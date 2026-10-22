"""Face Geometry editor: chin, jaw line, cheekbones and cheeks, as shape and/or volume edits.

Geometry mode — every control is a displacement of canonical-mesh vertices in centimetres along the
face's own axes (lateral / up / forward). Each frame, the canonical mesh is fitted to that frame's 3D
landmarks with a similarity transform (rigid points only, temporally smoothed per track), and the
displacements are projected through it. So a chin pushed forward shows as the head turns, sizes stay
constant while the actor talks or turns, and left/right follow the subject, not the screen. The
result feeds the shared deformation plan (eyes, iris, lips and nose pinned; hair in front of the face
is held in place; smiles damp cheek edits, jaw opening damps chin edits; identity preservation caps
every point's travel).

Appearance mode — fullness, hollows, prominence, contour, cleft and chin projection are rendered as
lighting-relative highlight/shadow on skin only (never on beards), with pores re-injected: apparent
volume changes without moving anything. Hybrid applies both (appearance at half weight).

This is a bounded, landmark-driven model on MediaPipe's canonical mesh (Apache-2.0). FLAME is not used
(its licence is non-commercial research only); projection cannot be measured from a single 2D image.
"""

from __future__ import annotations

import cv2
import numpy as np

from aevex.ml import features
from aevex.ml.face import mesh as M
from aevex.ml.imaging import ops
from aevex.ml.transforms import retouch
from aevex.pipeline.graph import FaceContext, Node, register_node

CHIN_C = [152, 175, 199, 200]
CHIN = {"R": [148, 176, 149, 171, 140, 170, 32, 208], "L": [377, 400, 378, 396, 369, 395, 262, 428]}
JAW = {"R": [172, 136, 150, 58, 132, 215, 138], "L": [397, 365, 379, 288, 361, 435, 367]}
CHEEK = {"R": [205, 206, 187, 207, 147], "L": [425, 426, 411, 427, 376]}
BUCCAL = {"R": [192, 213, 214, 212, 216, 177], "L": [416, 433, 434, 432, 436, 401]}
ZYGO_LAT = {"R": [116, 123, 137, 227, 34, 147], "L": [345, 352, 366, 447, 264, 376]}  # lateral arch, clear of the lids
ZYGO_MID = {"R": [50, 101, 118, 100, 36], "L": [280, 330, 347, 329, 266]}
APEX = {"R": [116, 117, 118, 101, 100, 50, 123], "L": [345, 346, 347, 330, 329, 280, 352]}
SUBMALAR = {"R": [123, 147, 213, 192, 187, 50], "L": [352, 376, 433, 416, 411, 280]}
GAIN = 2.5  # 2× power; the deformation solver's rest term passes ~55-75 % of a control's displacement
RADIUS = 1.45  # influence radii scale: wide enough that every single control stays fold-free at ±100
SHAPE_KEYS = ("chin_width", "chin_length", "chin_projection", "chin_roundness", "chin_taper", "chin_symmetry",
              "chin_jaw_transition", "lower_face_width", "v_square", "cheekbone_width", "cheekbone_height",
              "cheekbone_prominence", "cheekbone_projection", "cheek_fullness", "midface_volume", "hollow_cheeks",
              "buccal_fullness", "cheek_symmetry", "sagging_reduction", "volume_restoration")
VOLUME_KEYS = ("chin_cleft", "chin_projection", "cheekbone_prominence", "cheekbone_projection", "cheek_fullness",
               "midface_volume", "hollow_cheeks", "cheek_contour", "volume_restoration")


def _sides(ctx: FaceContext) -> dict[str, dict]:
    return {"R": ctx.params("face_geometry", "right") or {}, "L": ctx.params("face_geometry", "left") or {}}


def _num(p: dict, k: str) -> float:
    v = p.get(k, 0)
    return float(v) / 100.0 if isinstance(v, (int, float)) and not isinstance(v, bool) else 0.0


def active(p: dict) -> bool:
    return any(_num(p, k) for k in SHAPE_KEYS + VOLUME_KEYS + ("reference_match",))


# ------------------------------------------------------------------------------- pose-aware frame
def _canonical() -> np.ndarray:
    from aevex.ml.face.pose import FLIP

    return M.canonical_mesh().vertices.astype(np.float64) * FLIP  # image-aligned axes: x right, y down, z away


def face_transform(ctx: FaceContext, smoothing: float = 0.0, key: str = "face_geometry_pose") -> tuple[float, np.ndarray]:
    """(scale px/cm, rotation) of the canonical mesh fitted to this frame's 3D landmarks (rigid points)."""
    src = _canonical()[M.RIGID]
    dst = ctx.face.landmarks[M.RIGID, :3].astype(np.float64)
    if ctx.face.landmarks.shape[1] < 3:
        dst = np.column_stack([dst[:, :2], np.zeros(len(dst))])
    ms, md = src.mean(0), dst.mean(0)
    a, b = src - ms, dst - md
    u, sig, vt = np.linalg.svd(b.T @ a)
    d = np.sign(np.linalg.det(u @ vt))
    r = u @ np.diag([1.0, 1.0, d]) @ vt
    s = float((sig * [1.0, 1.0, d]).sum() / max((a ** 2).sum(), 1e-9))
    state = ctx.extras.get("temporal")
    if state is not None and smoothing > 0:
        key = (key, ctx.face.track)
        prev = state.get(key)
        if prev is not None:
            k = 0.85 * smoothing
            s = k * prev[0] + (1 - k) * s
            u2, _, vt2 = np.linalg.svd(k * prev[1] + (1 - k) * r)
            r = u2 @ vt2
        state[key] = (s, r)
    return s, r


def _axes() -> dict[str, np.ndarray]:
    """Face-local unit directions in (flipped) canonical space, per side."""
    v = _canonical()
    lat_l = np.sign(v[263, 0] - v[33, 0]) * np.array([1.0, 0, 0])  # toward the subject's left
    up = np.sign(v[10, 1] - v[152, 1]) * np.array([0, 1.0, 0])  # forehead side
    fwd = np.sign(v[1, 2] - v[234, 2]) * np.array([0, 0, 1.0])  # nose-tip side
    return {"R": -lat_l, "L": lat_l, "up": up, "fwd": fwd}


# ---------------------------------------------------------------------------------- geometry stage
def _shape_moves(ctx: FaceContext, p: dict, sides: dict[str, dict]) -> list[tuple[list[int], np.ndarray, float]]:
    """(indices, canonical displacement cm per index (N, 3), influence radius in IOD) for every control."""
    ax = _axes()
    up, fwd = ax["up"], ax["fwd"]
    smile = float(np.clip(max(ctx.blend_shape("mouthSmileLeft"), ctx.blend_shape("mouthSmileRight")), 0, 1))
    jaw = float(np.clip(ctx.blend_shape("jawOpen"), 0, 1))
    moves: list[tuple[list[int], np.ndarray, float]] = []

    def add(ids, vec, radius):
        if np.abs(vec).max() > 1e-6:
            moves.append((list(ids), np.repeat(GAIN * np.asarray(vec, float)[None], len(ids), 0), RADIUS * radius))

    for side, ps in sides.items():
        lat = ax[side]
        g = lambda k: _num(ps, k)  # noqa: E731
        vr = g("volume_restoration")
        add(CHIN[side], lat * 0.38 * g("chin_width"), 0.14)
        add(CHIN[side][:3], (lat * 0.25 - up * 0.2) * g("chin_roundness"), 0.12)
        add(CHIN[side], (-lat * 0.3 + up * 0.1) * g("chin_taper"), 0.14)
        add(JAW[side][1:3], (-lat * 0.15) * g("chin_taper"), 0.15)
        add([JAW[side][2], CHIN[side][2]], (-lat * 0.25 + up * 0.15) * g("chin_jaw_transition"), 0.12)
        add(JAW[side], lat * 0.5 * g("lower_face_width"), 0.17)
        add(CHIN[side], lat * 0.2 * g("lower_face_width"), 0.15)
        add(JAW[side][:4], lat * 0.45 * g("v_square"), 0.16)
        add(CHIN[side][:3], (lat * 0.25 - up * 0.15) * g("v_square"), 0.13)
        cheek_damp = 1 - 0.5 * smile
        add(ZYGO_LAT[side], lat * 0.45 * g("cheekbone_width"), 0.15)
        add(ZYGO_LAT[side], up * 0.4 * g("cheekbone_height"), 0.15)
        add(ZYGO_LAT[side], (fwd * 0.5 + lat * 0.1) * g("cheekbone_projection"), 0.15)
        add(ZYGO_LAT[side], (fwd * 0.3 + lat * 0.2) * g("cheekbone_prominence"), 0.15)
        add(CHEEK[side], (lat * 0.35 + fwd * 0.3) * (g("cheek_fullness") + 0.4 * vr) * cheek_damp, 0.16)
        add(BUCCAL[side], lat * 0.15 * g("cheek_fullness") * cheek_damp, 0.14)
        add(ZYGO_MID[side] + CHEEK[side][:2], (fwd * 0.35 + up * 0.1) * (g("midface_volume") + 0.6 * vr) * cheek_damp, 0.15)
        add(BUCCAL[side], -lat * 0.3 * (g("hollow_cheeks") - 0.5 * vr) * cheek_damp, 0.14)
        add(BUCCAL[side], lat * 0.4 * g("buccal_fullness") * cheek_damp, 0.14)
        add(BUCCAL[side] + CHEEK[side], (up * 0.45 + lat * 0.05) * (g("sagging_reduction") + 0.3 * vr), 0.16)
        add(JAW[side][:3], up * 0.2 * (g("sagging_reduction") + 0.3 * vr), 0.16)
    chin_damp = 1 - 0.5 * jaw
    add(CHIN_C, -up * 0.45 * _num(p, "chin_length") * chin_damp, 0.16)
    for side in ("R", "L"):
        add(CHIN[side][:3], -up * 0.3 * _num(p, "chin_length") * chin_damp, 0.15)
        add(CHIN[side][:3], fwd * 0.6 * _num(p, "chin_projection") * chin_damp, 0.13)
    add(CHIN_C, fwd * 0.6 * _num(p, "chin_projection") * chin_damp, 0.14)
    return moves


def _symmetry(ctx: FaceContext, s: float, r: np.ndarray, groups: list[dict[str, list[int]]], amount: float
              ) -> list[tuple[list[int], np.ndarray, float]]:
    """Mirror each left/right point pair across the facial midline (in the fitted canonical frame) and
    move both halfway toward the mirrored average."""
    if amount <= 0:
        return []
    q = ctx.face.landmarks[:468, :3].astype(np.float64)
    if q.shape[1] < 3:
        return []
    can = (q - q[M.RIGID].mean(0)) @ r / max(s, 1e-9)  # frame → canonical-aligned (cm)
    mid_x = float(can[[1, 4, 5, 6, 168, 152, 10]].mean(0)[0])
    out = []
    for grp in groups:
        for i_r, i_l in zip(grp["R"], grp["L"]):
            pr, pl = can[i_r], can[i_l]
            mirror_l = np.array([2 * mid_x - pl[0], pl[1], pl[2]])
            mirror_r = np.array([2 * mid_x - pr[0], pr[1], pr[2]])
            out.append(([i_r], ((pr + mirror_l) / 2 - pr)[None] * amount, 0.12))
            out.append(([i_l], ((pl + mirror_r) / 2 - pl)[None] * amount, 0.12))
    return out


def geometry(ctx: FaceContext, p: dict) -> None:
    if p.get("mode", "hybrid") == "appearance":
        return
    from aevex.ml.geometry_deformation.node import plan_for

    sides = _sides(ctx)
    strength = _num(p, "geometry_strength") if "geometry_strength" in p else 1.0
    s, r = face_transform(ctx, _num(p, "temporal_stabilization"))
    moves = _shape_moves(ctx, p, sides)
    moves += _symmetry(ctx, s, r, [CHIN], _num(p, "chin_symmetry"))
    moves += _symmetry(ctx, s, r, [ZYGO_LAT, CHEEK, BUCCAL], _num(p, "cheek_symmetry"))
    plan = plan_for(ctx)
    iod = ctx.iod
    cap = (0.32 - 0.18 * _num(p, "identity_preservation")) * iod
    for ids, d_can, radius in moves:
        # canonical cm (image-aligned axes) → image pixels through the fitted rotation and scale
        d = (s * np.asarray(d_can) @ r.T)[:, :2] * strength
        mag = np.linalg.norm(d, axis=1, keepdims=True)
        d *= np.minimum(1.0, cap / np.maximum(mag, 1e-6))
        plan.add(ctx.lm[ids], d, radius * iod)
    rm = _num(p, "reference_match")
    if rm > 0:
        from aevex.ml.face_deaging.node import contour_toward_profile, resolve

        model = resolve(ctx)
        out = contour_toward_profile(ctx, model, rm * strength, keep=M.JAW) if model is not None else None
        if out is not None:
            plan.add(out[0], out[1], 0.12 * iod)
        elif model is None:
            notes = ctx.extras.setdefault("notes", [])
            msg = "face geometry: reference matching needs an age profile selected in Reference De-Aging"
            if msg not in notes:
                notes.append(msg)
    plan.pin(ctx.lm[M.LIPS_OUTER], 0.05 * iod)
    plan.pin(ctx.lm[[1, 4, M.R_ALAR, M.L_ALAR, 98, 327]], 0.05 * iod)
    hair = ctx.mask("face_occluders")
    if hair.any():  # hair in front of the face stays where it is (beards move with the face)
        ctx.extras.setdefault("geometry_occluders", []).append(hair)


# -------------------------------------------------------------------------------- appearance stage
def _hull_mask(ctx: FaceContext, ids: list[int], soft: float) -> np.ndarray:
    m = np.zeros(ctx.work.shape[:2], np.float32)
    cv2.fillConvexPoly(m, cv2.convexHull(ctx.lm[ids].astype(np.float32)).astype(np.int32), 1.0)
    return ops.gauss(m, soft * ctx.iod)


def appearance(ctx: FaceContext, p: dict) -> None:
    mode = p.get("mode", "hybrid")
    if mode == "geometry":
        return
    weight = 1.0 if mode == "appearance" else 0.5
    sides = _sides(ctx)
    skin_full = ctx.mask("face_skin")
    box = ctx.crop_box(skin_full, 0.05)
    if box is None:
        return
    x0, y0, x1, y1 = box
    iod = ctx.iod
    lab = ops.bgr2lab(ctx.work[y0:y1, x0:x1])
    L0 = lab[..., 0].copy()
    L = L0.copy()
    light = np.clip(ops.gauss(L, 0.1 * iod) / 60.0, 0.3, 1.5)  # amounts follow the scene's exposure
    skin = skin_full[y0:y1, x0:x1]
    crop = lambda m: m[y0:y1, x0:x1]  # noqa: E731
    delta = np.zeros_like(L)
    fill = np.zeros_like(L)
    zone = np.zeros_like(L)
    hollow = retouch.fold_depth(L, iod, 0.08, 0.3)
    low = ops.gauss(L, 0.03 * iod) - ops.gauss(L, 0.15 * iod)
    for side, ps in sides.items():
        g = lambda k: _num(ps, k) * weight  # noqa: E731
        apex, sub = crop(_hull_mask(ctx, APEX[side], 0.05)), crop(_hull_mask(ctx, SUBMALAR[side], 0.06))
        mass = crop(_hull_mask(ctx, CHEEK[side] + [50, 101] if side == "R" else CHEEK[side] + [280, 330], 0.06))
        prom, proj = g("cheekbone_prominence"), g("cheekbone_projection")
        delta += (5 * apex - 4 * sub) * prom + 4 * apex * proj
        full, mid, hol, vr = g("cheek_fullness"), g("midface_volume"), g("hollow_cheeks"), g("volume_restoration")
        fill += sub * max(full, 0) + mass * max(mid, 0) + sub * max(-hol, 0) + (sub + mass) * 0.8 * vr
        delta += 2 * mass * (max(full, 0) + max(mid, 0)) - 4 * sub * (max(-full, 0) + max(hol, 0)) - 3 * mass * max(-mid, 0)
        delta += g("cheek_contour") * 1.0 * low * np.clip(apex + sub, 0, 1)
        zone = np.maximum.reduce([zone, apex, sub, mass])
    p_w = {k: _num(p, k) * weight for k in ("chin_cleft", "chin_projection")}
    if p_w["chin_cleft"] or p_w["chin_projection"]:
        pad = crop(_hull_mask(ctx, [175, 199, 200, 171, 396, 208, 428], 0.03))
        line = np.zeros(ctx.work.shape[:2], np.float32)
        cv2.line(line, tuple(int(v) for v in ctx.lm[200]), tuple(int(v) for v in ctx.lm[152]), 1.0,
                 max(int(0.025 * iod), 1), cv2.LINE_AA)
        groove = crop(ops.gauss(line, 0.012 * iod))
        cl = p_w["chin_cleft"]
        delta += -5 * groove * max(cl, 0) + 3 * pad * p_w["chin_projection"]
        fill += pad * max(-cl, 0) * 1.5
        zone = np.maximum.reduce([zone, pad, groove])
    L = L + delta * light + fill * hollow
    lab[..., 0] = retouch.reinject_fine(L, L0, iod, 0.9)
    ctx.commit(ops.lab2bgr(lab), np.clip(zone * 1.5, 0, 1) * skin, box)


features.register("geometry.face_shape", "experimental",
                  "3D-aware bounded warp: canonical-mesh displacements projected through a per-frame similarity fit; "
                  "eyes/lips/nose pinned; not a learned 3D morphable model (FLAME not used: non-commercial licence)")
features.register("geometry.face_volume", "available", "lighting-relative highlight/shadow volume on skin; no geometry change")
features.register("geometry.reference_match", "experimental",
                  "jaw/chin/cheek contour matched to the selected age profile's frontal contour; projection is not "
                  "recoverable from 2D references")

GEOMETRY_NODE = register_node(Node("face_geometry", "face_geometry", "geometry", geometry, active=active, sided=True))
APPEARANCE_NODE = register_node(Node("face_geometry_appearance", "face_geometry", "appearance", appearance,
                                     needs_segmentation=True, active=active, sided=True))
