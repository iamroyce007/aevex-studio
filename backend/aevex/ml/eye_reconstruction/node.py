"""Eye Reconstruction Studio: eye and periocular geometry edits, optionally guided by a profile's eye model.

Geometry. Every control is a displacement in centimetres along the face's own axes (lateral / up / forward),
projected each frame through the head pose like Face Geometry, so a change in prominence is (correctly) almost
invisible from the front and shows as the eye's position against the cheek and brow as the head turns. Nothing is
a 2D bulge or a resize:
  the eye unit (lid margins + iris) moves as a whole for spacing, inclination and prominence: the iris is never
    scaled, and the opening keeps its shape;
  the lid margins reshape only for the eyelid opening, scaled by the current openness, so blinks and squints still
    close the eye fully; the iris centre is held while a lid moves;
  the upper sulcus, lower lid, brow ridge and orbital rim move as soft tissue around a held lid margin.
Every other module still pins the eyes; this module moves them through the plan's carried groups.

Reference guidance. With an age profile, the profile's fitted periocular shape is compared with this person's own
eye shape fitted from this video (the same multi-view fitter, `ml/periocular`). The difference, weighted by both
fits' per-vertex confidence and by "reference influence", is applied. Only age-related soft tissue follows the
reference: lid shape, lid and under-eye fullness, brow position, orbital volume and prominence. Eye spacing and
inclination are stable anatomy: the reference never changes them, the sliders do.

Appearance. Fullness, depth and brow ridge also change the light: a fuller upper lid fills the sulcus shadow, a
deep-set eye darkens it, bags catch light above a shadow. Lighting-relative, fine detail re-injected.

Visibility. An eye turned away from the camera fades its edits out (never drawn through the nose), and poor
tracking pauses the module. Values are relative edits, not clinical measurements.
"""

from __future__ import annotations

import numpy as np

from aevex.ml import features
from aevex.ml.cheek_contour.node import confidence, natural
from aevex.ml.face.pose import FLIP
from aevex.ml.face_geometry.node import _axes, _canonical, _hull_mask, _num, face_transform
from aevex.ml.imaging import ops
from aevex.ml.periocular.fit import GROUPS, IDX, IRIS, PRIOR_CM, vertex_normals
from aevex.ml.transforms import retouch
from aevex.pipeline.graph import FaceContext, Node, register_node

GEOMETRY_KEYS = ("eye_prominence", "eye_depth", "eye_spacing", "inclination", "eyelid_opening", "upper_lid_fullness",
                 "lower_lid_fullness", "brow_ridge", "orbital_contour")
SIDES = {"R": "right", "L": "left"}
# travel at ±100, in cm along the face axes (before the naturalness limiter and the per-point cap)
UNIT_CM, OPEN_CM, SOFT_CM = 0.22, 0.12, 0.18
INCLINE_DEG = 7.0
NOSE_RIDGE = [168, 6, 197, 195, 5, 4, 1]
MAX_OPEN = 0.5  # a lid can open only a little: what was under it was never filmed


def _sides(ctx: FaceContext) -> dict[str, dict]:
    return {s: ctx.params("eye_reconstruction", name) or {} for s, name in SIDES.items()}


def active(p: dict) -> bool:
    return any(_num(p, k) for k in GEOMETRY_KEYS) or bool(p.get("age_profile") and _num(p, "reference_influence"))


def _points(side: str) -> dict[str, list[int]]:
    G = GROUPS[side]
    c, ring = IRIS[side]
    margin = sorted(set(G["upper"] + G["lower"]))
    return {"margin": margin, "iris": [c] + ring, "unit": margin + [c] + ring, "up_lid": G["upper"][1:-1],
            "low_lid": G["lower"][1:-1], "sulcus": G["upper1"][2:5], "lower_full": G["lower1"][3:6] + G["lower2"][3:6],
            "brow": G["brow_l"] + G["brow_u"][1:4], "rim": G["lower3"][2:7]}


def lash_tips(lm: np.ndarray, P: dict, iod: float) -> tuple[np.ndarray, np.ndarray]:
    """Approximate lash-tip positions: upper lashes ~0.07 eye distances out from the lid margin, lower ~0.035,
    along the direction away from the eye's centre."""
    c = lm[P["margin"], :2].mean(0)

    def out(ids, length):
        p = lm[ids, :2]
        d = p - c
        return p + d / (np.linalg.norm(d, axis=1, keepdims=True) + 1e-6) * length * iod

    return out(P["up_lid"], 0.07), out(P["low_lid"], 0.035)


def visibility(r: np.ndarray, side: str) -> float:
    """1 when the eye faces the camera, fading to 0 as it turns away (MediaPipe invents hidden landmarks)."""
    G = GROUPS[side]
    n = vertex_normals()[[G["upper"][4], G["lower"][4]]].mean(0) * FLIP  # image-aligned: z points away
    toward = -(r @ (n / (np.linalg.norm(n) + 1e-9)))[2]
    return float(np.clip((toward - 0.2) / 0.3, 0, 1))


def openness(ctx: FaceContext) -> float:
    blink = max(ctx.blend_shape("eyeBlinkLeft"), ctx.blend_shape("eyeBlinkRight"))
    squint = max(ctx.blend_shape("eyeSquintLeft"), ctx.blend_shape("eyeSquintRight"))
    return float(np.clip(1.0 - max(blink, 0.6 * squint), 0, 1))


def reference_deltas(ctx: FaceContext, p: dict) -> dict[int, np.ndarray] | None:
    """Per-vertex canonical displacement (image-aligned axes, cm) toward the profile's eye shape, or None."""
    infl = _num(p, "reference_influence")
    pid = p.get("age_profile")
    ref = (ctx.extras.get("eye_shapes") or {}).get(pid) if pid else None
    fits = ctx.extras.get("eye_video")
    vid = fits.get(ctx.face.track) if fits is not None and ctx.face.track is not None else None
    if not infl or ref is None:
        return None
    if vid is None:
        _note(ctx, "eye reconstruction: this person's own eye shape could not be fitted from the video; reference skipped")
        return None
    w = np.clip(1 - ref.sd / PRIOR_CM, 0, 1) * np.clip(1 - vid.sd / PRIOR_CM, 0, 1)
    d = (ref.shape - vid.shape) * w * infl * FLIP
    return {v: d[i] for v, i in IDX.items()}


def _note(ctx: FaceContext, msg: str) -> None:
    notes = ctx.extras.setdefault("notes", [])
    if msg not in notes:
        notes.append(msg)


def geometry(ctx: FaceContext, p: dict) -> None:
    from aevex.ml.geometry_deformation.node import plan_for

    conf = confidence(ctx)
    if conf <= 0:
        _note(ctx, "eye reconstruction paused on frames where the face is not tracked reliably")
        return
    n = _num(p, "naturalness") if "naturalness" in p else 0.6
    s, r = face_transform(ctx, 0.7, key="eye_reconstruction_pose")
    plan = plan_for(ctx)
    iod = ctx.iod
    cap = (0.08 - 0.04 * n) * iod
    ax = _axes()
    up, fwd = ax["up"], ax["fwd"]
    C = _canonical()
    lm = ctx.lm
    open_ = openness(ctx)
    ref = reference_deltas(ctx, p)

    def project(d_can: np.ndarray, k: float) -> np.ndarray:
        d = (s * np.atleast_2d(d_can) @ r.T)[:, :2] * k
        mag = np.linalg.norm(d, axis=1, keepdims=True)
        return d * np.minimum(1.0, cap / np.maximum(mag, 1e-6))

    for side, ps in _sides(ctx).items():
        k = conf * visibility(r, side)
        if k <= 0:
            continue
        g = {key: natural(_num(ps, key), n) for key in GEOMETRY_KEYS}
        P = _points(side)
        lat = ax[side]
        # the eye as a unit: spacing, inclination, prominence (and the reference's prominence)
        unit = np.repeat((lat * g["eye_spacing"] + fwd * (g["eye_prominence"] - 0.35 * g["eye_depth"]))[None] * UNIT_CM,
                         len(P["unit"]), 0)
        if g["inclination"]:
            centre = C[P["margin"]].mean(0)
            rel = np.vstack([C[P["margin"]] - centre, np.zeros((len(P["iris"]), 3))])  # the iris sits at the centre
            th = np.radians(INCLINE_DEG) * g["inclination"]
            unit += (up[None] * (rel @ lat)[:, None] - lat[None] * (rel @ up)[:, None]) * th  # outer corner rises
        lids = np.zeros((len(P["up_lid"]) + len(P["low_lid"]), 3))
        o = min(g["eyelid_opening"], MAX_OPEN)
        lids[: len(P["up_lid"])] += up * OPEN_CM * o
        lids[len(P["up_lid"]):] -= up * 0.35 * OPEN_CM * o
        soft = {"sulcus": (-up * 0.4 + fwd * 0.7) * SOFT_CM * g["upper_lid_fullness"],
                "lower_full": (fwd * 0.8 - up * 0.2) * SOFT_CM * g["lower_lid_fullness"],
                "brow": (fwd * 0.9 - up * 0.25) * SOFT_CM * g["brow_ridge"] + (fwd * 0.6 - up * 0.15) * SOFT_CM * g["eye_depth"],
                "rim": fwd * SOFT_CM * g["orbital_contour"]}
        soft = {key: np.repeat(v[None], len(P[key]), 0) for key, v in soft.items()}
        if ref is not None:
            dm = np.array([ref[v] for v in P["margin"]])
            unit += fwd * float(dm.mean(0) @ fwd)  # prominence follows the reference; spacing and tilt never do
            shape = {v: ref[v] - dm.mean(0) for v in P["margin"]}  # lid shape, without the unit move
            lids += np.array([shape[v] for v in P["up_lid"] + P["low_lid"]])
            for key in soft:
                soft[key] = soft[key] + np.array([ref[v] for v in P[key]])
        lids *= open_  # a closing lid closes fully: the edit fades with the blink
        nose = lm[NOSE_RIDGE]  # a turned head's far eye sits by the nose: the nose never follows it
        d_unit = project(unit, k)
        tips_u, tips_l = lash_tips(lm, P, iod)
        lash_d = np.vstack([d_unit[[P["margin"].index(v) for v in P["up_lid"]]], d_unit[[P["margin"].index(v) for v in P["low_lid"]]]])
        plan.carry(np.vstack([lm[P["unit"]], tips_u, tips_l]), np.vstack([d_unit, lash_d]), 0.09 * iod,
                   pins=nose, pin_sigma=0.03 * iod)
        d_lids = project(lids, k)
        # lashes ride on the lid margin: their tips get the margin's move, so they travel instead of stretching
        plan.carry(np.vstack([lm[P["up_lid"] + P["low_lid"]], tips_u, tips_l]), np.vstack([d_lids, d_lids]), 0.035 * iod,
                   pins=np.vstack([lm[P["iris"][:1]], nose]), pin_sigma=0.02 * iod)
        plan.carry(lm[P["sulcus"]], project(soft["sulcus"], k), 0.05 * iod, pins=lm[P["up_lid"]], pin_sigma=0.015 * iod)
        plan.carry(lm[P["lower_full"]], project(soft["lower_full"], k), 0.05 * iod, pins=lm[P["low_lid"]], pin_sigma=0.015 * iod)
        plan.add(lm[P["brow"]], project(soft["brow"], k), 0.07 * iod)
        plan.add(lm[P["rim"]], project(soft["rim"], k), 0.08 * iod)
    hair = ctx.mask("face_occluders")
    if hair.any():
        ctx.extras.setdefault("geometry_occluders", []).append(hair)


def appearance(ctx: FaceContext, p: dict) -> None:
    conf = confidence(ctx)
    n = _num(p, "naturalness") if "naturalness" in p else 0.6
    if conf <= 0:
        return
    s, r = face_transform(ctx, 0.7, key="eye_reconstruction_pose")
    vals = {}
    for side, ps in _sides(ctx).items():
        g = {key: natural(_num(ps, key), n) for key in GEOMETRY_KEYS}
        k = conf * visibility(r, side)
        if k > 0 and any(g[key] for key in ("eye_prominence", "eye_depth", "upper_lid_fullness", "lower_lid_fullness",
                                             "brow_ridge", "orbital_contour")):
            vals[side] = (g, k)
    if not vals:
        return
    G0 = {side: GROUPS[side] for side in vals}
    region = np.zeros(ctx.work.shape[:2], np.float32)
    for side, G in G0.items():
        region = np.maximum(region, _hull_mask(ctx, G["brow_l"] + G["lower3"], 0.03))
    box = ctx.crop_box(region, 0.03)
    if box is None:
        return
    x0, y0, x1, y1 = box
    iod = ctx.iod
    lab = ops.bgr2lab(ctx.work[y0:y1, x0:x1])
    L0 = lab[..., 0].copy()
    light = np.clip(ops.gauss(L0, 0.1 * iod) / 60.0, 0.3, 1.5)
    crop = lambda m: m[y0:y1, x0:x1]  # noqa: E731
    delta = np.zeros_like(L0)
    zone = np.zeros_like(L0)
    for side, (g, k) in vals.items():
        G = G0[side]
        opening = crop(_hull_mask(ctx, G["upper"] + G["lower"], 0.008))
        sulcus = crop(_hull_mask(ctx, G["upper1"] + G["upper2"], 0.025)) * (1 - opening)
        band = crop(_hull_mask(ctx, G["lower1"] + G["lower2"][2:7], 0.02)) * (1 - opening)
        rim = crop(_hull_mask(ctx, G["lower2"][2:7] + G["lower3"][2:7], 0.025)) * (1 - band) * (1 - opening)
        delta += sulcus * (4.5 * g["upper_lid_fullness"] + 2.0 * g["eye_prominence"] - 6.0 * g["eye_depth"] - 3.0 * g["brow_ridge"]) * light * k
        delta += band * 4.0 * g["lower_lid_fullness"] * light * k
        delta += rim * (3.0 * g["orbital_contour"] - 3.5 * g["lower_lid_fullness"]) * light * k
        zone = np.maximum.reduce([zone, sulcus, band, rim])
    L = L0 + delta
    lab[..., 0] = retouch.reinject_fine(L, L0, iod, 0.9)
    ctx.commit(ops.lab2bgr(lab), np.clip(zone * 1.5, 0, 1), box)


features.register("geometry.eye_reconstruction", "experimental",
                  "pose-projected eye and periocular geometry (eye unit, lids, soft tissue) with optional guidance from "
                  "a profile's multi-reference eye model; relative edits, not clinical measurements")

GEOMETRY_NODE = register_node(Node("eye_reconstruction", "eye_reconstruction", "geometry", geometry, active=active, sided=True))
APPEARANCE_NODE = register_node(Node("eye_reconstruction_appearance", "eye_reconstruction", "appearance", appearance,
                                     active=active, sided=True))
