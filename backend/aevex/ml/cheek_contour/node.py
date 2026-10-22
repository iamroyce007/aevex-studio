"""Cheek contouring: cheek-fat and puffiness reduction, buccal, midface and lower-cheek fullness, and
cheekbone and jawline definition, independent of the Face Geometry chin and cheekbone controls.

Geometry: displacements in centimetres along the face's own axes (lateral / forward / up), projected
each frame through the canonical-mesh similarity fit (as Face Geometry does), applied only to
soft-tissue points below the zygomatic arch:
  upper cheek   contour just under the cheekbone + the anterior cheek mass
  mid cheek     the buccal hollow and the contour beside it
  lower cheek   the contour toward the jaw angle and the tissue above it
The cheekbone arch itself gets no control points, so "less cheek fat" narrows the soft contour and
leaves cheekbone width alone. Lips, nose and eyes stay pinned by the shared deformation plan; smiles
damp the cheek edits (cheeks bulge when we smile) and jaw opening damps the lower cheek.

Appearance: cheekbone definition deepens the submalar shadow and lifts the cheekbone highlight;
jawline definition darkens just under the jaw edge; puffiness flattens (or adds) the broad convex
highlight of the cheeks. Lighting-relative, on skin only, pores kept.

Naturalness compresses large values (soft saturation) and caps every point's travel. Low tracking
confidence (presence, pose fit) fades the effect out instead of distorting the face.

This is an appearance-based approximation of soft-tissue fullness from landmarks; it does not measure
fat or tissue volume.
"""

from __future__ import annotations

import numpy as np

from aevex.ml import features
from aevex.ml.face_geometry.node import APEX, CHEEK, SUBMALAR, _axes, _hull_mask, _num, face_transform
from aevex.ml.imaging import ops
from aevex.ml.transforms import retouch
from aevex.pipeline.graph import FaceContext, Node, register_node

BIPOLAR = ("cheek_fat", "buccal", "midface", "lower_cheek", "puffiness")
DEFINITION = ("cheekbone_definition", "jawline_definition")
CONTOUR = {"R": {"upper": [93, 132], "mid": [132, 58], "lower": [58, 172, 136]},
           "L": {"upper": [323, 361], "mid": [361, 288], "lower": [288, 397, 365]}}
INNER = {"R": {"upper": [205, 187], "mid": [192, 213, 216], "lower": [214, 212, 135]},
         "L": {"upper": [425, 411], "mid": [416, 433, 436], "lower": [434, 432, 364]}}
JAW_EDGE = {"R": [172, 136, 150, 149, 176], "L": [397, 365, 379, 378, 400]}
CM = 0.9  # travel of a contour point at ±100 before the solver's rest term (cm along the face axes)

# Lower-face fat: jowls and chin pad (bipolar: negative reduces), double chin, neck and overall slimming (0..100)
LOWER = ("jowl_fat", "chin_fat", "double_chin", "neck_fat", "face_slim")
JAW_LINE = [172, 136, 150, 149, 176, 148, 152, 377, 400, 378, 379, 365, 397]  # jaw angle → chin → jaw angle
JOWL_IDX = {"R": [1, 2, 3], "L": [9, 10, 11]}
CHIN_IDX = [4, 5, 6, 7, 8]
SUBMENTAL_IDX = list(range(2, 11))
SUBMENTAL_TAPER = np.array([0.3, 0.6, 0.9, 1.0, 1.0, 1.0, 0.9, 0.6, 0.3])
# under-chin compression: (offset below the jaw line, travel toward it) in eye distances at 100. The travel grows
# with depth, so the soft tissue between jaw and neck is compressed into the jaw edge (a fold guard bounds it)
SUBMENTAL = ((0.0, 0.04), (0.12, 0.08), (0.24, 0.12), (0.36, 0.155), (0.5, 0.15), (0.65, 0.09))


def _sides(ctx: FaceContext) -> dict[str, dict]:
    return {"R": ctx.params("cheek_contour", "right") or {}, "L": ctx.params("cheek_contour", "left") or {}}


def active(p: dict) -> bool:
    return any(_num(p, k) for k in BIPOLAR + DEFINITION + LOWER)


def _slimmed(sides: dict[str, dict]) -> dict[str, dict]:
    """Overall face slimming feeds every region: cheeks here, the lower face in ``lower_amounts``."""
    out = {}
    for side, ps in sides.items():
        sl = _num(ps, "face_slim")
        ps = dict(ps)
        if sl:
            ps["cheek_fat"] = float(np.clip(_num(ps, "cheek_fat") - 0.6 * sl, -1, 1)) * 100
            ps["buccal"] = float(np.clip(_num(ps, "buccal") - 0.4 * sl, -1, 1)) * 100
        out[side] = ps
    return out


def lower_amounts(sides: dict[str, dict], n: float) -> dict[str, float]:
    """Reduction amounts (positive = less fat): jowls per side, chin, double chin, neck per side."""
    g = {side: {k: natural(_num(ps, k), n) for k in LOWER} for side, ps in sides.items()}
    mean = lambda k: (g["R"][k] + g["L"][k]) / 2  # noqa: E731 - central regions take both sides' value
    out = {"chin": -mean("chin_fat") + 0.5 * mean("face_slim"), "double_chin": mean("double_chin") + 0.9 * mean("face_slim")}
    for side in ("R", "L"):
        out[f"jowl_{side}"] = -g[side]["jowl_fat"] + 0.8 * g[side]["face_slim"]
        out[f"neck_{side}"] = g[side]["neck_fat"] + 0.5 * g[side]["face_slim"]
    return out


def jaw_normals(ctx: FaceContext) -> tuple[np.ndarray, np.ndarray]:
    """Jaw-line points and their outward unit normals (away from the face), in ROI pixels."""
    pts = ctx.lm[JAW_LINE].astype(np.float64)
    t = np.gradient(pts, axis=0)
    nrm = np.stack([t[:, 1], -t[:, 0]], 1)
    nrm /= np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-9
    centre = ctx.lm[:468].mean(0)
    flip = ((pts - centre) * nrm).sum(1) < 0
    nrm[flip] *= -1
    return pts, nrm


def lower_geometry(ctx: FaceContext, plan, amounts: dict[str, float], conf: float, cap: float) -> None:
    iod = ctx.iod
    pts, nrm = jaw_normals(ctx)
    up = -ctx.regions.ey
    smile = float(np.clip(max(ctx.blend_shape("mouthSmileLeft"), ctx.blend_shape("mouthSmileRight")), 0, 1))
    jaw = float(np.clip(ctx.blend_shape("jawOpen"), 0, 1))

    def add(p, d, radius):
        d = np.atleast_2d(d) * conf
        mag = np.linalg.norm(d, axis=1, keepdims=True)
        plan.add(p, d * np.minimum(1.0, cap / np.maximum(mag, 1e-6)), radius * iod)

    for side in ("R", "L"):
        j = amounts[f"jowl_{side}"] * (1 - 0.4 * smile) * (1 - 0.4 * jaw)
        if j:
            i = JOWL_IDX[side]
            add(pts[i], (-nrm[i] * 0.15 + up * 0.04) * j * iod, 0.14)
        nk = amounts[f"neck_{side}"]
        if nk:
            base = ctx.lm[172 if side == "R" else 397]
            inward = ctx.regions.ex if side == "R" else -ctx.regions.ex
            neck = np.array([base + ctx.regions.ey * k * iod for k in (0.25, 0.5, 0.75)])
            add(neck, inward * 0.12 * nk * iod, 0.18)
    c = amounts["chin"] * (1 - 0.5 * jaw)
    if c:
        add(pts[CHIN_IDX], -nrm[CHIN_IDX] * 0.09 * c * iod, 0.11)
    dc = amounts["double_chin"] * (1 - 0.6 * jaw)  # an open mouth drops the chin: the under-chin edit eases off
    if dc:
        i = SUBMENTAL_IDX
        for off, travel in SUBMENTAL:  # tapered toward the jaw sides: an abrupt edge there would shear the neck
            add(pts[i] + nrm[i] * off * iod, -nrm[i] * (travel * dc * iod * SUBMENTAL_TAPER)[:, None], 0.15)


def natural(v: float, n: float) -> float:
    """Soft limiter: small values pass unchanged, strong ones are compressed (tanh), more so with naturalness."""
    k = 2.0 * n
    if k < 1e-3 or v == 0:
        return v
    return float(np.tanh(k * v) / k)


def confidence(ctx: FaceContext) -> float:
    """1 with a well-tracked face; fades to 0 as landmark presence or the pose fit degrade."""
    c = float(np.clip((ctx.face.presence - 0.5) / 0.35, 0, 1))
    if ctx.face.pose is not None:
        c *= float(np.clip(1 - (ctx.face.pose.error - 0.04) / 0.06, 0, 1))
    return c


def _moves(ctx: FaceContext, sides: dict[str, dict], n: float) -> list[tuple[list[int], np.ndarray, float]]:
    ax = _axes()
    fwd, up = ax["fwd"], ax["up"]
    smile = float(np.clip(max(ctx.blend_shape("mouthSmileLeft"), ctx.blend_shape("mouthSmileRight")), 0, 1))
    jaw = float(np.clip(ctx.blend_shape("jawOpen"), 0, 1))
    damp = {"upper": 1 - 0.5 * smile, "mid": 1 - 0.5 * smile, "lower": (1 - 0.4 * smile) * (1 - 0.5 * jaw)}
    out: list[tuple[list[int], np.ndarray, float]] = []
    for side, ps in sides.items():
        lat = ax[side]
        g = {k: natural(_num(ps, k), n) for k in BIPOLAR + DEFINITION}
        zone = {"upper": 0.4 * g["cheek_fat"] + 0.35 * g["midface"] + 0.3 * g["puffiness"],
                "mid": g["cheek_fat"] + g["buccal"] + 0.35 * g["puffiness"],
                "lower": 0.8 * g["cheek_fat"] + g["lower_cheek"] + 0.5 * g["buccal"] + 0.35 * g["puffiness"]}
        for z, v in zone.items():
            if abs(v) < 1e-4:
                continue
            v *= damp[z]
            radius = 0.11 if z == "upper" else 0.15  # the upper zone sits under the cheekbone: keep it tight
            out.append((CONTOUR[side][z], np.repeat((lat * CM * v)[None], len(CONTOUR[side][z]), 0), radius))
            inner = lat * 0.45 + fwd * (0.9 if z == "upper" else 0.55)  # the cheek mass also sits forward
            out.append((INNER[side][z], np.repeat((inner * CM * 0.6 * v)[None], len(INNER[side][z]), 0), 0.12))
        if g["midface"]:
            out.append((INNER[side]["upper"], np.repeat(((fwd * 0.5 + up * 0.08) * CM * g["midface"] * damp["upper"])[None], 2, 0), 0.12))
        if g["cheekbone_definition"]:  # a little hollow under the cheekbone; the arch itself does not move
            ids = SUBMALAR[side][:3]
            out.append((ids, np.repeat(((-lat * 0.3 - fwd * 0.3) * CM * g["cheekbone_definition"])[None], len(ids), 0), 0.10))
    return out


def geometry(ctx: FaceContext, p: dict) -> None:
    from aevex.ml.geometry_deformation.node import plan_for

    conf = confidence(ctx)
    if conf <= 0:
        _note(ctx, "cheek contouring paused on frames where the face is not tracked reliably")
        return
    n = _num(p, "naturalness") if "naturalness" in p else 0.6
    raw = _sides(ctx)
    sides = _slimmed(raw)
    s, r = face_transform(ctx, 0.7, key="cheek_contour_pose")
    plan = plan_for(ctx)
    iod = ctx.iod
    cap = (0.15 - 0.07 * n) * iod
    corners = ctx.lm[[61, 291]]
    for ids, d_can, radius in _moves(ctx, sides, n):
        # points next to the mouth corners would push against the lip pins, whose falloff then widens and freezes
        # the whole lower cheek; the cheek moves through the points farther out
        near = np.linalg.norm(ctx.lm[ids][:, None] - corners[None], axis=2).min(1) < 0.4 * iod
        if near.all():
            continue
        ids, d_can = [i for i, x in zip(ids, near) if not x], np.asarray(d_can)[~near]
        d = (s * d_can @ r.T)[:, :2] * conf
        mag = np.linalg.norm(d, axis=1, keepdims=True)
        d *= np.minimum(1.0, cap / np.maximum(mag, 1e-6))
        plan.add(ctx.lm[ids], d, radius * iod)
    for side, ps in sides.items():  # jawline definition: tuck the soft tissue just under the jaw edge
        u = natural(_num(ps, "jawline_definition"), n)
        if u > 0:
            below = ctx.lm[JAW_EDGE[side]] + ctx.regions.ey * 0.12 * iod
            plan.add(below, -ctx.regions.ey * 0.05 * iod * u * conf, 0.14 * iod)
    lower_geometry(ctx, plan, lower_amounts(raw, n), conf, (0.26 - 0.1 * n) * iod)
    hair = ctx.mask("face_occluders")  # hanging hair stays; beards move with the face
    if hair.any():
        ctx.extras.setdefault("geometry_occluders", []).append(hair)


def _note(ctx: FaceContext, msg: str) -> None:
    notes = ctx.extras.setdefault("notes", [])
    if msg not in notes:
        notes.append(msg)


def _band(ctx: FaceContext, idx: list[int], depth: float, soft: float) -> np.ndarray:
    """Soft mask of the band from the jaw line to ``depth`` eye distances below it (outside the face)."""
    import cv2

    pts, nrm = jaw_normals(ctx)
    poly = np.vstack([pts[idx], (pts[idx] + nrm[idx] * depth * ctx.iod)[::-1]]).astype(np.int32)
    m = np.zeros(ctx.work.shape[:2], np.float32)
    cv2.fillPoly(m, [poly], 1.0)
    return ops.gauss(m, soft * ctx.iod)


def appearance(ctx: FaceContext, p: dict) -> None:
    conf = confidence(ctx)
    n = _num(p, "naturalness") if "naturalness" in p else 0.6
    raw = _sides(ctx)
    sides = _slimmed(raw)
    vals = {side: {k: natural(_num(ps, k), n) for k in ("puffiness", "cheekbone_definition", "jawline_definition")}
            for side, ps in sides.items()}
    low = lower_amounts(raw, n)
    dc = max(low["double_chin"], 0.0)
    jowl = max(low["jowl_R"], low["jowl_L"], 0.0)
    if conf <= 0 or not (any(v for d in vals.values() for v in d.values()) or dc or jowl):
        return
    skin_full = ctx.mask("face_skin")
    # the double chin and the jaw shadow sit on neck skin, below the face; beards are left as they are
    lower_skin = np.clip(np.maximum(skin_full, ctx.mask("neck")) * (1 - ctx.mask("facial_hair")), 0, 1)
    under = _band(ctx, list(range(1, 12)), 0.45, 0.03) if (dc or jowl) else np.zeros_like(skin_full)
    box = ctx.crop_box(np.maximum(skin_full, under), 0.05)
    if box is None:
        return
    x0, y0, x1, y1 = box
    iod = ctx.iod
    lab = ops.bgr2lab(ctx.work[y0:y1, x0:x1])
    L0 = lab[..., 0].copy()
    light = np.clip(ops.gauss(L0, 0.1 * iod) / 60.0, 0.3, 1.5)
    crop = lambda m: m[y0:y1, x0:x1]  # noqa: E731
    convex = np.maximum(ops.gauss(L0, 0.04 * iod) - ops.gauss(L0, 0.16 * iod), 0)  # broad cheek highlight
    delta = np.zeros_like(L0)
    zone = np.zeros_like(L0)
    for side, v in vals.items():
        apex, sub = crop(_hull_mask(ctx, APEX[side], 0.05)), crop(_hull_mask(ctx, SUBMALAR[side], 0.06))
        mass = crop(_hull_mask(ctx, CHEEK[side] + INNER[side]["mid"], 0.06))
        jaw = crop(_hull_mask(ctx, JAW_EDGE[side] + [int(i) for i in INNER[side]["lower"]], 0.04))
        cd, jd, pf = v["cheekbone_definition"], v["jawline_definition"], v["puffiness"]
        delta += (2.5 * apex - 4.0 * sub) * cd * light
        delta += -2.5 * jaw * jd * light
        delta += np.clip(pf, -1, 1) * 0.7 * convex * mass  # negative flattens the puffy highlight
        zone = np.maximum.reduce([zone, apex * (cd > 0), sub * (cd > 0), jaw * (jd > 0), mass * (pf != 0)])
    if dc or jowl:
        band = crop(under) * crop(lower_skin)
        if dc:
            # the double chin's fold: lighten its dark crease lines and flatten the bulge's highlight. Creases are
            # measured against a skin-only blur, and kept off the skin's edge: where a dark neck meets a white
            # collar the boundary itself would otherwise read as a crease and turn into a bright stripe.
            m = crop(lower_skin)
            base = ops.gauss(L0 * m, 0.03 * iod) / np.maximum(ops.gauss(m, 0.03 * iod), 1e-3)
            crease = np.clip(L0 - base, -8.0, 0)
            inner = np.clip((ops.gauss(m, 0.04 * iod) - 0.8) / 0.15, 0, 1)  # fades out within ~0.05 eye distances of non-skin
            delta += band * inner * (-crease * 0.75 * dc) - band * convex * 0.6 * dc
        # a defined jaw casts a soft shadow onto the neck just below its edge
        edge = crop(_band(ctx, list(range(1, 12)), 0.09, 0.02)) * crop(lower_skin)
        jd_eff = max(0.6 * dc, 0.45 * jowl, *(v["jawline_definition"] for v in vals.values()))
        delta += -4.0 * edge * jd_eff * light
        zone = np.maximum.reduce([zone, band, edge])
        skin_full = np.maximum(skin_full, lower_skin * (under > 0.01))
    L = L0 + delta * conf
    lab[..., 0] = retouch.reinject_fine(L, L0, iod, 0.9)
    ctx.commit(ops.lab2bgr(lab), np.clip(zone * 1.5, 0, 1) * crop(skin_full), box)


features.register("geometry.cheek_contour", "experimental",
                  "landmark-driven soft-tissue contouring (cheek fat, buccal, midface, lower cheek, puffiness) with the "
                  "cheekbone arch left in place; an appearance approximation, not a fat or volume measurement")

GEOMETRY_NODE = register_node(Node("cheek_contour", "cheek_contour", "geometry", geometry, active=active, sided=True))
APPEARANCE_NODE = register_node(Node("cheek_contour_appearance", "cheek_contour", "appearance", appearance,
                                     needs_segmentation=True, active=active, sided=True))
