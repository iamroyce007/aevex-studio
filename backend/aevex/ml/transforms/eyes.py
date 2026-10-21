"""Eyes: iris colour/brightness, sclera whitening, eye contrast and clarity, under-eye shadows.

Masks come from the tracked iris landmarks (468–477) clipped by the eyelid polygon, so lids occlude
the iris naturally. Per eye, edits fade out as the eye closes (lid gap / eye width), so blinks never
paint colour onto the eyelid. Inside the iris the pupil (dark centre disc) and specular reflections
are excluded, and recolouring keeps the iris's own lightness texture (crypts, limbal ring).
"""

from __future__ import annotations

import numpy as np

from aevex.ml import features
from aevex.ml.face import mesh as M
from aevex.ml.imaging import ops
from aevex.ml.transforms import retouch
from aevex.ml.under_eye import node as under_eye
from aevex.pipeline.graph import FaceContext, Node, register_node

KEYS = ("iris_color_strength", "iris_brightness", "contrast", "whitening", "under_eye_shadows", "refinement")
EYES = {"R": (M.R_IRIS_CENTER, M.R_IRIS, 159, 145, 33, 133, "iris_r", "eye_r"),
        "L": (M.L_IRIS_CENTER, M.L_IRIS, 386, 374, 263, 362, "iris_l", "eye_l")}


def active(p: dict) -> bool:
    return any(float(p.get(k, 0) or 0) for k in KEYS)


def openness(lm: np.ndarray, side: str) -> float:
    _, _, up, lo, a, b, *_ = EYES[side]
    return float(np.linalg.norm(lm[up] - lm[lo]) / (np.linalg.norm(lm[a] - lm[b]) + 1e-6))


def _iris_parts(ctx: FaceContext, box, side: str, L: np.ndarray):
    """(texture weight, pupil, specular, normalized radius) for one iris, inside ``box``."""
    x0, y0, x1, y1 = box
    c_id, ring, *_, iris_name, _ = EYES[side]
    iris = ctx.regions.full(iris_name)[y0:y1, x0:x1]
    c = ctx.lm[c_id] - [x0, y0]
    r = float(np.mean(np.linalg.norm(ctx.lm[ring] - ctx.lm[c_id], axis=1))) + 1e-6
    yy, xx = np.mgrid[0:y1 - y0, 0:x1 - x0].astype(np.float32)
    rho = np.hypot(xx - c[0], yy - c[1]) / r
    core = iris > 0.5
    if core.sum() < 8:
        return None
    Lp = float(np.percentile(L[core], 5))
    Lm = float(np.median(L[core]))
    pupil = (1 - ops.smoothstep(rho, 0.38, 0.55)) * (1 - ops.smoothstep(L, Lp + 4, Lp + 12))
    spec = ops.smoothstep(L, Lm + 18, Lm + 32)
    return iris * (1 - pupil) * (1 - spec), pupil, spec, rho, iris


def apply(ctx: FaceContext, p: dict) -> None:
    v = {k: float(p.get(k, 0) or 0) / 100.0 for k in KEYS}
    if v["under_eye_shadows"]:
        s = v["under_eye_shadows"]
        under_eye.apply(ctx, {"shadow_correction": 100 * s, "dark_circles": 50 * s})
    if not any(v[k] for k in KEYS if k != "under_eye_shadows"):
        return
    zone_full = np.maximum.reduce([ctx.regions.full(n) for n in ("eyes", "lash_line_upper", "lash_line_lower")])
    box = ctx.crop_box(zone_full, 0.06)
    if box is None:
        return
    x0, y0, x1, y1 = box
    iod = ctx.iod
    lab = ops.bgr2lab(ctx.work[y0:y1, x0:x1])
    L, a, b = lab[..., 0], lab[..., 1], lab[..., 2]
    target = retouch.hex_to_lab(str(p.get("iris_color") or "#4a7bd0"))
    commit = np.zeros(L.shape, np.float32)
    # a far eye hidden behind the nose still gets (predicted) landmarks: never paint it onto the nose
    from aevex.ml.eyelashes.node import occlusion_mask

    visible = occlusion_mask(ctx)[y0:y1, x0:x1]
    widths = {"R": float(np.linalg.norm(ctx.lm[33] - ctx.lm[133])), "L": float(np.linalg.norm(ctx.lm[263] - ctx.lm[362]))}
    wmax = max(widths.values()) + 1e-6
    for side in ("R", "L"):
        gate = float(ops.smoothstep(np.float32(openness(ctx.lm, side)), 0.08, 0.16))
        gate *= float(ops.smoothstep(np.float32(widths[side] / wmax), 0.55, 0.7))  # strongly turned-away eye
        if gate <= 0:
            continue
        parts = _iris_parts(ctx, box, side, L)
        eye = ctx.regions.full(EYES[side][7])[y0:y1, x0:x1] * gate
        if parts is not None:
            tex, pupil, spec, rho, iris = parts
            tex = tex * gate
            sel = tex > 0.5
            if v["iris_color_strength"] and sel.sum() > 8:
                k = v["iris_color_strength"] * tex
                Lm, am, bm = (float(np.median(ch[sel])) for ch in (L, a, b))
                # this eye's white is the exposure reference (an eye in shadow gets a darker iris)
                scl = (eye > 0.5) & (iris < 0.1)
                Y_t = (retouch.scene_luminance(target[0], float(np.percentile(L[scl], 75)), 82.0) if scl.sum() > 8
                       else retouch.scene_luminance(target[0], ctx.skin_ref["L"], 65.0))
                L_new = retouch.scale_albedo(L, float(np.clip(Y_t / retouch.to_lin(Lm), 0.4, 2.5)))
                # real irises are low-chroma with radial texture: cap the target chroma, keep local variation
                tc = float(np.hypot(target[1], target[2])) + 1e-6
                ta, tb = target[1] * min(1.0, 22.0 / tc), target[2] * min(1.0, 22.0 / tc)
                cs = np.clip(L_new / max(target[0], 1.0), 0, 1.2) * (0.75 + 0.25 * ops.smoothstep(rho, 0.4, 0.9))
                a_new = ta * cs + 0.8 * (a - am)
                b_new = tb * cs + 0.8 * (b - bm)
                L, a, b = L + (L_new - L) * k, a + (a_new - a) * k, b + (b_new - b) * k
            if v["iris_brightness"]:
                L = L + 10 * v["iris_brightness"] * tex
            if v["contrast"]:
                limbal = ops.smoothstep(rho, 0.75, 0.92) * (1 - ops.smoothstep(rho, 1.0, 1.12)) * eye
                L = L - 5 * v["contrast"] * limbal
            commit = np.maximum(commit, iris * gate)
        if v["whitening"]:
            sclera = np.clip(eye - ops.gauss(parts[4] if parts is not None else np.zeros_like(eye), 0.01 * iod) * 1.5, 0, 1)
            sel = sclera > 0.5
            if sel.sum() > 8:
                w = v["whitening"] * sclera
                Lt = float(np.percentile(L[sel], 90))
                lift = np.maximum(Lt - ops.gauss(L, 0.02 * iod), 0) * 0.35
                L = np.minimum(L + w * lift, np.maximum(L, min(Lt + 3, 92)))
                a = a - w * 0.8 * np.maximum(a, 0)
                b = b - w * 0.6 * np.maximum(b - 2, 0)
                commit = np.maximum(commit, sclera)
        if v["contrast"]:
            Lm_loc = ops.gauss(L, 0.04 * iod)
            L = L + (L - Lm_loc) * 0.4 * v["contrast"] * eye
            commit = np.maximum(commit, eye)
    if v["refinement"]:
        zone = zone_full[y0:y1, x0:x1]
        L = L + (L - ops.gauss(L, 0.008 * iod)) * 0.8 * v["refinement"] * zone
        commit = np.maximum(commit, zone)
    ctx.commit(ops.lab2bgr(np.dstack([L, a, b])), commit * visible, box)


features.register("eyes.iris", "available", "iris recolour/brightness with pupil and specular exclusion, lid-occluded, blink-gated")
features.register("eyes.sclera", "available", "sclera redness/yellow reduction and bounded lift keeping eyeball shading")
features.register("eyes.clarity", "available", "local contrast, limbal ring definition and clarity in the eye zone")

NODE = register_node(Node("eyes", "eyes", "appearance", apply, active=active))
