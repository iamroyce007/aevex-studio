"""Reference-guided de-aging (Mode A) on the current footage.

The current frame is unwrapped into UV and measured exactly like the references; the selected age
profile is registered to it with optical flow and the *difference* (profile − current) of the
wrinkle band, pore band and chroma pattern is rendered back onto this frame's mesh, re-scaled by
this frame's illumination. Lighting (base/low bands), expression and geometry stay the current
frame's, so the performance is untouched, and a profile of the same age changes almost nothing.

  reference strength      overall weight of the transfer
  wrinkle reduction       share of the current wrinkle band replaced by the profile's
  texture preservation    share of the current pores kept (100 = keep all)
  identity preservation   weakens transfer around eyes/nose/mouth and enforces a minimum face-embedding
                          similarity to the original frame (edit is backed off until it holds)
  target age + blend      interpolate two age profiles of the same character by their recorded ages
  geometry preservation   < 100 nudges the face contour toward the profile's frontal contour (experimental)
  temporal stability      raises the correction-layer stabiliser for this edit
Profiles are loaded by the pipeline (consent-checked) into ``ctx.extras['reference_profiles']``.
"""

from __future__ import annotations

import threading

import cv2
import numpy as np

from aevex.ml import features
from aevex.ml.face import mesh as M
from aevex.ml.face_deaging import uv
from aevex.ml.face_deaging.profile import CONTOUR, STABLE, ProfileModel, blend, frontal_shape
from aevex.ml.face_deaging.stats import match_amounts, micro_stats
from aevex.ml.imaging import ops
from aevex.ml.transforms import retouch
from aevex.pipeline.graph import FaceContext, Node, register_node


def _v(p: dict, k: str, default: float) -> float:
    v = p.get(k, default)
    return float(default if v is None or v == "" else v) / 100.0


def _note(ctx: FaceContext, msg: str) -> None:
    notes = ctx.extras.setdefault("notes", [])
    if msg not in notes:
        notes.append(msg)


def resolve(ctx: FaceContext, p: dict | None = None) -> ProfileModel | None:
    """The profile model for this frame (secondary profile blended by target age), or None."""
    p = p if p is not None else (ctx.params("reference") or {})
    store = ctx.extras.get("reference_profiles") or {}
    a = store.get(p.get("age_profile") or "")
    if a is None:
        return None
    b = store.get(p.get("secondary_profile") or "")
    t = float(p.get("target_age") or 0)
    if b is None or t <= 0 or a.age is None or b.age is None or abs(b.age - a.age) < 1e-3:
        return a.model
    w = round(float(np.clip((t - a.age) / (b.age - a.age), 0, 1)), 2)
    cache = ctx.extras.setdefault("reference_cache", {})
    key = ("blend", a.id, b.id, w)
    if key not in cache:
        cache[key] = blend(a.model, b.model, w)
    return cache[key]


def _delta_maps(ctx: FaceContext, model: ProfileModel) -> np.ndarray:
    """(S, S, 5): profile − current detail (mid, fine, a, b) in UV, plus confidence.

    The current frame is unwrapped and measured exactly like the references, and the profile is
    registered to it with optical flow, so only real differences between the two transfer: a profile
    of the same age changes almost nothing, and resampling blur cancels out."""
    from aevex.ml.face_deaging.profile import _nconv, detail_u8, register, warp

    frame = ctx.frame if ctx.frame.dtype == np.uint8 else (ctx.frame >> 8).astype(np.uint8)
    atlas, conf = uv.unwrap(frame, ctx.face.landmarks)
    lab = ops.bgr2lab(atlas / 255.0)
    L, a, b = lab[..., 0], lab[..., 1], lab[..., 2]
    iod = uv.uv_raster().iod
    norm = _nconv(L, conf, retouch.SL * iod) + 5
    g_p, g_b = _nconv(L, conf, 2 * retouch.SP * iod), _nconv(L, conf, 2 * retouch.SB * iod)
    mid, fine = (g_p - g_b) / norm, (L - g_p) / norm
    core = conf > 0.3
    if core.sum() < 200:
        return np.zeros(conf.shape + (5,), np.float32)
    a_dev = _nconv(a, conf, retouch.SB * iod) - float(np.median(a[core]))
    b_dev = _nconv(b, conf, retouch.SB * iod) - float(np.median(b[core]))
    flow = register(model.reg if model.reg is not None else detail_u8(model.mid + model.fine, model.conf),
                    detail_u8(mid + fine, conf))
    pm = model.maps()
    pm = np.dstack([warp(pm[..., i], flow) for i in range(pm.shape[2])])
    return np.dstack([pm[..., 0] - mid, pm[..., 1] - fine, pm[..., 2] - a_dev, pm[..., 3] - b_dev,
                      np.minimum(pm[..., 4], np.clip(conf * 3, 0, 1))]).astype(np.float32)


def _identity_zone(ctx: FaceContext) -> np.ndarray:
    r = ctx.regions
    nose = r.poly(r.P([168, 6, 197, 195, 5, 4, 45, 275, 129, 358, 98, 327]))
    z = np.maximum.reduce([r.dilate(r.eyes, 0.12), r.dilate(nose, 0.05), r.dilate(r.lips, 0.10)])
    z = r.soften(z, 0.06)
    return z if z.shape == r.roi_shape else cv2.resize(z, (r.roi_shape[1], r.roi_shape[0]), interpolation=cv2.INTER_LINEAR)


_embedder = None
_emb_lock = threading.Lock()


def _get_embedder():
    global _embedder
    with _emb_lock:
        if _embedder is None:
            try:
                from aevex.ml.face.identity import SFaceEmbedder

                _embedder = SFaceEmbedder()
            except Exception:  # noqa: BLE001 - model missing: the guard reports itself as unavailable
                _embedder = False
    return _embedder or None


def _identity_guard(ctx: FaceContext, before: np.ndarray, idp: float) -> None:
    emb = _get_embedder()
    if emb is None:
        _note(ctx, "identity guard unavailable (SFace model missing)")
        return
    from aevex.ml.face.identity import cosine

    lm = ctx.face.landmarks
    e0 = emb.embed(ctx.frame, lm)
    after = ctx.work
    need = 0.70 + 0.25 * idp
    sim = 1.0
    for f in (1.0, 0.6, 0.3, 0.0):
        ctx.work = before + (after - before) * f
        sim = cosine(e0, emb.embed(ctx.result(), lm))
        if sim >= need:
            break
    ctx.extras["identity_similarity"] = round(float(sim), 4)
    ctx.extras.setdefault("identity_similarities", []).append(float(sim))


def _with_adapter(ctx: FaceContext, model: ProfileModel, adapter_id: str) -> ProfileModel:
    """Refine the profile's UV detail with the selected character adapter (per request, base untouched)."""
    from aevex.core.config import get_settings
    from aevex.ml.adapters import network
    from aevex.ml.adapters.manager import MANAGER, IsolationError

    cache = ctx.extras.setdefault("reference_cache", {})
    key = ("adapter", id(model), adapter_id)
    if key in cache:
        return cache[key]
    try:
        ad = MANAGER.adapter(adapter_id)
    except IsolationError as exc:
        _note(ctx, f"reference adapter unavailable: {exc}")
        cache[key] = model
        return model
    if ad.is_test_fixture and not get_settings().allow_test_fixture_models:
        _note(ctx, "reference adapter ignored: it is a test fixture, not a trained model")
        cache[key] = model
        return model
    mask = model.conf > 0.05
    x, idx = network.features(model.mid, model.fine, mask)
    y = MANAGER.infer(ad.base_model_id, x, adapter_id) / 20.0
    mid, fine = model.mid.copy(), model.fine.copy()
    mid.ravel()[idx], fine.ravel()[idx] = y[:, 0], y[:, 1]
    refined = ProfileModel(mid, fine, model.ab, model.conf, model.stats, model.shape, model.n_frames, model.reg)
    cache[key] = refined
    return refined


def apply(ctx: FaceContext, p: dict) -> None:
    model = resolve(ctx, p)
    if model is not None and p.get("adapter"):
        model = _with_adapter(ctx, model, str(p["adapter"]))
    if model is None:
        _note(ctx, "reference: no ready age profile is loaded for this project")
        return
    rs = _v(p, "reference_strength", 60)
    wr, tp, idp = _v(p, "wrinkle_reduction", 60), _v(p, "texture_preservation", 70), _v(p, "identity_preservation", 80)
    if rs <= 0:
        return
    skin_full = ctx.mask("face_skin")
    box = ctx.crop_box(skin_full, 0.05)
    if box is None:
        return
    x0, y0, x1, y1 = box
    rx0, ry0, _, _ = ctx.roi
    maps, cov = uv.render(_delta_maps(ctx, model), ctx.face.landmarks, (rx0 + x0, ry0 + y0, rx0 + x1, ry0 + y1))
    d_mid, d_fine, d_a, d_b, p_conf = (maps[..., i] for i in range(5))
    skin = skin_full[y0:y1, x0:x1]
    # visibility and profile confidence gate reliability; they are not strengths
    reliable = ops.smoothstep(cov, 0.03, 0.25) * ops.smoothstep(p_conf, 0.1, 0.5)
    w = rs * reliable * skin * (1 - 0.5 * idp * _identity_zone(ctx)[y0:y1, x0:x1])
    if w.max() <= 1e-3:
        _note(ctx, "reference: profile does not cover the visible face")
        return
    before = ctx.work.copy()
    iod = ctx.iod
    lab = ops.bgr2lab(ctx.work[y0:y1, x0:x1])
    L, a, b = lab[..., 0], lab[..., 1], lab[..., 2]
    bd = retouch.split(L, iod)
    norm = bd.base + 5
    bd.mid = bd.mid + d_mid * norm * wr * w
    bd.fine = bd.fine + d_fine * norm * (1 - tp) * w
    a += d_a * 0.6 * w
    b += d_b * 0.6 * w
    lab[..., 0] = bd.join()
    ctx.commit(ops.lab2bgr(lab), skin, box)
    if idp > 0:
        _identity_guard(ctx, before, idp)


# ----------------------------------------------------------------------------- micro-detail targets
def targets(ctx: FaceContext) -> dict[str, dict[str, float]]:
    """Per-module 'Historical match' amounts: how much of each current micro-detail to remove so this
    frame matches the selected age profile. Smoothed over time per track to avoid flicker."""
    if "reference_targets" in ctx.extras:
        return ctx.extras["reference_targets"]
    out: dict[str, dict[str, float]] = {}
    model = resolve(ctx)
    if model is not None and model.stats:
        cur = micro_stats(ctx.frame, ctx.face.landmarks)
        state = ctx.extras.setdefault("temporal", {})
        key = ("reference_stats", ctx.face.track)
        prev = state.get(key)
        if prev:
            cur = {k: 0.8 * prev.get(k, v) + 0.2 * v for k, v in cur.items()}
        state[key] = cur
        am = match_amounts(model.stats, cur)
        g = am.get
        out["under_eye"] = {k: v for k, v in {"dark_circles": g("under_eye_dark"), "wrinkles": g("under_eye_lines"),
                                               "fine_creases": g("under_eye_lines"), "crows_feet": g("crows_feet")}.items()
                            if v is not None}
        out["skin_details"] = {k: v for k, v in {"pores": g("pores"), "uneven_texture": g("texture"), "dark_spots": g("spots"),
                                                  "post_acne_marks": g("spots"), "redness": g("redness")}.items()
                               if v is not None}
        if "brow_density" in model.stats and "brow_density" in cur:
            out["eyebrows"] = {"density_gap": max(model.stats["brow_density"] - cur["brow_density"], 0.0),
                               "contrast_gap": max(model.stats.get("brow_contrast", 0) - cur.get("brow_contrast", 0), 0.0)}
    ctx.extras["reference_targets"] = out
    return out


# --------------------------------------------------------------------------------------- geometry
def _similarity(src: np.ndarray, dst: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """Least-squares similarity (scale, rotation, translation) mapping src → dst (Umeyama)."""
    ms, md = src.mean(0), dst.mean(0)
    s0, d0 = src - ms, dst - md
    u, sig, vt = np.linalg.svd(d0.T @ s0)
    r = u @ vt
    if np.linalg.det(r) < 0:
        u[:, -1] *= -1
        r = u @ vt
    scale = sig.sum() / max((s0 ** 2).sum(), 1e-9)
    return scale, r, md - scale * ms @ r.T


def contour_toward_profile(ctx: FaceContext, model: ProfileModel, strength: float,
                           keep: list[int] | None = None) -> tuple[np.ndarray, np.ndarray] | None:
    """(points, displacements) moving this frame's face contour toward the profile's frontal contour.

    Profile and frame are compared in an eye/nose-aligned frontal frame (similarity fit on stable
    points); only near-frontal views compare reliably, so turned heads are damped, and points below
    the mouth follow jaw opening and smiles instead of being corrected toward a neutral shape."""
    if model.shape is None or strength <= 0:
        return None
    from aevex.ml.facial_firmness.node import visibility

    cur = frontal_shape(ctx.lm)
    n = len(STABLE)
    s, r, t = _similarity(model.shape[:n], cur[:n])
    target = model.shape[n:] @ r.T * s + t
    delta = target - cur[n:]  # frontal frame, IOD units
    ex, ey, iod = ctx.regions.ex, ctx.regions.ey, ctx.iod
    disp = (delta[:, :1] * ex + delta[:, 1:] * ey) * iod
    pts = ctx.lm[CONTOUR]
    vis = min(visibility(ctx.lm).values())
    jaw = float(np.clip(max(ctx.blend_shape("jawOpen"), ctx.blend_shape("mouthSmileLeft"), ctx.blend_shape("mouthSmileRight")), 0, 1))
    below_mouth = ((pts - ctx.lm[M.R_MOUTH]) @ ey) > 0
    damp = np.where(below_mouth, 1 - jaw, 1.0)[:, None]
    disp = disp * strength * vis * damp
    mag = np.linalg.norm(disp, axis=1, keepdims=True)
    disp *= np.minimum(1.0, 0.04 * iod / np.maximum(mag, 1e-6))
    if keep is not None:
        sel = np.isin(np.asarray(CONTOUR), keep)
        pts, disp = pts[sel], disp[sel]
    return pts, disp


def geometry(ctx: FaceContext, p: dict) -> None:
    gp = _v(p, "geometry_preservation", 90)
    if gp >= 1.0:
        return
    model = resolve(ctx, p)
    if model is None:
        return
    from aevex.ml.geometry_deformation.node import plan_for

    out = contour_toward_profile(ctx, model, 1 - gp)
    if out is not None:
        plan_for(ctx).add(out[0], out[1], 0.12 * ctx.iod)


features.register("reference.deaging", "experimental",
                  "UV-space wrinkle/pore/chroma transfer from the character's own age profiles with an identity guard; "
                  "validated by infrastructure tests on synthetic references only")
features.register("reference.micro_detail", "available",
                  "historical-match targets for under-eye, skin details and brows from the age profile's measurements")

NODE = register_node(Node("reference", "reference", "appearance", apply, needs_segmentation=True))
GEOMETRY_NODE = register_node(Node("reference_geometry", "reference", "geometry", geometry))
