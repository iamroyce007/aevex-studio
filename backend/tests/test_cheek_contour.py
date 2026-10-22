"""Cheek contouring: direction, cheekbones kept, pinned features, sides, locality, confidence, stability."""

from __future__ import annotations

import numpy as np

from aevex.ml.cheek_contour.node import CONTOUR, natural
from aevex.ml.face import mesh as M
from aevex.ml.face_geometry.node import ZYGO_LAT
from aevex.pipeline.graph import FaceFrame, process_face
from aevex.schemas.edit import EditDocument
from tests.test_face_geometry import close, disp, grab, requires_face_models, requires_testdata  # noqa: F401

pytestmark = [requires_face_models, requires_testdata]


def run(face, params, sides=None, presence=1.0, stages=("appearance", "geometry")):
    img, ff, seg = face
    state = {"params": params}
    if sides:
        state.update(link_sides=False, **sides)
    ff = FaceFrame(ff.frame_index, ff.track, ff.landmarks, ff.blendshapes, ff.pose, presence)
    return process_face(img, ff, EditDocument.model_validate({"modules": {"cheek_contour": state}}), seg,
                        stages=stages)


def inward(ctx, ids, side):
    u = ctx.regions.ex if side == "R" else -ctx.regions.ex  # toward the midline
    return float((disp(ctx, ids) @ u).mean())


def test_zero_is_the_original(close):
    out, ctx = run(close, {"cheek_fat": 0, "buccal": 0})
    assert np.array_equal(out, close[0]) and "geometry_disp" not in ctx.extras


def test_less_cheek_fat_narrows_the_cheeks_and_keeps_the_cheekbones(close):
    from aevex.ml.facial_firmness.node import visibility

    _, ctx = run(close, {"cheek_fat": -100, "naturalness": 0})
    iod = ctx.iod
    vis = visibility(ctx.lm)
    side = max(vis, key=vis.get)  # the side facing the camera; on a turned head the far jaw line sits by the pinned mouth
    contour = inward(ctx, CONTOUR[side]["mid"] + CONTOUR[side]["lower"], side)
    bone = abs(inward(ctx, ZYGO_LAT[side][:4], side))
    assert contour > 0.03 * iod, (side, contour / iod)
    assert bone < 0.3 * contour, (side, bone / iod, contour / iod)
    _, fuller = run(close, {"cheek_fat": 60, "naturalness": 0})
    assert inward(fuller, CONTOUR[side]["mid"], side) < -0.01 * fuller.iod  # positive adds fullness


def test_eyes_lips_nose_stay_and_the_background_is_untouched(close):
    img = close[0]
    out, ctx = run(close, {"cheek_fat": -100, "buccal": -100, "lower_cheek": -100, "naturalness": 0})
    iod = ctx.iod
    assert np.linalg.norm(disp(ctx, M.R_EYE + M.L_EYE), axis=1).max() < 0.006 * iod
    assert np.linalg.norm(disp(ctx, M.LIPS_INNER), axis=1).max() < 0.008 * iod
    assert np.linalg.norm(disp(ctx, [1, 4]), axis=1).max() < 0.01 * iod
    lm = ctx.face.landmarks[:468, :2]
    yy, xx = np.mgrid[0:img.shape[0], 0:img.shape[1]]
    centre, half = lm.mean(0), np.ptp(lm, axis=0).max() / 2
    far = np.hypot(xx - centre[0], yy - centre[1]) > half + 0.8 * iod
    assert np.array_equal(out[far], img[far])


def test_sides_are_independent_and_naturalness_softens(close):
    _, ctx = run(close, {}, sides={"left": {"cheek_fat": -100, "naturalness": 0}, "right": {"naturalness": 0}})
    left, right = inward(ctx, CONTOUR["L"]["mid"], "L"), inward(ctx, CONTOUR["R"]["mid"], "R")
    assert left > 0.01 * ctx.iod and abs(right) < 0.35 * left
    _, raw = run(close, {"cheek_fat": -100, "naturalness": 0})
    _, soft = run(close, {"cheek_fat": -100, "naturalness": 100})
    assert raw.geometry["max_disp_px"] > soft.geometry["max_disp_px"] > 0
    assert natural(0.1, 1.0) > 0.09 and natural(1.0, 1.0) < 0.5 and natural(-0.3, 0.0) == -0.3


def test_poor_tracking_suspends_the_effect(close):
    out, ctx = run(close, {"cheek_fat": -100}, presence=0.4)
    assert np.array_equal(out, close[0])
    assert any("paused" in n for n in ctx.extras.get("notes", []))


def test_definition_shades_skin_only(close):
    img = close[0]
    out, ctx = run(close, {"cheekbone_definition": 100, "naturalness": 0}, stages=("appearance",))
    changed = np.abs(out.astype(int) - img.astype(int)).max(2) > 2
    assert changed.sum() > 200
    x0, y0, x1, y1 = ctx.roi
    skin = np.zeros(img.shape[:2], np.float32)
    skin[y0:y1, x0:x1] = ctx.mask("face_skin")
    assert (changed & (skin < 0.05)).sum() < 0.05 * changed.sum() + 50  # shading stays on skin


def _toward_jaw(ctx, offset):
    """Mean displacement toward the jaw line of points ``offset`` eye distances below it (under the chin)."""
    from aevex.ml.cheek_contour.node import SUBMENTAL_IDX, jaw_normals

    pts, nrm = jaw_normals(ctx)
    i = SUBMENTAL_IDX
    q = pts[i] + nrm[i] * offset * ctx.iod
    d = ctx.extras["geometry_disp"][np.round(q[:, 1]).astype(int), np.round(q[:, 0]).astype(int)]
    return float((d * -nrm[i]).sum(1).mean())


def test_double_chin_compresses_the_tissue_under_the_chin_into_the_jaw(close):
    _, ctx = run(close, {"double_chin": 100, "naturalness": 0})
    iod = ctx.iod
    near, deep = _toward_jaw(ctx, 0.0), _toward_jaw(ctx, 0.36)
    assert deep > 0.04 * iod and deep > near + 0.02 * iod  # deeper tissue travels further: the fold is compressed
    # eyes and lips stay
    assert np.linalg.norm(disp(ctx, M.R_EYE + M.L_EYE), axis=1).max() < 0.01 * iod
    assert np.linalg.norm(disp(ctx, M.LIPS_INNER), axis=1).max() < 0.02 * iod


def test_jowls_chin_and_neck_slim_inward_and_overall_feeds_every_region(close):
    from aevex.ml.cheek_contour.node import JAW_LINE, JOWL_IDX, jaw_normals, lower_amounts

    _, ctx = run(close, {"jowl_fat": -100, "chin_fat": -100, "naturalness": 0})
    pts, nrm = jaw_normals(ctx)
    for side in "RL":
        i = JOWL_IDX[side]
        inward = float((disp(ctx, [JAW_LINE[k] for k in i]) * -nrm[i]).sum(1).mean())
        assert inward > 0.03 * ctx.iod, side
    amounts = lower_amounts({"R": {"face_slim": 100}, "L": {"face_slim": 100}}, 0.0)
    assert all(v > 0 for v in amounts.values())  # one slider slims cheeks, jowls, chin, double chin and neck
    fuller = lower_amounts({"R": {"jowl_fat": 60}, "L": {"jowl_fat": 60}}, 0.0)
    assert fuller["jowl_R"] < 0  # positive adds fullness


def test_double_chin_eases_off_when_the_mouth_opens(close):
    from aevex.pipeline.graph import FaceFrame
    from aevex.ml.face.landmarker import _DEFAULT_NAMES

    img, ff, seg = close
    b = np.array(ff.blendshapes, np.float32).copy()
    b[_DEFAULT_NAMES.index("jawOpen")] = 1.0
    opened = (img, FaceFrame(ff.frame_index, ff.track, ff.landmarks, b, ff.pose, ff.presence), seg)
    _, shut = run(close, {"double_chin": 50, "naturalness": 0})  # below the fold guard, so only the damping differs
    _, wide = run(opened, {"double_chin": 50, "naturalness": 0})
    assert _toward_jaw(wide, 0.36) < 0.6 * _toward_jaw(shut, 0.36)


def test_double_chin_shades_a_jaw_edge_on_the_neck(close):
    img = close[0]
    out, _ = run(close, {"double_chin": 100, "naturalness": 0}, stages=("appearance",))
    assert (np.abs(out.astype(int) - img.astype(int)).max(2) > 2).sum() > 150
