"""Phase 6 acceptance: firmness texture is local; geometry is bounded, fold-free and keeps eyes/lips/nose."""

from __future__ import annotations

import numpy as np
import pytest

from tests.conftest import TESTDATA, requires_face_models, requires_testdata

from aevex.ml.face import mesh as M
from aevex.ml.face.segmenter import MultiClassSegmenter, head_crop_box
from aevex.ml.face.tracker import FaceTracker
from aevex.pipeline.graph import FaceFrame, load_modules, process_face
from aevex.schemas.edit import EditDocument
from aevex.services.media_ingestion.probe import probe
from aevex.services.transcoding.frames import FrameDecoder

pytestmark = [requires_face_models, requires_testdata]
load_modules()

ALL_GEOMETRY = {"cheek_lift": 100, "jowls": 100, "jawline": 100, "lower_face": 100, "double_chin": 100,
                "neck_tightening": 100, "brow_lift": 100, "contour_refinement": 100}


@pytest.fixture(scope="module")
def face():
    p = TESTDATA / "mixkit-33277.mp4"
    tr = FaceTracker()
    for fr in FrameDecoder(p, probe(p)):
        obs = tr.process(fr.index, fr.image)
        if fr.index == 50:
            break
    img, o = fr.image, obs[0]
    seg = MultiClassSegmenter().segment(img, head_crop_box(o.landmarks, img.shape[1], img.shape[0]))
    return img, FaceFrame(50, 0, o.landmarks, o.blendshapes), seg


def run(face, modules, stages=("appearance", "geometry")):
    img, ff, seg = face
    return process_face(img, ff, EditDocument.model_validate({"modules": modules}), seg, stages=stages)


def disp_at(ctx, idx):
    d = ctx.extras["geometry_disp"]
    pts = np.round(ctx.lm[idx]).astype(int)
    return np.linalg.norm(d[pts[:, 1], pts[:, 0]], axis=1)


def test_geometry_moves_the_face_but_pins_eyes_lips_and_nose(face):
    _, ctx = run(face, {"firmness": {"params": ALL_GEOMETRY}, "under_eye": {"params": {"tightening": 100}}})
    assert "firmness_geometry" in ctx.applied and "geometry" in ctx.applied
    iod = ctx.iod
    assert ctx.geometry["max_disp_px"] > 0.02 * iod  # visibly reshapes
    from aevex.ml.geometry_deformation.node import MAX_DISP

    assert ctx.geometry["max_disp_px"] <= MAX_DISP * iod + 1e-3  # hard cap
    assert disp_at(ctx, M.R_EYE + M.L_EYE + [468, 473]).max() < 0.004 * iod
    assert disp_at(ctx, M.LIPS_INNER).max() < 0.004 * iod
    assert disp_at(ctx, M.LIPS_OUTER).max() < 0.006 * iod
    assert disp_at(ctx, [1, 4]).max() < 0.006 * iod


def test_geometry_field_is_smooth_and_never_folds(face):
    _, ctx = run(face, {"firmness": {"params": ALL_GEOMETRY}})
    d = ctx.extras["geometry_disp"]
    dux, duy = np.gradient(d[..., 0], axis=1), np.gradient(d[..., 0], axis=0)
    dvx, dvy = np.gradient(d[..., 1], axis=1), np.gradient(d[..., 1], axis=0)
    jac = (1 - dux) * (1 - dvy) - duy * dvx  # backward map x − d(x)
    assert jac.min() > 0.5  # orientation preserved everywhere: no fold-over or tearing
    assert max(np.abs(dux).max(), np.abs(dvy).max(), np.abs(duy).max(), np.abs(dvx).max()) <= 0.56  # ≤ 55 % local stretch


def test_geometry_scales_with_slider_and_zero_is_identity(face):
    img = face[0]
    out0, ctx0 = run(face, {"firmness": {"params": {"cheek_lift": 0}}})
    assert np.array_equal(out0, img) and "geometry_disp" not in ctx0.extras
    _, half = run(face, {"firmness": {"params": {"jowls": 25}}})  # below the stretch bound, the field is linear
    _, full = run(face, {"firmness": {"params": {"jowls": 50}}})
    assert full.geometry["max_disp_px"] == pytest.approx(2 * half.geometry["max_disp_px"], rel=0.05)


def test_turned_away_side_moves_less(face):
    from aevex.ml.facial_firmness.node import visibility

    img, ff, seg = face
    vis = visibility(ff.landmarks[:, :2])
    near, far = max(vis, key=vis.get), min(vis, key=vis.get)
    assert vis[far] < vis[near]
    _, ctx = run(face, {"firmness": {"params": {"cheek_lift": 100}}})
    cheek = {"R": [205, 50, 187], "L": [425, 280, 411]}
    assert disp_at(ctx, cheek[far]).mean() < disp_at(ctx, cheek[near]).mean()


def test_firmness_texture_is_local_to_its_regions(face):
    img = face[0]
    out, ctx = run(face, {"firmness": {"params": {"nasolabial_folds": 100, "marionette_lines": 100, "jowl_shadows": 100,
                                                  "volume": 100, "loose_skin": 100}}}, stages=("appearance",))
    ch = np.abs(out.astype(np.int16) - img.astype(np.int16)).max(axis=2) > 1
    zone = np.zeros(img.shape[:2], np.float32)
    x0, y0, x1, y1 = ctx.roi
    zone[y0:y1, x0:x1] = np.maximum.reduce([ctx.mask(n) for n in ("nasolabial", "marionette", "jowls", "cheeks")])
    assert ch.sum() > 500 and (ch & (zone < 0.01)).sum() / ch.sum() < 0.02
    lips = np.zeros_like(zone)
    lips[y0:y1, x0:x1] = ctx.mask("lips")
    assert (ch & (lips > 0.5)).sum() < 0.01 * (lips > 0.5).sum()  # only soft-edge spill at the lip border


def test_eye_edits_never_paint_a_hidden_far_eye_onto_the_nose(face):
    """Turned head: the far eye is behind the nose; its predicted iris must not be painted there."""
    import cv2

    img = face[0]
    out, ctx = run(face, {"eyes": {"params": {"iris_color": "#4a7bd0", "iris_color_strength": 100, "whitening": 100}}},
                   stages=("appearance",))
    ch = np.abs(out.astype(np.int16) - img.astype(np.int16)).max(axis=2) > 2
    lm = face[1].landmarks[:, :2]
    nose = np.zeros(img.shape[:2], np.uint8)
    cv2.fillConvexPoly(nose, cv2.convexHull(lm[[168, 6, 197, 195, 5, 4, 45, 275, 129, 358, 98, 327]].astype(np.int32)), 1)
    assert (ch & (nose > 0)).sum() == 0
    near_eye = M.R_EYE if np.linalg.norm(lm[33] - lm[133]) > np.linalg.norm(lm[263] - lm[362]) else M.L_EYE
    zone = np.zeros(img.shape[:2], np.uint8)
    cv2.fillPoly(zone, [lm[near_eye].astype(np.int32)], 1)
    assert (ch & (zone > 0)).sum() > 20  # the visible eye is still edited
