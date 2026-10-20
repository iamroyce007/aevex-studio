"""Phase 5 acceptance: every edit module is localized, mode-correct and keyframable."""

from __future__ import annotations

import numpy as np
import pytest

from tests.conftest import TESTDATA, requires_face_models, requires_testdata

from aevex.ml.face.segmenter import MultiClassSegmenter, head_crop_box
from aevex.ml.face.tracker import FaceTracker
from aevex.pipeline.graph import FaceFrame, load_modules, process_face
from aevex.pipeline.keyframes import evaluate, module_params
from aevex.schemas.edit import EditDocument
from aevex.services.media_ingestion.probe import probe
from aevex.services.transcoding.frames import FrameDecoder

pytestmark = [requires_face_models, requires_testdata]
load_modules()


@pytest.fixture(scope="module")
def face():
    p = TESTDATA / "mixkit-33539.mp4"
    tr = FaceTracker()
    for fr in FrameDecoder(p, probe(p)):
        obs = tr.process(fr.index, fr.image)
        if fr.index == 175:
            break
    img, o = fr.image, obs[0]
    seg = MultiClassSegmenter().segment(img, head_crop_box(o.landmarks, img.shape[1], img.shape[0]))
    return img, FaceFrame(175, 0, o.landmarks, o.blendshapes), seg


def run(face, modules):
    img, ff, seg = face
    out, ctx = process_face(img, ff, EditDocument.model_validate({"modules": modules}), seg)
    return img, out, ctx


def changed(img, out, thr=2):
    return np.abs(out.astype(np.int16) - img.astype(np.int16)).max(axis=2) > thr


def in_roi(ctx, mask):
    full = np.zeros(ctx.frame.shape[:2], np.float32)
    x0, y0, x1, y1 = ctx.roi
    full[y0:y1, x0:x1] = mask
    return full


def test_under_eye_is_local_and_visible(face):
    img, out, ctx = run(face, {"under_eye": {"params": {"puffiness": 90, "dark_circles": 80, "hollows": 80, "wrinkles": 80}}})
    ch = changed(img, out)
    zone = in_roi(ctx, np.maximum(ctx.mask("under_eye"), ctx.mask("orbital_contour")))
    assert ch.sum() > 500
    assert (ch & (zone < 0.01)).sum() / ch.sum() < 0.02  # >98% of changed pixels inside the under-eye zone
    eyes = in_roi(ctx, ctx.mask("eyes")) > 0.5
    assert (ch & eyes).sum() == 0  # eye opening (iris, sclera, lid motion) untouched


def test_skin_details_stay_on_skin_and_preserve_protects(face):
    params = {"pigmentation_mode": "remove", "dark_spots": 90, "post_acne_marks": 90, "redness": 60, "pores_mode": "reduce",
              "pores": 60, "uneven_texture": 50}
    img, out, ctx = run(face, {"skin_details": {"params": params}})
    ch = changed(img, out)
    skin = in_roi(ctx, ctx.mask("face_skin"))
    assert ch.sum() > 300 and (ch & (skin < 0.01)).sum() / ch.sum() < 0.02
    beard = in_roi(ctx, ctx.mask("facial_hair")) > 0.7
    assert (ch & beard).sum() / max(beard.sum(), 1) < 0.05  # facial hair is not retouched
    # 'preserve' pigmentation + aggressive pores: spots must be protected from the pore/texture filter
    keep = {**params, "pigmentation_mode": "preserve"}
    _, out2, ctx2 = run(face, {"skin_details": {"params": keep}})
    assert ctx2.protect.max() > 0.5


def test_keyframes_interpolate_per_frame():
    doc = EditDocument.model_validate({"modules": {"under_eye": {"params": {
        "puffiness": {"keyframes": [{"frame": 0, "value": 60}, {"frame": 100, "value": 40}]},
        "dark_circles": {"keyframes": [{"frame": 10, "value": 0, "interp": "hold"}, {"frame": 20, "value": 50}]}}}}})
    assert module_params(doc, "under_eye", 0)["puffiness"] == 60
    assert module_params(doc, "under_eye", 50)["puffiness"] == pytest.approx(50)
    assert module_params(doc, "under_eye", 500)["puffiness"] == 40
    assert module_params(doc, "under_eye", 15)["dark_circles"] == 0
    assert module_params(doc, "under_eye", 20)["dark_circles"] == 50
    assert evaluate(30.0, 7) == 30.0


def test_every_control_has_an_operation_or_explicit_status():
    """No slider without a real effect: each control's feature is implemented or explicitly labelled."""
    from aevex.ml.features import feature_status
    from aevex.schemas.controls import all_features

    status = feature_status()
    missing = [f for f in all_features() if f not in status]
    assert not missing, f"controls without an implementation or explicit status: {missing}"
