"""Jewellery stays exactly as filmed: detected on the neck, never edited, smeared, cloned or dragged."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from aevex.ml.face.segmenter import MultiClassSegmenter, head_crop_box
from aevex.pipeline.graph import FaceFrame, load_modules, process_face
from aevex.schemas.edit import EditDocument
from tests.test_face_geometry import grab, requires_face_models, requires_testdata

pytestmark = [requires_face_models, requires_testdata]
load_modules()


@pytest.fixture(scope="module")
def necklace():
    """A frontal clip frame, and the same frame with a thin gold chain drawn across the neck."""
    img, ff, seg = grab("mixkit-28287.mp4", 60)
    lm = ff.landmarks
    iod = float(np.linalg.norm(lm[[33, 133], :2].mean(0) - lm[[263, 362], :2].mean(0)))
    chin = lm[152, :2]
    jaw_l, jaw_r = lm[172, :2], lm[397, :2]
    half = 0.35 * np.linalg.norm(jaw_r - jaw_l)
    chained = img.copy()
    chain = np.zeros(img.shape[:2], np.uint8)
    for t in np.linspace(-1, 1, 70):
        p = chin + np.array([t * half, 0.55 * iod + 0.25 * iod * t * t])
        c = tuple(int(v) for v in np.round(p))
        cv2.circle(chained, c, 2, (35, 165, 225), -1, cv2.LINE_AA)  # gold link (BGR)
        cv2.circle(chained, c, 1, (150, 235, 255), -1, cv2.LINE_AA)  # glint
        cv2.circle(chain, c, 3, 255, -1)
    seg2 = MultiClassSegmenter().segment(chained, head_crop_box(lm, img.shape[1], img.shape[0]))
    return (img, ff, seg), (chained, ff, seg2), chain > 0, iod


def _on_skin(face, mask):
    """The part of ``mask`` lying on skin in the clean frame (a chain on a shirt moves with the shirt)."""
    from aevex.ml.face.segmenter import CLASSES

    _, _, seg = face
    skin = np.zeros(mask.shape, np.float32)
    x0, y0, x1, y1 = seg.roi
    skin[y0:y1, x0:x1] = seg.probs[..., CLASSES.index("body_skin")] + seg.probs[..., CLASSES.index("face_skin")]
    return mask & (skin > 0.5)


def _run(face, modules, stages=("appearance", "geometry")):
    img, ff, seg = face
    return process_face(img, ff, EditDocument.model_validate({"modules": modules}), seg, stages=stages)


def _full(ctx, name):
    m = np.zeros(ctx.frame.shape[:2], np.float32)
    x0, y0, x1, y1 = ctx.roi
    m[y0:y1, x0:x1] = ctx.mask(name)
    return m


def test_a_chain_on_the_neck_is_detected(necklace):
    clean, chained, chain, _ = necklace
    _, ctx = _run(chained, {"neck": {"params": {"smoothing": 1}}})
    orn = _full(ctx, "ornaments")
    neck = _full(ctx, "neck") > 0.5
    assert (orn[chain] > 0.5).mean() > 0.6, (orn[chain] > 0.5).mean()
    _, ctx0 = _run(clean, {"neck": {"params": {"smoothing": 1}}})
    false = (_full(ctx0, "ornaments") > 0.5) & neck
    assert false.sum() < 0.06 * neck.sum(), (false.sum(), neck.sum())  # erring toward protecting a little skin


def test_neck_edits_leave_the_chain_exactly_and_do_not_smear_it(necklace):
    clean, chained, chain, _ = necklace
    edits = {"neck": {"params": {"wrinkle_reduction": 100, "smoothing": 100, "pigmentation": 100}}}
    out, ctx = _run(chained, edits, stages=("appearance",))
    worn = _on_skin(clean, chain)
    assert worn.sum() > 0.6 * chain.sum()
    changed = np.abs(out[worn].astype(int) - chained[0][worn].astype(int)).max(1) > 3
    assert changed.mean() < 0.02, changed.mean()  # the chain on the neck as filmed (a few end pixels at the collar edge)
    ref, _ = _run((clean[0], clean[1], chained[2]), edits, stages=("appearance",))  # same segmentation: compare edits only
    ring = cv2.dilate(chain.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool) & ~cv2.dilate(
        chain.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    ring &= _full(ctx, "ornaments") < 0.05  # skin outside the protected margin
    # no gold bleeds into the skin beside the chain: each pixel lies between the original and the chain-free edit
    # (edge-aware smoothing may edit it a little less), never further away than the unedited original was
    d_out = np.abs(out[ring].astype(int) - ref[ring].astype(int)).max(1)
    d_orig = np.abs(chained[0][ring].astype(int) - ref[ring].astype(int)).max(1)
    assert (d_out <= d_orig + 3).mean() > 0.97, (d_out > d_orig + 3).mean()


def test_reshaping_does_not_drag_the_chain(necklace):
    clean, chained, chain, iod = necklace
    out, ctx = _run(chained, {"firmness": {"params": {"neck_tightening": 100, "double_chin": 100, "jawline": 100}}},
                    stages=("geometry",))
    d = ctx.extras.get("geometry_disp")
    assert d is not None and np.linalg.norm(d, axis=2).max() > 0.02 * iod
    # the skin beneath moves; the chain is put back exactly where and as it was filmed
    gold = _on_skin(clean, np.abs(chained[0].astype(int) - clean[0].astype(int)).max(2) > 20)  # drawn links on the neck
    moved = np.abs(out[gold].astype(int) - chained[0][gold].astype(int)).max(1)
    assert np.percentile(moved, 95) <= 3, (moved > 3).mean()
