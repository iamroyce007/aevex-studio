"""Region masks: anatomical placement checks on real frames (face-local geometry)."""

from __future__ import annotations

import numpy as np
import pytest

from tests.conftest import TESTDATA, requires_face_models, requires_testdata

from aevex.ml.face.regions import REGION_NAMES, FaceRegions
from aevex.ml.face.segmenter import MultiClassSegmenter, head_crop_box
from aevex.ml.face.tracker import FaceTracker
from aevex.services.media_ingestion.probe import probe
from aevex.services.transcoding.frames import FrameDecoder

pytestmark = [requires_face_models, requires_testdata]


@pytest.fixture(scope="module")
def regions():
    p = TESTDATA / "mixkit-28287.mp4"
    tr = FaceTracker()
    for fr in FrameDecoder(p, probe(p)):
        obs = tr.process(fr.index, fr.image)
        if fr.index == 300:
            break
    lm = obs[0].landmarks
    seg = MultiClassSegmenter().segment(fr.image, head_crop_box(lm, fr.image.shape[1], fr.image.shape[0]))
    R = FaceRegions(fr.image.shape, lm, seg)
    R.attach_image(fr.image)
    return R


def centroid(m):
    ys, xs = np.nonzero(m > 0.5)
    return np.array([xs.mean(), ys.mean()])


def down(R, pt):
    return float(pt @ R.ey)


def test_all_regions_non_empty(regions):
    for name in REGION_NAMES:
        m = getattr(regions, name)
        assert m.shape == regions.shape and 0 <= m.min() and m.max() <= 1.0001, name
        assert (m > 0.5).sum() > 5, f"{name} is empty"


def test_under_eye_zones_are_ordered_below_the_eye(regions):
    R = regions
    eye = down(R, centroid(R.eyes))
    bag, trough, rim = (down(R, centroid(getattr(R, n))) for n in ("under_eye_bag", "tear_trough", "orbital_contour"))
    assert eye < bag < trough < rim
    assert ((R.under_eye_bag > 0.5) & (R.eyes > 0.5)).sum() == 0  # never inside the eye opening


def test_skin_excludes_features_and_facial_hair(regions):
    R = regions
    for feature in ("eyes", "lips", "brows"):
        assert (R.face_skin[getattr(R, feature) > 0.5] > 0.5).mean() < 0.02, feature
    beard = R.facial_hair > 0.6
    assert beard.sum() > 200  # bearded subject
    assert (R.face_skin[beard] > 0.5).mean() < 0.1
    assert down(R, centroid(R.neck)) > down(R, centroid(R.lips))
    assert down(R, centroid(R.hair)) < down(R, centroid(R.brows))
