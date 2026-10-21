"""Phase 7 acceptance: reference-guided de-aging (Mode A).

SYNTHETIC TEST DATA NOTICE: no historical footage of any real person is used. The "younger" age
profile below is built from frames of a stock clip that were made to look younger with AEVEX's own
deterministic modules; the "older" profile is built from the same clip unedited. These only exercise
the infrastructure (UV registration, difference transfer, target-age blending, identity guard,
consent and deletion), and say nothing about de-aging quality on real archival references.
"""

from __future__ import annotations

import numpy as np
import pytest

from tests.conftest import TESTDATA, requires_face_models, requires_testdata
from tests.test_references import client, consent, make_character, media, upload, wait  # noqa: F401 - fixtures

from aevex.ml.face.segmenter import MultiClassSegmenter, head_crop_box
from aevex.ml.face.tracker import FaceTracker
from aevex.ml.face_deaging import uv
from aevex.ml.face_deaging.profile import ProfileBuilder
from aevex.ml.face_deaging.stats import micro_stats
from aevex.ml.imaging import ops
from aevex.pipeline.graph import FaceFrame, load_modules, process_face
from aevex.pipeline.profiles import LoadedProfile
from aevex.schemas.edit import EditDocument
from aevex.services.media_ingestion.probe import probe
from aevex.services.transcoding.frames import FrameDecoder

pytestmark = [requires_face_models, requires_testdata]
load_modules()
LINES = ("forehead_lines", "under_eye_lines", "crows_feet", "texture")


@pytest.fixture(scope="module")
def clip():
    p = TESTDATA / "mixkit-33539.mp4"
    tr, keep = FaceTracker(), {}
    for fr in FrameDecoder(p, probe(p)):
        obs = tr.process(fr.index, fr.image)
        if fr.index in (20, 60, 100, 140, 175, 230, 300) and obs:
            keep[fr.index] = (fr.image, obs[0])
        if fr.index >= 300:
            break
    seg = MultiClassSegmenter()
    segs = {i: seg.segment(img, head_crop_box(o.landmarks, img.shape[1], img.shape[0])) for i, (img, o) in keep.items()}
    return keep, segs


@pytest.fixture(scope="module")
def profiles(clip):
    keep, segs = clip
    young_doc = EditDocument.model_validate({"modules": {
        "age": {"params": {k: 95 for k in ("forehead", "crows_feet", "smile_lines", "nasolabial", "under_eye", "cheek_texture")}},
        "skin": {"params": {"smoothing": 60, "blemish_reduction": 70, "pigmentation": 70}},
        "under_eye": {"params": {"puffiness": 70, "dark_circles": 70}}}})
    yb, ob = ProfileBuilder(), ProfileBuilder()
    for i in (20, 60, 100, 140, 230, 300):
        img, o = keep[i]
        synthetic_young, _ = process_face(img, FaceFrame(i, 0, o.landmarks, o.blendshapes), young_doc, segs[i])
        assert yb.add(synthetic_young, o.landmarks, 1.0) and ob.add(img, o.landmarks, 1.0)
    return {"young": LoadedProfile("young", "fixture", 30.0, yb.finish()),
            "old": LoadedProfile("old", "fixture", 70.0, ob.finish())}


def test_canonical_mesh_uvs_are_per_vertex():
    r = uv.uv_raster()
    p = r.uv_px
    assert p[263, 0] > p[33, 0] and abs(p[263, 1] - p[33, 1]) < 0.05 * r.size  # eyes mirrored, level
    assert p[10, 1] < p[1, 1] < p[152, 1]  # forehead above nose tip above chin
    assert 100 < r.iod < 250


def test_uv_round_trip_and_occlusion(clip):
    keep, _ = clip
    img, o = keep[175]
    atlas, conf = uv.unwrap(img, o.landmarks)
    from aevex.ml.face.regions import FaceRegions

    roi = FaceRegions(img.shape, o.landmarks).roi
    back, cov = uv.render(atlas, o.landmarks, roi)
    x0, y0, x1, y1 = roi
    sel = cov > 0.3
    assert sel.sum() > 20000
    assert np.abs(back - img[y0:y1, x0:x1].astype(np.float32))[sel].mean() < 3.0
    assert 0.3 < (conf > 0.05).mean() / (uv.uv_raster().tri >= 0).mean() <= 1.0


def _apply(clip, profiles, params, idx=175):
    keep, segs = clip
    img, o = keep[idx]
    doc = EditDocument.model_validate({"modules": {"reference": {"params": {"reference_strength": 100, "wrinkle_reduction": 90,
                                                                            **params}}}})
    out, ctx = process_face(img, FaceFrame(idx, 0, o.landmarks, o.blendshapes), doc, segs[idx],
                            extras={"reference_profiles": profiles})
    return img, out, ctx, micro_stats(out, o.landmarks)


def test_transfer_moves_toward_the_profile_and_same_age_changes_little(clip, profiles):
    img, _, _, _ = _apply(clip, profiles, {"age_profile": "old"})
    cur = micro_stats(img, clip[0][175][1].landmarks)
    young_target = profiles["young"].model.stats
    _, out_y, ctx, st_y = _apply(clip, profiles, {"age_profile": "young"})
    _, out_o, _, st_o = _apply(clip, profiles, {"age_profile": "old"})
    for k in LINES:
        gap = cur[k] - young_target[k]
        assert gap > 0
        assert cur[k] - st_y[k] > 0.25 * gap, k  # moves a real share of the way to the younger profile
        assert abs(st_o[k] - cur[k]) < 0.5 * abs(cur[k] - st_y[k]) + 1e-3, k  # same-age profile ≈ no change
    # local: only face skin changes; lighting (base band) is the current frame's
    ch = np.abs(out_y.astype(np.int16) - img.astype(np.int16)).max(axis=2) > 2
    skin = np.zeros(img.shape[:2], np.float32)
    x0, y0, x1, y1 = ctx.roi
    skin[y0:y1, x0:x1] = ctx.mask("face_skin")
    assert ch.sum() > 2000 and (ch & (skin < 0.01)).sum() / ch.sum() < 0.02
    L0, L1 = ops.bgr2lab(ops.to_float(img))[..., 0], ops.bgr2lab(ops.to_float(out_y))[..., 0]
    s = 0.1 * ctx.iod
    assert np.abs(ops.gauss(L1, s) - ops.gauss(L0, s))[skin > 0.8].mean() < 1.0
    assert ctx.extras["identity_similarity"] >= 0.70 + 0.25 * 0.8  # identity guard threshold at default 80


def test_target_age_interpolates_between_profiles(clip, profiles):
    e = {}
    for t in (30, 50, 70):
        _, _, _, st = _apply(clip, profiles, {"age_profile": "young", "secondary_profile": "old", "target_age": t})
        e[t] = sum(st[k] for k in LINES)
    assert e[30] < e[50] < e[70]


def test_without_a_ready_profile_reference_is_a_reported_noop(clip):
    keep, segs = clip
    img, o = keep[175]
    doc = EditDocument.model_validate({"modules": {"reference": {"params": {"age_profile": "missing"}}}})
    out, ctx = process_face(img, FaceFrame(175, 0, o.landmarks, o.blendshapes), doc, segs[175], extras={"reference_profiles": {}})
    assert np.array_equal(out, img)
    assert any("no ready age profile" in n for n in ctx.extras["notes"])


def test_historical_match_targets_come_from_the_profile(clip, profiles):
    keep, segs = clip
    img, o = keep[175]
    doc = EditDocument.model_validate({"modules": {
        "reference": {"params": {"age_profile": "young", "reference_strength": 0}},
        "under_eye": {"params": {"reference_match": 100}}}})
    out, ctx = process_face(img, FaceFrame(175, 0, o.landmarks, o.blendshapes), doc, segs[175],
                            extras={"reference_profiles": profiles, "temporal": {}})
    t = ctx.extras["reference_targets"]["under_eye"]
    assert t["wrinkles"] > 0 and "under_eye" in ctx.applied
    assert np.abs(out.astype(np.int16) - img.astype(np.int16)).max() > 2


def test_profile_build_is_consent_gated_and_deleted_with_the_character(client, media):  # noqa: F811
    from aevex.core.storage import get_storage
    from aevex.pipeline.profiles import _cache, load_profiles

    c = make_character(client, "Test Subject P (stock footage fixture)")
    cid = c["id"]
    consent_id = consent(client, cid)
    r = upload(client, cid, media["a_clip"], "1990-06-01")
    assert wait(client, r.json()["job"]["id"])["status"] == "succeeded"
    prof = client.get(f"/api/characters/{cid}/age-profiles").json()[0]
    job = client.post(f"/api/age-profiles/{prof['id']}/build")
    assert job.status_code == 202, job.text
    assert wait(client, job.json()["id"])["status"] == "succeeded"
    prof = client.get(f"/api/characters/{cid}/age-profiles").json()[0]
    assert prof["status"] == "ready" and prof["features"]["n_frames"] >= 1 and prof["features"]["stats"]
    doc = EditDocument.model_validate({"modules": {"reference": {"params": {"age_profile": prof["id"]}}}})
    assert prof["id"] in load_profiles(doc)
    # revoking consent: the next render/preview cannot load the profile, and rebuilding is refused
    client.post(f"/api/consents/{consent_id}/revoke")
    notes: list[str] = []
    assert load_profiles(doc, notes) == {} and any("consent" in n for n in notes)
    assert client.post(f"/api/age-profiles/{prof['id']}/build").status_code == 403
    # deleting the character removes the model from storage and from process memory
    consent(client, cid)
    assert prof["id"] in load_profiles(doc)
    assert client.delete(f"/api/characters/{cid}", params={"confirm": c["display_name"]}).json()["status"] == "deleted"
    assert get_storage().list_prefix(f"characters/{cid}/") == []
    assert not any(v.character_id == cid for v in _cache.values())
    assert load_profiles(doc) == {}
