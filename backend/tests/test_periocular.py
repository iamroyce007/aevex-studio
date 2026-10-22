"""Multi-reference eye reconstruction: the periocular fit, its uncertainty and evidence, and the profile API.

The accuracy tests use SYNTHETIC references (the generic mesh with a known change, projected through known cameras
with landmark noise) because only they have a ground truth. The footage tests use stock clips and check
consistency, not accuracy: there is no measured ground truth for a real person's eyes here.
"""

from __future__ import annotations

import numpy as np
import pytest

from aevex.ml.face.landmarker import _DEFAULT_NAMES
from aevex.ml.face.mesh import canonical_mesh
from aevex.ml.periocular import evidence as ev
from aevex.ml.periocular import fit as F
from tests.conftest import TESTDATA, ff, requires_face_models, requires_testdata

C = canonical_mesh().vertices.astype(np.float64)


def blend(**kw):
    b = np.zeros(len(_DEFAULT_NAMES), np.float32)
    for k, v in kw.items():
        b[_DEFAULT_NAMES.index(k)] = v
    return b


def rot(yaw, pitch=0.0):
    a, p = np.radians(yaw), np.radians(pitch)
    ry = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
    rx = np.array([[1, 0, 0], [0, np.cos(p), -np.sin(p)], [0, np.sin(p), np.cos(p)]])
    return rx @ ry


def view(X, yaw, rng, *, pitch=0.0, noise=0.06, oid=None, bs=None, s=40.0):
    """A synthetic reference: shape X seen from (yaw, pitch), y down, with landmark noise in cm."""
    Y = X @ rot(yaw, pitch).T
    xy = np.column_stack([s * Y[:, 0] + 500, -s * Y[:, 1] + 400]) + rng.normal(0, noise * s, (len(X), 2))
    return F.EyeObservation(oid or f"v{yaw}_{rng.integers(1e9)}", np.vstack([xy, np.zeros((10, 2))]), bs)


def prominent(dz=0.2):
    X = C.copy()
    for side in "RL":
        for v in F.GROUPS[side]["upper"] + F.GROUPS[side]["lower"]:
            X[v, 2] += dz
    return X


def truth(X, name):
    return F.property_functions()[name][0](lambda v: X[v])


def test_landmark_groups_mirror_on_the_canonical_mesh():
    for g in F.GROUPS["R"]:
        r, l = C[F.GROUPS["R"][g]], C[F.GROUPS["L"][g]] * [-1, 1, 1]
        assert np.abs(r - l).max() < 1e-3, g
    assert (C[F.GROUPS["R"]["upper"], 0] < 0).all()  # subject's right eye is image left in a frontal view


def test_noiseless_views_recover_the_shape_exactly():  # synthetic
    rng = np.random.default_rng(0)
    X = prominent()
    P = F.properties(F.fit([view(X, y, rng, noise=0) for y in (-60, -30, 0, 30, 60)]))
    for name in ("eye_prominence.R", "eye_prominence.L", "eye_width.R", "eye_spacing", "eyelid_opening.L"):
        assert abs(P[name]["value"] - truth(X, name)) < 0.25, (name, P[name]["value"], truth(X, name))


def test_depth_needs_turned_views_and_says_so():  # synthetic
    rng = np.random.default_rng(1)
    X = prominent()
    multi = F.properties(F.fit([view(X, y, rng) for y in (-60, -45, -30, 0, 30, 45, 60) for _ in range(3)]))
    front = F.properties(F.fit([view(X, y, rng) for y in (-4, 0, 4) for _ in range(7)]))
    for side in "RL":
        m, f = multi[f"eye_prominence.{side}"], front[f"eye_prominence.{side}"]
        assert m["estimated"] and abs(m["value"] - truth(X, f"eye_prominence.{side}")) < 2.5 * m["std"] + 0.3
        # a frontal set cannot see depth: the generic value stays, flagged as not estimated
        assert not f["estimated"] and f["confidence"] < 0.3 and abs(f["value"] - f["generic"]) < 1.0
    assert front["eye_spacing"]["estimated"] and front["eye_width.R"]["estimated"]


def test_reported_uncertainty_matches_the_actual_error():  # synthetic, several noise draws
    X = C.copy()
    errs, stds = [], []
    for seed in range(8):
        rng = np.random.default_rng(100 + seed)
        P = F.properties(F.fit([view(X, y, rng) for y in (-5, 0, 5) for _ in range(5)]))
        errs.append(P["eye_spacing"]["value"] - truth(X, "eye_spacing"))
        stds.append(P["eye_spacing"]["std"])
    assert abs(np.mean(errs)) < 0.5 * np.mean(stds)  # unbiased
    # never over-confident; synthetic views have no systematic landmark bias, so the reported floor makes the
    # error bar conservative here, but not uselessly wide
    assert np.std(errs) < np.mean(stds) < 6 * np.std(errs)


def test_squinting_references_do_not_close_the_eye():  # synthetic
    rng = np.random.default_rng(2)
    X = C.copy()
    sq = C.copy()
    for side in "RL":  # squint: the upper lid drops 60 % of the way
        G = F.GROUPS[side]
        drop = (C[G["upper"][3:6], 1].mean() - C[G["lower"][3:6], 1].mean()) * 0.6
        sq[G["upper"][1:-1], 1] -= drop
    neutral = [view(X, y, rng) for y in (-20, 0, 20) for _ in range(2)]
    squints = [view(sq, y, rng, bs=blend(eyeSquintLeft=0.8, eyeSquintRight=0.8)) for y in (-20, 0, 20) for _ in range(3)]
    unlabelled = [F.EyeObservation(o.id + "u", o.landmarks, None) for o in squints]
    right = F.properties(F.fit(neutral + squints))["eyelid_opening.R"]["value"]
    averaged = F.properties(F.fit(neutral + unlabelled))["eyelid_opening.R"]["value"]
    t = truth(X, "eyelid_opening.R")
    assert abs(right - t) < 0.12 * t, (right, t)
    assert averaged < t - 0.25 * t  # what averaging would have done


def test_one_bad_photograph_is_outvoted():  # synthetic
    rng = np.random.default_rng(3)
    X = prominent()
    good = [view(X, y, rng) for y in (-50, -25, 0, 25, 50) for _ in range(2)]
    bad = view(X, 35, rng, oid="bad")
    for side in "RL":
        G = F.GROUPS[side]
        bad.landmarks[G["upper"] + G["lower"] + G["upper1"] + G["lower1"]] += rng.normal(0, 0.6 * 40, (34, 2))
    f = F.fit(good + [bad])
    P, ref = F.properties(f), F.properties(F.fit(good))
    assert f.ref_weight["bad"] < 0.3 < min(v for k, v in f.ref_weight.items() if k != "bad")
    for name in ("eye_prominence.R", "eyelid_opening.L", "eye_width.R"):
        assert abs(P[name]["value"] - ref[name]["value"]) < max(2 * ref[name]["std"], 0.5), name


def test_evidence_names_the_right_references():  # synthetic
    rng = np.random.default_rng(4)
    X = prominent()
    obs = [view(X, y, rng, oid=f"{y}_{i}") for y in (-60, 0, 60) for i in range(3)]
    P = F.properties(F.fit(obs))
    turned = sum(e["share"] for e in P["eye_prominence.L"]["evidence"] if not e["id"].startswith("0_"))
    frontal = sum(e["share"] for e in P["eye_spacing"]["evidence"] if e["id"].startswith("0_"))
    assert turned > 0.65 and frontal > 0.4
    assert "eye_prominence.asymmetry" in P and P["eye_prominence.asymmetry"]["generic"] == 0.0


def test_coverage_asks_for_missing_angles():
    q = ev.EyeQuality(40.0, 0.8, 0.45, 0.0, 0.02, 0.0, "natural")

    def cam(yaw):
        Y = C @ rot(yaw).T
        return F.fit_camera(np.column_stack([Y[:, 0], -Y[:, 1]]), C)

    def entry(yaw):
        return {"view": ev.view_of(cam(yaw)), "expression": "neutral", "tasks": ev.task_scores(q, cam(yaw), None)}

    cov = ev.coverage([entry(0)])
    assert not cov["sufficient"] and sum("profile" in r for r in cov["requests"]) == 2
    # a negative yaw here turns the subject's left side toward the camera
    assert entry(-30)["view"] == "three_quarter_left" and entry(70)["view"] == "profile_right"
    cov = ev.coverage([entry(0), entry(-30), entry(70)])
    assert cov["views"]["profile_right"] == 1 and not any("profile photograph" in r for r in cov["requests"])
    t = ev.task_scores(q, cam(70), None)
    t0 = ev.task_scores(q, cam(0), None)
    assert t["depth"] > t["shape"] and t0["shape"] > t0["depth"]


# --- footage ------------------------------------------------------------------------------------------------------

def _clip_observations(name, step=3, limit=400):
    from aevex.ml.face.tracker import FaceTracker
    from aevex.services.media_ingestion.probe import probe
    from aevex.services.transcoding.frames import FrameDecoder

    p = TESTDATA / name
    tr, out = FaceTracker(), []
    for fr in FrameDecoder(p, probe(p)):
        obs = tr.process(fr.index, fr.image)
        if fr.index % step == 0 and obs:
            o = obs[0]
            q = ev.measure(fr.image, o.landmarks)
            out.append(ev.observation(f"f{fr.index}", o.landmarks[:, :2], o.blendshapes, q))
        if fr.index >= limit:
            break
    return out


@requires_face_models
@requires_testdata
def test_a_turning_clip_gives_consistent_eyes_and_more_depth_confidence():
    obs = _clip_observations("mixkit-4738.mp4")
    assert len(obs) >= 20
    f = F.fit(obs)
    yaws = {o.id: abs(f.cameras[o.id].view()[0]) for o in obs}
    P = F.properties(f)
    # two disjoint halves of the same person agree within their uncertainty
    a, b = F.properties(F.fit(obs[0::2])), F.properties(F.fit(obs[1::2]))
    for name in ("eye_spacing", "eye_width.R", "eye_width.L", "inclination.R"):
        assert abs(a[name]["value"] - b[name]["value"]) < 3 * np.hypot(a[name]["std"], b[name]["std"]) + 0.5, name
    # the frontal frames alone know less about depth than the clip with its turn
    frontal = [o for o in obs if yaws[o.id] < 12]
    if len(frontal) >= 5 and max(yaws.values()) > 30:
        Pf = F.properties(F.fit(frontal))
        side = "L" if np.mean([f.cameras[o.id].view()[0] for o in obs]) > 0 else "R"
        assert P[f"eye_prominence.{side}"]["confidence"] > Pf[f"eye_prominence.{side}"]["confidence"] + 0.1
    iris = F.iris_size(obs, f)
    assert iris["value"] is None or 25 < iris["value"] < 75  # a plausible share of the eye width


@pytest.fixture(scope="module")
def client():
    from fastapi.testclient import TestClient

    from aevex.main import create_app

    with TestClient(create_app()) as c:
        yield c


@requires_face_models
@requires_testdata
def test_profile_eye_model_api(client, media_dir):
    from tests.test_references import consent, make_character, upload, wait

    clip = media_dir / "eyes_turn.mp4"
    ff("-i", str(TESTDATA / "mixkit-4738.mp4"), "-t", "4", "-an", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(clip))
    c = make_character(client, "Test Subject E (stock footage fixture)")
    cid = c["id"]
    consent(client, cid)
    assert wait(client, upload(client, cid, clip, "2015-05-01").json()["job"]["id"])["status"] == "succeeded"
    for fr in client.get(f"/api/characters/{cid}/frames").json():  # small stock faces: picked by hand, as a user would
        assert client.patch(f"/api/reference-frames/{fr['id']}", json={"selected": True}).status_code == 200
    prof = client.get(f"/api/characters/{cid}/age-profiles").json()[0]
    job = client.post(f"/api/age-profiles/{prof['id']}/build")
    assert job.status_code == 202, job.text
    assert wait(client, job.json()["id"])["status"] == "succeeded"
    prof = client.get(f"/api/characters/{cid}/age-profiles").json()[0]
    summary = prof["features"]["eyes"]
    assert summary["n_references"] >= 1 and "eye_spacing" in summary["confidence"]
    assert "value" not in str(summary)  # shape values stay in the encrypted report
    rep = client.get(f"/api/age-profiles/{prof['id']}/eyes").json()
    assert rep["status"] == "ready" and rep["coverage"]["requests"]  # one short clip never covers every angle
    some = next(iter(rep["references"]))
    assert rep["references"][some]["thumb_url"] and rep["references"][some]["tasks"]
    r = client.put(f"/api/age-profiles/{prof['id']}/eyes/exclusions", json={"exclusions": {"eye_prominence": [some]}})
    assert r.status_code == 200, r.text
    rep2 = r.json()
    assert rep2["exclusions"] == {"eye_prominence": [some]}
    assert all(e["id"] != some for e in rep2["properties"]["eye_prominence.L"]["evidence"])
    assert client.put(f"/api/age-profiles/{prof['id']}/eyes/exclusions", json={"exclusions": {"nose": []}}).status_code == 422
    # exclusions survive a rebuild
    assert wait(client, client.post(f"/api/age-profiles/{prof['id']}/build").json()["id"])["status"] == "succeeded"
    assert client.get(f"/api/age-profiles/{prof['id']}/eyes").json()["exclusions"] == {"eye_prominence": [some]}
    # deleting the character removes the eye model with everything else
    from aevex.core.storage import get_storage

    assert client.delete(f"/api/characters/{cid}", params={"confirm": c["display_name"]}).json()["status"] == "deleted"
    assert get_storage().list_prefix(f"characters/{cid}/") == []


def _report(values):  # synthetic eye report: {property: (value, std, estimated)}
    return {"properties": {k: {"value": v, "std": s, "estimated": e} for k, (v, s, e) in values.items()}}


def test_profile_comparison_separates_age_change_from_stable_anatomy():
    from aevex.pipeline.eyes import compare_reports

    young = _report({"lower_lid_fullness.R": (1.0, 0.4, True), "eye_spacing": (38.0, 0.5, True),
                     "eye_prominence.R": (25.0, 2.0, False), "tear_trough.R": (-1.0, 0.5, True)})
    old = _report({"lower_lid_fullness.R": (3.5, 0.4, True), "eye_spacing": (41.0, 0.5, True),
                   "eye_prominence.R": (22.0, 2.0, True), "tear_trough.R": (-1.4, 0.5, True)})
    cmp = compare_reports([{"id": "b", "label": "1990s", "approx_age": 62, "report": old},
                           {"id": "a", "label": "1960s", "approx_age": 30, "report": young}])
    P = cmp["properties"]
    assert [p["id"] for p in cmp["profiles"]] == ["a", "b"]  # ordered by age
    assert P["lower_lid_fullness.R"]["kind"] == "age_related" and P["lower_lid_fullness.R"]["z"] > 2
    assert "changes" in P["lower_lid_fullness.R"]["note"]
    assert P["eye_spacing"]["kind"] == "stable" and "not treated as an age change" in P["eye_spacing"]["note"]
    assert P["tear_trough.R"]["note"] == "no change beyond the uncertainty"
    assert P["eye_prominence.R"]["change"] is None  # not estimated in one profile: no comparison made
