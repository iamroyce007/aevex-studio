"""Phase 4 acceptance: character registry, consent enforcement, reference analysis, review, datasets,
deletion and retention.

TEST DATA NOTICE: the "characters" here are stock-footage models standing in for authorized subjects.
They are infrastructure fixtures only; no real actor data is used or implied.
"""

from __future__ import annotations

import json
import time
from datetime import datetime, timedelta, timezone

import pytest
from fastapi.testclient import TestClient

from tests.conftest import TESTDATA, ff, requires_face_models, requires_testdata

pytestmark = [requires_face_models, requires_testdata]


@pytest.fixture(scope="module")
def client():
    from aevex.main import create_app

    with TestClient(create_app()) as c:
        yield c


def wait(client, job_id, timeout=300):
    deadline = time.time() + timeout
    while time.time() < deadline:
        j = client.get(f"/api/jobs/{job_id}").json()
        if j["status"] in ("succeeded", "failed", "cancelled"):
            return j
        time.sleep(0.3)
    raise TimeoutError(job_id)


@pytest.fixture(scope="module")
def media(media_dir):
    a_clip = media_dir / "subject_a_1990.mp4"
    ff("-i", str(TESTDATA / "mixkit-28287.mp4"), "-ss", "2", "-t", "4", "-an", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(a_clip))
    a_photo = media_dir / "subject_a_1992.jpg"
    ff("-ss", "9", "-i", str(TESTDATA / "mixkit-28287.mp4"), "-frames:v", "1", str(a_photo))
    b_photo = media_dir / "subject_b.jpg"
    ff("-ss", "5", "-i", str(TESTDATA / "mixkit-44031.mp4"), "-frames:v", "1", str(b_photo))
    return {"a_clip": a_clip, "a_photo": a_photo, "b_photo": b_photo}


def make_character(client, name="Test Subject A (stock footage fixture)"):
    r = client.post("/api/characters", json={"display_name": name, "birth_date": "1960-03-01",
                                             "birth_date_source": "synthetic test fixture (not a real person record)"})
    assert r.status_code == 201, r.text
    return r.json()


def consent(client, cid, scopes=("face_reference",)):
    payload = {"scopes": list(scopes), "subject_name": "Stock model (fixture)", "rights_holder": "Mixkit licence (test)",
               "attestation": "Infrastructure test: stock footage licensed for use; stands in for an authorized subject."}
    r = client.post(f"/api/characters/{cid}/consents", data={"payload": json.dumps(payload)})
    assert r.status_code == 201, r.text
    return r.json()["id"]


def upload(client, cid, path, recording_date, license="Mixkit free licence (test fixture)"):
    with open(path, "rb") as f:
        return client.post(f"/api/characters/{cid}/references", files={"file": (path.name, f)},
                           data={"meta": json.dumps({"recording_date": recording_date, "license": license})})


def test_registry_starts_empty_and_birth_date_needs_provenance(client):
    assert client.get("/api/characters").json() == []
    r = client.post("/api/characters", json={"display_name": "X", "birth_date": "1950-01-01"})
    assert r.status_code == 422


def test_reference_workflow(client, media):
    c = make_character(client)
    cid = c["id"]
    # no consent → upload refused
    assert upload(client, cid, media["a_photo"], "1992").status_code == 403
    consent_id = consent(client, cid)
    r1 = upload(client, cid, media["a_clip"], "1990-06-01")
    r2 = upload(client, cid, media["a_photo"], "1992")
    r3 = upload(client, cid, media["b_photo"], "1991")  # a different person mixed into the references
    for r in (r1, r2, r3):
        assert r.status_code == 201, r.text
        assert wait(client, r.json()["job"]["id"])["status"] == "succeeded"
    ref1 = client.get(f"/api/references/{r1.json()['reference']['id']}").json()
    assert ref1["actor_age_at_recording"] == pytest.approx(30.25, abs=0.05)
    assert ref1["analysis"]["faces_kept"] >= 3
    profiles = client.get(f"/api/characters/{cid}/age-profiles").json()
    assert [p["age_group"] for p in profiles] == ["30-39"]  # from recording dates, not appearance
    frames = client.get(f"/api/characters/{cid}/frames").json()
    assert frames and all(f["identity_score"] is not None for f in frames)
    b_ref = r3.json()["reference"]["id"]
    b_frames = [f for f in frames if f["reference_id"] == b_ref]
    a_frames = [f for f in frames if f["reference_id"] != b_ref]
    assert max(f["identity_score"] for f in b_frames) < min(f["identity_score"] for f in a_frames)
    assert any(f["effective_selected"] for f in a_frames)
    # thumbnails are served decrypted via signed links only
    assert client.get(frames[0]["thumb_url"]).headers["content-type"] == "image/jpeg"
    assert client.get(frames[0]["thumb_url"].replace("sig=", "sig=x")).status_code == 403
    # manual review: mark the other person as wrong identity
    for f in b_frames:
        rv = client.patch(f"/api/reference-frames/{f['id']}", json={"review_status": "wrong_identity"})
        assert rv.json()["effective_selected"] is False
    # revoking consent blocks new uploads and worker-side analysis
    client.post(f"/api/consents/{consent_id}/revoke")
    assert upload(client, cid, media["a_photo"], "1992").status_code == 403
    job = client.post(f"/api/references/{r2.json()['reference']['id']}/analyze").json()
    failed = wait(client, job["id"])
    assert failed["status"] == "failed" and "consent" in failed["error"]
    # audit trail
    actions = {e["action"] for e in client.get(f"/api/characters/{cid}/audit").json()}
    assert {"consent.recorded", "reference.uploaded", "reference.analyzed", "consent.revoked"} <= actions


def test_dataset_manifest_ingestion_has_session_level_splits(client, media, tmp_path, monkeypatch):
    import yaml

    from aevex.core.config import get_settings

    c = make_character(client, "Test Subject C (stock footage fixture)")
    cid = c["id"]
    consent_id = consent(client, cid)
    monkeypatch.setattr(get_settings(), "datasets_dir", tmp_path)
    root = tmp_path / "subject_c"
    (root / "raw").mkdir(parents=True)
    items = []
    for i, session in enumerate(["s1", "s1", "s2", "s3", "s4"]):
        dst = root / "raw" / f"clip_{i}.jpg"
        dst.write_bytes(media["a_photo"].read_bytes())
        items.append({"path": f"raw/clip_{i}.jpg", "kind": "photo", "session": session, "license": "fixture licence",
                      "permissions": "reference", "recording_date": f"{1990 + i}-01-01", "styling": "natural"})
    (root / "manifest.yaml").write_text(yaml.safe_dump({"character": c["display_name"], "character_id": cid, "dataset": "fixture",
                                                       "consent_id": consent_id, "items": items}))
    r = client.post(f"/api/characters/{cid}/datasets/ingest", json={"folder": "subject_c", "export_faces": True})
    assert r.status_code == 202, r.text
    j = wait(client, r.json()["job"]["id"])
    assert j["status"] == "succeeded", j
    ds = client.get(f"/api/datasets/{r.json()['dataset_id']}").json()
    split_of = {}
    for it in ds["items"]:
        split_of.setdefault(it["session"], set()).add(it["split"])
    assert all(len(s) == 1 for s in split_of.values())  # no session crosses splits
    assert {"train", "val", "test"} <= {next(iter(s)) for s in split_of.values()}
    assert (root / "metadata" / "manifest.lock.json").exists()
    assert list((root / "aligned_faces").rglob("*.jpg"))
    # escaping the datasets directory is refused
    assert client.post(f"/api/characters/{cid}/datasets/ingest", json={"folder": "../.."}).status_code == 404


def test_delete_character_and_retention(client, media, sample_project=None):
    from aevex.core.storage import get_storage

    c = make_character(client, "Test Subject D (stock footage fixture)")
    cid = c["id"]
    consent(client, cid)
    r = upload(client, cid, media["a_photo"], "1995")
    wait(client, r.json()["job"]["id"])
    assert get_storage().list_prefix(f"characters/{cid}/")
    plan = client.get(f"/api/characters/{cid}/deletion-plan").json()
    assert plan["will_delete"]["reference_media"] == 1 and plan["will_delete"]["stored_objects"] > 0
    assert client.delete(f"/api/characters/{cid}", params={"confirm": "wrong"}).status_code == 400
    done = client.delete(f"/api/characters/{cid}", params={"confirm": c["display_name"]}).json()
    assert done["status"] == "deleted"
    assert get_storage().list_prefix(f"characters/{cid}/") == []
    assert client.get(f"/api/characters/{cid}").status_code == 404
    # retention purge
    c2 = make_character(client, "Test Subject E (stock footage fixture)")
    client.patch(f"/api/characters/{c2['id']}", json={"retention_days": 1})
    consent(client, c2["id"])
    r = upload(client, c2["id"], media["a_photo"], "1995")
    wait(client, r.json()["job"]["id"])
    from aevex.services.retention import purge_expired

    assert purge_expired(datetime.now(timezone.utc) + timedelta(days=3))["references_purged"]
    assert client.get(f"/api/characters/{c2['id']}/references").json() == []
