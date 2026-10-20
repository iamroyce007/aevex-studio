"""Phase 2: platform core via the HTTP API (upload → ingest → proxy → stream → export → cancel)."""

from __future__ import annotations

import time

import pytest
from fastapi.testclient import TestClient

from tests.conftest import ff


@pytest.fixture(scope="module")
def client():
    from aevex.main import create_app

    with TestClient(create_app()) as c:
        yield c


def wait_job(client, job_id, timeout=120):
    deadline = time.time() + timeout
    while time.time() < deadline:
        j = client.get(f"/api/jobs/{job_id}").json()
        if j["status"] in ("succeeded", "failed", "cancelled"):
            return j
        time.sleep(0.2)
    raise TimeoutError(job_id)


@pytest.fixture(scope="module")
def sample(media_dir):
    p = media_dir / "api_sample.mov"
    ff("-f", "lavfi", "-i", "testsrc2=s=640x360:r=30000/1001:d=2", "-f", "lavfi", "-i", "sine=f=330:sample_rate=48000:d=2",
       "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", str(p))
    return p


def test_capabilities_and_controls(client):
    caps = client.get("/api/system/capabilities").json()
    assert any(p["id"] == "mp4_h264" and p["available"] for p in caps["presets"])
    assert caps["features"]["media.ingest"]["status"] == "available"
    ctrl = client.get("/api/system/controls").json()
    assert {m["id"] for m in ctrl["modules"]} >= {"skin", "under_eye", "eyebrows", "voice", "reference"}


def test_upload_ingest_stream_export(client, sample):
    with open(sample, "rb") as f:
        r = client.post("/api/projects", files={"file": ("clip.mov", f, "video/quicktime")}, data={"name": "API test"})
    assert r.status_code == 201, r.text
    project = r.json()
    ingest = project["active_jobs"][0]
    j = wait_job(client, ingest["id"])
    assert j["status"] == "succeeded", j
    p = client.get(f"/api/projects/{project['id']}").json()
    assert p["status"] in ("ready", "analyzing")
    assert p["source"]["media_info"]["video"]["codec"] == "h264"
    assert p["proxy"] and p["audio"]

    # signed range streaming of the proxy
    url = p["proxy"]["url"]
    full = client.get(url)
    assert full.status_code == 200 and len(full.content) == p["proxy"]["size_bytes"]
    part = client.get(url, headers={"Range": "bytes=100-199"})
    assert part.status_code == 206 and len(part.content) == 100 and part.content == full.content[100:200]
    assert client.get(url.replace("sig=", "sig=0")).status_code == 403

    # export through the job system
    r = client.post(f"/api/projects/{project['id']}/export", json={"options": {"preset": "webm_vp9", "quality": "draft"}})
    assert r.status_code == 202
    ej = wait_job(client, r.json()["id"])
    assert ej["status"] == "succeeded", ej
    assets = client.get(f"/api/projects/{project['id']}/assets", params={"kind": "output"}).json()
    assert assets and assets[0]["media_info"]["video"]["codec"] == "vp9" and assets[0]["media_info"]["audio"]


def test_cancel_export(client, sample):
    with open(sample, "rb") as f:
        project = client.post("/api/projects", files={"file": ("c.mov", f)}, data={"name": "cancel"}).json()
    wait_job(client, project["active_jobs"][0]["id"])
    r = client.post(f"/api/projects/{project['id']}/export", json={"options": {"preset": "mov_prores", "quality": "master"}})
    jid = r.json()["id"]
    c = client.post(f"/api/jobs/{jid}/cancel")
    assert c.status_code in (200, 409)
    final = wait_job(client, jid)
    assert final["status"] in ("cancelled", "succeeded")


def test_rejects_bad_uploads_and_documents(client, media_dir, sample):
    bad = media_dir / "notes.txt"
    bad.write_text("hello")
    with open(bad, "rb") as f:
        assert client.post("/api/projects", files={"file": ("notes.txt", f)}).status_code == 415
    corrupt = media_dir / "corrupt.mp4"
    corrupt.write_bytes(b"\x00" * 10000)
    with open(corrupt, "rb") as f:
        project = client.post("/api/projects", files={"file": ("corrupt.mp4", f)}).json()
    j = wait_job(client, project["active_jobs"][0]["id"])
    assert j["status"] == "failed" and "unreadable" in j["error"]
    with open(sample, "rb") as f:
        pid = client.post("/api/projects", files={"file": ("ok.mov", f)}).json()["id"]
    ok = {"modules": {"under_eye": {"params": {"puffiness": {"keyframes": [{"frame": 0, "value": 60}, {"frame": 40, "value": 40}]}}}}}
    r = client.patch(f"/api/projects/{pid}", json={"edit_document": ok})
    assert r.status_code == 200 and r.json()["document_version"] == 2
    assert client.patch(f"/api/projects/{pid}", json={"edit_document": {"modules": {"nope": {}}}}).status_code == 422
    out_of_range = {"modules": {"skin": {"params": {"smoothing": 140}}}}
    assert client.patch(f"/api/projects/{pid}", json={"edit_document": out_of_range}).status_code == 422
    stale = client.patch(f"/api/projects/{pid}", json={"edit_document": ok, "base_version": 1})
    assert stale.status_code == 409
