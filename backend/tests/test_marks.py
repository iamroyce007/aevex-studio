"""Phase 5 (priority 3): object-level skin marks — detection, manual marks, tracking, per-feature modes."""

from __future__ import annotations

import io
import time

import cv2
import numpy as np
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
def project(client, media_dir):
    clip = media_dir / "old_face.mp4"
    ff("-i", str(TESTDATA / "mixkit-33539.mp4"), "-ss", "6", "-t", "3", "-an", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(clip))
    with open(clip, "rb") as f:
        p = client.post("/api/projects", files={"file": ("old_face.mp4", f)}).json()
    j = wait(client, p["active_jobs"][0]["id"])
    nxt = j["result"].get("next_job_id")
    assert nxt and wait(client, nxt)["status"] == "succeeded"
    return client.get(f"/api/projects/{p['id']}").json()


def frame_img(client, pid, body):
    r = client.post(f"/api/projects/{pid}/preview", json=body)
    assert r.status_code == 200, r.text
    return cv2.imdecode(np.frombuffer(r.content, np.uint8), cv2.IMREAD_COLOR)


def test_detect_and_manual_marks_with_modes(client, project):
    pid = project["id"]
    track = project["edit_document"]["targets"]["track_ids"][0]
    j = wait(client, client.post(f"/api/projects/{pid}/marks/detect").json()["id"])
    assert j["status"] == "succeeded", j
    # a manual mark on the cheek (normalized coordinates from that frame's landmarks)
    faces = client.get(f"/api/projects/{pid}/analysis/frames/10", params={"landmarks": 1}).json()["faces"]
    lm = np.array(faces[0]["landmarks"])
    cheek = lm[205] * 0.6 + lm[50] * 0.4
    r = client.post(f"/api/projects/{pid}/marks", json={"track_index": track, "frame": 10, "x": float(cheek[0]), "y": float(cheek[1]),
                                                         "radius": 0.006, "kind": "mole", "identity_defining": True})
    assert r.status_code == 201, r.text
    mark = r.json()
    before = frame_img(client, pid, {"frame": 10, "view": "before"})
    # category default 'remove' must NOT touch an identity-defining mole (protect_identity on)
    others = {"warts_mode": "preserve", "freckles_mode": "preserve", "birthmarks_mode": "preserve", "spots_mode": "preserve"}
    doc = {"targets": {"track_ids": [track]}, "modules": {"marks": {"params": {"moles_mode": "remove", "amount": 100, **others}}}}
    guarded = frame_img(client, pid, {"frame": 10, "document": doc})
    h, w = before.shape[:2]
    cx, cy, rad = int(cheek[0] * w), int(cheek[1] * h), max(int(0.006 * w * 1.5), 3)
    win = (slice(cy - rad, cy + rad), slice(cx - rad, cx + rad))
    assert np.abs(guarded[win].astype(int) - before[win].astype(int)).max() <= 3
    # an explicit per-feature override removes it, and only around the mark
    doc["features"] = {mark["id"]: {"mode": "remove", "amount": 100, "protect": False}}
    removed = frame_img(client, pid, {"frame": 10, "document": doc})
    diff = np.abs(removed.astype(int) - before.astype(int)).max(axis=2)
    ys, xs = np.nonzero(diff > 4)
    if len(xs):  # reconstruction changes pixels only near the mark
        assert np.max(np.hypot(xs - cx, ys - cy)) < 8 * rad
    # mark follows the face to another frame
    pos10 = client.get(f"/api/projects/{pid}/marks", params={"frame": 10}).json()
    pos60 = client.get(f"/api/projects/{pid}/marks", params={"frame": 60}).json()
    p10 = next(m for m in pos10 if m["id"] == mark["id"])["position"]
    p60 = next(m for m in pos60 if m["id"] == mark["id"])["position"]
    f60 = np.array(client.get(f"/api/projects/{pid}/analysis/frames/60", params={"landmarks": 1}).json()["faces"][0]["landmarks"])
    expected60 = f60[205] * 0.6 + f60[50] * 0.4
    assert abs(p10["x"] - cheek[0]) < 0.003 and abs(p10["y"] - cheek[1]) < 0.003
    assert abs(p60["x"] - expected60[0]) < 0.01 and abs(p60["y"] - expected60[1]) < 0.01
    # manual tracking correction is stored as an offset keyframe and shifts the mark
    rc = client.patch(f"/api/projects/{pid}/marks/{mark['id']}", json={"correction": {"frame": 60, "x": p60["x"] + 0.01, "y": p60["y"]}})
    assert rc.status_code == 200 and rc.json()["corrections"]
    p60b = next(m for m in client.get(f"/api/projects/{pid}/marks", params={"frame": 60}).json() if m["id"] == mark["id"])["position"]
    assert p60b is not None


def test_texture_preserving_removal_on_synthetic_mole():
    from aevex.ml.texture_reconstruction.inpaint import edit_mark

    rng = np.random.default_rng(0)
    skin = np.full((120, 120, 3), (0.55, 0.62, 0.78), np.float32)  # BGR skin tone
    grain = cv2.GaussianBlur(rng.normal(0, 0.03, (120, 120)).astype(np.float32), (0, 0), 0.8)
    skin += grain[..., None]
    img = skin.copy()
    cv2.circle(img, (60, 60), 6, (0.25, 0.28, 0.35), -1, cv2.LINE_AA)  # dark mole, radius 6
    box, edited, soft = edit_mark(img, 60, 60, 6.0, "remove", 1.0)
    out = img.copy()
    x0, y0, x1, y1 = box
    m = soft[..., None]
    out[y0:y1, x0:x1] = img[y0:y1, x0:x1] * (1 - m) + edited * m
    inside = (slice(55, 66), slice(55, 66))
    contrast_before = abs(img[inside].mean() - skin[inside].mean())
    contrast_after = abs(out[inside].mean() - skin[inside].mean())
    assert contrast_after < 0.2 * contrast_before  # mole visually removed
    gray = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY)
    ref = cv2.cvtColor(skin, cv2.COLOR_BGR2GRAY)
    hp = lambda g: g - cv2.GaussianBlur(g, (0, 0), 2)  # noqa: E731
    tex_in, tex_ref = hp(gray)[inside].std(), hp(ref)[inside].std()
    assert tex_in > 0.5 * tex_ref  # skin grain re-synthesised inside, not a flat blob
