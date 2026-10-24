"""People in a clip (grouping, per-person edits, discarding), one render at a time with a live stream,
interrupted-job recovery, and covering removed marks with the person's own skin texture."""

from __future__ import annotations

import io
import time

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from aevex.schemas.edit import EditDocument
from tests.conftest import TESTDATA, ff, requires_face_models, requires_testdata


def test_people_define_targets_and_own_edits():
    d = EditDocument.model_validate({
        "modules": {"skin": {"params": {"smoothing": 40}}, "temporal": {"params": {"strength": 70}}},
        "people": [{"id": "p1", "name": "A", "tracks": [3, 7], "modules": {"skin": {"params": {"smoothing": 90}}}},
                   {"id": "p2", "name": "B", "tracks": [5]},
                   {"id": "p3", "name": "C", "tracks": [9], "edit": False}],
        "discarded": [7]})
    assert d.targets.track_ids == [3, 5]  # edited people only, discarded faces left out
    own = d.for_track(3)
    assert own.modules["skin"].params["smoothing"] == 90
    assert own.modules["temporal"].params["strength"] == 70  # whole-clip settings stay shared
    assert d.for_track(5) is d and d.for_track(42) is d
    assert len(d.edit_variants()) == 2
    with pytest.raises(ValueError):  # a face belongs to one person
        EditDocument.model_validate({"people": [{"id": "a", "tracks": [1]}, {"id": "b", "tracks": [1]}]})
    with pytest.raises(ValueError):  # a person's own edits are validated like the shared ones
        EditDocument.model_validate({"people": [{"id": "a", "tracks": [1], "modules": {"skin": {"params": {"bogus": 1}}}}]})


def _analysis(tracks_frames: dict[int, range], emb: dict[int, np.ndarray]):
    from aevex.pipeline.analysis_store import Analysis, AnalysisBuilder

    n = max(max(fs) for fs in tracks_frames.values()) + 1
    b = AnalysisBuilder(640, 360)
    lm = np.full((478, 3), 100.0, np.float32)
    for i in range(n):
        b.add_frame(i / 25, i, 0.0)
    for t, fs in tracks_frames.items():
        for f in fs:
            b.add_obs(f, t, lm, 1.0, np.zeros(52), np.zeros(3), np.zeros(3), 0.0, 1.0)
    ids = sorted(emb)
    extra = {"x_track_ids": np.asarray(ids, np.int32), "x_track_embeddings": np.stack([emb[i] for i in ids])}
    with np.load(io.BytesIO(b.to_bytes(extra))) as z:
        return Analysis({k: z[k] for k in z.files})


def test_tracks_group_into_people():
    from aevex.pipeline.people import initial_people, suggest_people

    rng = np.random.default_rng(3)
    unit = lambda v: v / np.linalg.norm(v)  # noqa: E731
    a, b = unit(rng.normal(size=128)), unit(rng.normal(size=128))
    near = lambda v: unit(v + 0.15 * unit(rng.normal(size=128)))  # noqa: E731
    frames = {0: range(0, 50), 2: range(60, 100), 1: range(0, 50), 4: range(100, 103), 5: range(10, 40)}
    emb = {0: near(a), 2: near(a), 1: b, 4: near(b), 5: near(a)}
    stats = [{"track_index": t, "num_frames": len(fs), "mean_face_px": 6.0 if t == 4 else 90.0} for t, fs in frames.items()]
    people = suggest_people(_analysis(frames, emb), stats, fps=25)
    groups = [set(p["tracks"]) for p in people]
    assert {0, 2} in groups  # the same person across a cut
    assert not any({0, 5} <= g for g in groups)  # seen together in one frame: two people, however alike
    tiny = next(p for p in people if 4 in p["tracks"])
    assert not tiny["main"] or len(tiny["tracks"]) > 1  # a 3-frame speck is not someone to edit
    assert people[0]["main"] and people[0]["prominence"] == 1.0
    init = initial_people(people, targets=[2])
    assert [p["edit"] for p in init if 2 in p["tracks"]] == [True]
    assert sum(p["edit"] for p in init) == 1


def test_texture_cover_gives_a_filled_line_the_surrounding_grain():
    from aevex.ml.transforms import retouch

    rng = np.random.default_rng(0)
    iod = 120.0
    skin = 60 + cv2.GaussianBlur(rng.normal(0, 3, (300, 300)).astype(np.float32), (0, 0), 1.0) * 2.5
    lined = skin.copy()
    lined[148:153, 40:260] -= 8
    filled = lined.copy()  # a fill that lifts the line but leaves it smooth
    filled[148:153, 40:260] = cv2.GaussianBlur(skin, (0, 0), 4)[148:153, 40:260]
    defect = np.zeros_like(skin)
    defect[146:155, 40:260] = 1
    out = retouch.texture_cover(filled, lined, iod, defect, np.array([1.0, 0.0]), np.array([0.0, 1.0]))

    def grain(x):
        return float((x - cv2.GaussianBlur(x, (0, 0), retouch.TEXTURE_S * iod))[148:153, 60:240].std())

    assert grain(filled) < 0.5 * grain(skin)
    assert 0.75 * grain(skin) < grain(out) < 1.3 * grain(skin)
    assert abs(float(out[148:153, 60:240].mean() - filled[148:153, 60:240].mean())) < 1.0  # shading kept (< 1 L)
    assert np.allclose(out[:120], filled[:120])  # nothing changes away from the mark


def test_interrupted_jobs_are_recorded_after_a_restart():
    from aevex.core.db import init_db, session_scope
    from aevex.models import Job
    from aevex.services.jobs import recover_interrupted

    from aevex.models import Project, User

    init_db()
    with session_scope() as db:
        job = Job(kind="render", params={}, status="running")
        db.add(job)
        user = db.query(User).first() or User(email="recover@test.local", display_name="Recovery test")
        db.add(user)
        db.flush()
        project = Project(owner_id=user.id, name="cut off mid-analysis", status="analyzing")
        db.add(project)
        db.flush()
        analyze = Job(kind="analyze", params={}, status="running", project_id=project.id)
        db.add(analyze)
        db.flush()
        jid, pid = job.id, project.id
    assert recover_interrupted(force=True) >= 2
    with session_scope() as db:
        j = db.get(Job, jid)
        assert j.status == "failed" and "restarted" in j.error
        assert db.get(Project, pid).status == "error"  # retryable, not "analyzing" forever


@requires_testdata
@requires_face_models
def test_one_render_at_a_time_with_live_stream_and_people(media_dir):
    clip = media_dir / "people_clip.mp4"
    ff("-i", str(TESTDATA / "mixkit-44031.mp4"), "-t", "2", "-an", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(clip))
    from aevex.main import create_app

    with TestClient(create_app()) as client:
        with open(clip, "rb") as f:
            proj = client.post("/api/projects", files={"file": (clip.name, f)}, data={"name": "people"}).json()

        def wait(jid, timeout=600):
            end = time.time() + timeout
            while time.time() < end:
                j = client.get(f"/api/jobs/{jid}").json()
                if j["status"] in ("succeeded", "failed", "cancelled"):
                    return j
                time.sleep(0.3)
            raise TimeoutError(jid)

        pid = proj["id"]
        assert wait(proj["active_jobs"][0]["id"])["status"] == "succeeded"
        end = time.time() + 300
        while client.get(f"/api/projects/{pid}").json()["status"] != "ready" and time.time() < end:
            time.sleep(0.5)
        saved = client.get(f"/api/projects/{pid}").json()["edit_document"]
        assert saved["people"] and saved["people"][0]["edit"] and saved["targets"]["track_ids"]  # people from analysis
        analysis = client.get(f"/api/projects/{pid}/analysis").json()
        assert analysis["suggested_people"][0]["main"]

        # per-person edits: the person's own edits apply; a person left out is not touched
        person = {**saved["people"][0], "modules": {"skin": {"params": {"smoothing": 90}}}}
        own = {"modules": {}, "people": [person]}
        off = {"modules": {"skin": {"params": {"smoothing": 90}}}, "people": [{**person, "modules": None, "edit": False}]}
        frame = {"frame": 20, "view": "after"}
        before = client.post(f"/api/projects/{pid}/preview", json={**frame, "view": "before"}).content
        assert client.post(f"/api/projects/{pid}/preview", json={**frame, "document": own}).content != before
        assert client.post(f"/api/projects/{pid}/preview", json={**frame, "document": off}).content == before

        # a new render replaces the running one
        doc = {"modules": {"skin": {"params": {"smoothing": 60}}}, "people": saved["people"]}
        first = client.post(f"/api/projects/{pid}/renders", json={"document": doc, "options": {"preset": "mp4_h264", "quality": "standard"}}).json()
        second = client.post(f"/api/projects/{pid}/renders", json={"document": doc, "options": {"preset": "mp4_h264", "quality": "standard"}}).json()
        assert wait(first["id"])["status"] == "cancelled"
        done = wait(second["id"])
        assert done["status"] == "succeeded", done
        assert done["result"]["preview_asset_id"] != done["result"]["asset_id"]  # download + playable copy

        # the live stream: signed playlist, segments, finished with an end marker
        live = done["live_url"]
        assert live and live.endswith("index.m3u8")
        playlist = client.get(live)
        assert playlist.status_code == 200 and "#EXT-X-ENDLIST" in playlist.text
        seg = next(line for line in playlist.text.splitlines() if line.endswith(".m4s"))
        assert client.get(live.replace("index.m3u8", seg)).status_code == 200
        assert client.get(live.replace("index.m3u8", "../../etc")).status_code in (403, 404)
        bad = live.split("/")
        bad[-2] = "0" * 32
        assert client.get("/".join(bad)).status_code == 403
        assets = {a["id"]: a for kind in ("output", "preview") for a in client.get(f"/api/projects/{pid}/assets", params={"kind": kind}).json()}
        play = assets[done["result"]["preview_asset_id"]]["media_info"]["video"]
        assert play["codec"] == "h264" and max(play["display_width"], play["display_height"]) <= 1280


def test_evaluation_metrics_on_synthetic_frames():
    from aevex.pipeline.evaluation import audio_metrics, checks, landmark_jitter, seam_score, sharpness_ratio

    rng = np.random.default_rng(1)
    img = np.clip(rng.normal(128, 30, (200, 200, 3)), 0, 255).astype(np.uint8)
    box = (20, 20, 180, 180)
    soft = img.astype(np.float32)
    yy, xx = np.mgrid[0:200, 0:200]
    feather = np.clip(1.2 - np.hypot(xx - 100, yy - 100) / 50, 0, 1)[..., None]
    soft = np.clip(soft + 25 * feather, 0, 255).astype(np.uint8)  # a feathered brightening
    hard = img.copy()
    hard[60:140, 60:140] = np.clip(hard[60:140, 60:140].astype(int) + 25, 0, 255)  # a hard-edged patch
    assert seam_score(img, soft, box) < seam_score(img, hard, box)
    blurred = cv2.GaussianBlur(img, (0, 0), 2)
    assert sharpness_ratio(img, blurred, box) < 0.5 < sharpness_ratio(img, img, box)
    still = [np.full((478, 2), 100.0) + np.array([[i * 2.0, 0]]) for i in range(10)]
    for s in still:
        s[263] = s[33] + [60, 0]
    shaky = [s + rng.normal(0, 1.5, s.shape) for s in still]
    assert landmark_jitter(still) < 1e-6 < landmark_jitter(shaky)
    fs = 16000
    t = np.arange(fs * 3) / fs
    voice = (np.sin(2 * np.pi * 140 * t) * (0.5 + 0.5 * np.sin(2 * np.pi * 3 * t))).astype(np.float32)
    late = np.concatenate([np.zeros(int(0.05 * fs), np.float32), voice])[: len(voice)]
    m = audio_metrics(voice, late, fs)
    assert abs(m["av_offset_ms"] - 50) <= 10
    same = audio_metrics(voice, voice, fs)
    assert same["av_offset_ms"] == 0 and same["intelligibility"] > 0.95
    c = checks({"identity": 0.9, "seam": 0.9})
    assert c["identity"]["ok"] and not c["seam"]["ok"]


@requires_testdata
@requires_face_models
def test_deleting_a_project_stops_its_jobs_and_leaves_nothing_behind(media_dir):
    import time

    from aevex.core.storage import get_storage
    from aevex.main import create_app

    clip = media_dir / "delete_me.mp4"
    ff("-i", str(TESTDATA / "mixkit-44031.mp4"), "-t", "4", "-an", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(clip))
    with TestClient(create_app()) as client:
        with open(clip, "rb") as f:
            proj = client.post("/api/projects", files={"file": (clip.name, f)}, data={"name": "delete me"}).json()
        pid = proj["id"]
        deadline = time.time() + 120  # wait until analysis is under way, so the delete races a running job
        while time.time() < deadline:
            jobs = client.get("/api/jobs", params={"project_id": pid}).json()
            if any(j["kind"] == "analyze" and j["status"] == "running" for j in jobs):
                break
            time.sleep(0.2)
        job_ids = [j["id"] for j in client.get("/api/jobs", params={"project_id": pid}).json()]
        assert client.delete(f"/api/projects/{pid}").status_code == 204
        assert client.get(f"/api/projects/{pid}").status_code == 404
        assert all(p["id"] != pid for p in client.get("/api/projects").json())
        time.sleep(2)  # nothing may reappear from a job that was still finishing
        assert get_storage().list_prefix(f"projects/{pid}/") == []
        assert all(client.get(f"/api/jobs/{j}").status_code == 404 for j in job_ids)
