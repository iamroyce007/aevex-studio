"""Phase 3 acceptance: tracking, pose, identity association and scene cuts on real footage."""

from __future__ import annotations

import io

import numpy as np
import pytest

from tests.conftest import TESTDATA, ff, requires_face_models, requires_testdata

from aevex.ml.face.mesh import canonical_mesh
from aevex.ml.face.pose import Camera, HeadPose, project
from aevex.pipeline.analysis_store import Analysis
from aevex.pipeline.analyze import run_analysis
from aevex.services.media_ingestion.probe import probe

pytestmark = [requires_face_models, requires_testdata]


def analyze(path):
    b, summary, best, extra = run_analysis(path, probe(path))
    with np.load(io.BytesIO(b.to_bytes(extra))) as z:
        return Analysis({k: z[k] for k in z.files}), summary


@pytest.fixture(scope="module")
def closeup():
    return analyze(TESTDATA / "mixkit-44031.mp4")


def test_tracks_every_frame_of_a_closeup(closeup):
    a, s = closeup
    main = max(s["tracks"], key=lambda t: t["num_frames"])
    assert main["num_frames"] >= 0.98 * s["frame_count"]
    assert a.frame_count == s["frame_count"] == 241


def test_pose_reprojects_onto_landmarks(closeup):
    a, _ = closeup
    cam = Camera.approximate(a.width, a.height)
    errs = []
    from aevex.ml.face.mesh import RIGID

    for i in range(0, len(a.obs_frame), 10):
        lm = a.landmarks_px(i, a.width, a.height)
        uv, depth = project(canonical_mesh().vertices[RIGID], HeadPose(a.obs_rvec[i], a.obs_tvec[i], 0), cam)
        iod = np.linalg.norm(lm[33, :2] - lm[263, :2])
        errs.append(np.median(np.linalg.norm(uv - lm[RIGID, :2], axis=1)) / iod)
        assert np.all(depth > 0)
    assert np.median(errs) < 0.08  # generic canonical head vs a real person: a few % of eye distance


def test_identity_kept_through_occlusion(media_dir):
    src = TESTDATA / "mixkit-44031.mp4"
    occluded = media_dir / "occluded.mp4"
    ff("-i", str(src), "-t", "8", "-vf", "drawbox=x=0:y=0:w=iw:h=ih:color=black:t=fill:enable='between(t,3,4.2)'",
       "-c:v", "libx264", "-pix_fmt", "yuv420p", "-an", str(occluded))
    a, s = analyze(occluded)
    long_tracks = [t for t in s["tracks"] if t["num_frames"] > 20]
    assert len(long_tracks) == 1, s["tracks"]  # re-identified after the blackout instead of a new identity
    frames = a.track_frames(long_tracks[0]["track_index"])
    assert frames.min() < 60 and frames.max() > 110


def test_scene_cut_and_two_identities(media_dir):
    a_clip, b_clip = TESTDATA / "mixkit-44031.mp4", TESTDATA / "mixkit-28287.mp4"
    spliced = media_dir / "spliced.mp4"
    ff("-i", str(a_clip), "-i", str(b_clip), "-filter_complex",
       "[0:v]trim=0:3,setpts=PTS-STARTPTS,fps=25,scale=1280:720,setsar=1[a];"
       "[1:v]trim=2:5,setpts=PTS-STARTPTS,fps=25,scale=1280:720,setsar=1[b];[a][b]concat=n=2:v=1[v]",
       "-map", "[v]", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(spliced))
    a, s = analyze(spliced)
    assert any(70 <= c <= 80 for c in s["scene_cuts"]), s["scene_cuts"]
    long_tracks = [t for t in s["tracks"] if t["num_frames"] > 20]
    assert len(long_tracks) == 2  # different people → different identities
    first, second = sorted(long_tracks, key=lambda t: t["first_frame"])
    assert first["last_frame"] < 80 <= second["first_frame"] + 5
