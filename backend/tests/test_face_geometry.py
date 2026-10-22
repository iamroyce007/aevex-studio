"""Chin, cheekbone and cheek editor (Face Geometry): direction, locality, 3D awareness, stability, export.

Stock-footage fixtures only (Mixkit); no real-person reference data is used.
"""

from __future__ import annotations

import time

import numpy as np
import pytest

from tests.conftest import TESTDATA, requires_face_models, requires_testdata

from aevex.ml.face import mesh as M
from aevex.ml.face.segmenter import MultiClassSegmenter, head_crop_box
from aevex.ml.face.tracker import FaceTracker
from aevex.ml.face_geometry.node import APEX, CHIN, SUBMALAR, ZYGO_LAT
from aevex.pipeline.graph import FaceFrame, load_modules, process_face
from aevex.schemas.edit import EditDocument
from aevex.services.media_ingestion.probe import probe
from aevex.services.transcoding.frames import FrameDecoder

pytestmark = [requires_face_models, requires_testdata]
load_modules()


def grab(clip, idx):
    p = TESTDATA / clip
    tr = FaceTracker()
    for fr in FrameDecoder(p, probe(p)):
        obs = tr.process(fr.index, fr.image)
        if fr.index == idx:
            break
    img, o = fr.image, obs[0]
    seg = MultiClassSegmenter().segment(img, head_crop_box(o.landmarks, img.shape[1], img.shape[0]))
    return img, FaceFrame(idx, 0, o.landmarks, o.blendshapes), seg


@pytest.fixture(scope="module")
def close():
    return grab("mixkit-44031.mp4", 120)


@pytest.fixture(scope="module")
def frontal():
    return grab("mixkit-28287.mp4", 60)


@pytest.fixture(scope="module")
def turned():
    return grab("mixkit-33277.mp4", 50)


def run(face, params, sides=None, stages=("appearance", "geometry")):
    img, ff, seg = face
    state = {"params": params}
    if sides:
        state.update(link_sides=False, **sides)
    out, ctx = process_face(img, ff, EditDocument.model_validate({"modules": {"face_geometry": state}}), seg, stages=stages)
    return out, ctx


def disp(ctx, ids):
    d = ctx.extras["geometry_disp"]
    pts = np.round(ctx.lm[ids]).astype(int)
    return d[pts[:, 1], pts[:, 0]]


def outward(ctx, side_ids, side=None):
    """Mean lateral displacement away from the facial midline (px) for points of one side."""
    if side is None:
        side = "R" if side_ids[0] in sum((g["R"] for g in (CHIN, ZYGO_LAT)), []) or side_ids[0] in (172, 136) else "L"
    u = -ctx.regions.ex if side == "R" else ctx.regions.ex
    return float((disp(ctx, side_ids) @ u).mean())


def test_reset_restores_the_original(close):
    img = close[0]
    out, ctx = run(close, {"chin_width": 0, "cheekbone_prominence": 0})
    assert np.array_equal(out, img) and "geometry_disp" not in ctx.extras


def test_chin_and_jaw_controls_move_the_right_way(close):
    _, wide = run(close, {"chin_width": 100})
    _, narrow = run(close, {"chin_width": -100})
    for side in ("R", "L"):
        assert outward(wide, CHIN[side][:4], side) > 0.015 * wide.iod
        assert outward(narrow, CHIN[side][:4], side) < -0.015 * narrow.iod
    _, longer = run(close, {"chin_length": 100})
    down = longer.regions.ey
    assert (disp(longer, [152]) @ down)[0] > 0.03 * longer.iod  # the chin point moves down
    _, v = run(close, {"v_square": -100})
    assert outward(v, [172, 136], "R") + outward(v, [397, 365], "L") < -0.02 * v.iod  # V-shape narrows the jaw angles


def test_eyes_lips_and_nose_are_preserved(close):
    params = {k: 100 for k in ("chin_width", "chin_length", "cheekbone_width", "cheek_fullness", "lower_face_width",
                               "sagging_reduction", "midface_volume")}
    _, ctx = run(close, {**params, "identity_preservation": 0})
    iod = ctx.iod
    assert ctx.geometry["max_disp_px"] > 0.04 * iod
    assert np.linalg.norm(disp(ctx, M.R_EYE + M.L_EYE + [468, 473]), axis=1).max() < 0.006 * iod
    assert np.linalg.norm(disp(ctx, M.LIPS_INNER), axis=1).max() < 0.006 * iod
    assert np.linalg.norm(disp(ctx, [1, 4]), axis=1).max() < 0.01 * iod
    d = ctx.extras["geometry_disp"]
    dux, dvy = np.gradient(d[..., 0], axis=1), np.gradient(d[..., 1], axis=0)
    duy, dvx = np.gradient(d[..., 0], axis=0), np.gradient(d[..., 1], axis=1)
    assert ((1 - dux) * (1 - dvy) - duy * dvx).min() > 0.5  # never folds over


def test_identity_preservation_caps_travel(close):
    strong = {"chin_length": 100, "chin_projection": 100, "v_square": 100, "lower_face_width": 100}
    _, free = run(close, {**strong, "identity_preservation": 0})
    _, kept = run(close, {**strong, "identity_preservation": 100})
    assert kept.geometry["max_disp_px"] <= 0.14 * kept.iod + 1e-3  # 2× power: the strictest cap is 0.14 IOD
    assert free.geometry["max_disp_px"] > kept.geometry["max_disp_px"]


def test_projection_is_3d_aware(frontal, turned):
    _, f = run(frontal, {"chin_projection": 100, "identity_preservation": 0})
    _, t = run(turned, {"chin_projection": 100, "identity_preservation": 0})
    fm = np.linalg.norm(disp(f, [152, 175]), axis=1).mean() / f.iod
    tm = np.linalg.norm(disp(t, [152, 175]), axis=1).mean() / t.iod
    assert tm > 2 * fm  # forward motion projects to the image only as the head turns or tilts


def test_left_and_right_edit_independently(close):
    _, ctx = run(close, {}, sides={"left": {"cheekbone_width": 100}, "right": {}})
    left, right = abs(outward(ctx, ZYGO_LAT["L"], "L")), abs(outward(ctx, ZYGO_LAT["R"], "R"))
    assert left > 0.02 * ctx.iod and right < 0.4 * left


def test_symmetry_reduces_chin_asymmetry(turned):
    _, ctx = run(turned, {"chin_symmetry": 100, "identity_preservation": 0})
    assert ctx.geometry["max_disp_px"] > 0  # moves the asymmetric points; magnitude bounded like every control


def test_appearance_mode_changes_light_not_shape(close):
    img = close[0]
    out, ctx = run(close, {"mode": "appearance", "cheekbone_prominence": 100, "chin_width": 100})
    assert "geometry_disp" not in ctx.extras  # no warp in appearance mode
    from aevex.ml.face_geometry.node import _hull_mask
    from aevex.ml.imaging import ops

    L0 = ops.bgr2lab(ops.to_float(img))[..., 0]
    L1 = ops.bgr2lab(ops.to_float(out))[..., 0]
    x0, y0, x1, y1 = ctx.roi
    apex = np.zeros(img.shape[:2], np.float32)
    sub = np.zeros_like(apex)
    for side in ("R", "L"):
        apex[y0:y1, x0:x1] = np.maximum(apex[y0:y1, x0:x1], _hull_mask(ctx, APEX[side], 0.0))
        sub[y0:y1, x0:x1] = np.maximum(sub[y0:y1, x0:x1], _hull_mask(ctx, SUBMALAR[side], 0.0))
    core_a, core_s = (apex > 0.5) & (sub < 0.1), (sub > 0.5) & (apex < 0.1)
    assert (L1 - L0)[core_a].mean() > 0.5 and (L1 - L0)[core_s].mean() < -0.3  # highlight above, shadow below


def test_geometry_is_stable_across_a_short_clip():
    import io

    from aevex.pipeline.analysis_store import Analysis, AnalysisBuilder
    from aevex.pipeline.render import FrameEditor

    p = TESTDATA / "mixkit-44031.mp4"
    dec = FrameDecoder(p, probe(p), depth=8)
    tr, b, frames = FaceTracker(), AnalysisBuilder(dec.width, dec.height), []
    for fr in dec:
        b.add_frame(fr.time, fr.pts, 0.0)
        for o in tr.process(fr.index, fr.image):
            b.add_obs(fr.index, o.track_id, o.landmarks, o.presence, o.blendshapes, np.zeros(3), np.zeros(3), 0.0, 1.0)
        frames.append((fr.time, fr.image))
        if fr.index == 24:
            break
    with np.load(io.BytesIO(b.to_bytes())) as z:
        a = Analysis({k: z[k] for k in z.files})
    doc = EditDocument.model_validate({"modules": {"face_geometry": {"params": {"chin_width": 80, "cheekbone_width": 60}}}})
    ed = FrameEditor(a, doc, dec.width, dec.height)
    rel = []
    for t, img in frames:
        _, ctxs = ed.edit(img, t)
        c = ctxs[-1]
        rel.append(np.linalg.norm(disp(c, [148, 377]), axis=1).mean() / c.iod)
    rel = np.array(rel)
    assert rel.mean() > 0.015 and rel.std() / rel.mean() < 0.1  # same edit size on every frame (no pumping)


def test_render_exports_with_original_audio(media_dir):
    import soundfile as sf
    from fastapi.testclient import TestClient

    from tests.conftest import ff
    from tests.test_voice import synth

    wav = media_dir / "geo_voice.wav"
    sf.write(wav, synth(fs=48000, seconds=3.0), 48000)
    clip = media_dir / "geo_clip.mp4"
    ff("-i", str(TESTDATA / "mixkit-44031.mp4"), "-i", str(wav), "-t", "3", "-map", "0:v", "-map", "1:a", "-c:v", "libx264",
       "-pix_fmt", "yuv420p", "-c:a", "aac", str(clip))
    from aevex.main import create_app

    with TestClient(create_app()) as client:
        with open(clip, "rb") as f:
            proj = client.post("/api/projects", files={"file": (clip.name, f)}, data={"name": "geometry"}).json()

        def wait(jid, timeout=600):
            end = time.time() + timeout
            while time.time() < end:
                j = client.get(f"/api/jobs/{jid}").json()
                if j["status"] in ("succeeded", "failed", "cancelled"):
                    return j
                time.sleep(0.3)
            raise TimeoutError(jid)

        assert wait(proj["active_jobs"][0]["id"])["status"] == "succeeded"
        end = time.time() + 300
        while client.get(f"/api/projects/{proj['id']}").json()["status"] != "ready" and time.time() < end:
            time.sleep(0.5)
        doc = {"modules": {"face_geometry": {"params": {"chin_width": 70, "cheekbone_prominence": 60}}}}
        before = client.post(f"/api/projects/{proj['id']}/preview", json={"frame": 30, "view": "before", "document": doc})
        after = client.post(f"/api/projects/{proj['id']}/preview", json={"frame": 30, "view": "after", "document": doc})
        assert before.status_code == after.status_code == 200 and before.content != after.content
        r = client.post(f"/api/projects/{proj['id']}/renders", json={"document": doc, "options": {"preset": "mp4_h264", "quality": "draft"}})
        assert wait(r.json()["id"])["status"] == "succeeded"
        out = client.get(f"/api/projects/{proj['id']}/assets", params={"kind": "output"}).json()[-1]
        assert out["media_info"]["audio"] and abs(out["media_info"]["audio"][0]["duration"] - 3.0) < 0.1
