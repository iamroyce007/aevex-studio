"""Phase 9 acceptance: DSP voice engine (Mode A) — timing, sync, pitch, formant, locality, consent.

SYNTHETIC TEST DATA NOTICE: the "voice" is a source-filter vowel (pulse train through formant
resonators) generated here; no recording of any real person is used.
"""

from __future__ import annotations

import io
import json
import time

import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient
from scipy import signal

from tests.conftest import TESTDATA, ff, requires_testdata

from aevex.ml.voice import dsp

FS = 24000


def synth(fs=FS, f0=120.0, vib_hz=0.0, vib_depth=0.0, formants=(700, 1220, 2600), seconds=5.0, seed=0):
    rng = np.random.default_rng(seed)
    segs = [(0.3, 1.5), (1.9, 3.2), (3.6, 4.6)]
    n = int(seconds * fs)
    t = np.arange(n) / fs
    f = f0 * (1 + 0.05 * np.sin(2 * np.pi * 0.7 * t)) * (1 + vib_depth * np.sin(2 * np.pi * vib_hz * t))
    pulses = (np.diff(np.floor(np.cumsum(f / fs)), prepend=0) > 0).astype(float)
    y = signal.lfilter([1], [1, -0.97], pulses)
    for F, bw in zip(formants, (80, 100, 120)):
        r, th = np.exp(-np.pi * bw / fs), 2 * np.pi * F / fs
        y = signal.lfilter([1 - r], [1, -2 * r * np.cos(th), r * r], y)
    env = np.zeros(n)
    for a, b in segs:
        if b * fs <= n:
            env[int(a * fs):int(b * fs)] = np.hanning(int(b * fs) - int(a * fs)) ** 0.3
    return (y / np.abs(y).max() * 0.5 * env + rng.normal(0, 0.002, n)).astype(np.float32)


def f0_median(x, fs=FS):
    f0, *_ = dsp.analyze(x, fs)
    return float(np.median(f0[f0 > 0]))


def envelope_peak(x, fs=FS, lo=400, hi=1100):
    f0, sp, *_ = dsp.analyze(x, fs)
    fr = np.linspace(0, fs / 2, sp.shape[1])
    s = sp[f0 > 0].mean(0)
    m = (fr > lo) & (fr < hi)
    return float(fr[m][np.argmax(s[m])])


@pytest.fixture(scope="module")
def voice():
    return synth()


def outside(x, regions):
    m = np.ones(len(x), bool)
    for a, b in regions:
        m[a:b] = False
    return m


def test_speech_detection_finds_the_phrases(voice):
    regs = dsp.speech_regions(voice, FS)
    assert len(regs) == 3
    for (a, b), (s, e) in zip(regs, [(0.3, 1.5), (1.9, 3.2), (3.6, 4.6)]):
        assert a / FS <= s + 0.05 and b / FS >= e - 0.1  # each phrase covered


def test_pitch_shift_is_exact_and_keeps_timing_formants_and_loudness(voice):
    y, rep = dsp.process(voice[:, None], FS, dsp.VoiceParams(pitch_st=3))
    y = y[:, 0]
    assert len(y) == len(voice)  # sample-exact duration: lip sync cannot drift
    assert f0_median(y) / f0_median(voice) == pytest.approx(2 ** (3 / 12), rel=0.01)
    assert envelope_peak(y) / envelope_peak(voice) == pytest.approx(1.0, abs=0.04)
    regs = dsp.speech_regions(voice, FS)
    out = outside(voice, regs)
    assert np.array_equal(y[out], voice[out])  # pauses / non-speech bit-identical
    db = 20 * np.log10(np.sqrt(np.mean(y[~out] ** 2)) / np.sqrt(np.mean(voice[~out] ** 2)))
    assert abs(db) < 1.0
    # sync: energy envelopes line up at zero lag
    e0, e1 = dsp._envelope(voice, FS), dsp._envelope(y, FS)
    lags = signal.correlation_lags(len(e1), len(e0))
    lag = lags[np.argmax(signal.correlate(e1 - e1.mean(), e0 - e0.mean()))]
    assert abs(lag) <= int(0.005 * FS)
    assert rep["segments"] == 3 and rep["dialogue_channel"] == "mono"


def test_formant_shift_moves_the_envelope_not_the_pitch(voice):
    y, _ = dsp.process(voice[:, None], FS, dsp.VoiceParams(formant_pct=10))
    y = y[:, 0]
    assert f0_median(y) / f0_median(voice) == pytest.approx(1.0, abs=0.01)
    assert 1.05 < envelope_peak(y) / envelope_peak(voice) < 1.16


def test_tremor_and_roughness_reduction(voice):
    trem = synth(vib_hz=6.0, vib_depth=0.03)
    y, _ = dsp.process(trem[:, None], FS, dsp.VoiceParams(tremor_reduction=1.0))
    assert dsp.voice_stats(y[:, 0], FS)["tremor"] < 0.6 * dsp.voice_stats(trem, FS)["tremor"]
    rng = np.random.default_rng(3)
    jittery = synth(vib_hz=40.0, vib_depth=0.02 * rng.random())  # fast irregular f0 movement
    y2, _ = dsp.process(jittery[:, None], FS, dsp.VoiceParams(roughness_reduction=1.0))
    assert dsp.voice_stats(y2[:, 0], FS)["jitter"] < dsp.voice_stats(jittery, FS)["jitter"]


def test_voice_age_macro_intensity_and_identity():
    young = dsp.from_controls({"voice_age": -100})
    old = dsp.from_controls({"voice_age": 100})
    assert young.pitch_st > 0 > old.pitch_st and young.formant_pct > 0 > old.formant_pct
    assert young.breathiness < 0 < old.breathiness
    assert dsp.from_controls({"voice_age": -100, "intensity": 0}).is_identity()
    assert dsp.from_controls({}).is_identity()
    half = dsp.from_controls({"pitch": 4, "intensity": 50}).scaled()
    assert half.pitch_st == pytest.approx(2.0)


def test_stereo_keeps_side_and_multichannel_touches_only_the_centre(voice):
    side = (0.05 * np.sin(2 * np.pi * 300 * np.arange(len(voice)) / FS)).astype(np.float32)
    st = np.stack([voice + side, voice - side], 1)
    y, rep = dsp.process(st, FS, dsp.VoiceParams(pitch_st=2))
    assert rep["dialogue_channel"] == "mid"
    assert np.allclose((y[:, 0] - y[:, 1]) / 2, side, atol=1e-6)  # side (ambience/music width) untouched
    six = np.zeros((len(voice), 6), np.float32)
    six[:, 2] = voice
    six[:, 0] = six[:, 1] = side
    y6, rep6 = dsp.process(six, FS, dsp.VoiceParams(pitch_st=2))
    assert rep6["dialogue_channel"] == "centre"
    assert np.array_equal(y6[:, [0, 1, 3, 4, 5]], six[:, [0, 1, 3, 4, 5]]) and not np.array_equal(y6[:, 2], six[:, 2])


def test_reference_deltas_move_toward_the_reference(voice):
    cur = dsp.voice_stats(voice, FS)
    ref = dsp.voice_stats(synth(f0=150.0, formants=(770, 1340, 2860)), FS)
    d = dsp.reference_deltas(cur, ref, 1.0)
    assert d["pitch_st"] == pytest.approx(12 * np.log2(150 / 120), abs=0.5)
    assert d["formant_pct"] > 3
    assert dsp.reference_deltas(cur, ref, 0.0)["pitch_st"] == 0


# ------------------------------------------------------------------------------- pipeline + API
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
def talking_clip(media_dir):
    wav = media_dir / "synthetic_voice.wav"
    sf.write(wav, synth(fs=48000, seconds=4.0), 48000)
    out = media_dir / "face_with_synthetic_voice.mp4"
    ff("-i", str(TESTDATA / "mixkit-33539.mp4"), "-i", str(wav), "-t", "4", "-map", "0:v", "-map", "1:a",
       "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k", str(out))
    return out


@requires_testdata
def test_render_replaces_dialogue_in_sync_and_ab_preview(client, talking_clip, tmp_path):
    from aevex.services.media_ingestion.probe import probe

    with open(talking_clip, "rb") as f:
        p = client.post("/api/projects", files={"file": (talking_clip.name, f)}, data={"name": "voice test"}).json()
    assert wait(client, p["active_jobs"][0]["id"])["status"] == "succeeded"
    deadline = time.time() + 300
    while client.get(f"/api/projects/{p['id']}").json()["status"] != "ready" and time.time() < deadline:
        time.sleep(0.5)
    doc = {"modules": {"voice": {"params": {"pitch": 4}}}}
    # A/B preview: same window, original vs processed
    orig = client.post(f"/api/projects/{p['id']}/voice/preview", json={"start": 0, "duration": 4, "variant": "original", "document": doc})
    proc = client.post(f"/api/projects/{p['id']}/voice/preview", json={"start": 0, "duration": 4, "document": doc})
    assert orig.status_code == proc.status_code == 200
    a, sr = sf.read(io.BytesIO(orig.content), dtype="float32")
    b, _ = sf.read(io.BytesIO(proc.content), dtype="float32")
    a, b = (a.mean(1) if a.ndim == 2 else a), (b.mean(1) if b.ndim == 2 else b)
    assert len(a) == len(b) and f0_median(b, sr) / f0_median(a, sr) == pytest.approx(2 ** (4 / 12), rel=0.02)
    assert "not identity-preserving" in json.loads(proc.headers["X-Aevex-Voice"])["notice"]
    # full render: processed dialogue muxed in place of the original, same duration
    r = client.post(f"/api/projects/{p['id']}/renders", json={"document": doc, "options": {"preset": "mp4_h264", "quality": "draft"}})
    j = wait(client, r.json()["id"], timeout=600)
    assert j["status"] == "succeeded", j
    assert j["result"]["voice"]["segments"] >= 1
    out = [x for x in client.get(f"/api/projects/{p['id']}/assets", params={"kind": "output"}).json()][-1]
    src_info, out_info = probe(talking_clip), out["media_info"]
    assert abs(out_info["audio"][0]["duration"] - src_info.audio[0].duration) < 0.05
    dl = tmp_path / "render.mp4"
    dl.write_bytes(client.get(out["url"]).content)
    rendered = tmp_path / "render.wav"
    ff("-i", str(dl), "-ac", "1", "-ar", "48000", str(rendered))
    y, _ = sf.read(rendered, dtype="float32")
    src = tmp_path / "src.wav"
    ff("-i", str(talking_clip), "-ac", "1", "-ar", "48000", str(src))
    x, _ = sf.read(src, dtype="float32")
    assert f0_median(y, 48000) / f0_median(x, 48000) == pytest.approx(2 ** (4 / 12), rel=0.02)
    e0, e1 = dsp._envelope(x, 48000), dsp._envelope(y[:len(x)], 48000)
    lags = signal.correlation_lags(len(e1), len(e0))
    assert abs(lags[np.argmax(signal.correlate(e1 - e1.mean(), e0 - e0.mean()))]) <= int(0.01 * 48000)  # A/V sync kept
    # neural mode is reported unavailable and leaves audio untouched
    neural = client.post(f"/api/projects/{p['id']}/voice/preview",
                         json={"start": 0, "duration": 2, "document": {"modules": {"voice": {"params": {"mode": "neural", "pitch": 4}}}}})
    assert "unavailable" in " ".join(json.loads(neural.headers["X-Aevex-Voice"])["notes"])


@requires_testdata
def test_voice_reference_needs_voice_consent_and_is_measured(client, media_dir):
    wav = media_dir / "synthetic_ref_voice.wav"
    sf.write(wav, synth(fs=24000, f0=140.0), 24000)
    c = client.post("/api/characters", json={"display_name": "Voice Fixture (synthetic)", "birth_date": "1960-03-01",
                                             "birth_date_source": "synthetic test fixture (not a real person record)"}).json()
    meta = {"data": {"meta": json.dumps({"recording_date": "1990-05-01", "license": "synthetic fixture"})}}
    with open(wav, "rb") as f:
        assert client.post(f"/api/characters/{c['id']}/references", files={"file": (wav.name, f)}, **meta).status_code == 403
    payload = {"scopes": ["voice_reference"], "subject_name": "Synthetic voice (fixture)", "rights_holder": "generated",
               "attestation": "Infrastructure test: generated signal, no real person."}
    assert client.post(f"/api/characters/{c['id']}/consents", data={"payload": json.dumps(payload)}).status_code == 201
    with open(wav, "rb") as f:
        r = client.post(f"/api/characters/{c['id']}/references", files={"file": (wav.name, f)}, **meta)
    assert r.status_code == 201, r.text
    assert wait(client, r.json()["job"]["id"])["status"] == "succeeded"
    ref = client.get(f"/api/references/{r.json()['reference']['id']}").json()
    assert ref["analysis"]["voice"]["f0_median_hz"] == pytest.approx(140, rel=0.08)
    from aevex.pipeline.voice import profile_voice_stats

    pid = ref["age_profile_id"]
    assert pid and profile_voice_stats(pid, [])["f0_median_hz"] == pytest.approx(140, rel=0.08)
    assert client.delete(f"/api/characters/{c['id']}", params={"confirm": c["display_name"]}).status_code == 200
