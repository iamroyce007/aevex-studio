"""Render evaluation: objective visual and audio measurements of a finished render against the original.

Visual (sampled frames of the edited people, plus a contiguous window for temporal measures):
  flicker              motion-compensated change of the correction layer between frames (lower is better)
  landmark_jitter      re-tracked landmarks' frame-to-frame acceleration, edited ÷ original (≈1: no added shake)
  eye_shape_jitter     eye-width jerk, edited ÷ original; iris_size_jitter: iris-ratio spread, edited ÷ original;
  blink_correlation    eyelid-opening series, edited vs original (see eye_metrics)
  identity             SFace cosine similarity, original vs edited face (same person ≥ ~0.36; edits keep ≥ 0.6)
  sharpness            Laplacian variance on the face, edited ÷ original (≥ ~0.7: not smeared)
  seam                 gradient of the correction layer on the edit's boundary ÷ its mean inside (low: no hard edges)
  expression           mean change of eye/brow/mouth blendshapes after re-tracking (low: expressions kept)
Audio (when the render changed the voice):
  av_offset_ms         lag of the output's audio envelope against the original (0: in sync)
  pitch_change_st      median F0 change in semitones; prosody: correlation of the F0 contours
  intelligibility      band-envelope correlation, a STOI-like proxy (≥ ~0.8: words stay clear)
These are measurements, not judgements of realism; human ratings (1–5) are stored beside them.
"""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np

from aevex.core.config import get_settings
from aevex.core.db import session_scope
from aevex.core.storage import get_storage
from aevex.ml import features
from aevex.services.jobs import JobContext, job_handler

EXPRESSIVE = ("eyeBlinkLeft", "eyeBlinkRight", "browInnerUp", "browDownLeft", "browDownRight", "jawOpen", "mouthSmileLeft",
              "mouthSmileRight", "mouthFunnel", "mouthPucker", "eyeWideLeft", "eyeWideRight")
CHECKS = {  # metric: (good if, threshold, plain-language label)
    "identity": (">=", 0.6, "Still the same person"),
    "sharpness": (">=", 0.7, "Face detail kept"),
    "seam": ("<=", 0.27, "No visible edit edges"),
    "flicker": ("<=", 1.5, "Steady over time"),
    "landmark_jitter": ("<=", 1.3, "No added shake"),
    "expression": ("<=", 0.08, "Expressions kept"),
    "eye_detail": (">=", 0.85, "Eye detail kept"),
    "eye_shape_jitter": ("<=", 1.3, "Eye shape steady"),
    "iris_size_jitter": ("<=", 1.3, "Iris size steady"),
    "blink_correlation": (">=", 0.9, "Blinks kept"),
    "blink_lag_frames": ("abs<=", 1.0, "Blinks on time"),  # within a frame: the lag is a cross-correlation peak
    "gaze_correlation": (">=", 0.9, "Gaze kept"),
    "gaze_lag_frames": ("abs<=", 1.0, "No gaze delay"),
    "av_offset_ms": ("abs<=", 20.0, "Sound in sync"),
    "intelligibility": (">=", 0.8, "Speech stays clear"),
}


def _gray(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)


def sharpness_ratio(orig: np.ndarray, edited: np.ndarray, box) -> float:
    x0, y0, x1, y1 = box
    a = cv2.Laplacian(_gray(orig[y0:y1, x0:x1]), cv2.CV_32F).var()
    b = cv2.Laplacian(_gray(edited[y0:y1, x0:x1]), cv2.CV_32F).var()
    return float(b / (a + 1e-6))


def seam_score(orig: np.ndarray, edited: np.ndarray, box) -> float | None:
    """Correction-layer gradient on the edit boundary relative to the correction inside (None: nothing edited)."""
    x0, y0, x1, y1 = box
    c = edited[y0:y1, x0:x1].astype(np.float32) - orig[y0:y1, x0:x1].astype(np.float32)
    mag = cv2.GaussianBlur(np.abs(c).max(2), (0, 0), 1)
    strong = mag[mag > 1.0]
    if strong.size < 50:
        return None
    edit = (mag > max(0.5 * np.percentile(strong, 90), 1.5)).astype(np.uint8)  # the boundary sits at half strength
    k = np.ones((3, 3), np.uint8)
    band = (cv2.dilate(edit, k, iterations=2) - cv2.erode(edit, k, iterations=2)) > 0
    if not band.any():
        return None
    g = np.hypot(cv2.Sobel(mag, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(mag, cv2.CV_32F, 0, 1, ksize=3)) / 8
    return float(np.percentile(g[band], 90) / (mag[edit > 0].mean() + 1.0))


def landmark_jitter(seq: list[np.ndarray]) -> float:
    """Mean frame-to-frame acceleration of the landmarks, in inter-ocular distances."""
    if len(seq) < 3:
        return 0.0
    a = np.stack(seq)[:, :468, :2]
    iod = np.linalg.norm(a[:, 33] - a[:, 263], axis=1).mean() + 1e-6
    return float(np.linalg.norm(a[2:] - 2 * a[1:-1] + a[:-2], axis=2).mean() / iod)


def eye_box(lm: np.ndarray, w: int, h: int) -> tuple[int, int, int, int] | None:
    """Box around both eyes and brows (where crease, lash and iris detail live)."""
    pts = lm[[33, 133, 263, 362, 105, 334, 145, 374], :2]
    iod = float(np.linalg.norm(lm[33, :2] - lm[263, :2]))
    if iod < 8:
        return None
    x0, y0 = np.maximum(pts.min(0) - 0.12 * iod, 0).astype(int)
    x1, y1 = np.minimum(pts.max(0) + 0.12 * iod, [w, h]).astype(int)
    return (int(x0), int(y0), int(x1), int(y1)) if x1 - x0 > 8 and y1 - y0 > 4 else None


def _eye_series(seq: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per frame: eye-shape ratios (width, opening per eye, ÷ eye distance), and iris diameter ÷ eye width."""
    a = np.stack(seq)
    iod = np.linalg.norm(a[:, 33, :2] - a[:, 263, :2], axis=1) + 1e-6
    shape, opening, iris = [], [], []
    for outer, inner, top, bottom, ring, c in ((33, 133, 159, 145, [469, 470, 471, 472], 468),
                                               (263, 362, 386, 374, [474, 475, 476, 477], 473)):
        width = np.linalg.norm(a[:, outer, :2] - a[:, inner, :2], axis=1)
        op = np.linalg.norm(a[:, top, :2] - a[:, bottom, :2], axis=1)
        shape.append(width / iod)
        opening.append(op / iod)
        if a.shape[1] >= 478:
            iris.append(2 * np.linalg.norm(a[:, ring, :2] - a[:, c, None, :2], axis=2).mean(1) / (width + 1e-6))
    return np.stack(shape, 1), np.stack(opening, 1), (np.stack(iris, 1) if iris else np.zeros((len(a), 0)))


def eye_metrics(lm_o: list[np.ndarray], lm_e: list[np.ndarray]) -> dict:
    """Eye stability of the edit, from re-tracked landmarks of the original and edited frames:
    eye_shape_jitter   frame-to-frame jerk of eye width (blink-free shape), edited ÷ original
    iris_size_jitter   spread of the iris-diameter ratio, edited ÷ original (an iris must not pulse)
    blink_correlation  correlation of the eyelid-opening series, edited vs original (blinks stay where they were);
                       only reported when the clip actually blinks or moves its lids"""
    if len(lm_o) < 4:
        return {}
    so, oo, io = _eye_series(lm_o)
    se, oe, ie = _eye_series(lm_e)
    jerk = lambda x: float(np.abs(np.diff(x, 2, axis=0)).mean())  # noqa: E731
    # floors (about a third of a pixel at 1080p) keep a ratio of two landmark-noise levels from reading as shake
    out = {"eye_shape_jitter": (jerk(se) + 0.002) / (jerk(so) + 0.002)}
    if io.size and ie.size:
        out["iris_size_jitter"] = (float(ie.std(0).mean()) + 0.005) / (float(io.std(0).mean()) + 0.005)
    if oo.std(0).mean() > 0.01:
        out["blink_correlation"] = float(np.mean([np.corrcoef(oo[:, k], oe[:, k])[0, 1] for k in range(oo.shape[1])]))
        out["blink_lag_frames"] = float(np.median([_lag(oo[:, k], oe[:, k]) for k in range(oo.shape[1])]))
    go, ge = _gaze(lm_o), _gaze(lm_e)
    if go is not None and ge is not None and len(go) >= 8:
        # Gaze is compared after a 5-frame moving average, and only on axes where the eyes clearly move more than the
        # re-tracker's frame-to-frame noise: otherwise the correlation measures landmark noise, not gaze.
        so_, se_ = _smooth(go), _smooth(ge)
        noise = np.abs(np.diff(go, axis=0)).mean(0) / np.sqrt(2)
        moving = np.nonzero((so_.std(0) > 0.03) & (so_.std(0) > 2 * noise))[0]
        if len(moving):
            out["gaze_correlation"] = float(np.mean([np.corrcoef(so_[:, k], se_[:, k])[0, 1] for k in moving]))
            out["gaze_lag_frames"] = float(np.median([_lag(so_[:, k], se_[:, k]) for k in moving]))
    return out


def _smooth(x: np.ndarray, k: int = 5) -> np.ndarray:
    pad = np.pad(x, ((k // 2, k // 2), (0, 0)), mode="edge")
    return np.stack([np.convolve(pad[:, j], np.ones(k) / k, mode="valid") for j in range(x.shape[1])], 1)


def _gaze(seq: list[np.ndarray]) -> np.ndarray | None:
    """Iris centre within each eye opening (horizontal along the corners, vertical across), per frame: (n, 4)."""
    a = np.stack(seq)
    if a.shape[1] < 478:
        return None
    cols = []
    for outer, inner, c in ((33, 133, 468), (263, 362, 473)):
        axis = a[:, inner, :2] - a[:, outer, :2]
        width = np.linalg.norm(axis, axis=1, keepdims=True) + 1e-6
        u = axis / width
        rel = a[:, c, :2] - (a[:, outer, :2] + a[:, inner, :2]) / 2
        cols += [(rel * u).sum(1) / width[:, 0], (rel[:, 0] * -u[:, 1] + rel[:, 1] * u[:, 0]) / width[:, 0]]
    return np.stack(cols, 1)


def _lag(x: np.ndarray, y: np.ndarray, max_lag: int = 5) -> int:
    """Frames by which ``y`` trails ``x`` (positive = edited later), from the cross-correlation peak."""
    x, y = x - x.mean(), y - y.mean()
    best, lag = -np.inf, 0
    for k in range(-max_lag, max_lag + 1):
        a, b = (x[: len(x) - k], y[k:]) if k >= 0 else (x[-k:], y[: len(y) + k])
        if len(a) < 4:
            continue
        c = float((a * b).sum() / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))
        if c > best + 1e-6:
            best, lag = c, k
    return lag


def _nearest(observations, lm_ref: np.ndarray, w: int, h: int):
    best, dist = None, np.inf
    c = lm_ref[:468, :2].mean(0)
    for o in observations:
        lm = o.px(w, h)
        d = np.linalg.norm(lm[:468, :2].mean(0) - c)
        if d < dist:
            best, dist = (lm, o), d
    return best if dist < 0.5 * np.ptp(lm_ref[:468, 0]) else None


def _decode_audio(path: Path, out: Path, fs: int = 16000) -> np.ndarray | None:
    import soundfile as sf

    cmd = [get_settings().ffmpeg_bin, "-nostdin", "-v", "error", "-y", "-i", str(path), "-vn", "-ac", "1", "-ar", str(fs), str(out)]
    if subprocess.run(cmd, capture_output=True).returncode != 0 or not out.exists():
        return None
    x, _ = sf.read(out, dtype="float32")
    return x if len(x) > fs // 2 else None


def audio_metrics(orig: np.ndarray, edited: np.ndarray, fs: int = 16000) -> dict:
    import pyworld as pw

    n = min(len(orig), len(edited))
    a, b = orig[:n].astype(np.float64), edited[:n].astype(np.float64)
    hop = fs // 100
    env = lambda x: np.sqrt(np.convolve(x * x, np.ones(hop) / hop, "same")[::hop])  # noqa: E731
    ea, eb = env(a), env(b)
    lags = range(-20, 21)  # ±200 ms in 10 ms steps
    corr = [np.corrcoef(ea[max(0, -l):len(ea) - max(0, l)], eb[max(0, l):len(eb) - max(0, -l)])[0, 1] for l in lags]
    out = {"av_offset_ms": float(10 * list(lags)[int(np.nanargmax(corr))])}
    # band envelopes (STOI-like proxy): correlation of 1/3-octave-ish band energies over 384 ms segments
    spec_a = np.abs(cv2.dft(a.astype(np.float32)[: n // 256 * 256].reshape(-1, 256), flags=cv2.DFT_ROWS | cv2.DFT_COMPLEX_OUTPUT))
    spec_b = np.abs(cv2.dft(b.astype(np.float32)[: n // 256 * 256].reshape(-1, 256), flags=cv2.DFT_ROWS | cv2.DFT_COMPLEX_OUTPUT))
    ma, mb = np.hypot(spec_a[..., 0], spec_a[..., 1])[:, 2:100], np.hypot(spec_b[..., 0], spec_b[..., 1])[:, 2:100]
    edges = np.unique(np.geomspace(1, 98, 16).astype(int))
    ba = np.stack([ma[:, i:j].sum(1) for i, j in zip(edges[:-1], edges[1:])], 1)
    bb = np.stack([mb[:, i:j].sum(1) for i, j in zip(edges[:-1], edges[1:])], 1)
    seg = 24
    cs = [np.corrcoef(ba[s:s + seg, k], bb[s:s + seg, k])[0, 1] for s in range(0, len(ba) - seg, seg) for k in range(ba.shape[1])
          if ba[s:s + seg, k].std() > 1e-6 and bb[s:s + seg, k].std() > 1e-6]
    out["intelligibility"] = float(np.nanmean(cs)) if cs else None
    f0a, _ = pw.dio(a, fs, frame_period=10.0)
    f0b, _ = pw.dio(b, fs, frame_period=10.0)
    m = min(len(f0a), len(f0b))
    voiced = (f0a[:m] > 0) & (f0b[:m] > 0)
    if voiced.sum() > 20:
        out["pitch_change_st"] = float(np.median(12 * np.log2(f0b[:m][voiced] / f0a[:m][voiced])))
        out["prosody_corr"] = float(np.corrcoef(np.log(f0a[:m][voiced]), np.log(f0b[:m][voiced]))[0, 1])
    return out


def checks(metrics: dict) -> dict:
    out = {}
    for k, (op, thr, label) in CHECKS.items():
        v = metrics.get(k)
        if v is None:
            continue
        ok = v >= thr if op == ">=" else v <= thr if op == "<=" else abs(v) <= thr
        out[k] = {"ok": bool(ok), "label": label, "threshold": thr, "op": op}
    return out


@job_handler("evaluate", queue="vision")
def evaluate_render(ctx: JobContext) -> dict:
    from aevex.ml.face.identity import SFaceEmbedder, cosine
    from aevex.ml.face.landmarker import MediaPipeFaceLandmarker, blendshape_index
    from aevex.ml.temporal.metrics import correction_flicker
    from aevex.models import EvaluationReport, Job, MediaAsset, Project
    from aevex.pipeline.analysis_store import load_analysis
    from aevex.schemas.edit import EditDocument
    from aevex.services.media_ingestion.probe import MediaInfo
    from aevex.services.frame_store import get_frame

    pid = ctx.project_id
    with session_scope() as db:
        project = db.get(Project, pid)
        render = db.get(Job, ctx.params["render_job_id"])
        if render is None or render.status != "succeeded":
            raise ValueError("pick a finished render to evaluate")
        doc = EditDocument.model_validate(render.params.get("document") or {})
        res = render.result or {}
        out_asset = db.get(MediaAsset, res.get("preview_asset_id") or res.get("asset_id"))
        src_asset = db.get(MediaAsset, project.proxy_asset_id)
        out_key, out_info = out_asset.storage_key, MediaInfo.from_dict(out_asset.media_info)
        src_key, src_info = src_asset.storage_key, MediaInfo.from_dict(src_asset.media_info)
        full_out = db.get(MediaAsset, res.get("asset_id"))
        full_key = full_out.storage_key if full_out else out_key
        akey = project.analysis_key
    a = load_analysis(akey)
    tracks = doc.targets.track_ids
    frames = [f for f in range(a.frame_count) if any(a.observation(f, t) is not None for t in tracks)]
    if not frames:
        raise ValueError("none of the edited people are on screen")
    sample = sorted(set(frames[i] for i in np.linspace(0, len(frames) - 1, min(24, len(frames))).astype(int)))
    start = frames[len(frames) // 3]
    window = [f for f in range(start, min(start + 30, a.frame_count)) if f in set(frames)]
    emb = SFaceEmbedder()
    per: dict[str, list[float]] = {"identity": [], "sharpness": [], "eye_detail": [], "seam": [], "expression": []}
    lm_o, lm_e, win_o, win_e, rois = [], [], [], [], []
    ctx.stage("Measuring frames", 0.0, 0.8)
    with MediaPipeFaceLandmarker(video=False) as marker:
        todo = sorted(set(sample) | set(window))
        for k, f in enumerate(todo):
            t = float(a.frame_times[f])
            orig = get_frame(src_key, src_info, t, max_side=1280, depth=8)
            edit = get_frame(out_key, out_info, t, max_side=1280, depth=8)
            if edit.shape != orig.shape:
                edit = cv2.resize(edit, (orig.shape[1], orig.shape[0]), interpolation=cv2.INTER_AREA)
            h, w = orig.shape[:2]
            for tr in tracks:
                i = a.observation(f, tr)
                if i is None:
                    continue
                lm = a.landmarks_px(i, w, h)
                x0, y0 = np.maximum(lm[:468, :2].min(0).astype(int) - 4, 0)
                x1, y1 = np.minimum(lm[:468, :2].max(0).astype(int) + 4, [w, h])
                box = (int(x0), int(y0), int(x1), int(y1))
                if f in sample:
                    try:
                        per["identity"].append(cosine(emb.embed(orig, lm), emb.embed(edit, lm)))
                    except ValueError:
                        pass
                    per["sharpness"].append(sharpness_ratio(orig, edit, box))
                    eb = eye_box(lm, w, h)
                    if eb is not None:  # lid creases, lashes and iris texture, measured on their own
                        per["eye_detail"].append(sharpness_ratio(orig, edit, eb))
                    s = seam_score(orig, edit, box)
                    if s is not None:
                        per["seam"].append(s)
                    hit = _nearest(marker.detect(edit), lm, w, h)
                    if hit is not None and hit[1].blendshapes is not None and len(hit[1].blendshapes) == 52:
                        idx = [blendshape_index(n) for n in EXPRESSIVE]
                        per["expression"].append(float(np.abs(np.asarray(hit[1].blendshapes)[idx] - a.obs_blend[i][idx]).mean()))
                if f in window and tr == tracks[0]:
                    ho, he = _nearest(marker.detect(orig), lm, w, h), _nearest(marker.detect(edit), lm, w, h)
                    if ho is not None and he is not None:
                        lm_o.append(ho[0])
                        lm_e.append(he[0])
                    win_o.append(orig)
                    win_e.append(edit)
                    rois.append(box)
            ctx.progress((k + 1) / len(todo))
    metrics: dict = {k: float(np.median(v)) for k, v in per.items() if v}
    if len(win_o) > 2:
        metrics["flicker"] = correction_flicker(win_o, win_e, rois)
    if len(lm_o) > 3:
        metrics["landmark_jitter"] = landmark_jitter(lm_e) / (landmark_jitter(lm_o) + 1e-6)
        metrics.update(eye_metrics(lm_o, lm_e))
    metrics["frames_measured"] = len(sample)
    reports = [("visual", metrics)]
    if "voice" in doc.modules and doc.modules["voice"].enabled:
        ctx.stage("Measuring audio", 0.8, 1.0)
        work = Path(tempfile.mkdtemp(dir=get_settings().scratch_dir, prefix="eval-"))
        try:
            with get_storage().local_copy(src_key) as s, get_storage().local_copy(full_key) as o:
                x, y = _decode_audio(Path(s), work / "a.wav"), _decode_audio(Path(o), work / "b.wav")
            if x is not None and y is not None:
                reports.append(("audio", audio_metrics(x, y)))
        finally:
            shutil.rmtree(work, ignore_errors=True)
    ids = []
    with session_scope() as db:
        for kind, m in reports:
            r = EvaluationReport(project_id=pid, kind=kind, metrics={**m, "render_job_id": ctx.params["render_job_id"], "checks": checks(m)},
                                 notes="objective measurements; not a judgement of realism")
            db.add(r)
            db.flush()
            ids.append(r.id)
    return {"reports": ids}


features.register("evaluation.render", "available", "flicker, landmark stability, identity, sharpness, seams, expression; "
                  "A/V offset, pitch/prosody and an intelligibility proxy; human 1–5 ratings")
