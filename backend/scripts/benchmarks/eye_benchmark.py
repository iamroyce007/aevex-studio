"""Eye reconstruction benchmark on real footage (spec 19, Phase 10).

Usage: python scripts/benchmarks/eye_benchmark.py OUT.json CLIP [CLIP ...] [--frames N]

Use only footage you are authorised to process. For each clip it measures, per head-yaw range:
  frames with a tracked face, landmark presence, and the eye module's visibility weight for each eye;
and, with a fixed Eye Reconstruction edit (spacing +60, prominence +60, upper-lid fullness +40) rendered through
the real FrameEditor and re-tracked:
  eye-shape jitter, iris-size jitter, blink correlation and lag, gaze correlation and lag, landmark jitter
  (edited ÷ original, as in the render quality check), eye-region sharpness ratio,
  render speed (frames per second) and peak memory.
Numbers are printed and written as measured; nothing is extrapolated. Single-person stock clips are not a
substitute for authorised multi-angle footage of a real subject.
"""

from __future__ import annotations

import io
import json
import resource
import sys
import time
from pathlib import Path

import numpy as np

from aevex.ml.eye_reconstruction.node import visibility
from aevex.ml.face.landmarker import MediaPipeFaceLandmarker
from aevex.ml.face.pose import Camera, estimate_pose
from aevex.ml.face.tracker import FaceTracker
from aevex.ml.face_geometry.node import _canonical
from aevex.pipeline.analysis_store import Analysis, AnalysisBuilder
from aevex.pipeline.evaluation import _nearest, eye_box, eye_metrics, landmark_jitter, sharpness_ratio
from aevex.pipeline.graph import load_modules
from aevex.pipeline.render import FrameEditor
from aevex.schemas.edit import EditDocument
from aevex.services.media_ingestion.probe import probe
from aevex.services.transcoding.frames import FrameDecoder

YAW_BINS = [(0, 15), (15, 30), (30, 45), (45, 60), (60, 90)]
EDIT = {"eye_spacing": 60, "eye_prominence": 60, "upper_lid_fullness": 40, "naturalness": 40}


def _rotation(lm: np.ndarray) -> np.ndarray:
    import aevex.ml.face.mesh as M

    src = _canonical()[M.RIGID]
    dst = lm[M.RIGID, :3].astype(np.float64)
    a, b = src - src.mean(0), dst - dst.mean(0)
    u, _, vt = np.linalg.svd(b.T @ a)
    return u @ np.diag([1, 1, np.sign(np.linalg.det(u @ vt))]) @ vt


def bench(path: Path, max_frames: int) -> dict:
    info = probe(path)
    dec = FrameDecoder(path, info, depth=8)
    tr, b, frames = FaceTracker(), AnalysisBuilder(dec.width, dec.height), []
    cam = Camera.approximate(dec.width, dec.height)
    per_bin = {f"{lo}-{hi}": {"frames": 0, "presence": [], "vis_R": [], "vis_L": []} for lo, hi in YAW_BINS}
    total = 0
    for fr in dec:
        total += 1
        b.add_frame(fr.time, fr.pts, 0.0)
        obs = tr.process(fr.index, fr.image)
        for o in obs:
            b.add_obs(fr.index, o.track_id, o.landmarks, o.presence, o.blendshapes, np.zeros(3), np.zeros(3), 0.0, 1.0)
        if obs:
            o = obs[0]
            try:
                yaw = abs(estimate_pose(o.landmarks, cam).euler_deg()[0])
            except Exception:  # noqa: BLE001 - a failed pose just leaves the frame out of the yaw table
                yaw = None
            if yaw is not None:
                key = next(f"{lo}-{hi}" for lo, hi in YAW_BINS if yaw < hi or hi == 90)
                r = _rotation(o.landmarks)
                d = per_bin[key]
                d["frames"] += 1
                d["presence"].append(float(o.presence))
                d["vis_R"].append(visibility(r, "R"))
                d["vis_L"].append(visibility(r, "L"))
        frames.append((fr.time, fr.image))
        if len(frames) >= max_frames:
            break
    with np.load(io.BytesIO(b.to_bytes())) as z:
        a = Analysis({k: z[k] for k in z.files})
    tracked = int(len(set(np.asarray(a.obs_frame).tolist())))
    out = {"clip": path.name, "width": dec.width, "height": dec.height, "frames": len(frames), "frames_with_face": tracked,
           "yaw_bins": {k: {"frames": v["frames"], "presence": round(float(np.mean(v["presence"])), 3) if v["presence"] else None,
                            "visibility_right": round(float(np.mean(v["vis_R"])), 3) if v["vis_R"] else None,
                            "visibility_left": round(float(np.mean(v["vis_L"])), 3) if v["vis_L"] else None}
                        for k, v in per_bin.items()}}
    if not a.track_ids():
        return out
    track = a.track_ids()[0]
    doc = EditDocument.model_validate({"modules": {"eye_reconstruction": {"params": EDIT}},
                                       "people": [{"id": "p", "name": "P", "tracks": [track], "edit": True}]})
    ed = FrameEditor(a, doc, dec.width, dec.height)
    lm_o, lm_e, sharp = [], [], []
    t0 = time.perf_counter()
    edited = []
    for t, img in frames:
        e, _ = ed.edit(img, t)
        edited.append(e)
    fps = len(frames) / max(time.perf_counter() - t0, 1e-6)
    with MediaPipeFaceLandmarker(video=False) as marker:
        for (t, img), e in zip(frames, edited):
            ho, he = marker.detect(img), marker.detect(e)
            if not ho or not he:
                continue
            ref = ho[0].px(dec.width, dec.height)
            mo, me = _nearest(ho, ref, dec.width, dec.height), _nearest(he, ref, dec.width, dec.height)
            if mo is None or me is None:
                continue
            lm_o.append(mo[0])
            lm_e.append(me[0])
            box = eye_box(mo[0], dec.width, dec.height)
            if box is not None:
                sharp.append(sharpness_ratio(img, e, box))
    m = eye_metrics(lm_o, lm_e)
    if len(lm_o) > 3:
        m["landmark_jitter"] = landmark_jitter(lm_e) / (landmark_jitter(lm_o) + 1e-6)
    if sharp:
        m["eye_detail"] = float(np.median(sharp))
    out["edit"] = EDIT
    out["metrics"] = {k: round(float(v), 3) for k, v in m.items()}
    out["render_fps"] = round(fps, 2)
    out["peak_rss_mb"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024 if sys.platform == "darwin" else 1024), 1)
    return out


def main() -> None:
    args = sys.argv[1:]
    max_frames = 150
    if "--frames" in args:
        i = args.index("--frames")
        max_frames = int(args[i + 1])
        del args[i:i + 2]
    if len(args) < 2:
        raise SystemExit(__doc__)
    load_modules()
    results = [bench(Path(p), max_frames) for p in args[1:]]
    Path(args[0]).write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
