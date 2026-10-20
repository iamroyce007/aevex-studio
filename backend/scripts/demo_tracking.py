"""Demo: face analysis overlay rendered through the AEVEX media engine.

Usage: python scripts/demo_tracking.py INPUT OUTPUT.mp4
Draws the tracked 478-point mesh, track IDs, head-pose axes (solvePnP on the canonical mesh) and
blendshape meters (blink, jaw) on every frame, then exports with the original audio.
"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

from aevex.ml.face.landmarker import _DEFAULT_NAMES
from aevex.ml.face.mesh import canonical_mesh
from aevex.ml.face.pose import Camera, HeadPose, project
from aevex.pipeline.analyze import run_analysis
from aevex.services.media_ingestion.probe import probe
from aevex.services.transcoding.export import encode_frames, plan_export
from aevex.services.transcoding.frames import Frame, FrameDecoder
from aevex.services.transcoding.presets import ExportOptions

COLORS = [(80, 220, 255), (255, 170, 60), (120, 255, 120), (255, 90, 200)]
BLINK_L, BLINK_R, JAW = (_DEFAULT_NAMES.index(n) for n in ("eyeBlinkLeft", "eyeBlinkRight", "jawOpen"))


def draw(img: np.ndarray, a, frame: int, cam: Camera, sx: float, sy: float) -> np.ndarray:
    out = img.copy()
    tris = canonical_mesh().triangles
    edges = {tuple(sorted(e)) for t in tris for e in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0]))}
    h, w = out.shape[:2]
    for i in a.observations_at(frame):
        tid = int(a.obs_track[i])
        col = COLORS[tid % len(COLORS)]
        lm = a.landmarks_px(i, w, h)
        overlay = out.copy()
        for e0, e1 in edges:
            p0, p1 = lm[e0, :2], lm[e1, :2]
            cv2.line(overlay, (int(p0[0]), int(p0[1])), (int(p1[0]), int(p1[1])), col, 1, cv2.LINE_AA)
        out = cv2.addWeighted(overlay, 0.45, out, 0.55, 0)
        for c in (468, 473):
            r = np.linalg.norm(lm[c + 1, :2] - lm[c + 3, :2]) / 2
            cv2.circle(out, (int(lm[c, 0]), int(lm[c, 1])), max(int(r), 2), (255, 255, 255), 1, cv2.LINE_AA)
        pose = HeadPose(a.obs_rvec[i], a.obs_tvec[i], 0)
        origin = canonical_mesh().vertices[6:7]
        axes = origin + np.array([[0, 0, 0], [5, 0, 0], [0, 5, 0], [0, 0, 5]], np.float32)
        uv, _ = project(axes, pose, cam)
        uv = uv * [sx, sy]
        o = tuple(int(v) for v in uv[0])
        for k, c in zip(range(1, 4), [(0, 0, 255), (0, 255, 0), (255, 80, 0)]):
            cv2.arrowedLine(out, o, tuple(int(v) for v in uv[k]), c, 2, cv2.LINE_AA, tipLength=0.15)
        yaw, pitch, roll = pose.euler_deg()
        x0, y0 = int(lm[:468, 0].min()), int(lm[:468, 1].min())
        label = f"face {tid}  yaw {yaw:+.0f}  pitch {pitch:+.0f}  roll {roll:+.0f}"
        cv2.putText(out, label, (x0, max(y0 - 12, 20)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(out, label, (x0, max(y0 - 12, 20)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 1, cv2.LINE_AA)
        bs = a.obs_blend[i]
        for j, (name, v) in enumerate([("blink L", bs[BLINK_L]), ("blink R", bs[BLINK_R]), ("jaw open", bs[JAW])]):
            y = 30 + 22 * j + 70 * tid
            cv2.rectangle(out, (20, y - 12), (20 + 140, y + 4), (40, 40, 40), -1)
            cv2.rectangle(out, (20, y - 12), (20 + int(140 * float(v)), y + 4), col, -1)
            cv2.putText(out, f"face {tid} {name}", (170, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(out, f"AEVEX analysis  frame {frame}", (20, h - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def main(src: Path, dst: Path) -> None:
    from aevex.pipeline.analysis_store import Analysis
    import io

    info = probe(src)
    builder, summary, _, extra = run_analysis(src, info)
    with np.load(io.BytesIO(builder.to_bytes(extra))) as z:
        a = Analysis({k: z[k] for k in z.files})
    print({k: summary[k] for k in ("frame_count", "scene_cuts", "faces_detected_not_landmarkable")}, summary["tracks"])
    dec = FrameDecoder(src, info, depth=8)
    cam = Camera.approximate(a.width, a.height)
    sx, sy = dec.width / a.width, dec.height / a.height

    def frames():
        for fr in dec:
            yield Frame(fr.index, fr.pts, fr.time, draw(fr.image, a, fr.index, cam, sx, sy), fr.time_base)

    plan = plan_export(ExportOptions(preset="mp4_h264", quality="standard", ai_disclosure=False), info, src)
    n = encode_frames(plan, frames(), dst, info=info, width=dec.width, height=dec.height)
    print(f"wrote {n} frames -> {dst}")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
