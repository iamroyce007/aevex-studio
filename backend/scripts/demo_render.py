"""Demo: analyse a clip, render an EditDocument through the full pipeline, write a side-by-side video.

Usage: python scripts/demo_render.py INPUT OUT_SIDE_BY_SIDE.mp4 DOCUMENT_JSON [LABEL]
"""

from __future__ import annotations

import io
import json
import sys
import time
from pathlib import Path

import numpy as np

from aevex.pipeline.analysis_store import Analysis
from aevex.pipeline.analyze import run_analysis
from aevex.pipeline.render import render_video
from aevex.schemas.edit import EditDocument
from aevex.services.media_ingestion.probe import probe
from aevex.services.transcoding.presets import ExportOptions


def main(src: Path, out: Path, doc_json: str, label: str = "AEVEX") -> None:
    info = probe(src)
    t = time.time()
    b, summary, _, extra = run_analysis(src, info)
    with np.load(io.BytesIO(b.to_bytes(extra))) as z:
        a = Analysis({k: z[k] for k in z.files})
    main_track = max(summary["tracks"], key=lambda tr: tr["num_frames"])["track_index"]
    doc = EditDocument.model_validate({**json.loads(doc_json), "targets": {"track_ids": [main_track]}})
    print(f"analysis {time.time() - t:.1f}s, track {main_track}")
    edited = out.with_name(out.stem + "_edited.mp4")
    t = time.time()
    stats = render_video(src, info, a, doc, ExportOptions(quality="high", ai_disclosure=True), edited)
    print(f"render {time.time() - t:.1f}s", stats)
    side_by_side(src, edited, out, label, face_crop(a, main_track, info.video.display_width, info.video.display_height))
    print("wrote", out)


def side_by_side(left: Path, right: Path, out: Path, label: str, crop: tuple[int, int, int, int] | None = None,
                 height: int = 720) -> None:
    import cv2

    from aevex.services.transcoding.export import encode_frames, plan_export
    from aevex.services.transcoding.frames import Frame, FrameDecoder

    li, ri = probe(left), probe(right)
    dl, dr = FrameDecoder(left, li, depth=8), FrameDecoder(right, ri, depth=8)

    def tag(img, text):
        img = img.copy()
        cv2.rectangle(img, (14, 14), (24 + 14 * len(text), 52), (0, 0, 0), -1)
        cv2.putText(img, text, (22, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
        return img

    x0, y0, x1, y1 = crop or (0, 0, dl.width, dl.height)
    s = height / (y1 - y0)
    w = int(round((x1 - x0) * s / 2)) * 2

    def prep(img, text):
        return tag(cv2.resize(img[y0:y1, x0:x1], (w, height), interpolation=cv2.INTER_CUBIC), text)

    def frames():
        for a, b in zip(dl, dr):
            yield Frame(a.index, a.pts, a.time, np.hstack([prep(a.image, "ORIGINAL"), prep(b.image, label)]), a.time_base)

    plan = plan_export(ExportOptions(quality="high", ai_disclosure=True), li, right)
    encode_frames(plan, frames(), out, info=li, width=w * 2, height=height)


def face_crop(a: Analysis, track: int, w: int, h: int, margin: float = 1.25) -> tuple[int, int, int, int]:
    xs, ys = [], []
    for i in np.nonzero(a.obs_track == track)[0]:
        lm = a.landmarks_px(int(i), w, h)
        xs += [lm[:468, 0].min(), lm[:468, 0].max()]
        ys += [lm[:468, 1].min(), lm[:468, 1].max()]
    cx, cy = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2
    side = max(max(xs) - min(xs), max(ys) - min(ys)) * margin
    x0, y0 = int(max(cx - side / 2, 0)), int(max(cy - side / 2, 0))
    return x0, y0, int(min(x0 + side, w)), int(min(y0 + side, h))


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], sys.argv[4] if len(sys.argv) > 4 else "AEVEX")
