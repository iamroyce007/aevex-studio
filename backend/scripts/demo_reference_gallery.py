"""Demo: reference frame gallery (quality ranking, pose, identity consistency, auto-selection).

Usage: python scripts/demo_reference_gallery.py OUT.jpg VIDEO [OTHER_PERSON_IMAGE]
Stock footage stands in for authorized historical references (infrastructure demo only).
"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

from aevex.ml.identity_preservation.consistency import check_consistency
from aevex.ml.reference_analysis.analyzer import ReferenceAnalyzer
from aevex.ml.reference_selection.ranking import Candidate, select_frames
from aevex.services.media_ingestion.probe import probe


def main(out: Path, video: Path, other: Path | None) -> None:
    an = ReferenceAnalyzer(sample_fps=4, window_s=0.5)
    faces = an.analyze_video(video, probe(video))
    if other is not None:
        faces += ReferenceAnalyzer().analyze_still(other)
    emb = np.stack([f.embedding for f in faces])
    cons = check_consistency(emb)
    cands = [Candidate(str(i), f.score, f.pose["yaw"], f.pose["pitch"], float(cons.scores[i]), None) for i, f in enumerate(faces)]
    chosen = select_frames(cands, k=8)
    order = sorted(range(len(faces)), key=lambda i: -faces[i].score)[:24]
    tiles = []
    for i in order:
        f = faces[i]
        t = cv2.resize(f.crop, (200, 200))
        flagged = cons.flagged[i]
        color = (60, 60, 255) if flagged else ((80, 220, 120) if str(i) in chosen else (180, 180, 180))
        cv2.rectangle(t, (0, 0), (199, 199), color, 4)
        lines = [f"Q {f.score:.2f}  yaw {f.pose['yaw']:+.0f}", f"sharp {f.quality.sharpness:.0f} blur {f.quality.motion_blur:.2f}",
                 f"identity {cons.scores[i]:.2f}" + ("  OTHER?" if flagged else ("  SELECTED" if str(i) in chosen else ""))]
        for k, line in enumerate(lines):
            y = 150 + 16 * k
            cv2.putText(t, line, (6, y), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(t, line, (6, y), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 255), 1, cv2.LINE_AA)
        tiles.append(t)
    while len(tiles) % 6:
        tiles.append(np.zeros((200, 200, 3), np.uint8))
    rows = [np.hstack(tiles[i:i + 6]) for i in range(0, len(tiles), 6)]
    sheet = np.vstack(rows)
    header = np.full((40, sheet.shape[1], 3), 24, np.uint8)
    cv2.putText(header, f"AEVEX reference gallery: {len(faces)} faces ranked | green = auto-selected | red = identity outlier",
                (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.imwrite(str(out), np.vstack([header, sheet]), [cv2.IMWRITE_JPEG_QUALITY, 90])
    print(f"{len(faces)} faces, {int(cons.flagged.sum())} flagged, {len(chosen)} selected -> {out}")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]) if len(sys.argv) > 3 else None)
