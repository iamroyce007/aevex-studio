"""Still images and image sequences."""

from __future__ import annotations

import re
import subprocess
import zipfile
from pathlib import Path

import cv2
import numpy as np

from aevex.core.config import get_settings
from aevex.services.media_ingestion.formats import IMAGE_EXTENSIONS

MAX_SEQUENCE_FILES = 200_000
MAX_SEQUENCE_BYTES = 200 * 1024**3


class SequenceError(Exception):
    pass


def _natural_key(name: str):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", name)]


def load_still(path: str | Path) -> np.ndarray:
    """Decode a still to BGR (uint8 or uint16). EXIF orientation is applied (OpenCV does this by default)."""
    img = cv2.imread(str(path), cv2.IMREAD_COLOR | cv2.IMREAD_ANYDEPTH)
    if img is not None:
        return img
    # Fallback through FFmpeg for formats OpenCV lacks (EXR, DPX, exotic TIFF).
    s = get_settings()
    probe = subprocess.run(
        [s.ffprobe_bin, "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height", "-of", "csv=p=0", str(path)],
        capture_output=True, text=True,
    )
    try:
        w, h = (int(x) for x in probe.stdout.strip().split(",")[:2])
    except ValueError as exc:
        raise SequenceError(f"cannot decode image {path}") from exc
    raw = subprocess.run(
        [s.ffmpeg_bin, "-v", "error", "-i", str(path), "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "bgr48le", "-"],
        capture_output=True,
    ).stdout
    if len(raw) != w * h * 6:
        raise SequenceError(f"cannot decode image {path}")
    return np.frombuffer(raw, dtype="<u2").reshape(h, w, 3).copy()


def extract_sequence_zip(zip_path: Path, dest: Path) -> list[Path]:
    """Safely extract image files from a ZIP (no path traversal, size/count limits), naturally sorted."""
    dest.mkdir(parents=True, exist_ok=True)
    files: list[Path] = []
    total = 0
    with zipfile.ZipFile(zip_path) as zf:
        members = [m for m in zf.infolist() if not m.is_dir()]
        if len(members) > MAX_SEQUENCE_FILES:
            raise SequenceError("too many files in sequence archive")
        for m in sorted(members, key=lambda m: _natural_key(m.filename)):
            name = Path(m.filename).name
            if name.startswith(".") or "__MACOSX" in m.filename:
                continue
            if Path(name).suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            total += m.file_size
            if total > MAX_SEQUENCE_BYTES:
                raise SequenceError("sequence archive exceeds the size limit")
            target = dest / f"{len(files):08d}{Path(name).suffix.lower()}"
            with zf.open(m) as src, open(target, "wb") as out:
                while chunk := src.read(1 << 20):
                    out.write(chunk)
            files.append(target)
    if not files:
        raise SequenceError("archive contains no supported images")
    exts = {f.suffix for f in files}
    if len(exts) > 1:
        raise SequenceError(f"mixed image types in sequence: {sorted(exts)}")
    return files


def sequence_to_mezzanine(frames_dir: Path, ext: str, fps: float, out_path: Path) -> Path:
    """Encode an extracted, renumbered sequence to lossless FFV1/MKV (keeps up to 16-bit depth)."""
    s = get_settings()
    first = load_still(next(frames_dir.glob(f"*{ext}")))
    pix_fmt = "gbrp16le" if first.dtype == np.uint16 else "gbrp"
    cmd = [
        s.ffmpeg_bin, "-nostdin", "-v", "error", "-y",
        "-framerate", f"{fps:.6f}", "-start_number", "0", "-i", str(frames_dir / f"%08d{ext}"),
        "-c:v", "ffv1", "-level", "3", "-g", "1", "-slicecrc", "1", "-pix_fmt", pix_fmt, str(out_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise SequenceError(f"sequence encode failed: {proc.stderr.strip()[-400:]}")
    return out_path
