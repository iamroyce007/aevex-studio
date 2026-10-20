"""ffprobe wrapper producing a normalized ``MediaInfo`` description of any input."""

from __future__ import annotations

import json
import subprocess
from dataclasses import asdict, dataclass, field
from fractions import Fraction
from pathlib import Path

import numpy as np

from aevex.core.config import get_settings

HDR_TRANSFERS = {"smpte2084", "arib-std-b67"}
IMAGE_CODECS = {"png", "mjpeg", "jpegls", "webp", "tiff", "bmp", "jpeg2000", "jpegxl", "exr", "dpx", "targa"}
STILL_FORMATS_SUFFIX = "_pipe"


class ProbeError(Exception):
    pass


@dataclass
class VideoStreamInfo:
    index: int
    codec: str
    profile: str | None
    pix_fmt: str | None
    bit_depth: int
    width: int  # coded width (before rotation)
    height: int
    display_width: int  # after rotation, the size of decoded (autorotated) frames
    display_height: int
    sar: str | None
    rotation: int  # degrees, normalized to {0, 90, 180, 270} (clockwise display rotation)
    r_frame_rate: str
    avg_frame_rate: str
    fps: float  # nominal fps used for UI and CFR exports
    time_base: str
    start_time: float
    duration: float | None
    nb_frames: int | None
    field_order: str | None
    interlaced: bool
    color_range: str | None
    color_space: str | None
    color_transfer: str | None
    color_primaries: str | None
    hdr: bool
    hdr_format: str | None  # pq|hlg|None
    mastering_display: dict | None = None
    content_light: dict | None = None
    vfr: bool = False
    frame_interval_stats: dict | None = None
    has_alpha: bool = False


@dataclass
class AudioStreamInfo:
    index: int
    codec: str
    sample_rate: int
    channels: int
    channel_layout: str | None
    bit_rate: int | None
    start_time: float
    duration: float | None
    language: str | None
    sample_fmt: str | None


@dataclass
class MediaInfo:
    path: str
    format_name: str
    format_long_name: str
    container: str  # normalized container id (mp4, mov, mkv, webm, avi, mpeg, mpegts, asf, flv, mxf, gif, image, audio formats)
    kind: str  # video|image|audio
    duration: float | None
    start_time: float
    size_bytes: int
    bit_rate: int | None
    video: VideoStreamInfo | None
    audio: list[AudioStreamInfo] = field(default_factory=list)
    tags: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)

    @staticmethod
    def from_dict(d: dict) -> "MediaInfo":
        v = d.get("video")
        return MediaInfo(
            **{k: d[k] for k in d if k not in ("video", "audio")},
            video=VideoStreamInfo(**v) if v else None,
            audio=[AudioStreamInfo(**a) for a in d.get("audio", [])],
        )


def _ffprobe(args: list[str]) -> dict:
    cmd = [get_settings().ffprobe_bin, "-v", "error", "-print_format", "json", *args]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    except subprocess.TimeoutExpired as exc:
        raise ProbeError("ffprobe timed out") from exc
    if proc.returncode != 0:
        raise ProbeError(proc.stderr.strip() or "ffprobe failed")
    try:
        return json.loads(proc.stdout or "{}")
    except json.JSONDecodeError as exc:
        raise ProbeError("ffprobe produced invalid JSON") from exc


def _f(x, default=None):
    try:
        if x in (None, "N/A", ""):
            return default
        return float(x)
    except (TypeError, ValueError):
        return default


def _rate(r: str | None) -> float:
    try:
        fr = Fraction(r or "0/1")
        return float(fr) if fr.denominator else 0.0
    except (ValueError, ZeroDivisionError):
        return 0.0


def _bit_depth(stream: dict) -> int:
    raw = stream.get("bits_per_raw_sample")
    if raw and str(raw).isdigit():
        return int(raw)
    pf = stream.get("pix_fmt") or ""
    for depth in (16, 14, 12, 10, 9):
        if f"p{depth}" in pf or f"{depth}le" in pf or f"{depth}be" in pf:
            return depth
    if pf.startswith(("rgb48", "bgr48", "rgba64", "bgra64", "gray16")):
        return 16
    return 8


def _rotation(stream: dict) -> int:
    """Clockwise display rotation in degrees. Displaymatrix side data reports counter-clockwise
    degrees, the legacy ``rotate`` tag reports clockwise degrees."""
    for sd in stream.get("side_data_list", []) or []:
        if "rotation" in sd:
            return int(round(-_f(sd["rotation"], 0.0) / 90.0)) % 4 * 90
    return int(round(_f((stream.get("tags") or {}).get("rotate"), 0.0) / 90.0)) % 4 * 90


def _container(fmt: str, path: Path, tags: dict, codec: str | None) -> str:
    suffix = path.suffix.lower().lstrip(".")
    names = fmt.split(",")
    if fmt.endswith(STILL_FORMATS_SUFFIX) or fmt in ("image2", "png_pipe", "jpeg_pipe", "webp_pipe", "tiff_pipe"):
        return "image"
    if "matroska" in names:
        return "webm" if suffix == "webm" or (codec in ("vp8", "vp9", "av1") and suffix != "mkv") else "mkv"
    if "mov" in names:
        brand = (tags.get("major_brand") or "").strip().lower()
        if suffix in ("mov", "qt") or brand == "qt":
            return "mov"
        if suffix == "m4v":
            return "m4v"
        if suffix == "m4a":
            return "m4a"
        return "mp4"
    for key in ("mpegts", "mpeg", "avi", "asf", "flv", "mxf", "gif", "wav", "mp3", "aac", "flac", "aiff", "ogg", "webm"):
        if key in names:
            return key
    return names[0]


def _vfr_stats(path: Path, stream_index: int, max_packets: int = 600) -> tuple[bool, dict | None]:
    try:
        data = _ffprobe([
            "-select_streams", str(stream_index), "-read_intervals", f"%+#{max_packets}",
            "-show_entries", "packet=pts_time", str(path),
        ])
    except ProbeError:
        return False, None
    pts = sorted(_f(p.get("pts_time")) for p in data.get("packets", []) if _f(p.get("pts_time")) is not None)
    if len(pts) < 4:
        return False, None
    d = np.diff(np.asarray(pts, dtype=np.float64))
    d = d[d > 1e-6]
    if d.size < 3:
        return False, None
    med = float(np.median(d))
    rel_dev = float(np.percentile(np.abs(d - med), 95) / med) if med > 0 else 0.0
    stats = {"median_s": med, "min_s": float(d.min()), "max_s": float(d.max()), "p95_rel_dev": rel_dev, "sampled": int(d.size)}
    # Tolerate timestamp rounding (e.g. 1/1000 timebases for 29.97 content): 25% deviation threshold.
    return rel_dev > 0.25, stats


def _hdr_side_data(path: Path, stream_index: int) -> tuple[dict | None, dict | None]:
    try:
        data = _ffprobe([
            "-select_streams", str(stream_index), "-read_intervals", "%+#1",
            "-show_frames", "-show_entries", "frame=side_data_list", str(path),
        ])
    except ProbeError:
        return None, None
    md, cl = None, None
    for fr in data.get("frames", []):
        for sd in fr.get("side_data_list", []) or []:
            t = sd.get("side_data_type", "")
            if "Mastering display" in t:
                md = {k: v for k, v in sd.items() if k != "side_data_type"}
            elif "Content light" in t:
                cl = {k: v for k, v in sd.items() if k != "side_data_type"}
    return md, cl


def probe(path: str | Path, *, detect_vfr: bool = True) -> MediaInfo:
    path = Path(path)
    if not path.exists():
        raise ProbeError(f"file not found: {path}")
    data = _ffprobe(["-show_format", "-show_streams", str(path)])
    fmt = data.get("format") or {}
    streams = data.get("streams") or []
    if not fmt:
        raise ProbeError("unrecognized media format")
    tags = {k.lower(): v for k, v in (fmt.get("tags") or {}).items()}
    format_name = fmt.get("format_name", "")

    vstreams = [s for s in streams if s.get("codec_type") == "video" and not (s.get("disposition") or {}).get("attached_pic")]
    astreams = [s for s in streams if s.get("codec_type") == "audio"]

    video: VideoStreamInfo | None = None
    if vstreams:
        s = vstreams[0]
        rot = _rotation(s)
        w, h = int(s.get("width") or 0), int(s.get("height") or 0)
        dw, dh = (h, w) if rot in (90, 270) else (w, h)
        r_rate, avg_rate = s.get("r_frame_rate", "0/1"), s.get("avg_frame_rate", "0/1")
        fps = _rate(avg_rate) or _rate(r_rate)
        if fps > 1000:  # some containers report timebase-like rates
            fps = _rate(r_rate)
        transfer = s.get("color_transfer")
        field_order = s.get("field_order")
        nb = s.get("nb_frames")
        video = VideoStreamInfo(
            index=int(s["index"]),
            codec=s.get("codec_name", "unknown"),
            profile=s.get("profile"),
            pix_fmt=s.get("pix_fmt"),
            bit_depth=_bit_depth(s),
            width=w,
            height=h,
            display_width=dw,
            display_height=dh,
            sar=s.get("sample_aspect_ratio"),
            rotation=rot,
            r_frame_rate=r_rate,
            avg_frame_rate=avg_rate,
            fps=round(fps, 6),
            time_base=s.get("time_base", "1/1"),
            start_time=_f(s.get("start_time"), 0.0),
            duration=_f(s.get("duration")),
            nb_frames=int(nb) if nb and str(nb).isdigit() else None,
            field_order=field_order,
            interlaced=field_order not in (None, "unknown", "progressive"),
            color_range=s.get("color_range"),
            color_space=s.get("color_space"),
            color_transfer=transfer,
            color_primaries=s.get("color_primaries"),
            hdr=transfer in HDR_TRANSFERS,
            hdr_format={"smpte2084": "pq", "arib-std-b67": "hlg"}.get(transfer or ""),
            has_alpha=any(a in (s.get("pix_fmt") or "") for a in ("yuva", "rgba", "bgra", "argb", "abgr", "ya", "gbrap")),
        )

    container = _container(format_name, path, tags, video.codec if video else None)
    if video is not None and (container == "image" or (video.codec in IMAGE_CODECS and (video.nb_frames or 1) <= 1 and not _f(fmt.get("duration")))):
        kind = "image"
    elif video is not None:
        kind = "video"
    elif astreams:
        kind = "audio"
    else:
        raise ProbeError("no audio or video streams found")

    if video is not None and kind == "video":
        if detect_vfr:
            video.vfr, video.frame_interval_stats = _vfr_stats(path, video.index)
        if video.hdr:
            video.mastering_display, video.content_light = _hdr_side_data(path, video.index)

    audio = [
        AudioStreamInfo(
            index=int(a["index"]),
            codec=a.get("codec_name", "unknown"),
            sample_rate=int(a.get("sample_rate") or 0),
            channels=int(a.get("channels") or 0),
            channel_layout=a.get("channel_layout"),
            bit_rate=int(a["bit_rate"]) if str(a.get("bit_rate", "")).isdigit() else None,
            start_time=_f(a.get("start_time"), 0.0),
            duration=_f(a.get("duration")),
            language=(a.get("tags") or {}).get("language"),
            sample_fmt=a.get("sample_fmt"),
        )
        for a in astreams
    ]

    return MediaInfo(
        path=str(path),
        format_name=format_name,
        format_long_name=fmt.get("format_long_name", ""),
        container=container,
        kind=kind,
        duration=_f(fmt.get("duration")),
        start_time=_f(fmt.get("start_time"), 0.0),
        size_bytes=int(fmt.get("size") or path.stat().st_size),
        bit_rate=int(fmt["bit_rate"]) if str(fmt.get("bit_rate", "")).isdigit() else None,
        video=video,
        audio=audio,
        tags=tags,
    )
