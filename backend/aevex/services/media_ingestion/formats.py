"""Supported input families and the container ⇄ codec compatibility matrix used for exports."""

from __future__ import annotations

VIDEO_CONTAINERS = {"mp4", "mov", "m4v", "mkv", "webm", "avi", "mpeg", "mpegts", "asf", "flv", "mxf", "gif"}
IMAGE_CONTAINERS = {"image"}
AUDIO_CONTAINERS = {"wav", "mp3", "aac", "flac", "aiff", "m4a", "ogg", "mkv", "webm", "mp4", "mov"}

VIDEO_EXTENSIONS = {
    ".mp4", ".mov", ".qt", ".m4v", ".mkv", ".webm", ".avi", ".mpg", ".mpeg", ".m2v", ".wmv", ".asf",
    ".flv", ".ts", ".mts", ".m2ts", ".mxf", ".gif",
}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".tif", ".tiff", ".bmp", ".exr", ".dpx"}
AUDIO_EXTENSIONS = {".wav", ".mp3", ".aac", ".flac", ".aif", ".aiff", ".m4a", ".ogg", ".oga", ".opus"}
SEQUENCE_EXTENSIONS = {".zip"}

# Muxer name, codecs each container can carry (video/audio). "*" = anything FFmpeg can mux there.
CONTAINER_MATRIX: dict[str, dict] = {
    "mp4": {"muxer": "mp4", "ext": ".mp4", "video": {"h264", "hevc", "av1", "vp9", "mpeg4"},
            "audio": {"aac", "mp3", "alac", "opus", "flac", "ac3", "eac3"}},
    "mov": {"muxer": "mov", "ext": ".mov", "video": {"h264", "hevc", "prores", "dnxhd", "mjpeg", "png", "qtrle"},
            "audio": {"aac", "alac", "mp3", "ac3", "pcm_s16le", "pcm_s24le", "pcm_s32le", "pcm_f32le", "pcm_s16be", "pcm_s24be"}},
    "webm": {"muxer": "webm", "ext": ".webm", "video": {"vp8", "vp9", "av1"}, "audio": {"opus", "vorbis"}},
    "mkv": {"muxer": "matroska", "ext": ".mkv", "video": {"*"}, "audio": {"*"}},
    "mxf": {"muxer": "mxf", "ext": ".mxf", "video": {"dnxhd", "mpeg2video", "h264", "prores"},
            "audio": {"pcm_s16le", "pcm_s24le"}},
}

# Preferred audio encoder when the source audio cannot be stream-copied into the container.
AUDIO_FALLBACK = {
    "mp4": ("aac", {"bitrate": "192k"}),
    "mov": ("pcm_s24le", {}),
    "webm": ("libopus", {"bitrate": "160k"}),
    "mkv": ("flac", {}),
    "mxf": ("pcm_s24le", {}),
}


def container_accepts(container: str, kind: str, codec: str) -> bool:
    allowed = CONTAINER_MATRIX[container][kind]
    return "*" in allowed or codec in allowed


def classify_extension(filename: str) -> str | None:
    from pathlib import Path

    ext = Path(filename).suffix.lower()
    if ext in VIDEO_EXTENSIONS:
        return "video"
    if ext in IMAGE_EXTENSIONS:
        return "image"
    if ext in AUDIO_EXTENSIONS:
        return "audio"
    if ext in SEQUENCE_EXTENSIONS:
        return "sequence"
    return None
