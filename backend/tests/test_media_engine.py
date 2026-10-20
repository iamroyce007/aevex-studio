"""Phase 1 acceptance tests: universal ingestion, frame-exact I/O and reliable export."""

from __future__ import annotations

import json
import subprocess
import zipfile
from pathlib import Path

import numpy as np
import pytest

from tests.conftest import ff

from aevex.services.media_ingestion.capabilities import get_capabilities
from aevex.services.media_ingestion.images import extract_sequence_zip, load_still, sequence_to_mezzanine
from aevex.services.media_ingestion.probe import probe
from aevex.services.media_ingestion.validate import validate_media
from aevex.services.transcoding.audio import decode_pcm, extract_original_audio
from aevex.services.transcoding.export import transcode
from aevex.services.transcoding.frames import FrameDecoder
from aevex.services.transcoding.presets import ExportOptions, available_presets
from aevex.services.transcoding.proxy import make_proxy

V = ["-f", "lavfi", "-i", "testsrc2=s=320x240:r=25:d=2"]
A = ["-f", "lavfi", "-i", "sine=f=440:sample_rate=48000:d=2"]


def ffprobe_json(path: Path, *args: str) -> dict:
    out = subprocess.run(["ffprobe", "-v", "error", "-print_format", "json", *args, str(path)], capture_output=True, text=True)
    return json.loads(out.stdout)


def packet_times(path: Path) -> list[float]:
    d = ffprobe_json(path, "-select_streams", "v:0", "-show_entries", "packet=pts_time")
    return sorted(round(float(p["pts_time"]), 4) for p in d["packets"])


@pytest.fixture(scope="session")
def fixtures(media_dir: Path) -> dict[str, Path]:
    f: dict[str, Path] = {}

    def make(name: str, *args: str) -> None:
        path = media_dir / name
        ff(*args, str(path))
        f[name] = path

    make("h264_aac.mp4", *V, *A, "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest")
    make("prores_51.mov", *V[:3], "testsrc2=s=320x240:r=24000/1001:d=1", "-f", "lavfi", "-i", "sine=f=440:sample_rate=48000:d=1",
         "-c:v", "prores_ks", "-profile:v", "3", "-pix_fmt", "yuv422p10le", "-ac", "6", "-c:a", "pcm_s24le", "-shortest")
    make("hevc_hdr10.mkv", *V[:3], "testsrc2=s=320x240:r=25:d=1", "-c:v", "libx265", "-pix_fmt", "yuv420p10le",
         "-x265-params", "log-level=error:colorprim=bt2020:transfer=smpte2084:colormatrix=bt2020nc:"
         "master-display=G(13250,34500)B(7500,3000)R(34000,16000)WP(15635,16450)L(10000000,1):max-cll=1000,400",
         "-vf", "setparams=color_primaries=bt2020:color_trc=smpte2084:colorspace=bt2020nc:range=tv")
    make("vp9_opus.webm", *V, *A, "-c:v", "libvpx-vp9", "-deadline", "realtime", "-c:a", "libopus", "-shortest")
    make("mpeg4_mp3.avi", *V, *A, "-c:v", "mpeg4", "-c:a", "libmp3lame", "-shortest")
    make("mpeg2.mpg", *V, *A, "-c:v", "mpeg2video", "-c:a", "mp2", "-f", "mpeg", "-shortest")
    make("interlaced.ts", *V[:3], "testsrc2=s=320x240:r=25:d=1", "-c:v", "libx264", "-flags", "+ilme+ildct",
         "-x264-params", "tff=1", "-field_order", "tt", "-pix_fmt", "yuv420p")
    make("bluray.m2ts", *V, *A, "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "ac3", "-f", "mpegts", "-mpegts_m2ts_mode", "1", "-shortest")
    make("wmv.wmv", *V, *A, "-c:v", "wmv2", "-c:a", "wmav2", "-shortest")
    make("flv.flv", *V, *A, "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest")
    make("dnxhr.mxf", *V[:3], "testsrc2=s=640x360:r=25:d=1", "-f", "lavfi", "-i", "sine=f=440:sample_rate=48000:d=1",
         "-c:v", "dnxhd", "-profile:v", "dnxhr_sq", "-pix_fmt", "yuv422p", "-c:a", "pcm_s16le", "-shortest")
    make("anim.gif", "-f", "lavfi", "-i", "testsrc2=s=160x120:r=10:d=1")
    make("still.png", *V, "-frames:v", "1")
    make("still.jpg", *V, "-frames:v", "1")
    make("still.tiff", *V, "-frames:v", "1")
    import cv2  # this FFmpeg build has no WebP encoder; OpenCV writes the fixture

    cv2.imwrite(str(media_dir / "still.webp"), cv2.imread(str(f["still.png"])))
    f["still.webp"] = media_dir / "still.webp"
    for ext, codec in [("wav", "pcm_s16le"), ("mp3", "libmp3lame"), ("flac", "flac"), ("aiff", "pcm_s16be"), ("m4a", "aac"), ("ogg", "libopus")]:
        make(f"tone.{ext}", *A, "-c:a", codec)
    # VFR: 30 fps for 1 s, then 15 fps for 1 s, then 30 fps.
    make("vfr.mp4", "-f", "lavfi", "-i", "testsrc2=s=320x240:rate=30", "-t", "3", "-vf",
         "setpts='if(lt(N,30),N/30/TB,if(lt(N,45),(30+(N-30)*2)/30/TB,(60+(N-45))/30/TB))'",
         "-fps_mode", "passthrough", "-c:v", "libx264", "-pix_fmt", "yuv420p")
    # Rotation metadata (portrait phone footage): stream-copied with a display matrix.
    ff(*V, "-c:v", "libx264", "-pix_fmt", "yuv420p", str(media_dir / "landscape.mp4"))
    ff("-display_rotation", "90", "-i", str(media_dir / "landscape.mp4"), "-c", "copy", str(media_dir / "rotated.mp4"))
    f["rotated.mp4"] = media_dir / "rotated.mp4"
    # A/V sync probe: white flash at t=1.00 s and a 1 kHz beep at t=1.00 s, 59.94 fps.
    make("sync.mp4", "-f", "lavfi", "-i",
         "color=c=black:s=320x240:r=60000/1001:d=3,drawbox=x=0:y=0:w=iw:h=ih:color=white:t=fill:enable='between(t,1.0,1.03)'",
         "-f", "lavfi", "-i", "sine=f=1000:sample_rate=48000:d=3,volume=volume=0:enable='not(between(t,1.0,1.1))'",
         "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest")
    return f


@pytest.mark.parametrize("name,kind,container,codec", [
    ("h264_aac.mp4", "video", "mp4", "h264"),
    ("prores_51.mov", "video", "mov", "prores"),
    ("hevc_hdr10.mkv", "video", "mkv", "hevc"),
    ("vp9_opus.webm", "video", "webm", "vp9"),
    ("mpeg4_mp3.avi", "video", "avi", "mpeg4"),
    ("mpeg2.mpg", "video", "mpeg", "mpeg2video"),
    ("interlaced.ts", "video", "mpegts", "h264"),
    ("bluray.m2ts", "video", "mpegts", "h264"),
    ("wmv.wmv", "video", "asf", "wmv2"),
    ("flv.flv", "video", "flv", "h264"),
    ("dnxhr.mxf", "video", "mxf", "dnxhd"),
    ("anim.gif", "video", "gif", "gif"),
    ("still.png", "image", "image", "png"),
    ("still.jpg", "image", "image", "mjpeg"),
    ("still.webp", "image", "image", "webp"),
    ("still.tiff", "image", "image", "tiff"),
])
def test_probe_and_validate_formats(fixtures, name, kind, container, codec):
    info = probe(fixtures[name])
    assert info.kind == kind
    assert info.container == container
    assert info.video is not None and info.video.codec == codec
    expected = "image" if kind == "image" else "video"
    res = validate_media(fixtures[name], expected)
    assert res.ok, res.errors


@pytest.mark.parametrize("ext", ["wav", "mp3", "flac", "aiff", "m4a", "ogg"])
def test_audio_formats(fixtures, ext):
    info = probe(fixtures[f"tone.{ext}"])
    assert info.kind == "audio" and info.video is None and info.audio[0].sample_rate == 48000
    assert validate_media(fixtures[f"tone.{ext}"], "audio").ok


def test_metadata_detection(fixtures):
    hdr = probe(fixtures["hevc_hdr10.mkv"]).video
    assert hdr.hdr and hdr.hdr_format == "pq" and hdr.bit_depth == 10
    assert hdr.mastering_display and hdr.content_light
    prores = probe(fixtures["prores_51.mov"])
    assert prores.video.bit_depth == 10 and abs(prores.video.fps - 23.976) < 0.01
    assert prores.audio[0].channels == 6
    assert probe(fixtures["interlaced.ts"]).video.interlaced
    rot = probe(fixtures["rotated.mp4"]).video
    assert rot.rotation in (90, 270) and (rot.display_width, rot.display_height) == (240, 320)
    vfr = probe(fixtures["vfr.mp4"]).video
    assert vfr.vfr
    assert not probe(fixtures["h264_aac.mp4"]).video.vfr


def test_validation_rejects_garbage(media_dir):
    bad = media_dir / "garbage.mp4"
    bad.write_bytes(b"\x00" * 4096)
    res = validate_media(bad, "video")
    assert not res.ok
    wrong_kind = validate_media(media_dir / "tone.wav", "video")
    assert not wrong_kind.ok


def test_decoder_frames_rotation_and_depth(fixtures):
    info = probe(fixtures["rotated.mp4"])
    frames = list(FrameDecoder(fixtures["rotated.mp4"], info))
    assert len(frames) == 50 and frames[0].image.shape == (320, 240, 3)
    hdr_info = probe(fixtures["hevc_hdr10.mkv"])
    fr = next(iter(FrameDecoder(fixtures["hevc_hdr10.mkv"], hdr_info)))
    assert fr.image.dtype == np.uint16 and fr.image.max() > 255


def test_vfr_roundtrip_preserves_every_timestamp(fixtures, media_dir):
    src = fixtures["vfr.mp4"]
    out = media_dir / "vfr_out.mp4"
    n, _ = transcode(src, probe(src), ExportOptions(preset="mp4_h264", quality="draft"), out)
    assert n == len(packet_times(src))
    assert packet_times(out) == packet_times(src)


@pytest.mark.parametrize("preset", ["mp4_h264", "mp4_h265", "webm_vp9", "webm_av1", "mov_prores", "mov_dnxhr", "mkv_ffv1"])
def test_every_available_preset_exports(fixtures, media_dir, preset):
    avail = {p["id"]: p for p in available_presets()}
    if not avail[preset]["available"]:
        pytest.skip(f"{preset} encoder not in this FFmpeg build")
    src = fixtures["h264_aac.mp4"]
    out = media_dir / f"preset_{preset}"
    opts = ExportOptions(preset=preset, quality="draft", resolution=360 if preset == "mov_dnxhr" else "source")
    n, plan = transcode(src, probe(src), opts, out.with_suffix(plan_ext(preset)))
    info = probe(out.with_suffix(plan_ext(preset)))
    assert n == 50 and info.video.codec == plan.video.preset.codec
    assert info.audio, "audio must be preserved"
    assert info.tags.get("comment", "").startswith("Contains AI-assisted")


def plan_ext(preset: str) -> str:
    return {"mp4": ".mp4", "webm": ".webm", "mov": ".mov", "mkv": ".mkv"}[preset.split("_")[0]]


def test_audio_channels_and_codecs_preserved(fixtures, media_dir):
    src = fixtures["prores_51.mov"]
    out = media_dir / "prores_to_h264.mp4"
    transcode(src, probe(src), ExportOptions(preset="mp4_h264", quality="draft"), out)
    a = probe(out).audio[0]
    assert a.codec == "aac" and a.channels == 6  # PCM cannot live in MP4 → AAC, channels kept
    out2 = media_dir / "h264_to_prores.mov"
    transcode(fixtures["h264_aac.mp4"], probe(fixtures["h264_aac.mp4"]), ExportOptions(preset="mov_prores"), out2)
    p2 = probe(out2)
    assert p2.audio[0].codec == "aac"  # compatible → stream copied
    assert p2.video.codec == "prores" and p2.video.bit_depth == 10


def test_hdr_preserve_and_tonemap(fixtures, media_dir):
    src = fixtures["hevc_hdr10.mkv"]
    info = probe(src)
    keep = media_dir / "hdr_keep.mp4"
    transcode(src, info, ExportOptions(preset="mp4_h265", quality="draft"), keep)
    kv = probe(keep).video
    assert kv.hdr and kv.color_transfer == "smpte2084" and kv.bit_depth == 10 and kv.color_primaries == "bt2020"
    sdr = media_dir / "hdr_sdr.mp4"
    transcode(src, info, ExportOptions(preset="mp4_h264", quality="draft", hdr="tonemap_sdr"), sdr)
    sv = probe(sdr).video
    assert not sv.hdr and sv.bit_depth == 8 and sv.color_transfer == "bt709"
    from aevex.services.transcoding.presets import PresetUnavailable

    with pytest.raises(PresetUnavailable):
        transcode(src, info, ExportOptions(preset="mp4_h264", hdr="preserve"), media_dir / "never.mp4")


def test_rotation_exported_upright(fixtures, media_dir):
    out = media_dir / "rot_out.mp4"
    transcode(fixtures["rotated.mp4"], probe(fixtures["rotated.mp4"]), ExportOptions(quality="draft"), out)
    v = probe(out).video
    assert (v.width, v.height) == (240, 320) and v.rotation == 0


def _flash_time(path: Path) -> float:
    info = probe(path)
    for fr in FrameDecoder(path, info):
        if fr.image.mean() > 128:
            return fr.time
    raise AssertionError("flash not found")


def _beep_time(path: Path, tmp: Path) -> float:
    import soundfile as sf

    wav, sr, _ = decode_pcm(path, probe(path), tmp)
    data, _ = sf.read(wav, dtype="float32", always_2d=True)
    idx = int(np.argmax(np.abs(data[:, 0]) > 0.1))
    return idx / sr


def test_av_sync_full_and_clip(fixtures, media_dir):
    src = fixtures["sync.mp4"]
    base = _beep_time(src, media_dir / "s0.wav") - _flash_time(src)
    out = media_dir / "sync_out.webm"
    transcode(src, probe(src), ExportOptions(preset="webm_vp9", quality="draft"), out)
    off = _beep_time(out, media_dir / "s1.wav") - _flash_time(out)
    assert abs(off - base) < 1 / 59.94 + 0.005
    clip = media_dir / "sync_clip.mp4"
    transcode(src, probe(src), ExportOptions(quality="draft"), clip, clip=(0.5, 2.0))
    off_c = _beep_time(clip, media_dir / "s2.wav") - _flash_time(clip)
    assert abs(off_c - base) < 1 / 59.94 + 0.005
    assert abs(_flash_time(clip) - 0.5) < 0.03
    assert abs(probe(clip).duration - 1.5) < 0.1


def test_proxy_is_frame_exact(fixtures, media_dir):
    for name in ("vfr.mp4", "prores_51.mov", "hevc_hdr10.mkv"):
        src = fixtures[name]
        out = media_dir / f"proxy_{name}.mp4"
        make_proxy(src, probe(src), out)
        assert packet_times(out) == packet_times(src), name


def test_image_sequence_and_still(media_dir, fixtures):
    seq = media_dir / "seq"
    seq.mkdir(exist_ok=True)
    ff("-f", "lavfi", "-i", "testsrc2=s=160x120:r=24:d=1", str(seq / "frame_%d.png"))
    zpath = media_dir / "seq.zip"
    with zipfile.ZipFile(zpath, "w") as zf:
        for p in sorted(seq.glob("*.png")):
            zf.write(p, f"shot01/{p.name}")
        zf.writestr("../evil.png", b"not allowed")  # path traversal attempt is renumbered, never escapes
    files = extract_sequence_zip(zpath, media_dir / "seq_x")
    assert all(f.parent == media_dir / "seq_x" for f in files)
    good = [f for f in files if f.stat().st_size > 100]
    for f in files:
        if f not in good:
            f.unlink()
    mezz = sequence_to_mezzanine(media_dir / "seq_x", ".png", 24.0, media_dir / "seq.mkv")
    info = probe(mezz)
    assert info.video.codec == "ffv1" and abs(info.video.fps - 24) < 0.01
    assert len(list(FrameDecoder(mezz, info))) == 24
    img = load_still(fixtures["still.webp"])
    assert img.shape == (240, 320, 3)


def test_extract_original_audio_lossless(fixtures, media_dir):
    out = extract_original_audio(fixtures["prores_51.mov"], probe(fixtures["prores_51.mov"]), media_dir / "orig_audio.mka")
    a = probe(out).audio[0]
    assert a.codec == "pcm_s24le" and a.channels == 6


def test_capabilities_report():
    caps = get_capabilities()
    assert caps.has_encoder("libx264") and caps.has_decoder("prores")
    assert "bwdif" in caps.filters
