"""Colour metadata mapping and HDR→SDR tone mapping (NumPy; no zscale/libplacebo dependency)."""

from __future__ import annotations

import numpy as np

from aevex.services.media_ingestion.probe import VideoStreamInfo

# FFmpeg colourspace names → swscale matrix names
_MATRIX = {
    "bt709": "bt709",
    "bt2020nc": "bt2020",
    "bt2020c": "bt2020",
    "smpte170m": "bt601",
    "bt470bg": "bt601",
    "smpte240m": "smpte240m",
    "fcc": "fcc",
}


def swscale_matrix(v: VideoStreamInfo) -> str:
    if v.color_space in _MATRIX:
        return _MATRIX[v.color_space]
    if v.hdr or (v.color_primaries or "").startswith("bt2020"):
        return "bt2020"
    return "bt709" if v.display_height >= 720 or v.display_width >= 1280 else "bt601"


def swscale_range(v: VideoStreamInfo) -> str:
    if v.color_range == "pc" or (v.pix_fmt or "").startswith("yuvj"):
        return "pc"
    return "tv"


def is_yuv(v: VideoStreamInfo) -> bool:
    pf = v.pix_fmt or ""
    return pf.startswith(("yuv", "nv", "p01", "p21", "y210", "y410", "ayuv", "v210", "uyvy", "yuyv"))


def output_color(v: VideoStreamInfo | None, *, keep_hdr: bool) -> tuple[str, str]:
    """(swscale output matrix, ``setparams`` filter) for an export.

    FFmpeg ≥ 8 takes colour properties from frames, ignoring ``-color_trc``/``-color_primaries``
    output flags, so signalling is attached with ``setparams`` after the RGB→YUV conversion.
    """
    if v is not None and keep_hdr and v.hdr:
        trc = v.color_transfer or "smpte2084"
        return "bt2020", f"setparams=color_primaries=bt2020:color_trc={trc}:colorspace=bt2020nc:range=tv"
    if v is not None and not v.hdr and v.color_space in ("smpte170m", "bt470bg"):
        prim = v.color_primaries if v.color_primaries in ("smpte170m", "bt470bg") else "smpte170m"
        trc = v.color_transfer if v.color_transfer in ("smpte170m", "bt709", "bt470bg") else "smpte170m"
        return "bt601", f"setparams=color_primaries={prim}:color_trc={trc}:colorspace={v.color_space}:range=tv"
    return "bt709", "setparams=color_primaries=bt709:color_trc=bt709:colorspace=bt709:range=tv"


def x265_hdr_params(v: VideoStreamInfo) -> str:
    """x265 HDR10 signalling (mastering display + content light) from probed side data."""
    parts = ["hdr-opt=1", "repeat-headers=1", "colorprim=bt2020", "colormatrix=bt2020nc",
             f"transfer={v.color_transfer or 'smpte2084'}"]
    md = v.mastering_display or {}

    def r(key, scale):
        try:
            num, den = str(md[key]).split("/")
            return int(round(int(num) / int(den) * scale))
        except (KeyError, ValueError, ZeroDivisionError):
            return None

    g = (r("green_x", 50000), r("green_y", 50000))
    b = (r("blue_x", 50000), r("blue_y", 50000))
    rr = (r("red_x", 50000), r("red_y", 50000))
    wp = (r("white_point_x", 50000), r("white_point_y", 50000))
    lum = (r("max_luminance", 10000), r("min_luminance", 10000))
    if None not in (*g, *b, *rr, *wp, *lum):
        parts.append(f"master-display=G({g[0]},{g[1]})B({b[0]},{b[1]})R({rr[0]},{rr[1]})WP({wp[0]},{wp[1]})L({lum[0]},{lum[1]})")
    cl = v.content_light or {}
    if "max_content" in cl and "max_average" in cl:
        parts.append(f"max-cll={cl['max_content']},{cl['max_average']}")
    return ":".join(parts)


# --- tone mapping -------------------------------------------------------------------------

_M1, _M2 = 2610 / 16384, 2523 / 4096 * 128
_C1, _C2, _C3 = 3424 / 4096, 2413 / 4096 * 32, 2392 / 4096 * 32
BT2020_TO_BT709 = np.array(
    [[1.6605, -0.5876, -0.0728], [-0.1246, 1.1329, -0.0083], [-0.0182, -0.1006, 1.1187]], dtype=np.float32
)


def pq_eotf(e: np.ndarray) -> np.ndarray:
    """PQ signal [0,1] → absolute luminance / 10000 nits."""
    ep = np.power(np.clip(e, 0, 1), 1 / _M2)
    return np.power(np.maximum(ep - _C1, 0) / (_C2 - _C3 * ep), 1 / _M1)


def hlg_inverse_oetf(e: np.ndarray) -> np.ndarray:
    a, b, c = 0.17883277, 0.28466892, 0.55991073
    e = np.clip(e, 0, 1)
    return np.where(e <= 0.5, e * e / 3, (np.exp((e - c) / a) + b) / 12)


def _hable(x: np.ndarray) -> np.ndarray:
    A, B, C, D, E, F = 0.15, 0.50, 0.10, 0.20, 0.02, 0.30
    return ((x * (A * x + C * B) + D * E) / (x * (A * x + B) + D * F)) - E / F


def tonemap_to_sdr(bgr16: np.ndarray, transfer: str, peak_nits: float = 1000.0, sdr_white: float = 203.0) -> np.ndarray:
    """HDR (PQ or HLG, BT.2020) 16-bit BGR → SDR BT.709 8-bit BGR using a Hable curve."""
    rgb = bgr16[..., ::-1].astype(np.float32) / 65535.0
    if transfer == "smpte2084":
        lin = pq_eotf(rgb) * (10000.0 / sdr_white)
    else:
        lin = hlg_inverse_oetf(rgb) * (1000.0 / sdr_white)
    lin = np.einsum("ij,hwj->hwi", BT2020_TO_BT709, lin)
    lin = np.maximum(lin, 0)
    white = peak_nits / sdr_white
    mapped = _hable(lin) / _hable(np.float32(white))
    out = np.where(mapped <= 0.018, 4.5 * mapped, 1.099 * np.power(np.clip(mapped, 0, None), 0.45) - 0.099)
    return (np.clip(out, 0, 1)[..., ::-1] * 255.0 + 0.5).astype(np.uint8)


def to_uint8_view(img: np.ndarray) -> np.ndarray:
    """8-bit view for analysis models. PQ/HLG signals are already perceptual, so a shift is adequate."""
    if img.dtype == np.uint8:
        return img
    return (img >> 8).astype(np.uint8)
