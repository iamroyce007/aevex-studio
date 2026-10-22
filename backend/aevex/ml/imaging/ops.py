"""Shared image operations for retouching: colour spaces, frequency bands, edge-aware filters, ridge maps.

Images are float32. "Lab" is OpenCV float Lab (L 0..100, a/b ≈ -128..127) computed from BGR in [0,1].
All spatial parameters are given in pixels; callers scale them by inter-ocular distance so effects are
resolution independent.
"""

from __future__ import annotations

import cv2
import numpy as np


def to_float(img: np.ndarray) -> np.ndarray:
    if img.dtype == np.uint8:
        return img.astype(np.float32) / 255.0
    if img.dtype == np.uint16:
        return img.astype(np.float32) / 65535.0
    return img.astype(np.float32)


def from_float(img: np.ndarray, dtype) -> np.ndarray:
    img = np.clip(img, 0.0, 1.0)
    if dtype == np.uint8:
        return (img * 255.0 + 0.5).astype(np.uint8)
    if dtype == np.uint16:
        return (img * 65535.0 + 0.5).astype(np.uint16)
    return img


def bgr2lab(bgr: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(np.clip(bgr, 0, 1).astype(np.float32), cv2.COLOR_BGR2Lab)


def lab2bgr(lab: np.ndarray) -> np.ndarray:
    return np.clip(cv2.cvtColor(lab.astype(np.float32), cv2.COLOR_Lab2BGR), 0, 1)


def gauss(x: np.ndarray, sigma: float) -> np.ndarray:
    if sigma <= 0.3:
        return x
    h, w = x.shape[:2]
    k = min(int(sigma // 5), 6)
    if k < 2 or min(h, w) < 8 * k:
        return cv2.GaussianBlur(x, (0, 0), sigma, borderType=cv2.BORDER_REFLECT)
    # wide blur: blur a k× smaller copy and scale back. Area downsampling (box, var (k²−1)/12) and linear
    # upsampling (triangle, var ≈ k²/6) are part of the kernel, so the small blur makes up the rest.
    small = cv2.resize(x, (max(w // k, 1), max(h // k, 1)), interpolation=cv2.INTER_AREA)
    rest = max(sigma * sigma - (k * k - 1) / 12.0 - k * k / 6.0, 0.25 * k * k)
    small = cv2.GaussianBlur(small, (0, 0), float(np.sqrt(rest)) / k, borderType=cv2.BORDER_REFLECT)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


def fill_masked(img: np.ndarray, mask: np.ndarray, sigma: float) -> np.ndarray:
    """Replace masked pixels by their unmasked surroundings (normalised convolution); others unchanged."""
    m = np.clip(mask, 0, 1).astype(np.float32)
    w = 1 - m
    if img.ndim == 3:
        w3 = w[..., None]
        fill = gauss(img * w3, sigma) / np.maximum(gauss(w, sigma), 1e-3)[..., None]
        return img * w3 + fill * m[..., None]
    fill = gauss(img * w, sigma) / np.maximum(gauss(w, sigma), 1e-3)
    return img * w + fill * m


def box(x: np.ndarray, r: int) -> np.ndarray:
    return cv2.boxFilter(x, -1, (2 * r + 1, 2 * r + 1), borderType=cv2.BORDER_REFLECT)


def guided_filter(guide: np.ndarray, src: np.ndarray, radius: int, eps: float) -> np.ndarray:
    """He et al. guided filter (single-channel guide), O(N) with box filters."""
    radius = max(int(radius), 1)
    mean_i = box(guide, radius)
    mean_p = box(src, radius)
    corr_ip = box(guide * src, radius)
    var_i = box(guide * guide, radius) - mean_i * mean_i
    a = (corr_ip - mean_i * mean_p) / (var_i + eps)
    b = mean_p - a * mean_i
    return box(a, radius) * guide + box(b, radius)


def bands(x: np.ndarray, sigmas: list[float]) -> list[np.ndarray]:
    """Laplacian-style decomposition: [x - G(s0), G(s0) - G(s1), ..., G(s_last)] (sums back to x)."""
    out = []
    prev = x
    for s in sigmas:
        g = gauss(x, s)
        out.append(prev - g)
        prev = g
    out.append(prev)
    return out


def blackhat(x: np.ndarray, radius: float) -> np.ndarray:
    """Valley depth: morphological closing minus the image (≥ 0 in dark creases/pits narrower than 2·radius)."""
    r = max(int(round(radius)), 1)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    return np.maximum(cv2.morphologyEx(x, cv2.MORPH_CLOSE, k) - x, 0)


def tophat(x: np.ndarray, radius: float) -> np.ndarray:
    r = max(int(round(radius)), 1)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    return np.maximum(x - cv2.morphologyEx(x, cv2.MORPH_OPEN, k), 0)


def hessian_ridges(x: np.ndarray, sigma: float) -> tuple[np.ndarray, np.ndarray]:
    """(valleyness, elongation) at scale sigma. Valleys (dark lines) have a large positive principal
    curvature; elongation is near 1 for lines (wrinkles) and near 0 for blobs (pores)."""
    g = gauss(x, sigma)
    dxx = cv2.Sobel(g, cv2.CV_32F, 2, 0, ksize=3)
    dyy = cv2.Sobel(g, cv2.CV_32F, 0, 2, ksize=3)
    dxy = cv2.Sobel(g, cv2.CV_32F, 1, 1, ksize=3)
    tr = dxx + dyy
    disc = np.sqrt((dxx - dyy) ** 2 + 4 * dxy * dxy)
    l1 = 0.5 * (tr + disc)  # largest eigenvalue
    l2 = 0.5 * (tr - disc)
    valley = np.maximum(l1, 0) * sigma * sigma
    elong = np.clip((l1 - np.abs(l2)) / (np.abs(l1) + 1e-6), 0, 1)
    return valley, elong


def dog_blobs(x: np.ndarray, sigma: float, k: float = 1.6) -> np.ndarray:
    """Difference of Gaussians (positive for dark blobs of radius ≈ sigma·√2)."""
    return gauss(x, sigma * k) - gauss(x, sigma)


def smoothstep(x: np.ndarray, lo: float, hi: float) -> np.ndarray:
    t = np.clip((x - lo) / (hi - lo + 1e-9), 0, 1)
    return t * t * (3 - 2 * t)


def feather_composite(base: np.ndarray, edited: np.ndarray, mask: np.ndarray) -> np.ndarray:
    m = mask[..., None] if mask.ndim == 2 and base.ndim == 3 else mask
    return base * (1 - m) + edited * m


def masked_median(x: np.ndarray, mask: np.ndarray, thr: float = 0.5) -> float | None:
    sel = mask > thr
    if sel.sum() < 10:
        return None
    return float(np.median(x[sel]))


def bbox_of(mask: np.ndarray, pad: int, thr: float = 0.01) -> tuple[int, int, int, int] | None:
    ys, xs = np.nonzero(mask > thr)
    if len(xs) == 0:
        return None
    h, w = mask.shape[:2]
    return max(xs.min() - pad, 0), max(ys.min() - pad, 0), min(xs.max() + pad + 1, w), min(ys.max() + pad + 1, h)
