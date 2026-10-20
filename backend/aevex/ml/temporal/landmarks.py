"""Landmark and pose stabilisation for rendering.

One-Euro filtering (Casiez et al.) per coordinate: low cut-off when still (removes jitter), higher
when moving (no lag). Eyelid and mouth landmarks use a faster filter so blinks and speech are kept.
State resets on scene cuts and after gaps in the track.
"""

from __future__ import annotations

import math

import numpy as np

from aevex.ml.face import mesh as M

FAST = sorted(set(M.R_EYE + M.L_EYE + M.LIPS_OUTER + M.LIPS_INNER + M.R_IRIS + M.L_IRIS + [468, 473]))


class OneEuro:
    def __init__(self, min_cutoff: np.ndarray | float, beta: float, d_cutoff: float = 1.0):
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self.x_prev: np.ndarray | None = None
        self.dx_prev: np.ndarray | None = None
        self.t_prev: float | None = None

    @staticmethod
    def _alpha(cutoff, dt):
        tau = 1.0 / (2 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def __call__(self, x: np.ndarray, t: float, scale: float = 1.0) -> np.ndarray:
        if self.x_prev is None or self.t_prev is None or t <= self.t_prev:
            self.x_prev, self.dx_prev, self.t_prev = x.copy(), np.zeros_like(x), t
            return x
        dt = t - self.t_prev
        dx = (x - self.x_prev) / dt
        a_d = self._alpha(self.d_cutoff, dt)
        dx_hat = a_d * dx + (1 - a_d) * self.dx_prev
        cutoff = self.min_cutoff + self.beta * np.abs(dx_hat) / max(scale, 1e-6)
        a = self._alpha(cutoff, dt)
        x_hat = a * x + (1 - a) * self.x_prev
        self.x_prev, self.dx_prev, self.t_prev = x_hat, dx_hat, t
        return x_hat

    def reset(self) -> None:
        self.x_prev = self.dx_prev = self.t_prev = None


class LandmarkStabilizer:
    """strength 0..100 → min cut-off 6 Hz (light) .. 0.6 Hz (strong) for rigid points."""

    def __init__(self, strength: float = 50.0, max_gap_s: float = 0.25):
        s = float(np.clip(strength, 0, 100)) / 100.0
        rigid_cut = 6.0 * (1 - s) + 0.6 * s
        cut = np.full((478, 1), rigid_cut, np.float32)
        cut[FAST] = max(rigid_cut * 4, 8.0)  # blinks and lips stay responsive
        self.filter = OneEuro(cut, beta=0.8)
        self.max_gap = max_gap_s
        self.last_t: float | None = None
        self.enabled = s > 0

    def __call__(self, lm_px: np.ndarray, t: float, cut: bool = False) -> np.ndarray:
        if not self.enabled:
            return lm_px
        if cut or (self.last_t is not None and t - self.last_t > self.max_gap):
            self.filter.reset()
        self.last_t = t
        iod = float(np.linalg.norm(lm_px[33, :2] - lm_px[263, :2])) + 1e-6
        out = lm_px.copy()
        out[:, :2] = self.filter(lm_px[:, :2], t, scale=iod / 100.0)
        return out
