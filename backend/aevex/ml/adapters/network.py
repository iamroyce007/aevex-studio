"""Base-network interface used by the adapter system, and the small *test-fixture* network.

``DetailNet`` is a per-texel MLP over a 3×3 neighbourhood of UV detail maps (mid, fine) that
outputs refined detail. The weights written by ``create_fixture`` are seeded random values: it is a
TEST FIXTURE for exercising registry, adapter isolation and training infrastructure, not a trained
de-aging model, and it is registered with ``is_test_fixture=True`` everywhere it is used.

Weights are a flat ``{name: ndarray}`` mapping; ``forward`` never mutates them, so the same base
arrays can be shared read-only by concurrent requests that each bring their own adapter deltas.
"""

from __future__ import annotations

import io
from collections.abc import Mapping
from pathlib import Path

import numpy as np

IN, HIDDEN, OUT = 18, 16, 2  # 3×3 × (mid, fine) → (mid, fine)
LAYERS = ("w1", "w2", "w3")
FIXTURE_FAMILY = "detail_net_fixture"


def forward(weights: Mapping[str, np.ndarray], x: np.ndarray) -> np.ndarray:
    """(N, 18) neighbourhood features → (N, 2) refined centre detail (residual on the centre texel)."""
    h = np.tanh(x @ weights["w1"].T + weights["b1"])
    h = np.tanh(h @ weights["w2"].T + weights["b2"])
    centre = x[:, [8, 17]]  # centre texel of the mid and fine 3×3 blocks
    return centre + 0.1 * (h @ weights["w3"].T + weights["b3"])


def features(mid: np.ndarray, fine: np.ndarray, mask: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Neighbourhood features for every texel (or masked texels): returns (X (N, 18), flat indices)."""
    def patches(m: np.ndarray) -> np.ndarray:
        p = np.pad(m, 1, mode="edge")
        h, w = m.shape
        return np.stack([p[dy:dy + h, dx:dx + w] for dy in range(3) for dx in range(3)], axis=-1)

    f = np.concatenate([patches(mid), patches(fine)], axis=-1).reshape(-1, IN)
    idx = np.nonzero(mask.ravel())[0] if mask is not None else np.arange(f.shape[0])
    return f[idx].astype(np.float32) * 20.0, idx  # detail ratios are ~±0.05; scale into tanh's range


def save(weights: Mapping[str, np.ndarray]) -> bytes:
    buf = io.BytesIO()
    np.savez(buf, **{k: np.asarray(v, np.float32) for k, v in weights.items()})
    return buf.getvalue()


def load(data: bytes) -> dict[str, np.ndarray]:
    with np.load(io.BytesIO(data)) as z:
        return {k: z[k].astype(np.float32) for k in z.files}


def create_fixture(path: Path, seed: int = 0) -> Path:
    """Write the deterministic TEST-FIXTURE base weights (random, untrained) to ``path``."""
    rng = np.random.default_rng(seed)
    w = {"w1": rng.normal(0, 1 / np.sqrt(IN), (HIDDEN, IN)), "b1": np.zeros(HIDDEN),
         "w2": rng.normal(0, 1 / np.sqrt(HIDDEN), (HIDDEN, HIDDEN)), "b2": np.zeros(HIDDEN),
         "w3": rng.normal(0, 1 / np.sqrt(HIDDEN), (OUT, HIDDEN)), "b3": np.zeros(OUT)}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(save(w))
    return path
