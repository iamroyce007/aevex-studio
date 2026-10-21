"""Low-rank adapters (LoRA) that are *never merged* into base weights.

An adapter holds, per targeted weight matrix W (out × in), factors B (out × r) and A (r × in) and a
scale α/r. ``compose`` returns a new mapping in which targeted entries are fresh arrays W + s·B·A
and every other entry is the base array itself (read-only, shared). Base arrays are never written,
so unloading an adapter is simply dropping the reference to it.
"""

from __future__ import annotations

import hashlib
import io
from collections.abc import Mapping
from dataclasses import dataclass, field

import numpy as np


@dataclass
class LoRA:
    rank: int
    alpha: float
    factors: dict[str, tuple[np.ndarray, np.ndarray]] = field(default_factory=dict)  # name → (A (r×in), B (out×r))
    meta: dict = field(default_factory=dict)

    @property
    def scale(self) -> float:
        return self.alpha / max(self.rank, 1)

    def delta(self, name: str) -> np.ndarray | None:
        if name not in self.factors:
            return None
        a, b = self.factors[name]
        return self.scale * (b @ a)

    def to_bytes(self) -> bytes:
        buf = io.BytesIO()
        arrays = {"rank": np.int32(self.rank), "alpha": np.float32(self.alpha)}
        for k, (a, b) in self.factors.items():
            arrays[f"A__{k}"], arrays[f"B__{k}"] = a.astype(np.float32), b.astype(np.float32)
        np.savez(buf, **arrays)
        return buf.getvalue()

    @classmethod
    def from_bytes(cls, data: bytes) -> LoRA:
        with np.load(io.BytesIO(data)) as z:
            names = sorted({k[3:] for k in z.files if k.startswith("A__")})
            factors = {n: (z[f"A__{n}"].astype(np.float32), z[f"B__{n}"].astype(np.float32)) for n in names}
            return cls(int(z["rank"]), float(z["alpha"]), factors)


def init(base: Mapping[str, np.ndarray], targets: tuple[str, ...], rank: int = 4, alpha: float = 4.0, seed: int = 0) -> LoRA:
    """Standard LoRA init: A small random, B zero (the adapter starts as an exact no-op)."""
    rng = np.random.default_rng(seed)
    f = {}
    for n in targets:
        out_dim, in_dim = base[n].shape
        f[n] = (rng.normal(0, 1 / np.sqrt(in_dim), (rank, in_dim)).astype(np.float32), np.zeros((out_dim, rank), np.float32))
    return LoRA(rank, alpha, f)


def compose(base: Mapping[str, np.ndarray], adapter: LoRA | None) -> dict[str, np.ndarray]:
    """Per-request weights: base arrays shared as-is, targeted ones replaced by fresh W + ΔW."""
    if adapter is None:
        return dict(base)
    out = dict(base)
    for name in adapter.factors:
        out[name] = base[name] + adapter.delta(name)  # new array; base[name] untouched
    return out


def fingerprint(weights: Mapping[str, np.ndarray]) -> str:
    """SHA-256 over the exact bytes of every array (used to prove base weights never change)."""
    h = hashlib.sha256()
    for k in sorted(weights):
        h.update(k.encode())
        h.update(np.ascontiguousarray(weights[k]).tobytes())
    return h.hexdigest()
