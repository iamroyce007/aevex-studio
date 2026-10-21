"""LoRA training for ``DetailNet`` (numpy, base frozen): only adapter factors receive gradients.

Objective: restore a character's own UV skin detail from a degraded version of it (blurred wrinkle
band, attenuated pores) — a character-specific detail prior learned from the character's dataset.
With the test-fixture base this exercises the training infrastructure (splits, checkpoints, early
stopping, honest status); it is not presented as a trained de-aging model.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field

import numpy as np

from aevex.ml.adapters import lora, network
from aevex.ml.imaging import ops


@dataclass
class TrainConfig:
    rank: int = 4
    alpha: float = 4.0
    lr: float = 1e-2
    epochs: int = 20
    patience: int = 3
    batch: int = 4096
    max_samples: int = 60000
    seed: int = 0
    min_improvement: float = 0.02  # best val loss must beat the base model by ≥ 2 % to count as success


@dataclass
class TrainResult:
    adapter: lora.LoRA
    best_epoch: int
    history: list[dict] = field(default_factory=list)
    base_val: float = 0.0
    best_val: float = 0.0
    test: float | None = None
    base_test: float | None = None
    improved: bool = False


def degrade(mid: np.ndarray, fine: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    return ops.gauss(mid, 1.5) * 0.6, fine * 0.3 + rng.normal(0, 0.002, fine.shape).astype(np.float32)


def samples(frames: list[tuple[np.ndarray, np.ndarray, np.ndarray]], max_n: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """frames: (mid, fine, conf) UV maps → (X degraded neighbourhoods, Y clean centre targets)."""
    rng = np.random.default_rng(seed)
    xs, ys = [], []
    for mid, fine, conf in frames:
        dm, df = degrade(mid, fine, rng)
        x, idx = network.features(dm, df, conf > 0.5)
        y = np.stack([mid.ravel()[idx], fine.ravel()[idx]], 1).astype(np.float32) * 20.0
        xs.append(x)
        ys.append(y)
    if not xs:
        return np.zeros((0, network.IN), np.float32), np.zeros((0, network.OUT), np.float32)
    X, Y = np.concatenate(xs), np.concatenate(ys)
    if len(X) > max_n:
        keep = rng.choice(len(X), max_n, replace=False)
        X, Y = X[keep], Y[keep]
    return X, Y


def loss(weights: Mapping[str, np.ndarray], X: np.ndarray, Y: np.ndarray) -> float:
    if len(X) == 0:
        return float("nan")
    return float(np.mean((network.forward(weights, X) - Y) ** 2))


def _grads(base: Mapping[str, np.ndarray], ad: lora.LoRA, X: np.ndarray, Y: np.ndarray) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    w = lora.compose(base, ad)
    z1 = X @ w["w1"].T + w["b1"]
    h1 = np.tanh(z1)
    h2 = np.tanh(h1 @ w["w2"].T + w["b2"])
    y = X[:, [8, 17]] + 0.1 * (h2 @ w["w3"].T + w["b3"])
    dy = 2 * (y - Y) / y.size
    do = 0.1 * dy
    g = {"w3": do.T @ h2}
    dz2 = (do @ w["w3"]) * (1 - h2 * h2)
    g["w2"] = dz2.T @ h1
    dz1 = (dz2 @ w["w2"]) * (1 - h1 * h1)
    g["w1"] = dz1.T @ X
    s = ad.scale
    return {n: (s * b.T @ g[n], s * g[n] @ a.T) for n, (a, b) in ad.factors.items()}  # (dA, dB)


def train(base: Mapping[str, np.ndarray], train_xy, val_xy, test_xy=None, cfg: TrainConfig | None = None,
          on_epoch: Callable[[int, dict, lora.LoRA], None] | None = None,
          should_cancel: Callable[[], bool] | None = None) -> TrainResult:
    cfg = cfg or TrainConfig()
    (Xt, Yt), (Xv, Yv) = train_xy, val_xy
    if len(Xt) == 0 or len(Xv) == 0:
        raise ValueError("training needs non-empty train and validation splits")
    ad = lora.init(base, network.LAYERS, cfg.rank, cfg.alpha, cfg.seed)
    m = {n: (np.zeros_like(a), np.zeros_like(b)) for n, (a, b) in ad.factors.items()}
    v = {n: (np.zeros_like(a), np.zeros_like(b)) for n, (a, b) in ad.factors.items()}
    rng = np.random.default_rng(cfg.seed)
    base_val = loss(base, Xv, Yv)
    best = (base_val, -1, lora.LoRA(ad.rank, ad.alpha, {k: (a.copy(), b.copy()) for k, (a, b) in ad.factors.items()}))
    history, stale, step = [], 0, 0
    b1, b2, eps = 0.9, 0.999, 1e-8
    for epoch in range(cfg.epochs):
        if should_cancel and should_cancel():
            raise InterruptedError("training cancelled")
        order = rng.permutation(len(Xt))
        for i in range(0, len(order), cfg.batch):
            sel = order[i:i + cfg.batch]
            g = _grads(base, ad, Xt[sel], Yt[sel])
            step += 1
            for n, (ga, gb) in g.items():
                a, b = ad.factors[n]
                (ma, mb), (va, vb) = m[n], v[n]
                ma, mb = b1 * ma + (1 - b1) * ga, b1 * mb + (1 - b1) * gb
                va, vb = b2 * va + (1 - b2) * ga * ga, b2 * vb + (1 - b2) * gb * gb
                c1, c2 = 1 - b1 ** step, 1 - b2 ** step
                ad.factors[n] = (a - cfg.lr * (ma / c1) / (np.sqrt(va / c2) + eps), b - cfg.lr * (mb / c1) / (np.sqrt(vb / c2) + eps))
                m[n], v[n] = (ma, mb), (va, vb)
        w = lora.compose(base, ad)
        rec = {"epoch": epoch, "train": loss(w, Xt, Yt), "val": loss(w, Xv, Yv)}
        history.append(rec)
        if on_epoch:
            on_epoch(epoch, rec, ad)
        if rec["val"] < best[0] - 1e-9:
            best, stale = (rec["val"], epoch, lora.LoRA(ad.rank, ad.alpha, {k: (a.copy(), b.copy()) for k, (a, b) in ad.factors.items()})), 0
        else:
            stale += 1
            if stale >= cfg.patience:
                break
    best_val, best_epoch, best_ad = best
    res = TrainResult(best_ad, best_epoch, history, base_val, best_val,
                      improved=best_epoch >= 0 and best_val < base_val * (1 - cfg.min_improvement))
    if test_xy is not None and len(test_xy[0]):
        res.test = loss(lora.compose(base, best_ad), *test_xy)
        res.base_test = loss(base, *test_xy)
    return res
