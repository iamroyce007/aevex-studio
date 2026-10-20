"""Reference frame selection: quality-ranked, identity-consistent and pose-diverse."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

POSE_BINS = [(-90, -25), (-25, -8), (-8, 8), (8, 25), (25, 90)]


@dataclass
class Candidate:
    id: str
    quality: float
    yaw: float
    pitch: float
    identity: float | None
    manual: bool | None  # True force-include, False force-exclude
    review: str = "unreviewed"


def select_frames(cands: list[Candidate], *, k: int = 24, min_quality: float = 0.05, min_identity: float = 0.25,
                  frontal_share: float = 0.5) -> set[str]:
    """Choose up to ``k`` frames: manual picks first, then best quality per pose bin (frontal-weighted)."""
    chosen = {c.id for c in cands if c.manual is True}
    pool = [c for c in cands if c.manual is None and c.review not in ("rejected", "wrong_identity")
            and c.quality >= min_quality and (c.identity is None or c.identity >= min_identity)]
    if len(chosen) >= k:
        return chosen
    budget = k - len(chosen)
    frontal_budget = int(round(budget * frontal_share))
    bins: dict[int, list[Candidate]] = {i: [] for i in range(len(POSE_BINS))}
    for c in pool:
        for i, (lo, hi) in enumerate(POSE_BINS):
            if lo <= c.yaw < hi:
                bins[i].append(c)
                break
    for b in bins.values():
        b.sort(key=lambda c: -c.quality)
    frontal = bins[2][:frontal_budget]
    chosen.update(c.id for c in frontal)
    rest = [b for i, b in bins.items() if i != 2]
    rest.append(bins[2][frontal_budget:])
    # round-robin across remaining bins for pose diversity
    while len(chosen) < k and any(rest):
        for b in rest:
            if b and len(chosen) < k:
                chosen.add(b.pop(0).id)
    return chosen


def quality_report(cands: list[Candidate]) -> dict:
    if not cands:
        return {"frames": 0}
    q = np.array([c.quality for c in cands])
    ident = np.array([c.identity for c in cands if c.identity is not None])
    return {
        "frames": len(cands),
        "quality_p50": round(float(np.median(q)), 4),
        "quality_p90": round(float(np.percentile(q, 90)), 4),
        "usable": int((q >= 0.05).sum()),
        "pose_bins": {f"{lo}..{hi}": sum(1 for c in cands if lo <= c.yaw < hi) for lo, hi in POSE_BINS},
        "identity_p10": round(float(np.percentile(ident, 10)), 4) if len(ident) else None,
        "possible_other_person": int((ident < 0.25).sum()) if len(ident) else 0,
    }
