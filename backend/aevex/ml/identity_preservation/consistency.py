"""Identity consistency *within one character's authorized references* (never external matching).

The character anchor is the mean embedding of user-confirmed frames, or otherwise the medoid of the
largest same-person cluster. Frames far from the anchor are flagged for review ("possibly a different
person"), not silently dropped. Embedding similarity is advisory: ageing, makeup and prosthetics
legitimately lower it, and a high similarity does not prove identity.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from aevex.ml.face.identity import SAME_PERSON_COSINE


@dataclass
class ConsistencyResult:
    anchor: np.ndarray | None
    scores: np.ndarray  # cosine to anchor per input embedding
    cluster: np.ndarray  # cluster id per embedding (-1 when unknown)
    flagged: np.ndarray  # bool: likely not the character
    method: str


def _clusters(emb: np.ndarray, thr: float) -> np.ndarray:
    """Greedy agglomeration on cosine similarity (adequate for a few hundred faces)."""
    n = len(emb)
    labels = -np.ones(n, np.int32)
    sims = emb @ emb.T
    cur = 0
    order = np.argsort(-sims.sum(1))  # most "central" first
    for i in order:
        if labels[i] >= 0:
            continue
        members = np.nonzero((sims[i] >= thr) & (labels < 0))[0]
        labels[members] = cur
        cur += 1
    return labels


FLAG_BELOW = 0.5  # similarity to the character anchor (a mean embedding), not a pairwise threshold


def check_consistency(embeddings: np.ndarray, confirmed: np.ndarray | None = None, *,
                      flag_below: float = FLAG_BELOW) -> ConsistencyResult:
    if len(embeddings) == 0:
        return ConsistencyResult(None, np.zeros(0), np.zeros(0, np.int32), np.zeros(0, bool), "empty")
    emb = embeddings / (np.linalg.norm(embeddings, axis=1, keepdims=True) + 1e-8)
    labels = _clusters(emb, SAME_PERSON_COSINE)
    if confirmed is not None and confirmed.any():
        anchor = emb[confirmed].mean(0)
        method = "confirmed_frames"
    else:
        big = np.bincount(labels).argmax()
        members = np.nonzero(labels == big)[0]
        sub = emb[members]
        medoid = members[np.argmax((sub @ sub.T).sum(1))]
        anchor = emb[labels == big].mean(0) if len(members) > 1 else emb[medoid]
        method = "largest_cluster"
    anchor = anchor / (np.linalg.norm(anchor) + 1e-8)
    scores = emb @ anchor
    med = float(np.median(scores))
    mad = float(np.median(np.abs(scores - med))) + 1e-3
    outlier = scores < med - max(0.15, 4 * mad)
    # Flag only when low in absolute terms AND an outlier for this character: ageing, makeup or lighting
    # lower similarity too, so flagged frames go to human review rather than being dropped.
    return ConsistencyResult(anchor, scores, labels, (scores < flag_below) & outlier, method)
