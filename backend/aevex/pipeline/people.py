"""People in a clip: face tracks grouped by identity and ranked by how prominent they are on screen.

The tracker starts a new track whenever it loses a face (shot cuts, occlusion, turning away), so one
person is usually split across many tracks, and crowds add many small, brief faces. Tracks are grouped
by average-linkage clustering of their SFace identity embeddings; two tracks seen in the same frame are
never grouped (they are different people). Prominence is screen time × face area, so the people the
clip is about come first and background faces can be tucked away.
"""

from __future__ import annotations

import numpy as np

from aevex.pipeline.analysis_store import Analysis

SAME_PERSON = 0.36  # SFace cosine similarity (OpenCV's recommended verification threshold is 0.363)
MAIN_SHARE = 0.04  # a person is "main" with at least this share of the top person's prominence
MAX_MAIN = 12


def _co_occurring(analysis: Analysis, ids: list[int]) -> np.ndarray:
    pos = {t: i for i, t in enumerate(ids)}
    co = np.zeros((len(ids), len(ids)), bool)
    frames, tracks = analysis.obs_frame, analysis.obs_track
    order = np.argsort(frames, kind="stable")
    frames, tracks = frames[order], tracks[order]
    bounds = np.flatnonzero(np.diff(frames)) + 1
    for group in np.split(tracks, bounds):
        if len(group) > 1:
            idx = [pos[int(t)] for t in group if int(t) in pos]
            for a in idx:
                co[a, idx] = True
    np.fill_diagonal(co, False)
    return co


def _cluster(emb: np.ndarray, co: np.ndarray, threshold: float) -> list[list[int]]:
    """Average-linkage agglomeration with cannot-link constraints. Returns lists of row indices."""
    n = len(emb)
    sims = emb @ emb.T
    total = sims.copy()  # sum of pairwise similarities between clusters
    size = np.ones(n)
    blocked = co.copy()
    alive = np.ones(n, bool)
    members = [[i] for i in range(n)]
    while True:
        avg = total / np.outer(size, size)
        avg[~alive, :] = -np.inf
        avg[:, ~alive] = -np.inf
        avg[blocked] = -np.inf
        np.fill_diagonal(avg, -np.inf)
        i, j = np.unravel_index(int(np.argmax(avg)), avg.shape)
        if avg[i, j] < threshold:
            break
        total[i, :] += total[j, :]
        total[:, i] += total[:, j]
        size[i] += size[j]
        blocked[i, :] |= blocked[j, :]
        blocked[:, i] |= blocked[:, j]
        alive[j] = False
        members[i] += members[j]
    return [members[i] for i in range(n) if alive[i]]


def suggest_people(analysis: Analysis, tracks: list[dict], fps: float = 25.0) -> list[dict]:
    """Group ``tracks`` (dicts with track_index, num_frames, mean_face_px) into people, most prominent first."""
    info = {int(t["track_index"]): t for t in tracks}
    ids_all = analysis.extra.get("x_track_ids")
    emb_all = analysis.extra.get("x_track_embeddings")
    with_emb = [int(t) for t in ids_all] if ids_all is not None else []
    with_emb = [t for t in with_emb if t in info]
    groups: list[list[int]] = []
    if len(with_emb) > 1:
        row = {int(t): i for i, t in enumerate(ids_all)}
        emb = np.stack([emb_all[row[t]] for t in with_emb]).astype(np.float64)
        emb /= np.linalg.norm(emb, axis=1, keepdims=True) + 1e-8
        groups = [[with_emb[i] for i in g] for g in _cluster(emb, _co_occurring(analysis, with_emb), SAME_PERSON)]
    else:
        groups = [[t] for t in with_emb]
    groups += [[t] for t in info if t not in set(with_emb)]

    def prominence(t: int) -> float:
        return float(info[t]["num_frames"]) * float(info[t].get("mean_face_px") or 0) ** 2

    people = []
    for g in groups:
        g = sorted(g, key=prominence, reverse=True)
        people.append({"tracks": g, "cover": g[0], "frames": int(sum(info[t]["num_frames"] for t in g)),
                       "prominence": sum(prominence(t) for t in g)})
    people.sort(key=lambda p: p["prominence"], reverse=True)
    top = people[0]["prominence"] if people and people[0]["prominence"] > 0 else 1.0
    min_frames = max(12, int(round(0.75 * fps)))
    for rank, p in enumerate(people):
        p["prominence"] = round(p["prominence"] / top, 4)
        p["main"] = rank < MAX_MAIN and p["prominence"] >= MAIN_SHARE and p["frames"] >= min_frames
    return people


def initial_people(suggested: list[dict], targets: list[int] | None = None) -> list[dict]:
    """Edit-document ``people`` from a suggestion: main people only, named in order of prominence.
    With existing targets, the people containing them are edited; otherwise only the most prominent."""
    out = []
    for p in suggested:
        if not p["main"] and not (targets and set(p["tracks"]) & set(targets)):
            continue
        edit = bool(set(p["tracks"]) & set(targets)) if targets else not out
        out.append({"id": f"p{len(out) + 1}", "name": f"Person {len(out) + 1}", "tracks": p["tracks"], "edit": edit})
    return out
