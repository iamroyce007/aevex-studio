"""Skin-mark detection job: detect on several high-quality frames, keep marks that persist, anchor to the mesh."""

from __future__ import annotations

import numpy as np
from sqlalchemy import delete, select

from aevex.core.db import session_scope
from aevex.ml.face.segmenter import head_crop_box, shared_segmenter
from aevex.ml.feature_tracking.anchors import anchor_point, locate
from aevex.ml.face.regions import FaceRegions
from aevex.ml.skin_marks.detect import detect_marks
from aevex.models import MediaAsset, Project, SkinFeature
from aevex.pipeline.analysis_store import load_analysis
from aevex.schemas.edit import EditDocument
from aevex.services.frame_store import get_frame
from aevex.services.jobs import JobContext, job_handler
from aevex.services.media_ingestion.probe import MediaInfo


def pick_frames(a, track: int, k: int = 4) -> list[int]:
    idx = np.nonzero(a.obs_track == track)[0]
    if len(idx) == 0:
        return []
    order = idx[np.argsort(-a.obs_quality[idx])]
    chosen: list[int] = []
    min_gap = max(int(a.frame_count / (k * 3)), 5)
    for i in order:
        f = int(a.obs_frame[i])
        if all(abs(f - c) >= min_gap for c in chosen):
            chosen.append(f)
        if len(chosen) >= k:
            break
    return chosen


def detect_for_track(a, asset: MediaAsset, track: int) -> list[dict]:
    info = MediaInfo.from_dict(asset.media_info)
    frames = pick_frames(a, track)
    per_frame: list[list[dict]] = []
    ref_lm = None
    seg_model = shared_segmenter()
    for f in frames:
        img = get_frame(asset.storage_key, info, float(a.frame_times[f]), depth=8)
        h, w = img.shape[:2]
        i = a.observation(f, track)
        lm = a.landmarks_px(i, w, h)
        seg = seg_model.segment(img, head_crop_box(lm, w, h)) if seg_model else None
        R = FaceRegions(img.shape, lm, seg)
        R.attach_image(img)
        x0, y0, x1, y1 = R.roi
        found = []
        for m in detect_marks(img[y0:y1, x0:x1], R.full("face_skin"), R.iod_full):
            anchor = anchor_point(np.array([m.x + x0, m.y + y0]), lm)
            found.append({"anchor": anchor, "radius_rel": m.radius / R.iod_full, "kind": m.kind, "confidence": m.confidence,
                          "identity_defining": m.identity_defining, "descriptor": m.descriptor, "frame": f})
        per_frame.append(found)
        if ref_lm is None:
            ref_lm = lm
    if ref_lm is None:
        return []
    # cluster in the reference frame's geometry; require support from ≥ 2 frames when several were analysed
    iod = float(np.linalg.norm(ref_lm[33, :2] - ref_lm[263, :2]))
    pts = [(fi, m, locate(m["anchor"], ref_lm)[0]) for fi, ms in enumerate(per_frame) for m in ms]
    clusters: list[list[tuple]] = []
    for item in sorted(pts, key=lambda t: -t[1]["confidence"]):
        for c in clusters:
            if np.linalg.norm(c[0][2] - item[2]) < max(0.6 * c[0][1]["radius_rel"] * iod, 0.015 * iod):
                c.append(item)
                break
        else:
            clusters.append([item])
    need = 2 if len(per_frame) >= 2 else 1
    out = []
    for c in clusters:
        frames_hit = {fi for fi, _, _ in c}
        if len(frames_hit) < need:
            continue
        best = c[0][1]
        kinds = [m["kind"] for _, m, _ in c]
        best = {**best, "kind": max(set(kinds), key=kinds.count), "support": len(frames_hit),
                "identity_defining": any(m["identity_defining"] for _, m, _ in c)}
        out.append(best)
    return out


@job_handler("detect_marks", queue="vision")
def detect_marks_job(ctx: JobContext) -> dict:
    with session_scope() as db:
        project = db.get(Project, ctx.project_id)
        doc = EditDocument.model_validate(project.edit_document or {})
        tracks = ctx.params.get("tracks") or doc.targets.track_ids
        asset = db.get(MediaAsset, project.source_asset_id if ctx.params.get("source", True) else project.proxy_asset_id)
        db.expunge(asset)
        akey = project.analysis_key
    a = load_analysis(akey)
    results = {}
    ctx.stage("Detecting skin marks", 0.0, 1.0)
    for n, track in enumerate(tracks):
        marks = detect_for_track(a, asset, track)
        with session_scope() as db:
            db.execute(delete(SkinFeature).where(SkinFeature.project_id == ctx.project_id, SkinFeature.track_index == track,
                                                 SkinFeature.source == "auto"))
            for m in marks:
                db.add(SkinFeature(project_id=ctx.project_id, track_index=track, kind=m["kind"], source="auto", anchor=m["anchor"],
                                   radius_rel=float(m["radius_rel"]), detected_frame=int(m["frame"]), confidence=float(m["confidence"]),
                                   identity_defining=bool(m["identity_defining"]), descriptor={**m["descriptor"], "support": m["support"]}))
        results[str(track)] = len(marks)
        ctx.progress((n + 1) / len(tracks))
    return {"marks": results}


def features_for_project(project_id: str) -> list[dict]:
    with session_scope() as db:
        rows = db.scalars(select(SkinFeature).where(SkinFeature.project_id == project_id)).all()
        return [{"id": r.id, "track_index": r.track_index, "kind": r.kind, "anchor": r.anchor, "radius_rel": r.radius_rel,
                 "identity_defining": r.identity_defining, "corrections": r.corrections or [], "source": r.source,
                 "confidence": r.confidence} for r in rows]
