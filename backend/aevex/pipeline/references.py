"""Reference jobs: analyse uploaded historical media, refresh character identity, auto-select frames."""

from __future__ import annotations

import io

import cv2
import numpy as np
from sqlalchemy import select

from aevex.core.audit import audit
from aevex.core.db import session_scope
from aevex.core.storage import get_storage
from aevex.ml import features
from aevex.ml.identity_preservation.consistency import check_consistency
from aevex.ml.reference_analysis.analyzer import ReferenceAnalyzer
from aevex.ml.reference_selection.ranking import Candidate, quality_report, select_frames
from aevex.models import Character, MediaAsset, ReferenceFrame, ReferenceMedia
from aevex.services.consent import require_consent
from aevex.services.jobs import JobCancelled, JobContext, job_handler
from aevex.services.media_ingestion.probe import MediaInfo

features.register("reference.ingest", "available")
features.register("reference.frame_ranking", "available", models=("mediapipe_face_landmarker", "opencv_yunet"))
features.register("reference.identity_consistency", "available", models=("opencv_sface",))


def _jpeg(img: np.ndarray, q: int = 92) -> bytes:
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])
    return buf.tobytes()


def identity_index_key(character_id: str) -> str:
    return f"characters/{character_id}/identity/index.npz"


def _load_index(character_id: str) -> dict[str, np.ndarray]:
    st = get_storage()
    key = identity_index_key(character_id)
    if not st.exists(key):
        return {}
    with np.load(io.BytesIO(st.get_bytes(key))) as z:
        return {str(fid): z["embeddings"][i] for i, fid in enumerate(z["frame_ids"])}


def _save_index(character_id: str, index: dict[str, np.ndarray]) -> None:
    st = get_storage()
    key = identity_index_key(character_id)
    if not index:
        st.delete(key)
        return
    ids = sorted(index)
    buf = io.BytesIO()
    np.savez_compressed(buf, frame_ids=np.array(ids), embeddings=np.stack([index[i] for i in ids]).astype(np.float32))
    st.put_bytes(key, buf.getvalue(), encrypt=True)


def refresh_character(character_id: str) -> dict:
    """Recompute identity consistency and automatic frame selection for a whole character."""
    index = _load_index(character_id)
    with session_scope() as db:
        frames = db.scalars(select(ReferenceFrame).where(ReferenceFrame.character_id == character_id)).all()
        live = {f.id for f in frames}
        index = {k: v for k, v in index.items() if k in live}
        with_emb = [f for f in frames if f.id in index]
        result = None
        if with_emb:
            emb = np.stack([index[f.id] for f in with_emb])
            confirmed = np.array([f.review_status == "confirmed" for f in with_emb])
            result = check_consistency(emb, confirmed)
            for f, s, c in zip(with_emb, result.scores, result.cluster):
                f.identity_score = round(float(s), 4)
                f.identity_cluster = int(c)
        refs = {r.id: r for r in db.scalars(select(ReferenceMedia).where(ReferenceMedia.character_id == character_id))}
        by_profile: dict[str | None, list[ReferenceFrame]] = {}
        for f in frames:
            ref = refs.get(f.reference_id)
            if ref is not None and ref.kind != "voice":
                by_profile.setdefault(ref.age_profile_id, []).append(f)
        report = {}
        for pid, group in by_profile.items():
            cands = [Candidate(f.id, f.quality, f.pose.get("yaw", 0.0), f.pose.get("pitch", 0.0), f.identity_score,
                               f.selected, f.review_status) for f in group]
            chosen = select_frames(cands)
            for f in group:
                f.auto_selected = f.id in chosen
            report[pid or "unassigned"] = quality_report(cands)
    _save_index(character_id, index)
    return {"identity_method": result.method if result else None, "profiles": report}


def analyze_reference_inline(rid: str, *, user_id: str | None = None, on_progress=None, should_cancel=None,
                             refresh: bool = True) -> dict:
    """Analyse one reference (photo/video): detect, rank, align, embed, store encrypted frames."""
    with session_scope() as db:
        ref = db.get(ReferenceMedia, rid)
        if ref is None:
            raise JobCancelled()
        cid = ref.character_id
        require_consent(db, cid, "face_reference")  # enforced in the worker, not only the API
        from aevex.services.rights import check

        dec = check(db, ref.asset_id, "view_analyze")
        if dec.status == "not_permitted":
            raise PermissionError(f"analysis not permitted: {dec.reason}")
        asset = db.get(MediaAsset, ref.asset_id)
        key, info_d, kind = asset.storage_key, asset.media_info, ref.kind
        ref.status = "analyzing"
        old = db.scalars(select(ReferenceFrame).where(ReferenceFrame.reference_id == rid)).all()
        old_ids = [f.id for f in old]
        for f in old:
            db.delete(f)
    st = get_storage()
    st.delete_prefix(f"characters/{cid}/references/{rid}/frames/")
    if kind == "voice":
        raise ValueError("voice references are analysed by the voice engine")
    info = MediaInfo.from_dict(info_d) if info_d else None
    analyzer = ReferenceAnalyzer()
    progress = on_progress or (lambda f: None)
    try:
        with st.local_copy(key) as local:
            if info is not None and info.kind == "video":
                faces = analyzer.analyze_video(local, info, on_progress=lambda f: progress(0.85 * f), should_cancel=should_cancel)
            else:
                faces = analyzer.analyze_still(local)
    except InterruptedError:
        raise JobCancelled()
    index = _load_index(cid)
    for fid in old_ids:
        index.pop(fid, None)
    rows: list[tuple[ReferenceFrame, np.ndarray | None]] = []
    for n, f in enumerate(faces):  # write encrypted artifacts first; no DB transaction is open here
        prefix = f"characters/{cid}/references/{rid}/frames/{n:05d}"
        crop_key, thumb_key, data_key = f"{prefix}_crop.jpg", f"{prefix}_thumb.jpg", f"{prefix}.npz"
        st.put_bytes(crop_key, _jpeg(f.crop, 95), encrypt=True)
        st.put_bytes(thumb_key, _jpeg(cv2.resize(f.crop, (160, 160), interpolation=cv2.INTER_AREA), 88), encrypt=True)
        buf = io.BytesIO()
        np.savez_compressed(buf, landmarks=f.landmarks.astype(np.float32), landmarks_crop=f.landmarks_crop,
                            blendshapes=f.blendshapes.astype(np.float32),
                            embedding=f.embedding if f.embedding is not None else np.zeros(0, np.float32))
        st.put_bytes(data_key, buf.getvalue(), encrypt=True)
        rows.append((ReferenceFrame(reference_id=rid, character_id=cid, frame_index=f.frame_index, time_s=f.time_s,
                                    face_index=n, track_index=f.track, quality=round(f.score, 5), metrics=f.quality.to_dict(),
                                    pose=f.pose, bbox=f.bbox, crop_key=crop_key, thumb_key=thumb_key, data_key=data_key),
                     f.embedding))
        if n % 10 == 0:
            progress(0.85 + 0.12 * n / max(len(faces), 1))
    with session_scope() as db:
        for row, emb in rows:
            db.add(row)
            db.flush()
            if emb is not None:
                index[row.id] = emb
        ref = db.get(ReferenceMedia, rid)
        ref.status = "ready"
        tracks = sorted({f.track for f in faces})
        ref.analysis = {"faces_kept": len(faces), "tracks": len(tracks),
                        "best_quality": round(max((f.score for f in faces), default=0.0), 4),
                        "median_face_px": round(float(np.median([f.quality.face_px for f in faces])), 1) if faces else 0.0,
                        "warnings": _warnings(faces)}
        audit(db, "reference.analyzed", "reference_media", rid, actor_id=user_id, character_id=cid,
              details={"faces_kept": len(faces)}, commit=False)
    _save_index(cid, index)
    summary = refresh_character(cid) if refresh else {}
    return {"faces_kept": len(faces), "character": summary}


@job_handler("reference_analyze", queue="vision")
def analyze_reference(ctx: JobContext) -> dict:
    ctx.stage("Detecting, ranking and aligning faces", 0.0, 1.0)
    try:
        return analyze_reference_inline(ctx.params["reference_id"], user_id=ctx.user_id, on_progress=ctx.progress,
                                        should_cancel=ctx.cancel_requested)
    except Exception:
        with session_scope() as db:
            ref = db.get(ReferenceMedia, ctx.params["reference_id"])
            if ref is not None and ref.status == "analyzing":
                ref.status = "failed"
        raise


def _warnings(faces) -> list[str]:
    w = []
    if not faces:
        w.append("no usable faces were found")
        return w
    px = np.median([f.quality.face_px for f in faces])
    if px < 40:
        w.append(f"faces are small (median inter-ocular {px:.0f}px): fine texture features will be low-confidence")
    if np.median([f.quality.sharpness for f in faces]) < 30:
        w.append("footage is soft/blurry: wrinkle and pore measurements will be low-confidence")
    return w


@job_handler("character_refresh", queue="vision")
def refresh_job(ctx: JobContext) -> dict:
    return refresh_character(ctx.character_id)


def character_exists(character_id: str) -> bool:
    with session_scope() as db:
        c = db.get(Character, character_id)
        return c is not None and c.status == "active"
