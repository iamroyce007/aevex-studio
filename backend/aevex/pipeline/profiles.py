"""Age-profile models: build from a profile's approved references, load (consent-checked) for edits.

Build inputs are only the profile's own reference frames that are selected (manually or
automatically), not rejected or flagged as another identity, and of natural styling: makeup,
prosthetic and digitally altered references are excluded, 'unknown' styling counts half. The model
is stored encrypted under the character's storage prefix, so deleting the character deletes it.
"""

from __future__ import annotations

import io
import threading
from collections import OrderedDict
from dataclasses import dataclass
from datetime import datetime, timezone

import cv2
import numpy as np
from sqlalchemy import select

from aevex.core.audit import audit
from aevex.core.db import session_scope
from aevex.core.storage import get_storage
from aevex.ml.face_deaging.profile import ProfileBuilder, ProfileModel
from aevex.models import AgeProfile, Character, ReferenceFrame, ReferenceMedia
from aevex.schemas.edit import EditDocument
from aevex.services.consent import ConsentError, require_consent
from aevex.services.jobs import JobCancelled, JobContext, job_handler

STYLING_WEIGHT = {"natural": 1.0, "unknown": 0.5}  # makeup / prosthetic / digital: excluded
MIN_IDENTITY = 0.45


@dataclass
class LoadedProfile:
    id: str
    character_id: str
    age: float | None
    model: ProfileModel


def model_key(character_id: str, profile_id: str) -> str:
    return f"characters/{character_id}/profiles/{profile_id}/model.npz"


def usable_frames(db, profile_id: str) -> tuple[list[tuple[ReferenceFrame, float]], dict[str, int]]:
    refs = db.scalars(select(ReferenceMedia).where(ReferenceMedia.age_profile_id == profile_id,
                                                   ReferenceMedia.kind != "voice")).all()
    from aevex.services.rights import check

    out, skipped = [], {"styling": 0, "not_selected": 0, "review": 0, "identity": 0, "rights": 0}
    for ref in refs:
        sw = STYLING_WEIGHT.get(ref.styling)
        rights_ok = check(db, ref.asset_id, "reference_storage").status != "not_permitted"
        frames = db.scalars(select(ReferenceFrame).where(ReferenceFrame.reference_id == ref.id)).all()
        for f in frames:
            if not rights_ok:
                skipped["rights"] += 1
            elif sw is None:
                skipped["styling"] += 1
            elif f.review_status in ("rejected", "wrong_identity"):
                skipped["review"] += 1
            elif not (f.selected is True or (f.selected is None and f.auto_selected)):
                skipped["not_selected"] += 1
            elif f.identity_score is not None and f.identity_score < MIN_IDENTITY and f.review_status != "confirmed":
                skipped["identity"] += 1
            else:
                out.append((f, sw * max(float(f.quality), 0.05)))
    return out, skipped


def build_profile_inline(profile_id: str, *, user_id: str | None = None, on_progress=None, should_cancel=None) -> dict:
    progress = on_progress or (lambda f: None)
    with session_scope() as db:
        prof = db.get(AgeProfile, profile_id)
        if prof is None:
            raise JobCancelled()
        cid = prof.character_id
        require_consent(db, cid, "face_reference")  # enforced in the worker, not only the API
        frames, skipped = usable_frames(db, profile_id)
        items = [(f.crop_key, f.data_key, w, dict(f.pose or {})) for f, w in sorted(frames, key=lambda fw: -fw[1])]
        prof.status = "building"
    st = get_storage()
    builder = ProfileBuilder()
    used = 0
    try:
        for n, (crop_key, data_key, w, pose) in enumerate(items):
            if should_cancel and should_cancel():
                raise JobCancelled()
            crop = cv2.imdecode(np.frombuffer(st.get_bytes(crop_key), np.uint8), cv2.IMREAD_COLOR)
            with np.load(io.BytesIO(st.get_bytes(data_key))) as z:
                lm_src, lm_crop = z["landmarks"], z["landmarks_crop"]
            # depth in crop pixels: the crop is a similarity transform of the source frame
            s = np.linalg.norm(lm_crop[263] - lm_crop[33]) / max(np.linalg.norm(lm_src[263, :2] - lm_src[33, :2]), 1e-6)
            lm = np.column_stack([lm_crop[:, :2], lm_src[:, 2] * s]).astype(np.float32)
            used += builder.add(crop, lm, weight=w, yaw=pose.get("yaw", 0.0), pitch=pose.get("pitch", 0.0))
            progress(0.9 * (n + 1) / max(len(items), 1))
        model = builder.finish()
    except (ValueError, JobCancelled) as exc:
        with session_scope() as db:
            prof = db.get(AgeProfile, profile_id)
            if prof is not None:
                prof.status = "failed" if isinstance(exc, ValueError) else "empty"
                prof.features = {**(prof.features or {}), "error": str(exc) if isinstance(exc, ValueError) else "cancelled",
                                 "skipped": skipped}
        raise
    key = model_key(cid, profile_id)
    st.put_bytes(key, model.to_bytes(), encrypt=True)
    face = uv_face_area()
    summary = {"version": 1, "n_frames": used, "candidates": len(items), "skipped": skipped,
               "coverage": round(float((model.conf[face] > 0.5).mean()), 4), "stats": model.stats,
               "has_shape": model.shape is not None, "built_at": datetime.now(timezone.utc).isoformat()}
    with session_scope() as db:
        prof = db.get(AgeProfile, profile_id)
        kept = {k: v for k, v in (prof.features or {}).items() if k == "eye_exclusions"}  # the user's choices survive rebuilds
        prof.features, prof.features_key, prof.status = {**summary, **kept}, key, "ready"
        audit(db, "age_profile.built", "age_profile", profile_id, actor_id=user_id, character_id=cid,
              details={"n_frames": used, "coverage": summary["coverage"]}, commit=False)
    evict_profile(profile_id)
    try:  # the eye model is part of the profile, but a failure there must not fail the appearance model
        from aevex.pipeline.eyes import build_eye_model

        summary["eyes"] = build_eye_model(profile_id, user_id=user_id)["coverage"]
    except (ValueError, np.linalg.LinAlgError) as exc:
        with session_scope() as db:
            prof = db.get(AgeProfile, profile_id)
            prof.features = {**(prof.features or {}), "eyes": {"error": str(exc)}}
    progress(1.0)
    return summary


def uv_face_area() -> np.ndarray:
    from aevex.ml.face_deaging.uv import uv_raster

    return uv_raster().tri >= 0


@job_handler("build_age_profile", queue="vision")
def build_profile_job(ctx: JobContext) -> dict:
    ctx.stage("Building age profile from approved references", 0.0, 1.0)
    return build_profile_inline(ctx.params["profile_id"], user_id=ctx.user_id, on_progress=ctx.progress,
                                should_cancel=ctx.cancel_requested)


# ------------------------------------------------------------------------------------- loading
_cache: OrderedDict[tuple[str, str], LoadedProfile] = OrderedDict()
_lock = threading.Lock()
CACHE_SIZE = 8


def evict_profile(profile_id: str) -> None:
    with _lock:
        for k in [k for k in _cache if k[0] == profile_id]:
            del _cache[k]


def evict_character(character_id: str) -> None:
    with _lock:
        for k in [k for k, v in _cache.items() if v.character_id == character_id]:
            del _cache[k]


def profile_ids(doc: EditDocument) -> list[str]:
    """Profiles used by the shared edits or by any person's own edits."""
    ids: list[str] = []
    for mods in [doc.modules] + [p.modules for p in doc.people or () if p.modules is not None]:
        st = mods.get("reference")
        if st is None or not st.enabled:
            continue
        ids += [str(st.params.get(k)) for k in ("age_profile", "secondary_profile")
                if isinstance(st.params.get(k), str) and st.params.get(k)]
    return list(dict.fromkeys(ids))


def load_profiles(doc: EditDocument, notes: list[str] | None = None, project_id: str | None = None) -> dict[str, LoadedProfile]:
    """Profiles referenced by ``doc`` that are ready and whose character has active face-reference consent.
    Consent is re-checked on every load, so revocation takes effect for the next render or preview.
    Generated references (``gen-…``) belong to one project and are loaded only for that project."""
    out: dict[str, LoadedProfile] = {}
    notes = notes if notes is not None else []
    for pid in profile_ids(doc):
        if pid.startswith("gen-"):
            from aevex.pipeline.generative import load_generated

            g = load_generated(pid, project_id, notes)
            if g is not None:
                out[pid] = g
            continue
        with session_scope() as db:
            prof = db.get(AgeProfile, pid)
            if prof is None or prof.status != "ready" or not prof.features_key:
                notes.append(f"age profile {pid} is not ready")
                continue
            ch = db.get(Character, prof.character_id)
            if ch is None or ch.status != "active":
                notes.append(f"age profile {pid}: character unavailable")
                continue
            try:
                require_consent(db, prof.character_id, "face_reference")
            except ConsentError as exc:
                notes.append(f"age profile {pid}: {exc}")
                continue
            key, cid, age, stats = prof.features_key, prof.character_id, prof.approx_age, (prof.features or {}).get("stats", {})
        ck = (pid, key)
        with _lock:
            hit = _cache.get(ck)
            if hit is not None:
                _cache.move_to_end(ck)
        if hit is None:
            hit = LoadedProfile(pid, cid, age, ProfileModel.from_bytes(get_storage().get_bytes(key), stats))
            with _lock:
                _cache[ck] = hit
                while len(_cache) > CACHE_SIZE:
                    _cache.popitem(last=False)
        out[pid] = hit
    return out
