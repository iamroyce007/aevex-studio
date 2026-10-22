"""Character registry, consent records, members, age profiles, deletion."""

from __future__ import annotations

from fastapi import APIRouter, Depends, File, Form, HTTPException, Request, UploadFile
from pydantic import BaseModel
from sqlalchemy import func, or_, select
from sqlalchemy.orm import Session

from aevex.api.deps import asset_url
from aevex.core.audit import audit
from aevex.core.db import get_db
from aevex.core.security import character_role, get_current_user, require_character
from aevex.models import (
    AgeProfile,
    AuditEvent,
    Character,
    CharacterMember,
    ConsentRecord,
    MediaAsset,
    ReferenceFrame,
    ReferenceMedia,
    User,
)
from aevex.schemas.characters import AgeProfileCreate, CharacterCreate, CharacterOut, CharacterPatch, ConsentCreate, MemberAdd
from aevex.services.consent import SCOPES, active_consent

router = APIRouter(tags=["characters"])


def _ip(request: Request) -> str | None:
    return request.client.host if request.client else None


def character_out(db: Session, c: Character, user: User) -> CharacterOut:
    counts = {
        "references": int(db.scalar(select(func.count()).select_from(ReferenceMedia).where(ReferenceMedia.character_id == c.id)) or 0),
        "frames": int(db.scalar(select(func.count()).select_from(ReferenceFrame).where(ReferenceFrame.character_id == c.id)) or 0),
        "age_profiles": int(db.scalar(select(func.count()).select_from(AgeProfile).where(AgeProfile.character_id == c.id)) or 0),
    }
    return CharacterOut(
        id=c.id, display_name=c.display_name, description=c.description, birth_date=c.birth_date,
        birth_date_source=c.birth_date_source, retention_days=c.retention_days,
        identity_preservation=c.identity_preservation, status=c.status, created_at=c.created_at,
        role=character_role(db, c, user) or "viewer",
        consent={s: active_consent(db, c.id, s) is not None for s in SCOPES}, counts=counts,
    )


@router.get("/characters", response_model=list[CharacterOut])
def list_characters(user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    q = select(Character).where(Character.status == "active").order_by(Character.created_at.desc())
    if not user.is_admin:
        mine = select(CharacterMember.character_id).where(CharacterMember.user_id == user.id)
        q = q.where(or_(Character.owner_id == user.id, Character.id.in_(mine)))
    return [character_out(db, c, user) for c in db.scalars(q).all()]


@router.post("/characters", response_model=CharacterOut, status_code=201)
def create_character(body: CharacterCreate, request: Request, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    c = Character(owner_id=user.id, **body.model_dump())
    db.add(c)
    db.commit()
    audit(db, "character.created", "character", c.id, actor_id=user.id, character_id=c.id, ip=_ip(request))
    return character_out(db, c, user)


@router.get("/characters/{character_id}", response_model=CharacterOut)
def get_character(character_id: str, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    return character_out(db, require_character(db, character_id, user), user)


@router.patch("/characters/{character_id}", response_model=CharacterOut)
def patch_character(character_id: str, body: CharacterPatch, request: Request, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    c = require_character(db, character_id, user, "editor")
    data = body.model_dump(exclude_unset=True)
    if data.get("birth_date") and not (data.get("birth_date_source") or c.birth_date_source):
        raise HTTPException(422, "birth_date_source is required with a birth date")
    for k, v in data.items():
        setattr(c, k, v)
    db.commit()
    audit(db, "character.updated", "character", c.id, actor_id=user.id, character_id=c.id, details={"fields": list(data)}, ip=_ip(request))
    if "birth_date" in data:
        _reassign_age_groups(db, c)
    return character_out(db, c, user)


@router.post("/characters/{character_id}/members", status_code=201)
def add_member(character_id: str, body: MemberAdd, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    c = require_character(db, character_id, user, "owner")
    member = db.scalar(select(User).where(User.email == body.email))
    if member is None:
        raise HTTPException(404, "user not found")
    row = db.scalar(select(CharacterMember).where(CharacterMember.character_id == c.id, CharacterMember.user_id == member.id))
    if row is None:
        row = CharacterMember(character_id=c.id, user_id=member.id, role=body.role)
        db.add(row)
    else:
        row.role = body.role
    db.commit()
    audit(db, "character.member_set", "character", c.id, actor_id=user.id, character_id=c.id, details={"user": member.id, "role": body.role})
    return {"user_id": member.id, "role": body.role}


# ---------------------------------------------------------------- consent
@router.get("/characters/{character_id}/consents")
def list_consents(character_id: str, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    c = require_character(db, character_id, user)
    out = []
    for r in db.scalars(select(ConsentRecord).where(ConsentRecord.character_id == c.id).order_by(ConsentRecord.created_at.desc())):
        doc = db.get(MediaAsset, r.document_asset_id) if r.document_asset_id else None
        out.append({"id": r.id, "scopes": r.scopes, "subject_name": r.subject_name, "rights_holder": r.rights_holder,
                    "attestation": r.attestation, "status": r.status, "valid_from": r.valid_from, "valid_until": r.valid_until,
                    "revoked_at": r.revoked_at, "notes": r.notes, "document_url": asset_url(doc, user) if doc else None})
    return out


@router.post("/characters/{character_id}/consents", status_code=201)
def create_consent(character_id: str, request: Request, payload: str = Form(...), document: UploadFile | None = File(None),
                   user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    """Record an authorization. ``payload`` is a ConsentCreate JSON; ``document`` an optional signed release."""
    import json
    import tempfile
    from pathlib import Path

    from aevex.core.config import get_settings
    from aevex.services.assets import store_asset

    c = require_character(db, character_id, user, "owner")
    body = ConsentCreate.model_validate(json.loads(payload))
    rec = ConsentRecord(character_id=c.id, scopes=list(body.scopes), subject_name=body.subject_name,
                        rights_holder=body.rights_holder, attested_by_id=user.id, attestation=body.attestation,
                        valid_until=body.valid_until, notes=body.notes)
    db.add(rec)
    db.flush()
    if document is not None:
        suffix = Path(document.filename or "release.pdf").suffix or ".pdf"
        with tempfile.NamedTemporaryFile(dir=get_settings().scratch_dir, suffix=suffix, delete=False) as tmp:
            while chunk := document.file.read(1 << 20):
                tmp.write(chunk)
        try:
            asset = store_asset(db, path=tmp.name, key=f"characters/{c.id}/consent/{rec.id}{suffix}", kind="consent_document",
                                owner_id=user.id, character_id=c.id, filename=document.filename or f"release{suffix}",
                                sensitive=True, commit=False)
        finally:
            Path(tmp.name).unlink(missing_ok=True)
        rec.document_asset_id = asset.id
    db.commit()
    audit(db, "consent.recorded", "consent", rec.id, actor_id=user.id, character_id=c.id,
          details={"scopes": rec.scopes, "has_document": document is not None}, ip=_ip(request))
    return {"id": rec.id, "status": rec.status, "scopes": rec.scopes}


@router.post("/consents/{consent_id}/revoke")
def revoke_consent(consent_id: str, request: Request, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    from aevex.core.db import utcnow

    rec = db.get(ConsentRecord, consent_id)
    if rec is None:
        raise HTTPException(404, "consent not found")
    require_character(db, rec.character_id, user, "owner")
    rec.status = "revoked"
    rec.revoked_at = utcnow()
    db.commit()
    # loaded models derived from this consent leave memory now (other processes re-check within their lease)
    from aevex.ml.adapters.manager import evict_character as evict_adapters
    from aevex.pipeline.profiles import evict_character as evict_profiles

    if {"face_training", "voice_training"} & set(rec.scopes or []):
        evict_adapters(rec.character_id)
    if "face_reference" in (rec.scopes or []):
        evict_profiles(rec.character_id)
    audit(db, "consent.revoked", "consent", rec.id, actor_id=user.id, character_id=rec.character_id, ip=_ip(request))
    return {"id": rec.id, "status": rec.status}


# ---------------------------------------------------------------- age profiles
def _profile_out(db: Session, p: AgeProfile) -> dict:
    refs = db.scalars(select(ReferenceMedia).where(ReferenceMedia.age_profile_id == p.id)).all()
    frames = int(db.scalar(select(func.count()).select_from(ReferenceFrame).where(
        ReferenceFrame.reference_id.in_([r.id for r in refs] or [""]))) or 0)
    selected = int(db.scalar(select(func.count()).select_from(ReferenceFrame).where(
        ReferenceFrame.reference_id.in_([r.id for r in refs] or [""]),
        or_(ReferenceFrame.selected.is_(True), (ReferenceFrame.selected.is_(None) & ReferenceFrame.auto_selected.is_(True))))) or 0)
    ages = [r.actor_age_at_recording for r in refs if r.actor_age_at_recording is not None]
    return {"id": p.id, "label": p.label, "age_group": p.age_group, "approx_age": p.approx_age, "age_source": p.age_source,
            "notes": p.notes, "status": p.status, "references": len(refs), "frames": frames, "selected_frames": selected,
            "actor_age_range": [min(ages), max(ages)] if ages else None, "features": p.features or {}}


@router.get("/characters/{character_id}/age-profiles")
def list_profiles(character_id: str, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    c = require_character(db, character_id, user)
    return [_profile_out(db, p) for p in db.scalars(select(AgeProfile).where(AgeProfile.character_id == c.id).order_by(AgeProfile.approx_age))]


@router.post("/characters/{character_id}/age-profiles", status_code=201)
def create_profile(character_id: str, body: AgeProfileCreate, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    c = require_character(db, character_id, user, "editor")
    p = AgeProfile(character_id=c.id, label=body.label, age_group=body.age_group, approx_age=body.approx_age,
                   notes=body.notes, age_source="user" if body.approx_age is not None else "unknown")
    db.add(p)
    db.commit()
    return _profile_out(db, p)


@router.post("/age-profiles/{profile_id}/build", status_code=202)
def build_profile(profile_id: str, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    """Build the profile's appearance model from its approved, natural-styling reference frames."""
    from aevex.api.deps import job_out
    from aevex.pipeline.profiles import usable_frames
    from aevex.services.consent import ConsentError, require_consent
    from aevex.services.jobs import create_job, enqueue

    p = db.get(AgeProfile, profile_id)
    if p is None:
        raise HTTPException(404, "profile not found")
    require_character(db, p.character_id, user, "editor")
    try:
        require_consent(db, p.character_id, "face_reference")
    except ConsentError as exc:
        raise HTTPException(403, str(exc)) from exc
    frames, skipped = usable_frames(db, profile_id)
    if not frames:
        raise HTTPException(409, f"no usable reference frames for this profile (skipped: {skipped})")
    job = create_job(db, "build_age_profile", user_id=user.id, character_id=p.character_id, params={"profile_id": profile_id})
    enqueue(job)
    return job_out(job)


class EyeExclusions(BaseModel):
    exclusions: dict[str, list[str]]  # property (e.g. "eye_prominence") → reference frame ids left out of it


def _eye_out(db: Session, p: AgeProfile, user: User, rep: dict | None) -> dict:
    from aevex.api.references import frame_out
    from aevex.pipeline.eyes import frames_by_id

    if rep is None:
        return {"status": "missing", "summary": (p.features or {}).get("eyes"), "exclusions": (p.features or {}).get("eye_exclusions", {})}
    frames = frames_by_id(db, list(rep["references"]))
    for fid, e in rep["references"].items():
        f = frames.get(fid)
        e["thumb_url"] = frame_out(f, user)["thumb_url"] if f is not None else None
    from aevex.pipeline.eyes import PRIVATE_KEYS

    return {"status": "ready", **{k: v for k, v in rep.items() if k not in PRIVATE_KEYS},
            "exclusions": (p.features or {}).get("eye_exclusions", {})}


@router.get("/age-profiles/{profile_id}/eyes")
def get_eye_model(profile_id: str, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    """The profile's multi-reference eye reconstruction: each property with its uncertainty and the references
    behind it, how each reference was judged, and which angles are missing."""
    from aevex.pipeline.eyes import load_eye_report

    p = db.get(AgeProfile, profile_id)
    if p is None:
        raise HTTPException(404, "profile not found")
    require_character(db, p.character_id, user)
    return _eye_out(db, p, user, load_eye_report(p.character_id, p.id))


@router.put("/age-profiles/{profile_id}/eyes/exclusions")
def set_eye_exclusions(profile_id: str, body: EyeExclusions, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    """Leave references out of specific eye estimates (e.g. a blurred profile out of prominence) and refit."""
    from aevex.ml.periocular.evidence import TASK_OF
    from aevex.pipeline.eyes import build_eye_model
    from aevex.services.consent import ConsentError

    p = db.get(AgeProfile, profile_id)
    if p is None:
        raise HTTPException(404, "profile not found")
    require_character(db, p.character_id, user, "editor")
    unknown = sorted(set(body.exclusions) - set(TASK_OF))
    if unknown:
        raise HTTPException(422, f"unknown eye properties: {unknown}")
    p.features = {**(p.features or {}), "eye_exclusions": {k: sorted(set(v)) for k, v in body.exclusions.items() if v}}
    db.commit()
    try:
        rep = build_eye_model(profile_id, user_id=user.id)
    except ConsentError as exc:
        raise HTTPException(403, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from exc
    db.refresh(p)
    return _eye_out(db, p, user, rep)


@router.get("/characters/{character_id}/eyes/comparison")
def compare_eye_models(character_id: str, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    """Eye properties across this character's age profiles: which changed beyond their uncertainty, with stable
    anatomy (spacing, width, tilt, iris) kept apart from age-related soft tissue."""
    from aevex.pipeline.eyes import character_comparison

    c = require_character(db, character_id, user)
    return character_comparison(c.id)


@router.delete("/age-profiles/{profile_id}", status_code=204)
def delete_profile(profile_id: str, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    p = db.get(AgeProfile, profile_id)
    if p is None:
        raise HTTPException(404, "profile not found")
    require_character(db, p.character_id, user, "editor")
    from aevex.core.storage import get_storage
    from aevex.pipeline.profiles import evict_profile

    if p.features_key:
        get_storage().delete(p.features_key)
    evict_profile(p.id)
    db.delete(p)
    db.commit()


from aevex.services.references import ensure_group_profile  # noqa: E402  (re-exported for routers)


def _reassign_age_groups(db: Session, c: Character) -> None:
    from aevex.ml.age_conditioning.groups import age_at, group_for

    for ref in db.scalars(select(ReferenceMedia).where(ReferenceMedia.character_id == c.id)):
        age = age_at(ref.recording_date, c.birth_date)
        ref.actor_age_at_recording = age
        if age is not None and (ref.provenance or {}).get("profile_assignment", "auto") == "auto":
            ref.age_profile_id = ensure_group_profile(db, c, group_for(age)).id
    db.commit()


# ---------------------------------------------------------------- deletion & audit
@router.get("/characters/{character_id}/deletion-plan")
def get_deletion_plan(character_id: str, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    from aevex.services.character_deletion import deletion_plan

    return deletion_plan(db, require_character(db, character_id, user, "owner"))


@router.delete("/characters/{character_id}")
def delete_character_endpoint(character_id: str, confirm: str, request: Request, user: User = Depends(get_current_user),
                              db: Session = Depends(get_db)):
    """Delete Character Model & Associated Data. ``confirm`` must equal the character's display name."""
    from aevex.services.character_deletion import delete_character

    c = require_character(db, character_id, user, "owner")
    if confirm != c.display_name:
        raise HTTPException(400, "confirmation text must match the character's display name")
    return delete_character(db, c, user.id)


@router.get("/characters/{character_id}/audit")
def character_audit(character_id: str, limit: int = 200, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    c = require_character(db, character_id, user, "owner")
    rows = db.scalars(select(AuditEvent).where(AuditEvent.character_id == c.id).order_by(AuditEvent.ts.desc()).limit(min(limit, 1000)))
    return [{"ts": r.ts, "action": r.action, "resource_type": r.resource_type, "resource_id": r.resource_id,
             "actor_id": r.actor_id, "details": r.details} for r in rows]
