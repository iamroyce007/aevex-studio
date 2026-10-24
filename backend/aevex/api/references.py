"""Historical reference media: upload (consent-gated, encrypted), analysis, frame gallery and review."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

from fastapi import APIRouter, Depends, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import Response
from pydantic import BaseModel, Field
from sqlalchemy import or_, select
from sqlalchemy.orm import Session

from aevex.api.deps import job_out
from aevex.core.audit import audit
from aevex.core.config import get_settings
from aevex.core.db import get_db
from aevex.core.security import get_current_user, require_character, sign_path, verify_signature
from aevex.core.storage import get_storage
from aevex.models import MediaAsset, ReferenceFrame, ReferenceMedia, User
from aevex.schemas.characters import DATE, ReferenceFramePatch
from aevex.services.consent import ConsentError, require_consent
from aevex.services.jobs import create_job, enqueue
from aevex.services.media_ingestion.formats import classify_extension

router = APIRouter(tags=["references"])


from aevex.services.rights import RightsIn, set_rights  # noqa: E402


class ReferenceMeta(BaseModel):
    kind: str | None = None  # inferred from the file when omitted
    age_profile_id: str | None = None
    recording_date: str | None = Field(None, pattern=DATE)
    portrayed_age: float | None = Field(None, ge=0, le=120)
    styling: str = Field("natural", pattern="^(natural|makeup|prosthetic|digital|unknown)$")
    source_title: str = ""
    license: str = Field(min_length=1, description="Licence/permission under which this media may be used")
    provenance: dict = Field(default_factory=dict)
    rights: RightsIn | None = None  # structured rights; without it only analysis + reference storage are recorded


def frame_out(f: ReferenceFrame, user: User) -> dict:
    return {
        "id": f.id, "reference_id": f.reference_id, "frame_index": f.frame_index, "time_s": f.time_s,
        "track_index": f.track_index, "quality": f.quality, "metrics": f.metrics, "pose": f.pose,
        "identity_score": f.identity_score, "identity_cluster": f.identity_cluster, "selected": f.selected,
        "auto_selected": f.auto_selected, "review_status": f.review_status,
        "effective_selected": f.selected if f.selected is not None else f.auto_selected,
        "thumb_url": sign_path(f"/api/reference-frames/{f.id}/thumb.jpg?u={user.id}", f"frame:{f.id}:{user.id}"),
        "crop_url": sign_path(f"/api/reference-frames/{f.id}/crop.jpg?u={user.id}", f"frame:{f.id}:{user.id}"),
    }


def reference_out(db: Session, r: ReferenceMedia) -> dict:
    asset = db.get(MediaAsset, r.asset_id)
    return {"id": r.id, "character_id": r.character_id, "age_profile_id": r.age_profile_id, "kind": r.kind,
            "filename": asset.filename if asset else None, "recording_date": r.recording_date,
            "actor_age_at_recording": r.actor_age_at_recording, "portrayed_age": r.portrayed_age, "styling": r.styling,
            "source_title": r.source_title, "license": r.license, "provenance": r.provenance, "status": r.status,
            "analysis": r.analysis, "created_at": r.created_at,
            "media": {k: (asset.media_info or {}).get(k) for k in ("kind", "container", "duration")} if asset else {}}


@router.get("/characters/{character_id}/references")
def list_references(character_id: str, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    c = require_character(db, character_id, user)
    return [reference_out(db, r) for r in db.scalars(select(ReferenceMedia).where(ReferenceMedia.character_id == c.id).order_by(ReferenceMedia.created_at.desc()))]


HEIC_EXTENSIONS = {".heic", ".heif"}


class _Converted:
    def __init__(self, path: Path):
        self.name = str(path)


def _heic_to_jpeg(src: Path) -> "_Converted":
    """HEIC/HEIF → JPEG with macOS's built-in `sips` (no extra dependency). Elsewhere the upload is refused with
    a clear message rather than stored in a format the analysers cannot read."""
    import shutil
    import subprocess

    sips = shutil.which("sips")
    dst = src.with_suffix(".jpg")
    try:
        if sips is None:
            raise HTTPException(415, "HEIC photos can only be converted on macOS; export them as JPEG and upload again")
        proc = subprocess.run([sips, "-s", "format", "jpeg", "-s", "formatOptions", "95", str(src), "--out", str(dst)],
                              capture_output=True, text=True, timeout=60)
        if proc.returncode != 0 or not dst.exists():
            raise HTTPException(422, f"could not read this HEIC photo: {proc.stderr.strip()[:200]}")
    finally:
        src.unlink(missing_ok=True)
    return _Converted(dst)


@router.post("/characters/{character_id}/references", status_code=201)
def upload_reference(character_id: str, request: Request, file: UploadFile = File(...), meta: str = Form(...),
                     user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    from aevex.services.references import ReferenceError, create_reference

    c = require_character(db, character_id, user, "editor")
    m = ReferenceMeta.model_validate(json.loads(meta))
    heic = Path(file.filename or "").suffix.lower() in HEIC_EXTENSIONS
    ext_kind = "image" if heic else classify_extension(file.filename or "")
    kind = m.kind or {"video": "video", "image": "photo", "audio": "voice"}.get(ext_kind or "", "")
    if kind not in ("photo", "video", "voice"):
        raise HTTPException(415, "reference must be a photo, video or voice recording")
    try:
        require_consent(db, c.id, "voice_reference" if kind == "voice" else "face_reference")
    except ConsentError as exc:
        raise HTTPException(403, f"{exc}. Record an authorization before uploading this person's likeness.") from exc
    suffix = Path(file.filename or "").suffix.lower()
    with tempfile.NamedTemporaryFile(dir=get_settings().scratch_dir, suffix=suffix, delete=False) as tmp:
        while chunk := file.file.read(8 << 20):
            tmp.write(chunk)
    if heic:  # iPhone / Photos exports: converted to JPEG on arrival (the analysers read JPEG, PNG, TIFF…)
        tmp = _heic_to_jpeg(Path(tmp.name))
        suffix = ".jpg"
    try:
        name = file.filename or f"reference{suffix}"
        if heic:
            name = str(Path(name).with_suffix(".jpg"))
        ref, result = create_reference(db, c, Path(tmp.name), kind=kind, filename=name,
                                       user_id=user.id, license=m.license, recording_date=m.recording_date,
                                       portrayed_age=m.portrayed_age, styling=m.styling, source_title=m.source_title,
                                       provenance={**m.provenance, "uploaded_via": "api",
                                                   "ip": request.client.host if request.client else None},
                                       age_profile_id=m.age_profile_id)
    except ReferenceError as exc:
        raise HTTPException(422, str(exc)) from exc
    finally:
        Path(tmp.name).unlink(missing_ok=True)
    rights = m.rights or RightsIn(license_type="other", permitted_uses=["view_analyze", "reference_storage"],
                                  likeness_authorization=ref.provenance.get("consent_id"),
                                  notes=f"recorded at upload from the declared licence: {m.license}")
    set_rights(db, ref.asset_id, rights, user_id=user.id, basis="declared" if m.rights else "upload_default", character_id=c.id)
    db.commit()
    job = None
    from aevex.services.jobs.runner import HANDLERS

    kind_job = "voice_reference_analyze" if kind == "voice" else "reference_analyze"
    if kind_job in HANDLERS:
        job = create_job(db, kind_job, character_id=c.id, user_id=user.id, params={"reference_id": ref.id})
        enqueue(job)
    return {"reference": reference_out(db, ref), "job": job_out(job) if job else None, "warnings": result.warnings}


@router.get("/references/{reference_id}")
def get_reference(reference_id: str, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    r = db.get(ReferenceMedia, reference_id)
    if r is None:
        raise HTTPException(404, "reference not found")
    require_character(db, r.character_id, user)
    return reference_out(db, r)


class ReferencePatch(BaseModel):
    age_profile_id: str | None = None
    recording_date: str | None = Field(None, pattern=DATE)
    styling: str | None = Field(None, pattern="^(natural|makeup|prosthetic|digital|unknown)$")
    portrayed_age: float | None = None


@router.patch("/references/{reference_id}")
def patch_reference(reference_id: str, body: ReferencePatch, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    from aevex.ml.age_conditioning.groups import age_at

    r = db.get(ReferenceMedia, reference_id)
    if r is None:
        raise HTTPException(404, "reference not found")
    c = require_character(db, r.character_id, user, "editor")
    data = body.model_dump(exclude_unset=True)
    for k, v in data.items():
        setattr(r, k, v)
    if "age_profile_id" in data:
        r.provenance = {**(r.provenance or {}), "profile_assignment": "manual" if data["age_profile_id"] else "auto"}
    if "recording_date" in data:
        r.actor_age_at_recording = age_at(r.recording_date, c.birth_date)
    db.commit()
    from aevex.pipeline.references import refresh_character

    refresh_character(c.id)
    return reference_out(db, r)


@router.delete("/references/{reference_id}", status_code=204)
def delete_reference_endpoint(reference_id: str, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    from aevex.services.character_deletion import delete_reference

    r = db.get(ReferenceMedia, reference_id)
    if r is None:
        raise HTTPException(404, "reference not found")
    require_character(db, r.character_id, user, "editor")
    delete_reference(db, r, user.id)


@router.post("/references/{reference_id}/analyze", status_code=202)
def reanalyze_reference(reference_id: str, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    r = db.get(ReferenceMedia, reference_id)
    if r is None:
        raise HTTPException(404, "reference not found")
    require_character(db, r.character_id, user, "editor")
    job = create_job(db, "reference_analyze", character_id=r.character_id, user_id=user.id, params={"reference_id": r.id})
    enqueue(job)
    return job_out(job)


@router.get("/characters/{character_id}/frames")
def character_frames(character_id: str, age_profile_id: str | None = None, reference_id: str | None = None,
                     selected_only: bool = False, limit: int = 500, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    c = require_character(db, character_id, user)
    q = select(ReferenceFrame).where(ReferenceFrame.character_id == c.id)
    if reference_id:
        q = q.where(ReferenceFrame.reference_id == reference_id)
    if age_profile_id:
        refs = select(ReferenceMedia.id).where(ReferenceMedia.age_profile_id == age_profile_id)
        q = q.where(ReferenceFrame.reference_id.in_(refs))
    if selected_only:
        q = q.where(or_(ReferenceFrame.selected.is_(True), ReferenceFrame.selected.is_(None) & ReferenceFrame.auto_selected.is_(True)))
    q = q.order_by(ReferenceFrame.quality.desc()).limit(min(limit, 2000))
    return [frame_out(f, user) for f in db.scalars(q).all()]


@router.patch("/reference-frames/{frame_id}")
def review_frame(frame_id: str, body: ReferenceFramePatch, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    f = db.get(ReferenceFrame, frame_id)
    if f is None:
        raise HTTPException(404, "frame not found")
    require_character(db, f.character_id, user, "editor")
    data = body.model_dump(exclude_unset=True)
    if "selected" in data:
        f.selected = data["selected"]
    if data.get("review_status"):
        f.review_status = data["review_status"]
        if f.review_status in ("rejected", "wrong_identity"):
            f.selected = False
    db.commit()
    audit(db, "reference_frame.reviewed", "reference_frame", f.id, actor_id=user.id, character_id=f.character_id, details=data)
    from aevex.pipeline.references import refresh_character

    refresh_character(f.character_id)
    db.refresh(f)
    return frame_out(f, user)


def _frame_image(frame_id: str, which: str, u: str, exp: int, sig: str, db: Session) -> Response:
    if not verify_signature(f"frame:{frame_id}:{u}", exp, sig):
        raise HTTPException(403, "invalid or expired link")
    f = db.get(ReferenceFrame, frame_id)
    if f is None:
        raise HTTPException(404, "frame not found")
    data = get_storage().get_bytes(f.thumb_key if which == "thumb" else f.crop_key)
    if which == "crop":
        audit(db, "reference_frame.viewed", "reference_frame", f.id, actor_id=u, character_id=f.character_id)
    return Response(data, media_type="image/jpeg", headers={"Cache-Control": "private, no-store"})


@router.get("/reference-frames/{frame_id}/thumb.jpg")
def frame_thumb(frame_id: str, u: str, exp: int, sig: str, db: Session = Depends(get_db)):
    return _frame_image(frame_id, "thumb", u, exp, sig, db)


@router.get("/reference-frames/{frame_id}/crop.jpg")
def frame_crop(frame_id: str, u: str, exp: int, sig: str, db: Session = Depends(get_db)):
    return _frame_image(frame_id, "crop", u, exp, sig, db)
