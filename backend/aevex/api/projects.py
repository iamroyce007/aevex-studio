from __future__ import annotations

import tempfile
from pathlib import Path

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from sqlalchemy import or_, select
from sqlalchemy.orm import Session

from aevex.api.deps import asset_out, asset_url, get_asset, job_out
from aevex.core.config import get_settings
from aevex.core.db import get_db
from aevex.core.security import get_current_user, project_role, require_project
from aevex.core.storage import get_storage
from aevex.models import Job, MediaAsset, Project, ProjectMember, User
from aevex.schemas.api import ExportRequest, JobOut, ProjectOut, ProjectPatch, ProjectSummary
from aevex.services.jobs import create_job, enqueue
from aevex.services.media_ingestion.formats import classify_extension
from aevex.services.transcoding.presets import ExportOptions

router = APIRouter(tags=["projects"])


def _safe_name(name: str) -> str:
    keep = "".join(c if c.isalnum() or c in "._- " else "_" for c in Path(name).name)
    return keep.strip() or "upload"


def project_out(db: Session, project: Project, user: User) -> ProjectOut:
    out = ProjectOut(
        id=project.id, name=project.name, status=project.status, created_at=project.created_at,
        updated_at=project.updated_at, character_id=project.character_id, adapter_id=project.adapter_id,
        analysis_summary=project.analysis_summary or {}, edit_document=project.edit_document or {},
        document_version=project.document_version, role=project_role(db, project, user) or "viewer",
    )
    out.source = asset_out(get_asset(db, project.source_asset_id), user)
    out.proxy = asset_out(get_asset(db, project.proxy_asset_id), user)
    out.audio = asset_out(get_asset(db, project.audio_asset_id), user)
    jobs = db.scalars(select(Job).where(Job.project_id == project.id, Job.status.in_(("queued", "running"))).order_by(Job.created_at)).all()
    out.active_jobs = [job_out(j) for j in jobs]
    out.thumbnail_url = _thumb_url(db, project, user)
    return out


def _thumb_url(db: Session, project: Project, user: User) -> str | None:
    thumb = db.scalar(select(MediaAsset).where(MediaAsset.project_id == project.id, MediaAsset.kind == "thumbnail").limit(1))
    return asset_url(thumb, user) if thumb else None


@router.get("/projects", response_model=list[ProjectSummary])
def list_projects(user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    q = select(Project).order_by(Project.updated_at.desc())
    if not user.is_admin:
        member_ids = select(ProjectMember.project_id).where(ProjectMember.user_id == user.id)
        q = q.where(or_(Project.owner_id == user.id, Project.id.in_(member_ids)))
    out = []
    for p in db.scalars(q).all():
        s = ProjectSummary.model_validate(p)
        s.thumbnail_url = _thumb_url(db, p, user)
        out.append(s)
    return out


@router.post("/projects", response_model=ProjectOut, status_code=201)
def create_project(
    file: UploadFile = File(...),
    name: str = Form(""),
    sequence_fps: float | None = Form(None),
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    filename = _safe_name(file.filename or "upload")
    kind = classify_extension(filename)
    if kind not in ("video", "sequence"):
        raise HTTPException(415, f"unsupported file type '{Path(filename).suffix}'. Upload a video or a ZIP image sequence.")
    project = Project(owner_id=user.id, name=name.strip() or Path(filename).stem, status="uploading")
    db.add(project)
    db.commit()
    s = get_settings()
    with tempfile.NamedTemporaryFile(dir=s.scratch_dir, delete=False, suffix=Path(filename).suffix) as tmp:
        written = 0
        while chunk := file.file.read(8 << 20):
            written += len(chunk)
            if written > s.max_upload_bytes:
                tmp.close()
                Path(tmp.name).unlink(missing_ok=True)
                db.delete(project)
                db.commit()
                raise HTTPException(413, "upload too large")
            tmp.write(chunk)
    try:
        key = f"projects/{project.id}/uploads/{filename}"
        get_storage().put_file(key, tmp.name)
    finally:
        Path(tmp.name).unlink(missing_ok=True)
    job = create_job(db, "ingest", project_id=project.id, user_id=user.id,
                     params={"upload_key": key, "filename": filename, "sequence_fps": sequence_fps})
    project.status = "queued"
    db.commit()
    enqueue(job)
    db.refresh(project)
    return project_out(db, project, user)


@router.get("/projects/{project_id}", response_model=ProjectOut)
def get_project(project_id: str, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    return project_out(db, require_project(db, project_id, user), user)


@router.patch("/projects/{project_id}", response_model=ProjectOut)
def patch_project(project_id: str, body: ProjectPatch, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    project = require_project(db, project_id, user, "editor")
    if body.name is not None:
        project.name = body.name.strip() or project.name
    if body.edit_document is not None:
        if body.base_version is not None and body.base_version != project.document_version:
            raise HTTPException(409, f"edit document changed (server version {project.document_version})")
        from aevex.schemas.edit import EditDocument

        from pydantic import ValidationError

        try:
            doc = EditDocument.model_validate(body.edit_document)
        except ValidationError as exc:
            raise HTTPException(422, exc.errors(include_url=False, include_context=False)) from exc
        from aevex.api.analysis import anchor_strokes

        anchor_strokes(db, project, doc)
        project.edit_document = doc.model_dump(mode="json")
        project.document_version += 1
    db.commit()
    return project_out(db, project, user)


STOP_WAIT_S = 20.0  # how long a delete waits for the project's running jobs to stop


@router.delete("/projects/{project_id}", status_code=204)
def delete_project(project_id: str, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    """Delete the project with its media, analysis, renders and jobs. Running jobs are stopped first, so none can
    write files into the project after it is gone."""
    import shutil
    import time

    from aevex.services.jobs.runner import request_cancel
    from aevex.services.renders import live_dir

    project = require_project(db, project_id, user, "owner")
    job_ids = [j.id for j in db.scalars(select(Job).where(Job.project_id == project.id))]
    for job in db.scalars(select(Job).where(Job.project_id == project.id, Job.status.in_(("queued", "running")))):
        request_cancel(db, job, commit=False)
    db.commit()
    deadline = time.monotonic() + STOP_WAIT_S
    while time.monotonic() < deadline:  # a job notices the cancel at its next progress update
        db.expire_all()
        if not db.scalar(select(Job.id).where(Job.project_id == project.id, Job.status == "running").limit(1)):
            break
        time.sleep(0.25)
    project.source_asset_id = project.proxy_asset_id = project.audio_asset_id = None
    db.commit()
    get_storage().delete_prefix(f"projects/{project.id}/")
    for jid in job_ids:  # live render streams live outside the project's storage
        shutil.rmtree(live_dir(jid), ignore_errors=True)
    db.delete(project)
    db.commit()


def require_edit_rights(db: Session, project) -> None:
    from aevex.services.rights import check

    dec = check(db, project.source_asset_id, "edit_transform")
    if dec.status == "not_permitted":
        raise HTTPException(403, f"editing this footage is not permitted: {dec.reason}")


@router.post("/projects/{project_id}/export", response_model=JobOut, status_code=202)
def export_project(project_id: str, body: ExportRequest, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    project = require_project(db, project_id, user, "editor")
    if project.source_asset_id is None:
        raise HTTPException(409, "project media is not ingested yet")
    require_edit_rights(db, project)
    opts = ExportOptions(**body.options)  # validates
    job = create_job(db, "export", project_id=project.id, user_id=user.id,
                     params={"options": opts.model_dump(mode="json"), "clip": body.clip})
    enqueue(job)
    return job_out(job)


@router.get("/projects/{project_id}/assets")
def project_assets(project_id: str, kind: str | None = None, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    project = require_project(db, project_id, user)
    q = select(MediaAsset).where(MediaAsset.project_id == project.id).order_by(MediaAsset.created_at.desc())
    if kind:
        q = q.where(MediaAsset.kind == kind)
    return [asset_out(a, user) for a in db.scalars(q).all()]


def _asset_for_rights(db: Session, asset_id: str, user: User, minimum: str):
    from aevex.core.security import require_character
    from aevex.models import MediaAsset

    asset = db.get(MediaAsset, asset_id)
    if asset is None:
        raise HTTPException(404, "asset not found")
    if asset.project_id:
        require_project(db, asset.project_id, user, minimum)
    elif asset.character_id:
        require_character(db, asset.character_id, user, minimum)
    elif asset.owner_id != user.id:
        raise HTTPException(404, "asset not found")
    return asset


@router.get("/assets/{asset_id}/rights")
def get_rights(asset_id: str, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    from aevex.services.rights import ACTIVITIES, rights_of, summary

    _asset_for_rights(db, asset_id, user, "viewer")
    return {"asset_id": asset_id, "activities_known": list(ACTIVITIES), **summary(rights_of(db, asset_id))}


@router.put("/assets/{asset_id}/rights")
def put_rights(asset_id: str, body: dict, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    """Record what the rights holder permitted for this asset (activity by activity)."""
    from pydantic import ValidationError

    from aevex.services.rights import RightsIn, set_rights, summary

    asset = _asset_for_rights(db, asset_id, user, "editor")
    try:
        rights = RightsIn.model_validate(body)
    except ValidationError as exc:
        raise HTTPException(422, exc.errors(include_url=False, include_context=False)) from exc
    rec = set_rights(db, asset_id, rights, user_id=user.id, character_id=asset.character_id)
    db.commit()
    return {"asset_id": asset_id, **summary(rec)}
