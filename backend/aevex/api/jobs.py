from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import select
from sqlalchemy.orm import Session

from aevex.api.deps import job_out
from aevex.core.db import get_db
from aevex.core.security import character_role, get_current_user, project_role
from aevex.models import Character, Job, Project, User
from aevex.schemas.api import JobOut
from aevex.services.jobs import request_cancel

router = APIRouter(tags=["jobs"])


def _can_see(db: Session, job: Job, user: User, minimum: str = "viewer") -> bool:
    from aevex.core.security import ROLE_RANK

    if user.is_admin or job.created_by == user.id:
        return True
    role = None
    if job.project_id:
        p = db.get(Project, job.project_id)
        role = project_role(db, p, user) if p else None
    elif job.character_id:
        c = db.get(Character, job.character_id)
        role = character_role(db, c, user) if c else None
    return role is not None and ROLE_RANK[role] >= ROLE_RANK[minimum]


@router.get("/jobs", response_model=list[JobOut])
def list_jobs(project_id: str | None = None, character_id: str | None = None, active: bool = False, limit: int = 50,
              user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    q = select(Job).order_by(Job.created_at.desc()).limit(min(limit, 200))
    if project_id:
        q = q.where(Job.project_id == project_id)
    if character_id:
        q = q.where(Job.character_id == character_id)
    if active:
        q = q.where(Job.status.in_(("queued", "running")))
    return [job_out(j) for j in db.scalars(q).all() if _can_see(db, j, user)]


@router.get("/jobs/{job_id}", response_model=JobOut)
def get_job(job_id: str, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    job = db.get(Job, job_id)
    if job is None or not _can_see(db, job, user):
        raise HTTPException(404, "job not found")
    out = job_out(job)
    if job.kind == "render" and job.status in ("running", "succeeded"):
        from aevex.services.renders import live_url

        out.live_url = live_url(job.id, user.id)
    return out


@router.post("/jobs/{job_id}/cancel", response_model=JobOut)
def cancel_job(job_id: str, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    job = db.get(Job, job_id)
    if job is None or not _can_see(db, job, user, "editor"):
        raise HTTPException(404, "job not found")
    if job.status in ("succeeded", "failed", "cancelled"):
        raise HTTPException(409, f"job already {job.status}")
    return job_out(request_cancel(db, job))
