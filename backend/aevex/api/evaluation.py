"""Render evaluation: run objective measurements on a finished render, read reports, add human ratings."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.orm import Session

from aevex.api.deps import job_out
from aevex.core.db import get_db
from aevex.core.security import get_current_user, require_project
from aevex.models import EvaluationReport, HumanRating, Job, User
from aevex.schemas.api import JobOut
from aevex.services.jobs import create_job, enqueue

router = APIRouter(tags=["evaluation"])
CRITERIA = ("realism", "identity", "temporal", "naturalness", "lip_sync")


class EvaluateIn(BaseModel):
    render_job_id: str | None = None  # default: the project's latest finished render


@router.post("/projects/{project_id}/evaluations", response_model=JobOut, status_code=202)
def start_evaluation(project_id: str, body: EvaluateIn, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    project = require_project(db, project_id, user, "editor")
    q = select(Job).where(Job.project_id == project.id, Job.kind == "render", Job.status == "succeeded")
    job = db.get(Job, body.render_job_id) if body.render_job_id else db.scalars(q.order_by(Job.finished_at.desc())).first()
    if job is None or job.project_id != project.id or job.status != "succeeded":
        raise HTTPException(409, "render the project first; evaluation measures a finished render")
    ev = create_job(db, "evaluate", project_id=project.id, user_id=user.id, params={"render_job_id": job.id})
    enqueue(ev)
    return job_out(ev)


@router.get("/projects/{project_id}/evaluations")
def list_evaluations(project_id: str, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    project = require_project(db, project_id, user)
    out = []
    for r in db.scalars(select(EvaluationReport).where(EvaluationReport.project_id == project.id).order_by(EvaluationReport.created_at.desc()).limit(20)):
        ratings = db.scalars(select(HumanRating).where(HumanRating.evaluation_id == r.id)).all()
        mos = {c: round(sum(x.score for x in ratings if x.criterion == c) / n, 2)
               for c in CRITERIA if (n := sum(1 for x in ratings if x.criterion == c))}
        out.append({"id": r.id, "kind": r.kind, "metrics": r.metrics, "notes": r.notes, "created_at": r.created_at,
                    "ratings": mos, "rating_count": len(ratings)})
    return out


class RatingIn(BaseModel):
    criterion: str
    score: float = Field(ge=1, le=5)
    comment: str = Field("", max_length=2000)


@router.post("/evaluations/{evaluation_id}/ratings", status_code=201)
def rate(evaluation_id: str, body: RatingIn, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    r = db.get(EvaluationReport, evaluation_id)
    if r is None:
        raise HTTPException(404, "evaluation not found")
    require_project(db, r.project_id, user)
    if body.criterion not in CRITERIA:
        raise HTTPException(422, f"criterion must be one of {', '.join(CRITERIA)}")
    stimulus = str((r.metrics or {}).get("render_job_id", ""))
    db.add(HumanRating(evaluation_id=r.id, project_id=r.project_id, rater_id=user.id, stimulus=stimulus,
                       criterion=body.criterion, score=body.score, comment=body.comment))
    db.commit()
    return {"ok": True}
