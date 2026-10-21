"""Generative references (Google Gemini "Nano Banana"): status, request, results, delete."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import Response
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.orm import Session

from aevex.api.deps import job_out
from aevex.core.audit import audit
from aevex.core.config import get_settings
from aevex.core.db import get_db
from aevex.core.security import get_current_user, require_project, sign_path, verify_signature
from aevex.core.storage import get_storage
from aevex.ml.generative.reference import build_prompt
from aevex.models import GeneratedReference, User
from aevex.services.genai import gemini
from aevex.services.jobs import create_job, enqueue

router = APIRouter(tags=["generative"])


@router.get("/system/generative")
def generative_status(user: User = Depends(get_current_user)):
    s = get_settings()
    return {"provider": "google-gemini", "configured": gemini.configured(), "model": s.gemini_image_model,
            "fast_model": s.gemini_fast_image_model,
            "setup": "Put AEVEX_GEMINI_API_KEY=<your key> in the repository .env file and restart the API.",
            "billing_note": "Gemini image models have no free-tier quota; enable billing for the key's Google project."}


class GenerateRequest(BaseModel):
    acknowledge_external_processing: bool = Field(description="face crops from this clip are sent to Google's Gemini API")
    years_younger: int = Field(20, ge=3, le=60)
    target_age: int | None = Field(None, ge=10, le=100)
    quality: str = Field("best", pattern="^(best|fast)$")
    per_shot: int = Field(1, ge=1, le=3)
    max_keyframes: int = Field(6, ge=1, le=16)
    track: int | None = None
    extra_prompt: str = Field("", max_length=500)


def _out(g: GeneratedReference, user: User) -> dict:
    kfs = []
    for n, k in enumerate(g.keyframes or []):
        item = {kk: vv for kk, vv in k.items() if not kk.endswith("_key")}
        for which in ("original", "generated"):
            if k.get(f"{which}_key"):
                item[f"{which}_url"] = sign_path(f"/api/generative-references/{g.id}/keyframes/{n}/{which}.jpg?u={user.id}",
                                                 f"gen:{g.id}:{n}:{which}:{user.id}")
        kfs.append(item)
    return {"id": g.id, "project_id": g.project_id, "status": g.status, "provider": g.provider, "model": g.model,
            "params": g.params, "keyframes": kfs, "error": g.error, "created_at": g.created_at, "finished_at": g.finished_at,
            "notice": "Generated with Google Gemini (SynthID-watermarked keyframes); AEVEX propagates the look to every frame."}


@router.post("/projects/{project_id}/generative-references", status_code=202)
def request_generation(project_id: str, body: GenerateRequest, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    from aevex.api.projects import require_edit_rights

    project = require_project(db, project_id, user, "editor")
    if not gemini.configured():
        raise HTTPException(409, "no Gemini API key configured: put AEVEX_GEMINI_API_KEY in the repository .env file")
    if not body.acknowledge_external_processing:
        raise HTTPException(403, "confirm that face crops from this clip may be sent to Google's Gemini API")
    if not project.analysis_key:
        raise HTTPException(409, "the clip has not been analysed yet")
    require_edit_rights(db, project)
    s = get_settings()
    model = s.gemini_image_model if body.quality == "best" else s.gemini_fast_image_model
    track = body.track if body.track is not None else ((project.edit_document or {}).get("targets") or {}).get("track_ids", [0])[0]
    g = GeneratedReference(project_id=project.id, model=model, created_by=user.id,
                           prompt=build_prompt(body.years_younger, body.target_age, body.extra_prompt),
                           params={**body.model_dump(exclude={"acknowledge_external_processing"}), "track": track})
    db.add(g)
    db.flush()
    job = create_job(db, "generative_reference", project_id=project.id, user_id=user.id, params={"generated_id": g.id})
    audit(db, "generative.requested", "project", project.id, actor_id=user.id,
          details={"provider": "google-gemini", "model": model, "max_keyframes": body.max_keyframes, "generated_id": g.id},
          commit=False)
    db.commit()
    enqueue(job)
    return {"generated": _out(g, user), "job": job_out(job)}


@router.get("/projects/{project_id}/generative-references")
def list_generated(project_id: str, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    project = require_project(db, project_id, user)
    rows = db.scalars(select(GeneratedReference).where(GeneratedReference.project_id == project.id)
                      .order_by(GeneratedReference.created_at.desc())).all()
    return [_out(g, user) for g in rows]


@router.get("/generative-references/{gid}/keyframes/{n}/{which}.jpg")
def keyframe_image(gid: str, n: int, which: str, u: str, exp: int, sig: str, db: Session = Depends(get_db)):
    if which not in ("original", "generated") or not verify_signature(f"gen:{gid}:{n}:{which}:{u}", exp, sig):
        raise HTTPException(403, "invalid or expired link")
    g = db.get(GeneratedReference, gid)
    if g is None or n >= len(g.keyframes or []) or not g.keyframes[n].get(f"{which}_key"):
        raise HTTPException(404, "not found")
    return Response(get_storage().get_bytes(g.keyframes[n][f"{which}_key"]), media_type="image/jpeg",
                    headers={"Cache-Control": "private, max-age=600"})


@router.delete("/generative-references/{gid}", status_code=204)
def delete_generated(gid: str, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    g = db.get(GeneratedReference, gid)
    if g is None:
        raise HTTPException(404, "not found")
    require_project(db, g.project_id, user, "editor")
    get_storage().delete_prefix(f"projects/{g.project_id}/generative/{gid}/")
    db.delete(g)
    db.commit()
