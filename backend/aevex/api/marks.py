"""Skin-mark features: list, detect, add manually, correct tracking, delete."""

from __future__ import annotations

from typing import Literal

import numpy as np
from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.orm import Session

from aevex.api.analysis import project_analysis
from aevex.api.deps import job_out
from aevex.core.db import get_db
from aevex.core.security import get_current_user, require_project
from aevex.ml.feature_tracking.anchors import anchor_point, face_frame, locate
from aevex.models import SkinFeature, User
from aevex.services.jobs import create_job, enqueue

router = APIRouter(tags=["marks"])
KINDS = Literal["mole", "wart", "skin_tag", "freckle", "birthmark", "spot", "acne", "scar", "bump", "other"]


def _out(f: SkinFeature, doc: dict) -> dict:
    edit = (doc.get("features") or {}).get(f.id)
    return {"id": f.id, "track_index": f.track_index, "kind": f.kind, "source": f.source, "radius_rel": f.radius_rel,
            "confidence": f.confidence, "identity_defining": f.identity_defining, "detected_frame": f.detected_frame,
            "descriptor": f.descriptor, "corrections": f.corrections, "edit": edit}


@router.get("/projects/{project_id}/marks")
def list_marks(project_id: str, track: int | None = None, frame: int | None = None, user: User = Depends(get_current_user),
               db: Session = Depends(get_db)):
    """Marks with (optionally) their position on ``frame`` in normalized image coordinates."""
    project = require_project(db, project_id, user)
    q = select(SkinFeature).where(SkinFeature.project_id == project.id)
    if track is not None:
        q = q.where(SkinFeature.track_index == track)
    rows = db.scalars(q).all()
    out = [_out(f, project.edit_document or {}) for f in rows]
    if frame is not None:
        a = project_analysis(db, project)
        for item, f in zip(out, rows):
            if a.observation(frame, f.track_index) is None:
                item["position"] = None
                continue
            lm = _landmarks(a, frame, f.track_index)
            pos, visible = locate(f.anchor, lm)
            _, _, _, iod = face_frame(lm)
            item["position"] = {"x": float(pos[0] / a.width), "y": float(pos[1] / a.height),
                                "radius": float(f.radius_rel * iod / a.width), "visible": visible}
    return out


@router.post("/projects/{project_id}/marks/detect", status_code=202)
def detect(project_id: str, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    project = require_project(db, project_id, user, "editor")
    project_analysis(db, project)
    job = create_job(db, "detect_marks", project_id=project.id, user_id=user.id, params={})
    enqueue(job)
    return job_out(job)


class ManualMark(BaseModel):
    track_index: int
    frame: int
    x: float = Field(ge=0, le=1)  # normalized image coordinates
    y: float = Field(ge=0, le=1)
    radius: float = Field(gt=0, le=0.2, description="radius as a fraction of image width")
    kind: KINDS = "mole"
    identity_defining: bool = False


def _landmarks(a, frame: int, track: int):
    i = a.observation(frame, track)
    if i is None:
        raise HTTPException(409, "the face is not tracked on that frame")
    lm = a.landmarks_norm(i)
    lm[:, 0] *= a.width
    lm[:, 1] *= a.height
    return lm


@router.post("/projects/{project_id}/marks", status_code=201)
def add_mark(project_id: str, body: ManualMark, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    project = require_project(db, project_id, user, "editor")
    a = project_analysis(db, project)
    lm = _landmarks(a, body.frame, body.track_index)
    _, _, _, iod = face_frame(lm)
    anchor = anchor_point(np.array([body.x * a.width, body.y * a.height]), lm)
    f = SkinFeature(project_id=project.id, track_index=body.track_index, kind=body.kind, source="manual", anchor=anchor,
                    radius_rel=body.radius * a.width / iod, detected_frame=body.frame, confidence=1.0,
                    identity_defining=body.identity_defining)
    db.add(f)
    db.commit()
    return _out(f, project.edit_document or {})


class MarkPatch(BaseModel):
    kind: KINDS | None = None
    identity_defining: bool | None = None
    correction: dict | None = Field(None, description="{frame, x, y}: true position (normalized) on that frame")
    clear_corrections: bool = False


@router.patch("/projects/{project_id}/marks/{mark_id}")
def patch_mark(project_id: str, mark_id: str, body: MarkPatch, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    project = require_project(db, project_id, user, "editor")
    f = db.get(SkinFeature, mark_id)
    if f is None or f.project_id != project.id:
        raise HTTPException(404, "mark not found")
    if body.kind:
        f.kind = body.kind
    if body.identity_defining is not None:
        f.identity_defining = body.identity_defining
    if body.clear_corrections:
        f.corrections = []
    if body.correction:
        a = project_analysis(db, project)
        frame = int(body.correction["frame"])
        lm = _landmarks(a, frame, f.track_index)
        pos, _ = locate(f.anchor, lm)
        _, ex, ey, iod = face_frame(lm)
        d = np.array([body.correction["x"] * a.width, body.correction["y"] * a.height]) - pos
        corr = [c for c in (f.corrections or []) if c["frame"] != frame]
        corr.append({"frame": frame, "dx": float(d @ ex / iod), "dy": float(d @ ey / iod)})
        f.corrections = sorted(corr, key=lambda c: c["frame"])
    db.commit()
    return _out(f, project.edit_document or {})


@router.delete("/projects/{project_id}/marks/{mark_id}", status_code=204)
def delete_mark(project_id: str, mark_id: str, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    project = require_project(db, project_id, user, "editor")
    f = db.get(SkinFeature, mark_id)
    if f is None or f.project_id != project.id:
        raise HTTPException(404, "mark not found")
    db.delete(f)
    db.commit()
