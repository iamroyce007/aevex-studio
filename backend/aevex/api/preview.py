"""Interactive single-frame preview (before / after / split / mask views) and render jobs."""

from __future__ import annotations

import threading
from collections import OrderedDict
from typing import Literal

import cv2
import numpy as np
from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import Response
from pydantic import BaseModel, Field, ValidationError
from sqlalchemy.orm import Session

from aevex.api.analysis import anchor_strokes, project_analysis
from aevex.api.deps import job_out
from aevex.core.db import get_db
from aevex.core.security import get_current_user, require_project
from aevex.ml.face.regions import DEBUG_COLORS, visualize
from aevex.ml.face.segmenter import head_crop_box, shared_segmenter
from aevex.models import MediaAsset, User
from aevex.schemas.api import JobOut
from aevex.schemas.edit import EditDocument
from aevex.services.frame_store import FrameNotFound, get_frame
from aevex.services.jobs import create_job, enqueue
from aevex.services.media_ingestion.probe import MediaInfo

router = APIRouter(tags=["preview"])
_seg_cache: OrderedDict[tuple, object] = OrderedDict()
_seg_lock = threading.Lock()


class PreviewRequest(BaseModel):
    frame: int = Field(ge=0)
    document: dict | None = None
    view: Literal["after", "before", "split", "masks", "mesh"] = "after"
    masks: list[str] = Field(default_factory=list)
    max_side: int = Field(1280, ge=128, le=4096)
    source: bool = False  # full-resolution source instead of the proxy


def _segment(key, frame, lm, w, h):
    with _seg_lock:
        if key in _seg_cache:
            return _seg_cache[key]
    segm = shared_segmenter()
    seg = segm.segment(frame, head_crop_box(lm, w, h)) if segm else None
    with _seg_lock:
        _seg_cache[key] = seg
        while len(_seg_cache) > 32:
            _seg_cache.popitem(last=False)
    return seg


@router.post("/projects/{project_id}/preview")
def preview(project_id: str, body: PreviewRequest, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    from aevex.pipeline.graph import FaceFrame, needs_segmentation, process_face
    from aevex.pipeline.graph import load_modules

    load_modules()
    project = require_project(db, project_id, user)
    a = project_analysis(db, project)
    if body.frame >= a.frame_count:
        raise HTTPException(404, "frame out of range")
    try:
        doc = EditDocument.model_validate(body.document if body.document is not None else (project.edit_document or {}))
    except ValidationError as exc:
        raise HTTPException(422, exc.errors(include_url=False, include_context=False)) from exc
    anchor_strokes(db, project, doc)
    asset = db.get(MediaAsset, project.source_asset_id if body.source else project.proxy_asset_id)
    try:
        frame = get_frame(asset.storage_key, MediaInfo.from_dict(asset.media_info), float(a.frame_times[body.frame]),
                          max_side=body.max_side, depth=8)
    except FrameNotFound as exc:
        raise HTTPException(404, str(exc)) from exc
    h, w = frame.shape[:2]
    out = frame
    notes: list[str] = []
    from aevex.pipeline.marks import features_for_project

    from aevex.pipeline.profiles import load_profiles

    extras = {"features": features_for_project(project.id), "time": float(a.frame_times[body.frame]), "notes": notes}
    extras["reference_profiles"] = load_profiles(doc, notes, project.id)
    from aevex.pipeline.eyes import load_eye_shapes, video_eye_fits

    extras["eye_shapes"] = load_eye_shapes(doc, notes)
    extras["eye_video"] = video_eye_fits(project.id, a)
    if body.view not in ("before",):
        need_seg = needs_segmentation(doc) or body.view == "masks"
        for track in doc.targets.track_ids:
            i = a.observation(body.frame, track)
            if i is None:  # this person is not on screen in this frame
                continue
            lm = a.landmarks_px(i, w, h)
            seg = _segment((project.id, body.frame, track, w), frame, lm, w, h) if need_seg else None
            face = FaceFrame(body.frame, track, lm, a.obs_blend[i], None, float(a.obs_presence[i]))
            person = doc.person_of(track)
            extras["person"] = person.id if person else None
            if body.view == "masks":
                from aevex.ml.face.regions import FaceRegions

                regions = FaceRegions(frame.shape, lm, seg)
                regions.attach_image(frame)
                names = [m for m in body.masks if m in DEBUG_COLORS] or ["face_skin", "under_eye", "hair", "neck"]
                out = visualize(out, regions, names)
            else:
                tdoc = doc.for_track(track)  # this person's own edits, or the shared ones
                out, ctx = process_face(out, face, tdoc, seg, extras=dict(extras))
                from aevex.pipeline.graph import has_stage_work

                notes.extend(ctx.applied)
                for stage in ("geometry", "cgi"):
                    if has_stage_work(tdoc, stage):
                        out, sctx = process_face(out, face, tdoc, seg, extras=dict(extras), stages=(stage,))
                        notes.extend(sctx.applied)
    if body.view == "mesh":  # tracked face mesh over the edited frame (region/landmark inspection)
        from aevex.ml.face.mesh import canonical_mesh

        tris = canonical_mesh().triangles
        overlay = out.copy()
        for track in doc.targets.track_ids:
            i = a.observation(body.frame, track)
            if i is None:
                continue
            lm = a.landmarks_px(i, w, h)[:468, :2]
            polys = [np.round(lm[t] * 4).astype(np.int32) for t in tris]
            cv2.polylines(overlay, polys, True, (255, 200, 90), 1, cv2.LINE_AA, shift=2)
        out = cv2.addWeighted(overlay, 0.45, out, 0.55, 0)
    if body.view == "split":
        mid = w // 2
        out = np.concatenate([frame[:, :mid], out[:, mid:]], axis=1)
        cv2.line(out, (mid, 0), (mid, h), (255, 255, 255), 1)
    ok, buf = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, 92])
    return Response(buf.tobytes(), media_type="image/jpeg", headers={"X-Aevex-Notes": ",".join(notes)[:500], "Cache-Control": "no-store"})


class RenderRequest(BaseModel):
    preview: bool = False
    range: tuple[int, int] | None = None
    options: dict = Field(default_factory=dict)
    document: dict | None = None


@router.post("/projects/{project_id}/renders", response_model=JobOut, status_code=202)
def start_render(project_id: str, body: RenderRequest, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    from aevex.services.transcoding.presets import ExportOptions

    project = require_project(db, project_id, user, "editor")
    if not project.analysis_key:
        raise HTTPException(409, "analysis not available yet")
    doc = EditDocument.model_validate(body.document if body.document is not None else (project.edit_document or {}))
    anchor_strokes(db, project, doc)
    from aevex.api.projects import require_edit_rights

    require_edit_rights(db, project)
    ExportOptions(**body.options)
    from aevex.services.jobs import supersede

    supersede(db, kind="render", project_id=project.id, reason="replaced by a newer render")  # one render at a time
    job = create_job(db, "render", project_id=project.id, user_id=user.id,
                     params={"preview": body.preview, "range": body.range, "options": body.options,
                             "document": doc.model_dump(mode="json")})
    enqueue(job)
    return job_out(job)
