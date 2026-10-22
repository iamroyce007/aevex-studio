from __future__ import annotations

import cv2
from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import Response
from pydantic import BaseModel
from sqlalchemy import select
from sqlalchemy.orm import Session

from aevex.api.deps import asset_url, job_out
from aevex.core.db import get_db
from aevex.core.security import get_current_user, require_project
from aevex.ml.face.pose import HeadPose
from aevex.models import FaceTrack, MediaAsset, Project, User
from aevex.pipeline.analysis_store import Analysis, load_analysis
from aevex.schemas.api import JobOut
from aevex.services.frame_store import FrameNotFound, get_frame
from aevex.services.jobs import create_job, enqueue
from aevex.services.media_ingestion.probe import MediaInfo

router = APIRouter(tags=["analysis"])


def project_analysis(db: Session, project: Project) -> Analysis:
    if not project.analysis_key:
        raise HTTPException(409, "analysis not available yet")
    return load_analysis(project.analysis_key)


def anchor_strokes(db: Session, project: Project, doc) -> None:
    """Anchor new brush strokes to the tracked face of the frame they were painted on."""
    if not project.analysis_key or not any(s.anchors == [] for st in doc.modules.values() for s in st.masks):
        return
    from aevex.ml.feature_tracking.masks import anchor_document

    video = MediaInfo.from_dict(db.get(MediaAsset, project.source_asset_id).media_info).video
    anchor_document(doc, load_analysis(project.analysis_key), video.display_width, video.display_height)


@router.post("/projects/{project_id}/analyze", response_model=JobOut, status_code=202)
def reanalyze(project_id: str, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    project = require_project(db, project_id, user, "editor")
    if not project.proxy_asset_id:
        raise HTTPException(409, "project media is not ingested yet")
    job = create_job(db, "analyze", project_id=project.id, user_id=user.id)
    enqueue(job)
    return job_out(job)


@router.get("/projects/{project_id}/analysis")
def get_analysis(project_id: str, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    project = require_project(db, project_id, user)
    a = project_analysis(db, project)
    tracks = []
    for t in db.scalars(select(FaceTrack).where(FaceTrack.project_id == project.id).order_by(FaceTrack.track_index)):
        thumb = db.scalar(select(MediaAsset).where(MediaAsset.storage_key == t.thumbnail_key)) if t.thumbnail_key else None
        frames = a.track_frames(t.track_index)
        tracks.append({
            "track_index": t.track_index, "label": t.label, "first_frame": t.first_frame, "last_frame": t.last_frame,
            "num_frames": t.num_frames, "best_frame": t.best_frame, "mean_face_px": round(t.mean_face_px, 1),
            "stats": t.stats, "thumbnail_url": asset_url(thumb, user) if thumb else None,
            "presence_ranges": _ranges(frames.tolist()),
        })
    s = project.analysis_summary or {}
    from aevex.pipeline.people import suggest_people

    fps = (len(a.frame_times) - 1) / max(float(a.frame_times[-1] - a.frame_times[0]), 1e-6) if a.frame_count > 1 else 25.0
    return {
        "frame_count": a.frame_count,
        "suggested_people": suggest_people(a, tracks, fps),
        "frame_times": [round(float(x), 6) for x in a.frame_times],
        "width": a.width, "height": a.height,
        "scene_cuts": s.get("scene_cuts", []),
        "tracks": tracks,
        "unlandmarkable_frames": s.get("unlandmarkable_frames", []),
        "warnings": s.get("warnings", []),
    }


def _ranges(frames: list[int]) -> list[list[int]]:
    out: list[list[int]] = []
    for f in frames:
        if out and f == out[-1][1] + 1:
            out[-1][1] = f
        else:
            out.append([f, f])
    return out


@router.get("/projects/{project_id}/analysis/frames/{frame}")
def faces_at(project_id: str, frame: int, landmarks: bool = False, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    project = require_project(db, project_id, user)
    a = project_analysis(db, project)
    if not 0 <= frame < a.frame_count:
        raise HTTPException(404, "frame out of range")
    faces = []
    for i in a.observations_at(frame):
        lm = a.landmarks_norm(i)
        yaw, pitch, roll = HeadPose(a.obs_rvec[i], a.obs_tvec[i], 0).euler_deg()
        face = {
            "track_index": int(a.obs_track[i]),
            "bbox": [round(float(v), 5) for v in (lm[:468, 0].min(), lm[:468, 1].min(), lm[:468, 0].max(), lm[:468, 1].max())],
            "presence": round(float(a.obs_presence[i]), 3),
            "pose": {"yaw": round(yaw, 1), "pitch": round(pitch, 1), "roll": round(roll, 1)},
            "quality": round(float(a.obs_quality[i]), 3),
        }
        if landmarks:
            face["landmarks"] = [[round(float(x), 5), round(float(y), 5)] for x, y in lm[:, :2]]
        faces.append(face)
    return {"frame": frame, "time": float(a.frame_times[frame]), "faces": faces}


class TrackPatch(BaseModel):
    label: str


@router.patch("/projects/{project_id}/tracks/{track_index}")
def label_track(project_id: str, track_index: int, body: TrackPatch, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    project = require_project(db, project_id, user, "editor")
    t = db.scalar(select(FaceTrack).where(FaceTrack.project_id == project.id, FaceTrack.track_index == track_index))
    if t is None:
        raise HTTPException(404, "track not found")
    t.label = body.label[:200]
    db.commit()
    return {"track_index": t.track_index, "label": t.label}


@router.get("/projects/{project_id}/frames/{frame}.jpg")
def frame_image(project_id: str, frame: int, max_side: int = 1280, source: bool = False,
                user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    project = require_project(db, project_id, user)
    a = project_analysis(db, project)
    if not 0 <= frame < a.frame_count:
        raise HTTPException(404, "frame out of range")
    asset = db.get(MediaAsset, project.source_asset_id if source else project.proxy_asset_id)
    try:
        img = get_frame(asset.storage_key, MediaInfo.from_dict(asset.media_info), float(a.frame_times[frame]),
                        max_side=min(max(max_side, 64), 4096))
    except FrameNotFound as exc:
        raise HTTPException(404, str(exc)) from exc
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 90])
    return Response(buf.tobytes(), media_type="image/jpeg", headers={"Cache-Control": "private, max-age=600"})


@router.get("/projects/{project_id}/eyes")
def project_eyes(project_id: str, track: int, profile: str | None = None, user: User = Depends(get_current_user),
                 db: Session = Depends(get_db)):
    """This person's eye properties fitted from the video, and (with an age profile) how they differ from the
    profile's, with suggested Under Eyes starting values where the difference is beyond the uncertainty."""
    from aevex.models import AgeProfile
    from aevex.core.security import require_character
    from aevex.pipeline.eyes import load_eye_report, video_eye_fits, video_vs_profile
    from aevex.services.consent import ConsentError, require_consent

    project = require_project(db, project_id, user)
    a = project_analysis(db, project)
    props = video_eye_fits(project.id, a).properties(track)
    if props is None:
        raise HTTPException(404, "this person is not on screen long enough to fit their eyes")
    out: dict = {"video": props}
    if profile:
        prof = db.get(AgeProfile, profile)
        if prof is None:
            raise HTTPException(404, "profile not found")
        require_character(db, prof.character_id, user)
        try:
            require_consent(db, prof.character_id, "face_reference")
        except ConsentError as exc:
            raise HTTPException(403, str(exc)) from exc
        rep = load_eye_report(prof.character_id, prof.id)
        if rep is None:
            raise HTTPException(409, "this profile has no eye model yet: rebuild it")
        out["comparison"] = video_vs_profile(props, rep["properties"])
    return out
