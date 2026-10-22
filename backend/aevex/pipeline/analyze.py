"""Face analysis job: tracking, landmarks, blendshapes, head pose, scene cuts, track summaries."""

from __future__ import annotations

import shutil
import tempfile
from pathlib import Path

import cv2
import numpy as np
from sqlalchemy import delete

from aevex.core.config import get_settings
from aevex.core.db import session_scope
from aevex.core.storage import get_storage
from aevex.ml import features
from aevex.ml.face.pose import Camera, HeadPose, estimate_pose
from aevex.ml.face.quality import measure, quality_score
from aevex.ml.face.tracker import FaceTracker
from aevex.ml.temporal.scene import SceneCutDetector, cuts_from_scores
from aevex.models import FaceTrack, MediaAsset, Project
from aevex.pipeline.analysis_store import AnalysisBuilder, save_analysis
from aevex.services.assets import store_asset
from aevex.services.jobs import JobContext, job_handler
from aevex.services.media_ingestion.probe import MediaInfo
from aevex.services.transcoding.frames import FrameDecoder

features.register("face.analysis", "available", models=("mediapipe_face_landmarker",))
features.register("temporal.scene_cuts", "available")


def _online_cut(scores: list[float]) -> bool:
    if len(scores) < 2:
        return False
    s = scores[-1]
    recent = np.median(scores[-8:-1]) if len(scores) > 2 else 0.0
    return s > 27.0 and s > 2.5 * recent + 3


def run_analysis(video: Path, info: MediaInfo, *, on_progress=None, should_cancel=None, max_side: int = 1280):
    """Analyze a video file. Returns (builder, summary dict, per-track best crops)."""
    dec = FrameDecoder(video, info, depth=8, max_side=max_side, square_pixels=True)
    builder = AnalysisBuilder(dec.width, dec.height)
    cam = Camera.approximate(dec.width, dec.height)
    tracker = FaceTracker()
    scene = SceneCutDetector()
    scale_to_source = (info.video.display_width / dec.width) if info.video else 1.0
    expected = max(1, int((info.video.duration or info.duration or 1) * (info.video.fps or 25))) if info.video else 1
    poses: dict[int, HeadPose] = {}
    best: dict[int, tuple[float, int, np.ndarray]] = {}
    track_stats: dict[int, dict] = {}
    scores: list[float] = []
    for fr in dec:
        score = scene.score(fr.image)
        scores.append(score)
        cut = _online_cut(scores)
        builder.add_frame(fr.time, fr.pts, score)
        if cut:
            poses.clear()
        for ob in tracker.process(fr.index, fr.image, cut=cut):
            try:
                pose = estimate_pose(ob.landmarks, cam, poses.get(ob.track_id))
            except (ValueError, cv2.error):
                continue
            poses[ob.track_id] = pose
            yaw, pitch, roll = pose.euler_deg()
            q = measure(fr.image, ob.landmarks, scale_to_source=scale_to_source, euler=(yaw, pitch, roll),
                        blend=ob.blendshapes, presence=ob.presence)
            qs = quality_score(q)
            builder.add_obs(fr.index, ob.track_id, ob.landmarks, ob.presence, ob.blendshapes, pose.rvec, pose.tvec, pose.error, qs)
            st = track_stats.setdefault(ob.track_id, {"frames": 0, "first": fr.index, "last": fr.index, "px": 0.0,
                                                       "yaw_min": 999.0, "yaw_max": -999.0})
            st["frames"] += 1
            st["last"] = fr.index
            st["px"] += q.face_px
            st["yaw_min"] = min(st["yaw_min"], yaw)
            st["yaw_max"] = max(st["yaw_max"], yaw)
            if qs > best.get(ob.track_id, (-1.0, 0, None))[0]:
                x0, y0, x1, y1 = ob.bbox
                cx, cy, s = (x0 + x1) / 2, (y0 + y1) / 2, max(x1 - x0, y1 - y0) * 1.6
                h, w = fr.image.shape[:2]
                crop = fr.image[int(max(cy - s / 2, 0)):int(min(cy + s / 2, h)), int(max(cx - s / 2, 0)):int(min(cx + s / 2, w))]
                best[ob.track_id] = (qs, fr.index, cv2.resize(crop, (256, 256), interpolation=cv2.INTER_AREA) if crop.size else None)
        if on_progress and fr.index % 10 == 0:
            on_progress(min(fr.index / expected, 0.99))
        if should_cancel and fr.index % 30 == 0 and should_cancel():
            dec.close()
            raise InterruptedError()
    cuts = np.nonzero(cuts_from_scores(np.asarray(scores)))[0].tolist()
    embeddings = tracker.embeddings()
    tracks = []
    for tid, st in sorted(track_stats.items()):
        tracks.append({
            "track_index": tid, "first_frame": st["first"], "last_frame": st["last"], "num_frames": st["frames"],
            "mean_face_px": st["px"] / max(st["frames"], 1), "best_frame": best.get(tid, (0, st["first"], None))[1],
            "yaw_range": [round(st["yaw_min"], 1), round(st["yaw_max"], 1)],
        })
    n = builder.frame_times and len(builder.frame_times) or 0
    summary = {
        "frame_count": n,
        "duration": float(builder.frame_times[-1]) if n else 0.0,
        "width": builder.width,
        "height": builder.height,
        "scene_cuts": cuts,
        "tracks": tracks,
        "faces_detected_not_landmarkable": tracker.stats.detections_unlandmarkable,
        "unlandmarkable_frames": _ranges(tracker.stats.unlandmarkable_frames),
        "reidentified": tracker.stats.reidentified,
        "camera_vfov_deg": get_settings().camera_vertical_fov_deg,
    }
    extra = {}
    if embeddings:
        ids = sorted(embeddings)
        extra = {"x_track_ids": np.asarray(ids, np.int32), "x_track_embeddings": np.stack([embeddings[i] for i in ids])}
    return builder, summary, best, extra


def _ranges(frames: list[int]) -> list[list[int]]:
    out: list[list[int]] = []
    for f in frames:
        if out and f - out[-1][1] <= 3:
            out[-1][1] = f
        else:
            out.append([f, f])
    return out


@job_handler("analyze", queue="vision")
def analyze_project(ctx: JobContext) -> dict:
    pid = ctx.project_id
    with session_scope() as db:
        project = db.get(Project, pid)
        proxy = db.get(MediaAsset, project.proxy_asset_id)
        info = MediaInfo.from_dict(proxy.media_info)
        key, owner = proxy.storage_key, project.owner_id
        project.status = "analyzing"
    work = Path(tempfile.mkdtemp(dir=get_settings().scratch_dir, prefix="analyze-"))
    try:
        ctx.stage("Tracking faces", 0.0, 0.9)
        with get_storage().local_copy(key) as video:
            try:
                builder, summary, best, extra = run_analysis(Path(video), info, on_progress=ctx.progress,
                                                             should_cancel=ctx.cancel_requested)
            except InterruptedError:
                from aevex.services.jobs import JobCancelled

                raise JobCancelled()
        ctx.stage("Saving analysis", 0.9, 1.0)
        akey = f"projects/{pid}/analysis/analysis.npz"
        save_analysis(akey, builder, extra)
        with session_scope() as db:
            db.execute(delete(FaceTrack).where(FaceTrack.project_id == pid))
            for old in db.query(MediaAsset).filter(MediaAsset.project_id == pid, MediaAsset.kind == "thumbnail"):
                get_storage().delete(old.storage_key)
                db.delete(old)
            db.flush()
            for t in summary["tracks"]:
                tkey = None
                crop = best.get(t["track_index"], (0, 0, None))[2]
                if crop is not None:
                    path = work / f"track{t['track_index']}.jpg"
                    cv2.imwrite(str(path), crop, [cv2.IMWRITE_JPEG_QUALITY, 90])
                    tkey = f"projects/{pid}/analysis/track_{t['track_index']}.jpg"
                    store_asset(db, path=path, key=tkey, kind="thumbnail", owner_id=owner, project_id=pid,
                                media_info={"track_index": t["track_index"]}, commit=False)
                db.add(FaceTrack(project_id=pid, track_index=t["track_index"], first_frame=t["first_frame"],
                                 last_frame=t["last_frame"], num_frames=t["num_frames"], best_frame=t["best_frame"],
                                 mean_face_px=t["mean_face_px"], thumbnail_key=tkey, stats={"yaw_range": t["yaw_range"]}))
            project = db.get(Project, pid)
            project.analysis_key = akey
            project.analysis_summary = {**(project.analysis_summary or {}), **summary}
            doc = dict(project.edit_document or {})
            if summary["tracks"]:
                # track numbers are new after every analysis, so people (and discarded faces) start over;
                # a person's own edits go back to the shared edits
                from aevex.pipeline.analysis_store import load_analysis
                from aevex.pipeline.people import initial_people, suggest_people

                fps = (info.video.fps if info.video else None) or 25.0
                people = initial_people(suggest_people(load_analysis(akey), summary["tracks"], fps))
                doc.update(people=people, discarded=[],
                           targets={"track_ids": sorted(t for p in people if p["edit"] for t in p["tracks"])})
                project.edit_document = doc
                project.document_version = (project.document_version or 1) + 1
            project.status = "ready"
        return {"frames": summary["frame_count"], "tracks": len(summary["tracks"]), "scene_cuts": summary["scene_cuts"]}
    except Exception:
        with session_scope() as db:
            p = db.get(Project, pid)
            if p is not None and p.status == "analyzing":
                p.status = "error"
        raise
    finally:
        shutil.rmtree(work, ignore_errors=True)
