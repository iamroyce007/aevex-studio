"""Rendering: decode → per-face graph (stabilised landmarks) → temporal correction layer → encode with audio."""

from __future__ import annotations

import hashlib
import json
import shutil
import tempfile
from collections.abc import Callable, Iterator
from pathlib import Path

import numpy as np

from aevex.core.config import get_settings
from aevex.core.db import session_scope
from aevex.core.storage import get_storage
from aevex.ml.face.pose import Camera, estimate_pose
from aevex.ml.face.segmenter import head_crop_box, shared_segmenter
from aevex.ml.temporal.landmarks import LandmarkStabilizer
from aevex.ml.temporal.scene import cuts_from_scores
from aevex.models import MediaAsset, Project
from aevex.pipeline.analysis_store import Analysis, load_analysis
from aevex.pipeline.graph import FaceFrame, load_modules, needs_segmentation, process_face
from aevex.pipeline.keyframes import module_params
from aevex.schemas.edit import EditDocument
from aevex.services.assets import store_asset
from aevex.services.jobs import JobCancelled, JobContext, job_handler
from aevex.services.media_ingestion.probe import MediaInfo, probe
from aevex.services.transcoding.export import Cancelled, encode_frames, plan_export
from aevex.services.transcoding.frames import Frame, FrameDecoder
from aevex.services.transcoding.presets import ExportOptions

load_modules()

from aevex.ml import features  # noqa: E402

features.register("temporal.stabilizer", "available",
                  "One-Euro landmark filtering + flow-gated correction-layer stabilisation, reset on cuts")


class FrameEditor:
    """Stateful per-video editor (temporal state lives here; one instance per render)."""

    def __init__(self, analysis: Analysis, doc: EditDocument, width: int, height: int, features: list[dict] | None = None,
                 project_id: str | None = None):
        self.a = analysis
        self.doc = doc
        self.w, self.h = width, height
        temporal = module_params(doc, "temporal", 0) or {"strength": 60, "landmark_smoothing": 50, "scene_cut_sensitivity": 50}
        self.cuts = cuts_from_scores(analysis.scene_scores, float(temporal.get("scene_cut_sensitivity", 50)))
        self.stabilizers = {t: LandmarkStabilizer(float(temporal.get("landmark_smoothing", 50))) for t in doc.targets.track_ids}
        # expression values scale several edits (smiles damp cheek edits, jaw opening damps the lower face); raw
        # per-frame blendshapes jitter, which made edit sizes pulse, so they are filtered like the landmarks
        from aevex.ml.temporal.landmarks import OneEuro

        self.blend_filters = {t: OneEuro(2.5, beta=4.0) for t in doc.targets.track_ids}
        self.temporal_strength = float(temporal.get("strength", 60))
        self.need_seg = needs_segmentation(doc)
        self._stage_work: dict[tuple[int, str], bool] = {}
        self.cam = Camera.approximate(width, height)
        self.poses: dict[int, object] = {}
        from aevex.ml.feature_tracking.tracker import MarkTracker

        self.extras: dict = {"camera": self.cam, "temporal": {}, "w": width, "h": height, "features": features or [],
                             "mark_tracker": MarkTracker(), "notes": []}
        from aevex.pipeline.profiles import load_profiles

        self.extras["reference_profiles"] = load_profiles(doc, self.extras["notes"], project_id)
        from aevex.pipeline.eyes import load_eye_shapes, video_eye_fits

        self.extras["eye_shapes"] = load_eye_shapes(doc, self.extras["notes"])
        self.extras["eye_video"] = video_eye_fits(project_id, analysis)
        ref = doc.modules.get("reference")
        if ref is not None and ref.enabled and self.extras["reference_profiles"]:
            ref_p = module_params(doc, "reference", 0) or {}
            self.temporal_strength = max(self.temporal_strength, float(ref_p.get("temporal_stability", 70) or 0))
        from aevex.ml.temporal.stabilizer import CorrectionStabilizer

        self.correction = CorrectionStabilizer(self.temporal_strength)

    def analysis_index(self, t: float) -> int | None:
        i = self.a.frame_at_time(t)
        if abs(float(self.a.frame_times[i]) - t) > 0.02:
            return None
        return i

    def edit(self, image: np.ndarray, t: float, *, stabilise: bool = True) -> tuple[np.ndarray, list]:
        idx = self.analysis_index(t)
        if idx is None:
            return image, []
        cut = bool(self.cuts[idx])
        if cut:
            self.correction.reset()
            self.poses.clear()
            self.extras["temporal"].clear()  # pose/geometry/accessory smoothing starts over in a new shot
            self.extras["mark_tracker"].reset()
        out = image
        contexts = []
        for track in self.doc.targets.track_ids:
            i = self.a.observation(idx, track)
            if i is None:
                continue
            lm = self.a.landmarks_px(i, self.w, self.h)
            if stabilise:
                lm = self.stabilizers[track](lm, t, cut)
            try:
                pose = estimate_pose(lm, self.cam, self.poses.get(track))
                self.poses[track] = pose
            except Exception:  # noqa: BLE001 - pose is optional for appearance nodes
                pose = None
            seg = None
            if self.need_seg:
                segm = shared_segmenter()
                if segm is not None:
                    seg = segm.segment(out, head_crop_box(lm, self.w, self.h))
            blend = self.a.obs_blend[i]
            if stabilise:
                f = self.blend_filters[track]
                if cut:
                    f.reset()
                blend = np.clip(f(blend.astype(np.float32), t), 0, 1)
            face = FaceFrame(idx, track, lm, blend, pose, float(self.a.obs_presence[i]))
            person = self.doc.person_of(track)
            extras = {**self.extras, "track": track, "time": t, "person": person.id if person else None}
            doc = self.doc.for_track(track)  # this person's own edits, or the shared ones
            edited, ctx = process_face(out, face, doc, seg, extras=extras)
            if stabilise and self.temporal_strength > 0:
                edited = self.correction.stabilise(track, out, edited, ctx)
            if self._has_stage(doc, "geometry"):
                edited, ctx = process_face(edited, face, doc, seg, extras=extras, stages=("geometry",))
            if self._has_stage(doc, "cgi"):
                edited, _ = process_face(edited, face, doc, seg, extras=extras, stages=("cgi",))
            out = edited
            contexts.append(ctx)
        return out, contexts

    def _has_stage(self, doc: EditDocument, stage: str) -> bool:
        key = (id(doc), stage)
        if key not in self._stage_work:
            from aevex.pipeline.graph import has_stage_work

            self._stage_work[key] = has_stage_work(doc, stage)
        return self._stage_work[key]


def render_video(source: Path, info: MediaInfo, analysis: Analysis, doc: EditDocument, opts: ExportOptions, out_path: Path, *,
                 frame_range: tuple[int, int] | None = None, max_side: int | None = None, features: list[dict] | None = None,
                 project_id: str | None = None, live_dir: Path | None = None,
                 on_progress: Callable[[float], None] | None = None, should_cancel: Callable[[], bool] | None = None) -> dict:
    clip = None
    if frame_range is not None:
        f0, f1 = frame_range
        t0 = float(analysis.frame_times[f0])
        t1 = float(analysis.frame_times[min(f1, analysis.frame_count - 1)]) + 1e-3
        clip = (t0, t1)
    voice_report: dict = {}
    voice_notes: list[str] = []
    voice_tmp = None
    override_audio = None
    if opts.audio != "none" and info.audio and "voice" in doc.modules:
        from aevex.pipeline.voice import process_audio_file

        voice_tmp = Path(tempfile.mkdtemp(dir=get_settings().scratch_dir, prefix="voice-"))
        override_audio, voice_report = process_audio_file(source, info, doc, voice_tmp / "dialogue.wav", clip=clip, notes=voice_notes)
    plan = plan_export(opts, info, source, clip=clip, override_audio=override_audio)
    dec = FrameDecoder(source, info, depth=plan.process_depth, max_side=max_side,
                       start_time=clip[0] if clip else None, end_time=clip[1] if clip else None)
    if live_dir is not None:  # also stream the frames as they are edited, so the editor can play them at once
        from aevex.services.renders import hls_output_args

        plan.extra_outputs = [hls_output_args(live_dir, dec.width, dec.height, plan.extra_maps[0] if plan.extra_maps else None)]
    editor = FrameEditor(analysis, doc, dec.width, dec.height, features, project_id)
    total = (frame_range[1] - frame_range[0] + 1) if frame_range else analysis.frame_count
    edited_frames = 0

    def frames() -> Iterator[Frame]:
        nonlocal edited_frames
        for fr in dec:
            if should_cancel and fr.index % 8 == 0 and should_cancel():
                dec.close()
                raise Cancelled()
            out, ctxs = editor.edit(fr.image, fr.time)
            edited_frames += bool(ctxs)
            if on_progress and fr.index % 4 == 0:
                on_progress(min(fr.index / max(total, 1), 0.99))
            yield Frame(fr.index, fr.pts, fr.time, out, fr.time_base)

    try:
        written = encode_frames(plan, frames(), out_path, info=info, width=dec.width, height=dec.height,
                                timeline_origin=clip[0] if clip else 0.0)
    finally:
        if voice_tmp is not None:
            shutil.rmtree(voice_tmp, ignore_errors=True)
    ref_sim = editor.extras.get("identity_similarities") or []
    stats = {"frames": written, "frames_with_edits": edited_frames, "encoder": plan.video.encoder,
             "notes": plan.notes + voice_notes + list(dict.fromkeys(editor.extras["notes"]))}
    if voice_report:
        stats["voice"] = {k: v for k, v in voice_report.items() if k != "regions"}
    if ref_sim:
        stats["identity_similarity"] = {"min": round(min(ref_sim), 4), "mean": round(sum(ref_sim) / len(ref_sim), 4)}
    return stats


def provenance(doc: EditDocument, project: Project, extra: dict) -> dict:
    from aevex import __version__
    from aevex.ml.adapters.registry import recorded_checksums

    doc_json = json.dumps(doc.model_dump(mode="json"), sort_keys=True)
    return {
        "generator": f"AEVEX Studio {__version__}",
        "ai_modified": True,
        "project_id": project.id,
        "edit_document_sha256": hashlib.sha256(doc_json.encode()).hexdigest(),
        "modules": sorted(k for k, v in doc.modules.items() if v.enabled),
        "base_model_checksums": recorded_checksums(),
        "character_id": project.character_id,
        "adapter_id": project.adapter_id,
        **extra,
    }


@job_handler("render", queue="vision")
def render_job(ctx: JobContext) -> dict:
    pid = ctx.project_id
    preview = bool(ctx.params.get("preview"))
    with session_scope() as db:
        project = db.get(Project, pid)
        doc = EditDocument.model_validate(ctx.params.get("document") or project.edit_document or {})
        asset = db.get(MediaAsset, project.proxy_asset_id if preview else project.source_asset_id)
        from aevex.services.rights import check, rights_of, summary

        dec = check(db, project.source_asset_id, "edit_transform")
        if dec.status == "not_permitted":
            raise PermissionError(f"editing this footage is not permitted: {dec.reason}")
        rights_summary = {**summary(rights_of(db, project.source_asset_id)), "edit_transform": dec.status}
        info = MediaInfo.from_dict(asset.media_info)
        key, owner, akey = asset.storage_key, project.owner_id, project.analysis_key
        db.expunge(project)
    if not akey:
        raise RuntimeError("project has no analysis yet")
    analysis = load_analysis(akey)
    opts = ExportOptions(**(ctx.params.get("options") or {}))
    if preview:
        opts = opts.model_copy(update={"preset": "mp4_h264", "quality": "draft", "resolution": "source"})
    fr = ctx.params.get("range")
    work = Path(tempfile.mkdtemp(dir=get_settings().scratch_dir, prefix="render-"))
    from aevex.services.renders import clean_live, live_dir, remux_to_mp4

    clean_live()
    live = live_dir(ctx.job_id, create=True)
    try:
        ctx.stage("Rendering", 0.0, 0.95)
        with get_storage().local_copy(key) as src:
            out = work / f"render{plan_export(opts, info, Path(src)).extension}"
            try:
                from aevex.pipeline.marks import features_for_project

                stats = render_video(Path(src), info, analysis, doc, opts, out, frame_range=tuple(fr) if fr else None,
                                     features=features_for_project(pid), project_id=pid,
                                     max_side=1280 if preview else None, live_dir=live,
                                     on_progress=ctx.progress, should_cancel=ctx.cancel_requested)
            except Cancelled:
                raise JobCancelled()
        ctx.stage("Storing output", 0.95, 1.0)
        kind = "preview" if preview else "output"
        playable = None if preview else remux_to_mp4(live, work / "playable.mp4")
        with session_scope() as db:
            project = db.get(Project, pid)
            out_asset = store_asset(db, path=out, key=f"projects/{pid}/renders/{ctx.job_id}{out.suffix}", kind=kind,
                                    owner_id=owner, project_id=pid, media_info=probe(out).to_dict(),
                                    filename=f"{project.name}_{'preview' if preview else 'render'}{out.suffix}")
            play_asset = out_asset if playable is None else store_asset(
                db, path=playable, key=f"projects/{pid}/renders/{ctx.job_id}.playable.mp4", kind="preview", owner_id=owner,
                project_id=pid, media_info=probe(playable).to_dict(), filename=f"{project.name}_preview.mp4")
            from aevex.models import GeneratedReference
            from aevex.pipeline.profiles import profile_ids

            gens = [{"id": g.id, "provider": g.provider, "model": g.model}
                    for g in (db.get(GeneratedReference, i) for i in profile_ids(doc) if i.startswith("gen-")) if g is not None]
            prov = provenance(doc, project, {"job_id": ctx.job_id, "output_sha256": out_asset.sha256, "range": fr,
                                             "source_rights": rights_summary, "generative_references": gens, **stats})
            pkey = f"projects/{pid}/renders/{ctx.job_id}.provenance.json"
            store_asset(db, path=_write_json(work / "provenance.json", prov), key=pkey, kind="provenance", owner_id=owner,
                        project_id=pid, filename="provenance.json")
        return {"asset_id": out_asset.id, "preview_asset_id": play_asset.id,
                "live_offset": float(analysis.frame_times[fr[0]]) if fr else 0.0, **stats}
    finally:
        shutil.rmtree(work, ignore_errors=True)


def _write_json(path: Path, data: dict) -> Path:
    path.write_text(json.dumps(data, indent=2, default=str))
    return path
