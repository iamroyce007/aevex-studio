"""Project ingestion (validate → source → proxy → original audio) and plain exports."""

from __future__ import annotations

import shutil
import tempfile
from pathlib import Path

from aevex.core.config import get_settings
from aevex.core.db import session_scope
from aevex.core.storage import get_storage
from aevex.models import MediaAsset, Project
from aevex.services.assets import store_asset
from aevex.services.jobs import JobContext, create_job, enqueue, job_handler
from aevex.services.media_ingestion.images import extract_sequence_zip, sequence_to_mezzanine
from aevex.services.media_ingestion.probe import MediaInfo, probe
from aevex.services.media_ingestion.validate import validate_media
from aevex.services.transcoding.audio import extract_original_audio
from aevex.services.transcoding.export import Cancelled, transcode
from aevex.services.transcoding.presets import ExportOptions
from aevex.services.transcoding.proxy import make_proxy


class IngestError(RuntimeError):
    pass


def _set_project(project_id: str, **fields) -> None:
    with session_scope() as db:
        p = db.get(Project, project_id)
        if p is not None:
            for k, v in fields.items():
                setattr(p, k, v)


@job_handler("ingest", queue="media")
def ingest_project(ctx: JobContext) -> dict:
    pid = ctx.project_id
    assert pid is not None
    storage = get_storage()
    upload_key: str = ctx.params["upload_key"]
    filename: str = ctx.params["filename"]
    _set_project(pid, status="ingesting")
    work = Path(tempfile.mkdtemp(dir=get_settings().scratch_dir, prefix="ingest-"))
    try:
        with storage.local_copy(upload_key) as local:
            src = Path(local)
            if src.suffix.lower() == ".zip":
                ctx.stage("Extracting image sequence", 0.0, 0.1)
                frames = extract_sequence_zip(src, work / "frames")
                fps = float(ctx.params.get("sequence_fps") or 24.0)
                src = sequence_to_mezzanine(work / "frames", frames[0].suffix, fps, work / "sequence.mkv")
                filename = Path(filename).with_suffix(".mkv").name
            ctx.stage("Validating media", 0.1, 0.15)
            result = validate_media(src, "video")
            if not result.ok:
                raise IngestError("; ".join(result.errors))
            info: MediaInfo = result.info  # type: ignore[assignment]
            ctx.stage("Storing source", 0.15, 0.2)
            with session_scope() as db:
                project = db.get(Project, pid)
                assert project is not None
                owner = project.owner_id
                source_key = f"projects/{pid}/source/{Path(filename).name}"
                src_asset = store_asset(db, path=src, key=source_key, kind="source", owner_id=owner,
                                        project_id=pid, media_info=info.to_dict(), filename=filename)
                project.source_asset_id = src_asset.id
                project.analysis_summary = {**(project.analysis_summary or {}), "warnings": result.warnings}
            ctx.stage("Building proxy", 0.2, 0.85)
            proxy_path = work / "proxy.mp4"
            make_proxy(src, info, proxy_path, on_progress=ctx.progress)
            proxy_info = probe(proxy_path)
            with session_scope() as db:
                proxy_asset = store_asset(db, path=proxy_path, key=f"projects/{pid}/proxy.mp4", kind="proxy",
                                          owner_id=owner, project_id=pid, media_info=proxy_info.to_dict())
                db.get(Project, pid).proxy_asset_id = proxy_asset.id
            audio_id = None
            if info.audio:
                ctx.stage("Preserving original audio", 0.85, 0.95)
                audio_path = extract_original_audio(src, info, work / "original_audio.mka")
                with session_scope() as db:
                    a = store_asset(db, path=audio_path, key=f"projects/{pid}/original_audio.mka", kind="audio",
                                    owner_id=owner, project_id=pid, media_info=probe(audio_path).to_dict())
                    db.get(Project, pid).audio_asset_id = a.id
                    audio_id = a.id
        if upload_key != source_key:
            storage.delete(upload_key)
        ctx.stage("Finalizing", 0.95, 1.0)
        next_job = None
        from aevex.services.jobs.runner import HANDLERS

        if ctx.params.get("auto_analyze", True) and "analyze" in HANDLERS:
            with session_scope() as db:
                job = create_job(db, "analyze", project_id=pid, user_id=ctx.user_id)
                next_job = job.id
            _set_project(pid, status="analyzing")
            enqueue(job)
        else:
            _set_project(pid, status="ready")
        return {"source_asset_id": src_asset.id, "proxy_asset_id": proxy_asset.id, "audio_asset_id": audio_id,
                "warnings": result.warnings, "next_job_id": next_job}
    except Exception:
        _set_project(pid, status="error")
        raise
    finally:
        shutil.rmtree(work, ignore_errors=True)


@job_handler("export", queue="media")
def export_project(ctx: JobContext) -> dict:
    """Transcode-only export of the project source (no edits) using any available preset."""
    pid = ctx.project_id
    opts = ExportOptions(**ctx.params.get("options", {}))
    clip = tuple(ctx.params["clip"]) if ctx.params.get("clip") else None
    with session_scope() as db:
        project = db.get(Project, pid)
        src_asset = db.get(MediaAsset, project.source_asset_id)
        info = MediaInfo.from_dict(src_asset.media_info)
        key, owner = src_asset.storage_key, project.owner_id
    work = Path(tempfile.mkdtemp(dir=get_settings().scratch_dir, prefix="export-"))
    try:
        with get_storage().local_copy(key) as src:
            ctx.stage("Encoding", 0.0, 0.95)
            from aevex.services.transcoding.export import plan_export

            ext = plan_export(opts, info, Path(src)).extension
            out = work / f"export{ext}"
            try:
                frames, plan = transcode(Path(src), info, opts, out, clip=clip, on_progress=ctx.progress,
                                         should_cancel=ctx.cancel_requested)
            except Cancelled:
                from aevex.services.jobs import JobCancelled

                raise JobCancelled()
        ctx.stage("Storing output", 0.95, 1.0)
        with session_scope() as db:
            asset = store_asset(db, path=out, key=f"projects/{pid}/exports/{ctx.job_id}{ext}", kind="output",
                                owner_id=owner, project_id=pid, media_info=probe(out).to_dict(),
                                filename=f"export_{opts.preset}{ext}")
        return {"asset_id": asset.id, "frames": frames, "encoder": plan.video.encoder, "notes": plan.notes}
    finally:
        shutil.rmtree(work, ignore_errors=True)
