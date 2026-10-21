"""Voice A/B preview and measurements for a project's dialogue."""

from __future__ import annotations

import io
import json
import tempfile
from pathlib import Path

import soundfile as sf
from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import Response
from pydantic import BaseModel, Field, ValidationError
from sqlalchemy.orm import Session

from aevex.core.config import get_settings
from aevex.core.db import get_db
from aevex.core.security import get_current_user, require_project
from aevex.core.storage import get_storage
from aevex.ml.voice import dsp
from aevex.models import MediaAsset, User
from aevex.schemas.edit import EditDocument
from aevex.services.media_ingestion.probe import MediaInfo
from aevex.services.transcoding.audio import decode_pcm

router = APIRouter(tags=["voice"])
MAX_PREVIEW_S = 30.0


class VoicePreview(BaseModel):
    start: float = Field(0.0, ge=0)
    duration: float = Field(10.0, gt=0, le=MAX_PREVIEW_S)
    variant: str = Field("processed", pattern="^(processed|original)$")
    document: dict | None = None


def _source_audio(db: Session, project) -> tuple[Path, MediaInfo, str]:
    asset = db.get(MediaAsset, project.source_asset_id)
    info = MediaInfo.from_dict(asset.media_info)
    if not info.audio:
        raise HTTPException(409, "this project's media has no audio")
    return asset.storage_key, info, asset.id


@router.post("/projects/{project_id}/voice/preview")
def voice_preview(project_id: str, body: VoicePreview, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    """A/B audition: the same window of dialogue, original or processed with the document's voice settings."""
    from aevex.pipeline.voice import DSP_NOTE, needs_reference, voice_params

    project = require_project(db, project_id, user)
    try:
        doc = EditDocument.model_validate(body.document if body.document is not None else (project.edit_document or {}))
    except ValidationError as exc:
        raise HTTPException(422, exc.errors(include_url=False, include_context=False)) from exc
    key, info, _ = _source_audio(db, project)
    with get_storage().local_copy(key) as local, tempfile.TemporaryDirectory(dir=get_settings().scratch_dir) as tmp:
        wav, sr, _ = decode_pcm(Path(local), info, Path(tmp) / "a.wav")
        audio, sr = sf.read(wav, dtype="float32", always_2d=True)
    a, b = int(body.start * sr), int((body.start + body.duration) * sr)
    seg = audio[a:b]
    if len(seg) == 0:
        raise HTTPException(404, "window is outside the audio")
    notes: list[str] = []
    report: dict = {"variant": body.variant}
    if body.variant == "processed":
        voice = seg.mean(1) if seg.shape[1] <= 2 else seg[:, 2]
        cur = dsp.voice_stats(voice, sr) if needs_reference(doc) else None
        vp = voice_params(doc, notes, cur)
        if vp is not None:
            seg, rep = dsp.process(seg, sr, vp)
            report.update({k: v for k, v in rep.items() if k != "regions"}, mode="dsp", notice=DSP_NOTE)
    buf = io.BytesIO()
    sf.write(buf, seg, sr, format="WAV", subtype="PCM_16")
    report["notes"] = notes
    return Response(buf.getvalue(), media_type="audio/wav",
                    headers={"X-Aevex-Voice": json.dumps(report, default=str)[:4000], "Cache-Control": "no-store"})


@router.post("/projects/{project_id}/voice/analyze")
def voice_analyze(project_id: str, start: float = 0.0, duration: float = 60.0, user: User = Depends(get_current_user),
                  db: Session = Depends(get_db)):
    """Measurements of the project's dialogue (pitch, range, tilt, centroid, harmonicity, jitter, tremor)."""
    project = require_project(db, project_id, user)
    key, info, _ = _source_audio(db, project)
    with get_storage().local_copy(key) as local, tempfile.TemporaryDirectory(dir=get_settings().scratch_dir) as tmp:
        wav, sr, _ = decode_pcm(Path(local), info, Path(tmp) / "a.wav", mono=True)
        x, sr = sf.read(wav, dtype="float32")
    x = x[int(start * sr): int((start + min(duration, 120.0)) * sr)]
    return {"sample_rate": sr, "stats": dsp.voice_stats(x, sr)}
