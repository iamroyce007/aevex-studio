"""Voice in the pipeline: processing a project's dialogue for renders/previews, and analysing
voice references (consent-checked) for reference-guided parameters.

Mode A (DSP) is the only mode that runs. Mode B (neural voice conversion) needs a licensed model in an
isolated service and voice-training consent; until one is integrated a document asking for it gets a
note and its audio is left untouched (never silently replaced by DSP).
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf
from sqlalchemy import select

from aevex.core.audit import audit
from aevex.core.config import get_settings
from aevex.core.db import session_scope
from aevex.core.storage import get_storage
from aevex.ml import features
from aevex.ml.voice import dsp
from aevex.models import AgeProfile, Character, MediaAsset, ReferenceMedia
from aevex.pipeline.keyframes import module_params
from aevex.schemas.edit import EditDocument
from aevex.services.consent import ConsentError, require_consent
from aevex.services.jobs import JobCancelled, JobContext, job_handler
from aevex.services.media_ingestion.probe import MediaInfo
from aevex.services.transcoding.audio import decode_pcm

DSP_NOTE = "DSP voice transformation (WORLD vocoder): changes pitch/formants/timbre; not identity-preserving neural de-aging"


def voice_params(doc: EditDocument, notes: list[str] | None = None, current_stats: dict | None = None) -> dsp.VoiceParams | None:
    """Parameters for this document, or None when the voice is untouched."""
    notes = notes if notes is not None else []
    st = doc.modules.get("voice")
    if st is None or not st.enabled:
        return None
    p = module_params(doc, "voice", 0) or {}
    if p.get("mode") == "neural":
        notes.append("neural voice conversion is unavailable (no licensed model in an isolated service); audio left unchanged")
        return None
    if p.get("dialogue_separation"):
        notes.append("dialogue separation is unavailable; background inside speech segments is processed with the voice")
    ref = None
    if p.get("reference_profile") and float(p.get("reference_strength", 50) or 0) > 0:
        ref_stats = profile_voice_stats(str(p["reference_profile"]), notes)
        if ref_stats and current_stats:
            ref = dsp.reference_deltas(current_stats, ref_stats, float(p.get("reference_strength", 50)) / 100)
    vp = dsp.from_controls(p, ref)
    return None if vp.is_identity() else vp


def needs_reference(doc: EditDocument) -> bool:
    st = doc.modules.get("voice")
    return bool(st and st.enabled and st.params.get("reference_profile"))


def profile_voice_stats(profile_id: str, notes: list[str]) -> dict | None:
    """Median voice measurements over the profile's analysed voice references (voice-reference consent required)."""
    with session_scope() as db:
        prof = db.get(AgeProfile, profile_id)
        if prof is None:
            notes.append(f"voice reference profile {profile_id} not found")
            return None
        ch = db.get(Character, prof.character_id)
        if ch is None or ch.status != "active":
            notes.append("voice reference: character unavailable")
            return None
        try:
            require_consent(db, prof.character_id, "voice_reference")
        except ConsentError as exc:
            notes.append(f"voice reference: {exc}")
            return None
        refs = db.scalars(select(ReferenceMedia).where(ReferenceMedia.age_profile_id == profile_id,
                                                       ReferenceMedia.kind == "voice", ReferenceMedia.status == "ready")).all()
        stats = [r.analysis.get("voice") for r in refs if (r.analysis or {}).get("voice")]
    if not stats:
        notes.append("voice reference profile has no analysed voice references")
        return None
    keys = set.intersection(*(set(s) for s in stats))
    return {k: float(np.median([s[k] for s in stats])) for k in keys}


def process_audio_file(source: Path, info: MediaInfo, doc: EditDocument, out_wav: Path, *, clip: tuple[float, float] | None = None,
                       notes: list[str] | None = None) -> tuple[Path | None, dict]:
    """Decode the first audio stream on the normalized timeline, transform dialogue, write float WAV.
    Returns (path or None when nothing changes, report)."""
    notes = notes if notes is not None else []
    if not info.audio:
        return None, {}
    with tempfile.TemporaryDirectory(dir=get_settings().scratch_dir) as tmp:
        wav, sr, _ = decode_pcm(source, info, Path(tmp) / "in.wav")
        audio, sr = sf.read(wav, dtype="float32", always_2d=True)
    cur = None
    if needs_reference(doc):
        voice = audio.mean(1) if audio.shape[1] <= 2 else audio[:, 2]
        cur = dsp.voice_stats(voice, sr)
    vp = voice_params(doc, notes, cur)
    if vp is None:
        return None, {}
    regions = None
    if clip is not None:  # only speech inside the clip is processed; the rest stays original
        voice = audio.mean(1) if audio.shape[1] <= 2 else audio[:, 2]
        a, b = int(clip[0] * sr), int(clip[1] * sr)
        regions = [(s + a, t + a) for s, t in dsp.speech_regions(voice[a:b], sr)]
    out, report = dsp.process(audio, sr, vp, regions=regions)
    sf.write(out_wav, out, sr, subtype="FLOAT")
    report["mode"] = "dsp"
    report["notice"] = DSP_NOTE
    if cur:
        report["current_voice"] = cur
    return out_wav, report


# --------------------------------------------------------------------------- voice references
def analyze_voice_reference_inline(rid: str, *, user_id: str | None = None) -> dict:
    with session_scope() as db:
        ref = db.get(ReferenceMedia, rid)
        if ref is None:
            raise JobCancelled()
        cid = ref.character_id
        require_consent(db, cid, "voice_reference")  # enforced in the worker, not only the API
        asset = db.get(MediaAsset, ref.asset_id)
        key, info = asset.storage_key, MediaInfo.from_dict(asset.media_info)
        ref.status = "analyzing"
    with get_storage().local_copy(key) as local, tempfile.TemporaryDirectory(dir=get_settings().scratch_dir) as tmp:
        wav, sr, _ = decode_pcm(Path(local), info, Path(tmp) / "ref.wav", mono=True)
        x, sr = sf.read(wav, dtype="float32")
    stats = dsp.voice_stats(x, sr)
    with session_scope() as db:
        ref = db.get(ReferenceMedia, rid)
        ref.analysis = {**(ref.analysis or {}), "voice": stats,
                        "warnings": [] if stats else ["no speech was detected in this reference"]}
        ref.status = "ready" if stats else "failed"
        audit(db, "reference.analyzed", "reference_media", rid, actor_id=user_id, character_id=cid,
              details={"kind": "voice", "speech_seconds": stats.get("speech_seconds", 0)}, commit=False)
    return {"voice": stats}


@job_handler("voice_reference_analyze", queue="media")
def voice_reference_job(ctx: JobContext) -> dict:
    ctx.stage("Measuring voice (pitch, timbre, harmonicity, jitter, tremor)", 0.0, 1.0)
    try:
        return analyze_voice_reference_inline(ctx.params["reference_id"], user_id=ctx.user_id)
    except Exception:
        with session_scope() as db:
            ref = db.get(ReferenceMedia, ctx.params["reference_id"])
            if ref is not None and ref.status == "analyzing":
                ref.status = "failed"
        raise


features.register("voice.dsp", "available", DSP_NOTE)
features.register("voice.reference", "experimental", "parameters derived from the character's consented voice references")
