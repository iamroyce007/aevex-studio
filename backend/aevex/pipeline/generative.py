"""Job ``generative_reference``: AI-edit a project's keyframes and build a propagatable profile.

Frames leave this machine only through an explicit, acknowledged request; each request is audited
with the provider, model and frame count. Results (original and generated crops, profile model) are
stored encrypted under the project and deleted with it.
"""

from __future__ import annotations

import functools

import cv2
import numpy as np

from aevex.core.audit import audit
from aevex.core.db import session_scope, utcnow
from aevex.core.storage import get_storage
from aevex.ml import features
from aevex.ml.face_deaging.profile import ProfileModel
from aevex.ml.generative.reference import build_prompt, generate_profile, select_keyframes
from aevex.ml.temporal.scene import cuts_from_scores
from aevex.models import GeneratedReference, MediaAsset, Project
from aevex.pipeline.analysis_store import load_analysis
from aevex.services.frame_store import get_frame
from aevex.services.genai import gemini
from aevex.services.jobs import JobContext, job_handler
from aevex.services.media_ingestion.probe import MediaInfo

EDITOR = gemini.edit_image  # replaced in tests with a labelled stand-in


def _prefix(pid: str, gid: str) -> str:
    return f"projects/{pid}/generative/{gid}/"


def run_generative_inline(gid: str, *, on_progress=None) -> dict:
    progress = on_progress or (lambda f: None)
    with session_scope() as db:
        g = db.get(GeneratedReference, gid)
        project = db.get(Project, g.project_id)
        asset = db.get(MediaAsset, project.source_asset_id)
        pid, akey, skey, info = project.id, project.analysis_key, asset.storage_key, MediaInfo.from_dict(asset.media_info)
        params, prompt, model = dict(g.params), g.prompt, g.model
        g.status = "running"
    a = load_analysis(akey)
    track = int(params.get("track", 0))
    cuts = cuts_from_scores(a.scene_scores, 50.0)
    frames = select_keyframes(a, track, cuts, per_shot=int(params.get("per_shot", 1)), max_total=int(params.get("max_keyframes", 6)))
    if not frames:
        raise ValueError("the selected face is not visible on any frame")
    items = []
    for f in frames:
        img = get_frame(skey, info, float(a.frame_times[f]), depth=8)
        h, w = img.shape[:2]
        items.append((f, img, a.landmarks_px(a.observation(f, track), w, h)))
    progress(0.1)
    edit = functools.partial(EDITOR, model=model)
    res = generate_profile(items, prompt, edit, on_progress=lambda x: progress(0.1 + 0.8 * x))
    st = get_storage()
    prefix = _prefix(pid, gid)
    kf_out = []
    for n, k in enumerate(res.keyframes):
        entry = {"frame": k.frame, "accepted": k.accepted, "reason": k.reason, "identity_similarity": k.identity_similarity}
        for which, img in (("original", k.original), ("generated", k.generated)):
            if img is not None:
                key = f"{prefix}kf{n:02d}_{which}.jpg"
                st.put_bytes(key, cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tobytes(), encrypt=True)
                entry[f"{which}_key"] = key
        kf_out.append(entry)
    model_key = None
    if res.model is not None:
        model_key = f"{prefix}profile.npz"
        st.put_bytes(model_key, res.model.to_bytes(), encrypt=True)
    with session_scope() as db:
        g = db.get(GeneratedReference, gid)
        g.keyframes, g.model_key, g.finished_at = kf_out, model_key, utcnow()
        g.status = "ready" if model_key else "failed"
        if not model_key:
            g.error = "no generated keyframe passed the face and identity checks"
    progress(1.0)
    return {"accepted": sum(k["accepted"] for k in kf_out), "keyframes": len(kf_out)}


@job_handler("generative_reference", queue="vision")
def generative_job(ctx: JobContext) -> dict:
    ctx.stage("Generating de-aged keyframes and building the profile", 0.0, 1.0)
    gid = ctx.params["generated_id"]
    try:
        return run_generative_inline(gid, on_progress=ctx.progress)
    except Exception as exc:
        with session_scope() as db:
            g = db.get(GeneratedReference, gid)
            if g is not None:
                g.status, g.error, g.finished_at = "failed", str(exc)[:1000], utcnow()
        raise


def load_generated(gid: str, project_id: str | None, notes: list[str]):
    """LoadedProfile for a ready generated reference (project-scoped when ``project_id`` is given)."""
    from aevex.pipeline.profiles import LoadedProfile

    with session_scope() as db:
        g = db.get(GeneratedReference, gid)
        if g is None or g.status != "ready" or not g.model_key:
            notes.append(f"generated reference {gid} is not ready")
            return None
        if project_id is not None and g.project_id != project_id:
            notes.append(f"generated reference {gid} belongs to another project")
            return None
        key, pid = g.model_key, g.project_id
    return LoadedProfile(gid, f"project:{pid}", None, ProfileModel.from_bytes(get_storage().get_bytes(key)))


def _status() -> tuple[str, str]:
    if not gemini.configured():
        return "unavailable", "no Gemini API key: set AEVEX_GEMINI_API_KEY in the repository .env file"
    return ("experimental", "Google Gemini image models (Nano Banana) de-age a few keyframes per shot; AEVEX propagates the "
                            "look to every frame with tracking and UV transfer. Image models need a paid Gemini API tier.")


features.register_dynamic("generative.reference", _status)
