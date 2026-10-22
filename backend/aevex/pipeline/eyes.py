"""Eye model of an age profile: the multi-reference periocular fit, its evidence and coverage.

Uses the same frames the profile's appearance model uses (approved, natural or unknown styling, rights and consent
checked). The fitted values and per-reference evidence are biometric, so they are stored encrypted; the profile's
database summary carries only confidences, counts and requests for more references.
"""

from __future__ import annotations

import io
import json
from datetime import datetime, timezone

import cv2
import numpy as np
from sqlalchemy import select

from aevex.core.audit import audit
from aevex.core.db import session_scope
from aevex.ml.face.segmenter import head_crop_box, shared_segmenter
from aevex.ml.periocular import evidence as ev
from aevex.ml.periocular.fit import EyeObservation, fit, iris_size, properties
from aevex.models import AgeProfile, ReferenceFrame, ReferenceMedia
from aevex.services.consent import require_consent
from aevex.core.storage import get_storage

MIN_REFERENCES = 3
DOMINANT_SHARE = 0.6  # one reference carrying more than this of a property, with others available, is flagged


def eyes_key(character_id: str, profile_id: str) -> str:
    return f"characters/{character_id}/profiles/{profile_id}/eyes.json"


def _accessory_prob(img: np.ndarray, lm: np.ndarray) -> np.ndarray | None:
    seg = shared_segmenter()
    if seg is None:
        return None
    h, w = img.shape[:2]
    box = head_crop_box(lm, w, h)
    s = seg.segment(img, box)
    full = np.zeros((h, w), np.float32)
    x0, y0, x1, y1 = box
    full[y0:y1, x0:x1] = s.channel("other")
    return full


def _base(name: str) -> str:
    return name.split(".")[0]


def report(obs: list[EyeObservation], entries: dict[str, dict], exclusions: dict[str, list[str]] | None = None) -> dict:
    """Fit, properties (with per-property exclusions refitted without the excluded references), per-reference
    assessment and coverage. ``entries`` maps reference id → {"view", "expression", "tasks", ...}."""
    if len(obs) < 1:
        raise ValueError("no usable references")
    f = fit(obs)
    props = properties(f)
    props["iris_size"] = iris_size(obs, f)
    exclusions = {k: [i for i in v if i in entries] for k, v in (exclusions or {}).items() if v}
    for base, ids in exclusions.items():
        keep = [o for o in obs if o.id not in set(ids)]
        if not keep:
            continue
        f2 = fit(keep)
        p2 = properties(f2)
        p2["iris_size"] = iris_size(keep, f2)
        for name in list(props):
            if _base(name) == base and name in p2:
                props[name] = {**p2[name], "excluded": ids}
    notes = []
    for name, p in props.items():
        p["label"] = name
        p["task"] = ev.TASK_OF.get(_base(name))
        top = p["evidence"][0]["share"] if p["evidence"] else 0.0
        if len(obs) >= MIN_REFERENCES and top > DOMINANT_SHARE and p["estimated"]:
            p["dominated_by"] = p["evidence"][0]["id"]
            notes.append(f"{name} rests mostly on one reference; check it or add more.")
    best = max((ev.image_weight(ev.EyeQuality(**o.meta["quality"])) for o in obs), default=1.0)
    for o in obs:
        e = entries[o.id]
        e["fit_weight"] = round(f.ref_weight.get(o.id, 0.0), 3)
        e["residual"] = round(f.residual.get(o.id, 0.0), 4)
        e["yaw"], e["pitch"] = (round(v, 1) for v in f.cameras[o.id].view())
        e["view"] = ev.view_of(f.cameras[o.id])
        e["tasks"] = ev.task_scores(ev.EyeQuality(**o.meta["quality"]), f.cameras[o.id], o.blendshapes, best)
        if e["fit_weight"] < 0.3:
            notes.append(f"Reference {o.id} disagrees with the others and was largely ignored.")
    cov = ev.coverage(list(entries.values()))
    if len(obs) < MIN_REFERENCES:
        cov["requests"].insert(0, f"Only {len(obs)} usable reference(s): results stay close to a generic eye shape.")
        cov["sufficient"] = False
    return {"version": 1, "properties": props, "references": entries, "coverage": cov, "notes": notes,
            "noise_cm": round(f.noise, 4)}


def summary(rep: dict) -> dict:
    """What may live unencrypted in the database: confidences and counts, no shape values."""
    return {"version": 1, "n_references": len(rep["references"]),
            "confidence": {k: p["confidence"] for k, p in rep["properties"].items()},
            "estimated": sorted(k for k, p in rep["properties"].items() if p["estimated"]),
            "coverage": {k: rep["coverage"][k] for k in ("views", "expressions", "best_per_task", "sufficient", "requests")},
            "built_at": datetime.now(timezone.utc).isoformat()}


def build_eye_model(profile_id: str, *, user_id: str | None = None) -> dict:
    from aevex.pipeline.profiles import STYLING_WEIGHT, usable_frames

    with session_scope() as db:
        prof = db.get(AgeProfile, profile_id)
        if prof is None:
            raise ValueError("profile not found")
        cid = prof.character_id
        require_consent(db, cid, "face_reference")
        frames, _ = usable_frames(db, profile_id)
        styling = {r.id: r.styling for r in db.scalars(select(ReferenceMedia).where(ReferenceMedia.age_profile_id == profile_id))}
        items = [(f.id, f.reference_id, f.crop_key, f.data_key) for f, _ in frames]
        exclusions = dict((prof.features or {}).get("eye_exclusions") or {})
    st = get_storage()
    obs, entries = [], {}
    for fid, rid, crop_key, data_key in items:
        crop = cv2.imdecode(np.frombuffer(st.get_bytes(crop_key), np.uint8), cv2.IMREAD_COLOR)
        with np.load(io.BytesIO(st.get_bytes(data_key))) as z:
            lm_src, lm_crop = z["landmarks"], z["landmarks_crop"]
            blend = z["blendshapes"] if "blendshapes" in z.files else None
        sty = styling.get(rid, "unknown")
        q = ev.measure(crop, lm_crop, seg_other=_accessory_prob(crop, lm_crop), styling=sty)
        q.eye_px = float(np.mean([np.linalg.norm(lm_src[a, :2] - lm_src[b, :2]) for a, b in ((33, 133), (263, 362))]))
        o = ev.observation(fid, lm_src[:, :2], blend, q, STYLING_WEIGHT.get(sty, 0.5))
        o.meta["group"] = rid  # frames of one reference share its biases
        if o.weight <= 0.02:
            continue
        obs.append(o)
        entries[fid] = {"id": fid, "reference_id": rid, "quality": q.to_dict(), "weight": round(o.weight, 3),
                        "expression": ev.expression_of(blend)}
    rep = report(obs, entries, exclusions)
    rep["built_at"] = datetime.now(timezone.utc).isoformat()
    key = eyes_key(cid, profile_id)
    st.put_bytes(key, json.dumps(rep).encode(), encrypt=True)
    with session_scope() as db:
        prof = db.get(AgeProfile, profile_id)
        prof.features = {**(prof.features or {}), "eyes": summary(rep)}
        audit(db, "age_profile.eyes_built", "age_profile", profile_id, actor_id=user_id, character_id=cid,
              details={"n_references": len(obs)}, commit=False)
    return rep


def load_eye_report(character_id: str, profile_id: str) -> dict | None:
    st = get_storage()
    key = eyes_key(character_id, profile_id)
    return json.loads(st.get_bytes(key)) if st.exists(key) else None


def frames_by_id(db, ids: list[str]) -> dict[str, ReferenceFrame]:
    return {f.id: f for f in db.scalars(select(ReferenceFrame).where(ReferenceFrame.id.in_(ids or [""])))}
