"""Eye model of an age profile: the multi-reference periocular fit, its evidence and coverage.

Uses the same frames the profile's appearance model uses (approved, natural or unknown styling, rights and consent
checked). The fitted values and per-reference evidence are biometric, so they are stored encrypted; the profile's
database summary carries only confidences, counts and requests for more references.
"""

from __future__ import annotations

import io
import json
from dataclasses import dataclass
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
            "noise_cm": round(f.noise, 4), **shape_record(f)}


def shape_record(f) -> dict:
    """The fitted shape and its per-axis uncertainty (canonical cm), for rendering; never sent to the browser."""
    from aevex.ml.periocular.fit import VERTS

    sd = np.sqrt(np.maximum(np.einsum("vii->vi", f.cov), 0))
    return {"verts": list(VERTS), "shape": np.round(f.shape, 4).tolist(), "sd": np.round(sd, 4).tolist()}


PRIVATE_KEYS = ("verts", "shape", "sd")


@dataclass
class EyeShape:
    """A fitted periocular shape: canonical cm (MediaPipe canonical axes) and per-axis standard deviation."""

    shape: np.ndarray  # (len(VERTS), 3)
    sd: np.ndarray  # (len(VERTS), 3)

    @classmethod
    def from_fit(cls, f) -> "EyeShape":
        r = shape_record(f)
        return cls(np.asarray(r["shape"]), np.asarray(r["sd"]))


def eye_profile_ids(doc) -> list[str]:
    ids: list[str] = []
    for mods in [doc.modules] + [p.modules for p in doc.people or () if p.modules is not None]:
        st = mods.get("eye_reconstruction")
        if st is not None and st.enabled and isinstance(st.params.get("age_profile"), str) and st.params.get("age_profile"):
            ids.append(st.params["age_profile"])
    return list(dict.fromkeys(ids))


def load_eye_shapes(doc, notes: list[str] | None = None) -> dict[str, EyeShape]:
    """Fitted eye shapes of the profiles the document uses, re-checking consent on every load."""
    from aevex.services.consent import ConsentError

    out: dict[str, EyeShape] = {}
    for pid in eye_profile_ids(doc):
        with session_scope() as db:
            prof = db.get(AgeProfile, pid)
            if prof is None or prof.status != "ready":
                if notes is not None:
                    notes.append("eye reconstruction: the selected age profile is not built yet")
                continue
            try:
                require_consent(db, prof.character_id, "face_reference")
            except ConsentError:
                if notes is not None:
                    notes.append("eye reconstruction: no active consent for the selected character; reference ignored")
                continue
            cid = prof.character_id
        rep = load_eye_report(cid, pid)
        if rep is None or "shape" not in rep:
            if notes is not None:
                notes.append("eye reconstruction: rebuild the age profile to create its eye model")
            continue
        out[pid] = EyeShape(np.asarray(rep["shape"]), np.asarray(rep["sd"]))
    return out


class VideoEyeFits:
    """Each tracked person's own eye shape, fitted once from the analysed frames of this video (the same fitter as
    for references), so reference guidance moves only what differs."""

    MAX_FRAMES = 80

    def __init__(self, analysis):
        self.a = analysis
        self._fits: dict[int, EyeShape | None] = {}
        self._full: dict[int, tuple] = {}

    def get(self, track: int) -> EyeShape | None:
        if track not in self._fits:
            self._fits[track] = self._fit(track)
        return self._fits[track]

    def properties(self, track: int) -> dict | None:
        """This person's eye properties as fitted from the video (same definitions as a profile's report)."""
        from aevex.ml.periocular.fit import iris_size, properties

        self.get(track)
        if track not in self._full:
            return None
        f, obs = self._full[track]
        props = properties(f)
        props["iris_size"] = iris_size(obs, f)
        return props

    def _fit(self, track: int) -> EyeShape | None:
        from aevex.ml.periocular.fit import EyeObservation, fit

        a = self.a
        idx = np.nonzero(np.asarray(a.obs_track) == track)[0]
        if len(idx) < 3:
            return None
        idx = idx[np.linspace(0, len(idx) - 1, min(len(idx), self.MAX_FRAMES)).astype(int)]
        obs = [EyeObservation(f"o{i}", a.landmarks_px(int(i), a.width, a.height)[:, :2], np.asarray(a.obs_blend[i]),
                              float(np.clip(a.obs_presence[i], 0.05, 1))) for i in idx]  # spread over the clip
        try:
            f = fit(obs)
        except (ValueError, np.linalg.LinAlgError):
            return None
        self._full[track] = (f, obs)
        return EyeShape.from_fit(f)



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


_video_fits: dict[tuple, VideoEyeFits] = {}


def video_eye_fits(project_id: str | None, analysis) -> VideoEyeFits:
    """One fitter per analysed video, kept across previews (fits are made lazily, per person)."""
    key = (project_id, analysis.frame_count, len(analysis.obs_frame))
    if key not in _video_fits:
        while len(_video_fits) >= 8:
            _video_fits.pop(next(iter(_video_fits)))
        _video_fits[key] = VideoEyeFits(analysis)
    return _video_fits[key]


# --- historical age profiles ---------------------------------------------------------------------------------------

# Stable anatomy does not change with adult age; a difference between profiles points to lenses, pose coverage or a
# wrong identity, never to ageing. Soft tissue (lids, fat pads, brow position) does change, so references guide it.
STABLE = ("eye_spacing", "eye_width", "inclination", "iris_size")
AGE_RELATED = ("eyelid_opening", "upper_lid_fullness", "lower_lid_fullness", "tear_trough", "brow_height",
               "eye_depth", "eye_prominence")


def compare_reports(items: list[dict]) -> dict:
    """Compare eye properties across a character's age profiles.

    ``items``: [{"id", "label", "approx_age", "report"}] in any order. A change is called out only when it exceeds
    twice the combined uncertainty of the two estimates, and only between estimated values."""
    items = sorted(items, key=lambda i: (i.get("approx_age") is None, i.get("approx_age") or 0))
    names = sorted({k for i in items for k in i["report"]["properties"] if not k.endswith(".asymmetry")})
    out = {}
    for name in names:
        base = name.split(".")[0]
        kind = "stable" if base in STABLE else "age_related" if base in AGE_RELATED else "other"
        rows = []
        for i in items:
            p = i["report"]["properties"].get(name)
            if p is None:
                continue
            rows.append({"profile": i["id"], "label": i["label"], "approx_age": i.get("approx_age"), "value": p["value"],
                         "std": p["std"], "estimated": p["estimated"]})
        est = [r for r in rows if r["estimated"] and r["value"] is not None]
        entry = {"kind": kind, "profiles": rows, "change": None, "z": None, "note": None}
        if len(est) >= 2:
            a, b = est[0], est[-1]
            change = b["value"] - a["value"]
            z = change / max(float(np.hypot(a["std"], b["std"])), 1e-6)
            entry.update(change=round(change, 2), z=round(z, 2))
            if abs(z) >= 2 and kind == "stable":
                entry["note"] = ("differs between profiles although it is stable anatomy: likely lens, pose coverage or "
                                 "a reference of someone else; not treated as an age change")
            elif abs(z) >= 2:
                entry["note"] = f"changes between {a['label']} and {b['label']}"
            else:
                entry["note"] = "no change beyond the uncertainty"
        elif rows:
            entry["note"] = "estimated in fewer than two profiles"
        out[name] = entry
    return {"profiles": [{"id": i["id"], "label": i["label"], "approx_age": i.get("approx_age")} for i in items],
            "properties": out}


def character_comparison(character_id: str) -> dict:
    with session_scope() as db:
        profs = [(p.id, p.label, p.approx_age) for p in db.scalars(
            select(AgeProfile).where(AgeProfile.character_id == character_id, AgeProfile.status == "ready"))]
    items = []
    for pid, label, age in profs:
        rep = load_eye_report(character_id, pid)
        if rep is not None:
            items.append({"id": pid, "label": label, "approx_age": age, "report": rep})
    return compare_reports(items)



# Suggested Under Eyes starting values from how this video's eyes differ from the profile's: only where the difference
# is beyond twice the combined uncertainty. One percent of eye-to-eye width of fullness ≈ 25 slider points.
POINTS_PER_PCT = 25.0


def video_vs_profile(video: dict, profile: dict) -> dict:
    rows, suggest = {}, {}
    for name, v in video.items():
        p = profile.get(name)
        if p is None or name.endswith(".asymmetry") or v.get("value") is None or p.get("value") is None:
            continue
        both = v["estimated"] and p["estimated"]
        delta = v["value"] - p["value"]
        z = delta / max(float(np.hypot(v["std"], p["std"])), 1e-6) if both else None
        rows[name] = {"video": v["value"], "video_std": v["std"], "profile": p["value"], "profile_std": p["std"],
                      "estimated": both, "delta": round(delta, 2) if both else None, "z": round(z, 2) if z is not None else None}
    def side_mean(base: str, sign: float) -> float:
        vals = [sign * r["delta"] for k, r in rows.items() if k.split(".")[0] == base and r["z"] is not None and abs(r["z"]) >= 2]
        return float(np.mean(vals)) if vals else 0.0
    bags = side_mean("lower_lid_fullness", 1.0)  # fuller in the video than at the profile's age
    trough = side_mean("tear_trough", -1.0)  # more hollow in the video
    if bags > 0:
        suggest["puffiness"] = int(np.clip(round(bags * POINTS_PER_PCT), 0, 100))
    if trough > 0:
        suggest["hollows"] = int(np.clip(round(trough * POINTS_PER_PCT), 0, 100))
    return {"properties": rows, "under_eye": suggest}
