"""Shared creation of reference media (used by the upload API and manifest-based dataset ingestion)."""

from __future__ import annotations

from pathlib import Path

from sqlalchemy import select
from sqlalchemy.orm import Session

from aevex.core.audit import audit
from aevex.core.db import new_id
from aevex.models import AgeProfile, Character, ReferenceMedia
from aevex.services.assets import store_asset
from aevex.services.consent import require_consent
from aevex.services.media_ingestion.validate import ValidationResult, validate_media


class ReferenceError(ValueError):
    pass


def ensure_group_profile(db: Session, character: Character, group: str) -> AgeProfile:
    p = db.scalar(select(AgeProfile).where(AgeProfile.character_id == character.id, AgeProfile.age_group == group,
                                           AgeProfile.age_source == "recording_date"))
    if p is None:
        lo = 70 if group == "70+" else (0 if group == "<20" else int(group.split("-")[0]))
        p = AgeProfile(character_id=character.id, label=f"Age {group} (from recording dates)", age_group=group,
                       approx_age=lo + 5, age_source="recording_date")
        db.add(p)
        db.flush()
    return p


def create_reference(
    db: Session,
    character: Character,
    path: Path,
    *,
    kind: str,
    filename: str,
    user_id: str,
    license: str,
    recording_date: str | None = None,
    portrayed_age: float | None = None,
    styling: str = "natural",
    source_title: str = "",
    provenance: dict | None = None,
    age_profile_id: str | None = None,
    dataset_id: str | None = None,
) -> tuple[ReferenceMedia, ValidationResult]:
    from aevex.ml.age_conditioning.groups import age_at, group_for

    if kind not in ("photo", "video", "voice"):
        raise ReferenceError("reference kind must be photo, video or voice")
    if not license.strip():
        raise ReferenceError("a licence/permission statement is required for every reference")
    consent = require_consent(db, character.id, "voice_reference" if kind == "voice" else "face_reference")
    result = validate_media(path, {"photo": "image", "video": "video", "voice": "audio"}[kind])
    if not result.ok:
        raise ReferenceError("; ".join(result.errors))
    rid = new_id()
    suffix = Path(filename).suffix.lower()
    asset = store_asset(db, path=path, key=f"characters/{character.id}/references/{rid}/original{suffix}",
                        kind=f"reference_{kind}", owner_id=user_id, character_id=character.id, filename=filename,
                        media_info=result.info.to_dict(), sensitive=True, commit=False)
    db.flush()
    ref = ReferenceMedia(id=rid, character_id=character.id, asset_id=asset.id, kind=kind, dataset_id=dataset_id,
                         recording_date=recording_date, portrayed_age=portrayed_age, styling=styling,
                         source_title=source_title, license=license,
                         provenance={**(provenance or {}), "consent_id": consent.id, "sha256": asset.sha256,
                                     "profile_assignment": "manual" if age_profile_id else "auto"})
    ref.actor_age_at_recording = age_at(recording_date, character.birth_date)
    if age_profile_id:
        prof = db.get(AgeProfile, age_profile_id)
        if prof is None or prof.character_id != character.id:
            raise ReferenceError("age profile not found for this character")
        ref.age_profile_id = prof.id
    elif ref.actor_age_at_recording is not None:
        ref.age_profile_id = ensure_group_profile(db, character, group_for(ref.actor_age_at_recording)).id
    db.add(ref)
    db.commit()
    audit(db, "reference.uploaded", "reference_media", ref.id, actor_id=user_id, character_id=character.id,
          details={"kind": kind, "license": license, "styling": styling, "consent_id": consent.id,
                   "sha256": asset.sha256, "dataset_id": dataset_id})
    return ref, result
