"""Likeness consent: scoped authorization records enforced by the API and the workers."""

from __future__ import annotations

from datetime import datetime, timezone

from sqlalchemy import select
from sqlalchemy.orm import Session

from aevex.models import ConsentRecord

SCOPES = {
    "face_reference": "Use authorized photos/footage of this person as appearance references",
    "face_training": "Train a person-specific face adapter on the authorized dataset",
    "voice_reference": "Analyse authorized recordings of this person's voice to guide DSP processing",
    "voice_training": "Train or run person-specific neural voice conversion (voice likeness)",
}


class ConsentError(PermissionError):
    pass


def _aware(dt: datetime | None) -> datetime | None:
    if dt is None:
        return None
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


def active_consent(db: Session, character_id: str, scope: str) -> ConsentRecord | None:
    now = datetime.now(timezone.utc)
    for rec in db.scalars(select(ConsentRecord).where(ConsentRecord.character_id == character_id,
                                                       ConsentRecord.status == "active")):
        if scope not in (rec.scopes or []):
            continue
        if _aware(rec.valid_from) and _aware(rec.valid_from) > now:
            continue
        if _aware(rec.valid_until) and _aware(rec.valid_until) < now:
            rec.status = "expired"
            db.commit()
            continue
        return rec
    return None


def require_consent(db: Session, character_id: str, scope: str) -> ConsentRecord:
    if scope not in SCOPES:
        raise ValueError(f"unknown consent scope {scope}")
    rec = active_consent(db, character_id, scope)
    if rec is None:
        raise ConsentError(f"no active '{scope}' consent for this character")
    return rec
