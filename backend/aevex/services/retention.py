"""Retention enforcement: reference media older than a character's retention window is purged."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

from sqlalchemy import select

from aevex.core.audit import audit
from aevex.core.db import session_scope
from aevex.models import Character, ReferenceMedia


def purge_expired(now: datetime | None = None) -> dict:
    from aevex.services.character_deletion import delete_reference

    now = now or datetime.now(timezone.utc)
    purged: list[str] = []
    with session_scope() as db:
        for ch in db.scalars(select(Character).where(Character.status == "active")).all():
            cutoff = now - timedelta(days=ch.retention_days)
            mine: list[str] = []
            for ref in db.scalars(select(ReferenceMedia).where(ReferenceMedia.character_id == ch.id)).all():
                created = ref.created_at if ref.created_at.tzinfo else ref.created_at.replace(tzinfo=timezone.utc)
                if created < cutoff:
                    delete_reference(db, ref, actor_id=None)
                    mine.append(ref.id)
            if mine:
                audit(db, "retention.purge", "character", ch.id, character_id=ch.id,
                      details={"retention_days": ch.retention_days, "references_purged": len(mine)})
                purged += mine
    return {"references_purged": purged}
