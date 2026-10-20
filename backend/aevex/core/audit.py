"""Audit trail for identity-sensitive operations (reference use, consent, downloads, deletions, training)."""

from __future__ import annotations

import logging

from sqlalchemy.orm import Session

from aevex.models import AuditEvent

log = logging.getLogger("aevex.audit")


def audit(
    db: Session,
    action: str,
    resource_type: str,
    resource_id: str | None = None,
    *,
    actor_id: str | None = None,
    character_id: str | None = None,
    project_id: str | None = None,
    details: dict | None = None,
    ip: str | None = None,
    commit: bool = True,
) -> AuditEvent:
    ev = AuditEvent(
        action=action,
        resource_type=resource_type,
        resource_id=resource_id,
        actor_id=actor_id,
        character_id=character_id,
        project_id=project_id,
        details=details or {},
        ip=ip,
    )
    db.add(ev)
    if commit:
        db.commit()
    log.info("audit %s %s/%s actor=%s character=%s", action, resource_type, resource_id, actor_id, character_id)
    return ev
