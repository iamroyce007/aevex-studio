"""Authentication, role checks and signed media URLs."""

from __future__ import annotations

import hashlib
import hmac
import secrets
import time

from fastapi import Depends, HTTPException, Request
from sqlalchemy import select
from sqlalchemy.orm import Session

from aevex.core.config import get_settings
from aevex.core.db import get_db, utcnow
from aevex.models import ApiToken, Character, CharacterMember, Project, ProjectMember, User

ROLE_RANK = {"viewer": 1, "editor": 2, "owner": 3}
DEV_EMAIL = "local@aevex.dev"


def hash_token(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def create_api_token(db: Session, user: User, name: str = "default") -> str:
    token = "aevex_" + secrets.token_urlsafe(32)
    db.add(ApiToken(user_id=user.id, name=name, token_hash=hash_token(token)))
    db.commit()
    return token


def ensure_dev_user(db: Session) -> User:
    user = db.scalar(select(User).where(User.email == DEV_EMAIL))
    if user is None:
        user = User(email=DEV_EMAIL, display_name="Local Developer", is_admin=True)
        db.add(user)
        db.commit()
    return user


def get_current_user(request: Request, db: Session = Depends(get_db)) -> User:
    auth = request.headers.get("authorization", "")
    if auth.lower().startswith("bearer "):
        row = db.scalar(select(ApiToken).where(ApiToken.token_hash == hash_token(auth[7:].strip()), ApiToken.revoked.is_(False)))
        if row is None:
            raise HTTPException(401, "invalid token")
        row.last_used_at = utcnow()
        db.commit()
        user = db.get(User, row.user_id)
        if user is None:
            raise HTTPException(401, "invalid token")
        return user
    if get_settings().auth_mode == "dev":
        return ensure_dev_user(db)
    raise HTTPException(401, "authentication required")


def _role_ok(role: str | None, minimum: str) -> bool:
    return role is not None and ROLE_RANK.get(role, 0) >= ROLE_RANK[minimum]


def project_role(db: Session, project: Project, user: User) -> str | None:
    if user.is_admin or project.owner_id == user.id:
        return "owner"
    m = db.scalar(select(ProjectMember).where(ProjectMember.project_id == project.id, ProjectMember.user_id == user.id))
    return m.role if m else None


def character_role(db: Session, character: Character, user: User) -> str | None:
    if user.is_admin or character.owner_id == user.id:
        return "owner"
    m = db.scalar(select(CharacterMember).where(CharacterMember.character_id == character.id, CharacterMember.user_id == user.id))
    return m.role if m else None


def require_project(db: Session, project_id: str, user: User, minimum: str = "viewer") -> Project:
    project = db.get(Project, project_id)
    if project is None or not _role_ok(project_role(db, project, user), minimum):
        raise HTTPException(404, "project not found")
    return project


def require_character(db: Session, character_id: str, user: User, minimum: str = "viewer") -> Character:
    ch = db.get(Character, character_id)
    if ch is None or ch.status == "deleted" or not _role_ok(character_role(db, ch, user), minimum):
        raise HTTPException(404, "character not found")
    return ch


# --- signed URLs -----------------------------------------------------------------------------

def _sig(resource: str, exp: int) -> str:
    key = get_settings().secret_key.encode()
    return hmac.new(key, f"{resource}:{exp}".encode(), hashlib.sha256).hexdigest()[:32]


def sign_path(path: str, resource: str, ttl: int | None = None) -> str:
    exp = int(time.time()) + (ttl or get_settings().signed_url_ttl_s)
    sep = "&" if "?" in path else "?"
    return f"{path}{sep}exp={exp}&sig={_sig(resource, exp)}"


def verify_signature(resource: str, exp: int, sig: str) -> bool:
    if exp < time.time():
        return False
    return hmac.compare_digest(_sig(resource, exp), sig)
