"""Helpers for registering stored files as MediaAsset rows."""

from __future__ import annotations

import mimetypes
from pathlib import Path

from sqlalchemy.orm import Session

from aevex.core.storage import StoredObject, get_storage
from aevex.models import MediaAsset

mimetypes.add_type("video/mp4", ".m4v")
mimetypes.add_type("video/x-matroska", ".mkv")
mimetypes.add_type("audio/x-matroska", ".mka")
mimetypes.add_type("video/mp2t", ".mts")
mimetypes.add_type("video/mp2t", ".m2ts")
mimetypes.add_type("application/mxf", ".mxf")
mimetypes.add_type("model/gltf-binary", ".glb")
mimetypes.add_type("image/webp", ".webp")


def guess_type(filename: str) -> str:
    return mimetypes.guess_type(filename)[0] or "application/octet-stream"


def store_asset(
    db: Session,
    *,
    path: Path | str,
    key: str,
    kind: str,
    owner_id: str,
    filename: str | None = None,
    project_id: str | None = None,
    character_id: str | None = None,
    media_info: dict | None = None,
    sensitive: bool = False,
    commit: bool = True,
) -> MediaAsset:
    """Upload a local file to object storage (encrypted when ``sensitive``) and record it."""
    stored: StoredObject = get_storage().put_file(key, path, encrypt=sensitive)
    name = filename or Path(key).name
    asset = MediaAsset(
        owner_id=owner_id,
        project_id=project_id,
        character_id=character_id,
        kind=kind,
        storage_key=key,
        filename=name,
        content_type=guess_type(name),
        size_bytes=stored.size,
        sha256=stored.sha256,
        encrypted=stored.encrypted,
        sensitivity="identity" if sensitive else "normal",
        media_info=media_info or {},
    )
    db.add(asset)
    if commit:
        db.commit()
    return asset


def delete_asset(db: Session, asset: MediaAsset, *, commit: bool = True) -> None:
    get_storage().delete(asset.storage_key)
    db.delete(asset)
    if commit:
        db.commit()
