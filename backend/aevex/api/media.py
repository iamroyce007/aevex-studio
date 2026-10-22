"""Signed media delivery with HTTP range support (works directly in <video> tags)."""

from __future__ import annotations

import os
import re
from collections.abc import Iterator

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import RedirectResponse, Response, StreamingResponse
from sqlalchemy.orm import Session

from aevex.core.audit import audit
from aevex.core.db import get_db
from aevex.core.security import verify_signature
from aevex.core.storage import S3Storage, get_storage
from aevex.models import MediaAsset

router = APIRouter(tags=["media"])
MAX_DECRYPT_INLINE = 256 * 1024 * 1024


def _iter_file(path: str, start: int, length: int, chunk: int = 1 << 20) -> Iterator[bytes]:
    with open(path, "rb") as f:
        f.seek(start)
        remaining = length
        while remaining > 0:
            data = f.read(min(chunk, remaining))
            if not data:
                break
            remaining -= len(data)
            yield data


@router.get("/live/{job_id}/{u}/{exp}/{sig}/{name}")
def live_stream(job_id: str, u: str, exp: int, sig: str, name: str):
    """A running (or just finished) render's HLS stream; the link is signed per job and user."""
    from aevex.services.renders import SAFE_NAME, live_dir, live_signature_ok

    if not SAFE_NAME.match(name) or not live_signature_ok(job_id, u, exp, sig):
        raise HTTPException(403, "invalid or expired link")
    path = live_dir(job_id) / name
    if not path.is_file():
        raise HTTPException(404, "not rendered yet")
    if name.endswith(".m3u8"):
        return Response(path.read_bytes(), media_type="application/vnd.apple.mpegurl", headers={"Cache-Control": "no-store"})
    return Response(path.read_bytes(), media_type="video/mp4", headers={"Cache-Control": "private, max-age=3600"})


@router.get("/media/{asset_id}/content")
def media_content(asset_id: str, request: Request, u: str, exp: int, sig: str, download: int = 0, db: Session = Depends(get_db)):
    if not verify_signature(f"asset:{asset_id}:{u}", exp, sig):
        raise HTTPException(403, "invalid or expired link")
    asset = db.get(MediaAsset, asset_id)
    if asset is None:
        raise HTTPException(404, "not found")
    disposition = f'{"attachment" if download else "inline"}; filename="{asset.filename}"'
    if asset.sensitivity == "identity":
        audit(db, "media.access", "media_asset", asset.id, actor_id=u, character_id=asset.character_id,
              project_id=asset.project_id, details={"download": bool(download)},
              ip=request.client.host if request.client else None)
    storage = get_storage()
    if isinstance(storage, S3Storage) and not asset.encrypted:
        return RedirectResponse(storage.presigned_url(asset.storage_key, 600))
    path = storage.local_path_if_plain(asset.storage_key)
    if path is None:
        if asset.size_bytes > MAX_DECRYPT_INLINE:
            raise HTTPException(413, "encrypted asset too large to stream inline")
        data = storage.get_bytes(asset.storage_key)
        return Response(data, media_type=asset.content_type, headers={"Content-Disposition": disposition, "Cache-Control": "private, no-store"})
    size = os.path.getsize(path)
    headers = {"Accept-Ranges": "bytes", "Content-Disposition": disposition, "Cache-Control": "private, max-age=3600"}
    rng = request.headers.get("range")
    if rng:
        m = re.match(r"bytes=(\d*)-(\d*)", rng)
        if not m or (not m.group(1) and not m.group(2)):
            raise HTTPException(416, "bad range")
        if m.group(1):
            start = int(m.group(1))
            end = int(m.group(2)) if m.group(2) else size - 1
        else:
            start = max(size - int(m.group(2)), 0)
            end = size - 1
        end = min(end, size - 1)
        if start > end or start >= size:
            return Response(status_code=416, headers={"Content-Range": f"bytes */{size}"})
        length = end - start + 1
        headers.update({"Content-Range": f"bytes {start}-{end}/{size}", "Content-Length": str(length)})
        return StreamingResponse(_iter_file(str(path), start, length), status_code=206, media_type=asset.content_type, headers=headers)
    headers["Content-Length"] = str(size)
    return StreamingResponse(_iter_file(str(path), 0, size), media_type=asset.content_type, headers=headers)
