from __future__ import annotations

from sqlalchemy.orm import Session

from aevex.core.security import sign_path
from aevex.models import Job, MediaAsset, User
from aevex.schemas.api import AssetOut, JobOut

API_PREFIX = "/api"


def asset_url(asset: MediaAsset, user: User, *, download: bool = False) -> str:
    path = f"{API_PREFIX}/media/{asset.id}/content?u={user.id}"
    if download:
        path += "&download=1"
    return sign_path(path, f"asset:{asset.id}:{user.id}")


def asset_out(asset: MediaAsset | None, user: User) -> AssetOut | None:
    if asset is None:
        return None
    out = AssetOut.model_validate(asset)
    out.url = asset_url(asset, user)
    out.download_url = asset_url(asset, user, download=True)
    return out


def job_out(job: Job) -> JobOut:
    return JobOut.model_validate(job)


def get_asset(db: Session, asset_id: str | None) -> MediaAsset | None:
    return db.get(MediaAsset, asset_id) if asset_id else None
