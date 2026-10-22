"""API response/request contracts (the OpenAPI schema at /docs is generated from these)."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class ORM(BaseModel):
    model_config = ConfigDict(from_attributes=True)


class AssetOut(ORM):
    id: str
    kind: str
    filename: str
    content_type: str
    size_bytes: int
    encrypted: bool
    sensitivity: str
    media_info: dict
    created_at: datetime
    url: str | None = None
    download_url: str | None = None


class JobOut(ORM):
    id: str
    kind: str
    status: str
    progress: float
    stage: str
    message: str
    error: str | None
    params: dict
    result: dict
    project_id: str | None
    character_id: str | None
    created_at: datetime
    started_at: datetime | None
    finished_at: datetime | None
    live_url: str | None = None  # renders: the stream of frames rendered so far


class ProjectSummary(ORM):
    id: str
    name: str
    status: str
    created_at: datetime
    updated_at: datetime
    character_id: str | None
    adapter_id: str | None
    thumbnail_url: str | None = None


class ProjectOut(ProjectSummary):
    source: AssetOut | None = None
    proxy: AssetOut | None = None
    audio: AssetOut | None = None
    analysis_summary: dict
    edit_document: dict
    document_version: int
    role: str
    active_jobs: list[JobOut] = Field(default_factory=list)


class ProjectPatch(BaseModel):
    name: str | None = None
    edit_document: dict | None = None
    base_version: int | None = None  # optimistic concurrency for edit documents


class ExportRequest(BaseModel):
    options: dict = Field(default_factory=dict)
    clip: tuple[float, float] | None = None


class Capabilities(BaseModel):
    ffmpeg: dict
    presets: list[dict]
    models: list[dict]
    features: dict[str, Any]
    job_backend: str
    auth_mode: str
