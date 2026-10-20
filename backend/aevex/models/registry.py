"""Model registry: immutable base models and disposable, character-scoped adapters."""

from __future__ import annotations

from datetime import datetime

from sqlalchemy import Float, ForeignKey, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column

from aevex.core.db import Base, new_id, utcnow


class BaseModelRecord(Base):
    __tablename__ = "base_models"
    id: Mapped[str] = mapped_column(String(100), primary_key=True)  # e.g. "face_age_delta@1.0.0"
    family: Mapped[str] = mapped_column(String(60))  # face_model|voice_model|segmentation_model|...
    version: Mapped[str] = mapped_column(String(40))
    path: Mapped[str] = mapped_column(String(1000))
    sha256: Mapped[str] = mapped_column(String(64))
    license: Mapped[str] = mapped_column(String(200), default="")
    is_test_fixture: Mapped[bool] = mapped_column(default=False)
    registered_at: Mapped[datetime] = mapped_column(default=utcnow)
    meta: Mapped[dict] = mapped_column(default=dict)


class TrainingRun(Base):
    __tablename__ = "training_runs"
    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=new_id)
    character_id: Mapped[str] = mapped_column(ForeignKey("characters.id", ondelete="CASCADE"), index=True)
    dataset_id: Mapped[str | None] = mapped_column(ForeignKey("datasets.id", ondelete="SET NULL"), default=None)
    base_model_id: Mapped[str] = mapped_column(ForeignKey("base_models.id"))
    base_model_sha256: Mapped[str] = mapped_column(String(64))
    modality: Mapped[str] = mapped_column(String(10))  # face|voice
    config: Mapped[dict] = mapped_column(default=dict)
    status: Mapped[str] = mapped_column(String(20), default="queued")  # queued|running|succeeded|failed|cancelled
    workspace_prefix: Mapped[str] = mapped_column(String(512))
    metrics: Mapped[dict] = mapped_column(default=dict)
    best_epoch: Mapped[int | None] = mapped_column(Integer, default=None)
    error: Mapped[str | None] = mapped_column(Text, default=None)
    job_id: Mapped[str | None] = mapped_column(ForeignKey("jobs.id", ondelete="SET NULL"), default=None)
    created_at: Mapped[datetime] = mapped_column(default=utcnow)
    finished_at: Mapped[datetime | None] = mapped_column(default=None)


class AdapterRecord(Base):
    __tablename__ = "adapters"
    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=new_id)
    character_id: Mapped[str] = mapped_column(ForeignKey("characters.id", ondelete="CASCADE"), index=True)
    base_model_id: Mapped[str] = mapped_column(ForeignKey("base_models.id"))
    base_model_sha256: Mapped[str] = mapped_column(String(64))
    training_run_id: Mapped[str | None] = mapped_column(ForeignKey("training_runs.id", ondelete="SET NULL"), default=None)
    dataset_id: Mapped[str | None] = mapped_column(ForeignKey("datasets.id", ondelete="SET NULL"), default=None)
    modality: Mapped[str] = mapped_column(String(10))  # face|voice
    adapter_type: Mapped[str] = mapped_column(String(30))  # lora|rvc_model|isolated_copy
    version: Mapped[int] = mapped_column(Integer, default=1)
    storage_key: Mapped[str] = mapped_column(String(512))
    sha256: Mapped[str] = mapped_column(String(64))
    size_bytes: Mapped[int] = mapped_column(Integer, default=0)
    config: Mapped[dict] = mapped_column(default=dict)
    license_status: Mapped[str] = mapped_column(String(30), default="consent_verified")
    deployment_status: Mapped[str] = mapped_column(String(20), default="available")  # available|disabled|deleting|deleted
    is_test_fixture: Mapped[bool] = mapped_column(default=False)
    created_at: Mapped[datetime] = mapped_column(default=utcnow)
    deleted_at: Mapped[datetime | None] = mapped_column(default=None)


class EvaluationReport(Base):
    __tablename__ = "evaluation_reports"
    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=new_id)
    project_id: Mapped[str | None] = mapped_column(ForeignKey("projects.id", ondelete="CASCADE"), default=None, index=True)
    character_id: Mapped[str | None] = mapped_column(ForeignKey("characters.id", ondelete="CASCADE"), default=None, index=True)
    adapter_id: Mapped[str | None] = mapped_column(ForeignKey("adapters.id", ondelete="CASCADE"), default=None)
    kind: Mapped[str] = mapped_column(String(30))  # visual|audio|training
    metrics: Mapped[dict] = mapped_column(default=dict)
    notes: Mapped[str] = mapped_column(Text, default="")
    created_at: Mapped[datetime] = mapped_column(default=utcnow)


class HumanRating(Base):
    __tablename__ = "human_ratings"
    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=new_id)
    evaluation_id: Mapped[str | None] = mapped_column(ForeignKey("evaluation_reports.id", ondelete="CASCADE"), default=None)
    project_id: Mapped[str | None] = mapped_column(ForeignKey("projects.id", ondelete="CASCADE"), default=None)
    rater_id: Mapped[str] = mapped_column(ForeignKey("users.id"))
    stimulus: Mapped[str] = mapped_column(String(300))  # e.g. render job id + segment
    criterion: Mapped[str] = mapped_column(String(60))  # realism|identity|temporal|naturalness|lip_sync
    score: Mapped[float] = mapped_column(Float)  # 1..5 MOS
    comment: Mapped[str] = mapped_column(Text, default="")
    created_at: Mapped[datetime] = mapped_column(default=utcnow)
