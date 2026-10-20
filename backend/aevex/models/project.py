from __future__ import annotations

from datetime import datetime

from sqlalchemy import Boolean, Float, ForeignKey, Integer, String, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column

from aevex.core.db import Base, new_id, utcnow


class Project(Base):
    __tablename__ = "projects"
    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=new_id)
    owner_id: Mapped[str] = mapped_column(ForeignKey("users.id"), index=True)
    name: Mapped[str] = mapped_column(String(300))
    status: Mapped[str] = mapped_column(String(30), default="created")  # created|ingesting|analyzing|ready|error
    source_asset_id: Mapped[str | None] = mapped_column(ForeignKey("media_assets.id", use_alter=True, ondelete="SET NULL"), default=None)
    proxy_asset_id: Mapped[str | None] = mapped_column(ForeignKey("media_assets.id", use_alter=True, ondelete="SET NULL"), default=None)
    audio_asset_id: Mapped[str | None] = mapped_column(ForeignKey("media_assets.id", use_alter=True, ondelete="SET NULL"), default=None)
    analysis_key: Mapped[str | None] = mapped_column(String(512), default=None)
    analysis_summary: Mapped[dict] = mapped_column(default=dict)
    edit_document: Mapped[dict] = mapped_column(default=dict)
    document_version: Mapped[int] = mapped_column(Integer, default=1)
    # Explicit, project-scoped character binding. NULL = base models only, no character data.
    character_id: Mapped[str | None] = mapped_column(ForeignKey("characters.id", ondelete="SET NULL"), default=None)
    adapter_id: Mapped[str | None] = mapped_column(ForeignKey("adapters.id", ondelete="SET NULL"), default=None)
    created_at: Mapped[datetime] = mapped_column(default=utcnow)
    updated_at: Mapped[datetime] = mapped_column(default=utcnow, onupdate=utcnow)


class ProjectMember(Base):
    __tablename__ = "project_members"
    __table_args__ = (UniqueConstraint("project_id", "user_id"),)
    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=new_id)
    project_id: Mapped[str] = mapped_column(ForeignKey("projects.id", ondelete="CASCADE"), index=True)
    user_id: Mapped[str] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), index=True)
    role: Mapped[str] = mapped_column(String(20), default="editor")  # owner|editor|viewer


class FaceTrack(Base):
    __tablename__ = "face_tracks"
    __table_args__ = (UniqueConstraint("project_id", "track_index"),)
    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=new_id)
    project_id: Mapped[str] = mapped_column(ForeignKey("projects.id", ondelete="CASCADE"), index=True)
    track_index: Mapped[int] = mapped_column(Integer)
    first_frame: Mapped[int] = mapped_column(Integer)
    last_frame: Mapped[int] = mapped_column(Integer)
    num_frames: Mapped[int] = mapped_column(Integer)
    best_frame: Mapped[int] = mapped_column(Integer)
    mean_face_px: Mapped[float] = mapped_column(Float, default=0.0)
    thumbnail_key: Mapped[str | None] = mapped_column(String(512), default=None)
    label: Mapped[str] = mapped_column(String(200), default="")
    stats: Mapped[dict] = mapped_column(default=dict)


class SkinFeature(Base):
    """A persistent, individually editable skin mark (mole, wart, freckle, scar, ...) anchored to the face mesh."""

    __tablename__ = "skin_features"
    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=new_id)
    project_id: Mapped[str] = mapped_column(ForeignKey("projects.id", ondelete="CASCADE"), index=True)
    track_index: Mapped[int] = mapped_column(Integer)
    kind: Mapped[str] = mapped_column(String(30))  # mole|wart|freckle|birthmark|skin_tag|spot|acne|scar|bump|other
    source: Mapped[str] = mapped_column(String(20), default="auto")  # auto|manual
    anchor: Mapped[dict] = mapped_column(default=dict)  # {"tri": int, "bary": [a,b,c]} on the canonical mesh
    radius_rel: Mapped[float] = mapped_column(Float)  # radius as a fraction of inter-ocular distance
    detected_frame: Mapped[int] = mapped_column(Integer)
    confidence: Mapped[float] = mapped_column(Float, default=0.5)
    identity_defining: Mapped[bool] = mapped_column(Boolean, default=False)
    descriptor: Mapped[dict] = mapped_column(default=dict)  # colour contrast, elevation cue, etc.
    corrections: Mapped[list] = mapped_column(default=list)  # [{"frame": i, "dx": .., "dy": ..}] manual tracking fixes
    created_at: Mapped[datetime] = mapped_column(default=utcnow)


class Accessory(Base):
    __tablename__ = "accessories"
    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=new_id)
    owner_id: Mapped[str | None] = mapped_column(ForeignKey("users.id"), default=None)
    name: Mapped[str] = mapped_column(String(200))
    category: Mapped[str] = mapped_column(String(30))  # glasses|sunglasses|hat|cap|headwear
    storage_key: Mapped[str] = mapped_column(String(512))
    builtin: Mapped[bool] = mapped_column(Boolean, default=False)
    fit: Mapped[dict] = mapped_column(default=dict)
    created_at: Mapped[datetime] = mapped_column(default=utcnow)
