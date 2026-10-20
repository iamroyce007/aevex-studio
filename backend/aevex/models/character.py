"""Character registry: characters are runtime data created by users, never code or configuration."""

from __future__ import annotations

from datetime import datetime

from sqlalchemy import Boolean, Float, ForeignKey, Integer, String, Text, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column

from aevex.core.db import Base, new_id, utcnow


class Character(Base):
    __tablename__ = "characters"
    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=new_id)
    owner_id: Mapped[str] = mapped_column(ForeignKey("users.id"), index=True)
    display_name: Mapped[str] = mapped_column(String(200))
    description: Mapped[str] = mapped_column(Text, default="")
    # Verified facts entered by the rights holder, with their source; never inferred from images.
    birth_date: Mapped[str | None] = mapped_column(String(10), default=None)  # YYYY-MM-DD
    birth_date_source: Mapped[str | None] = mapped_column(String(500), default=None)
    retention_days: Mapped[int] = mapped_column(Integer, default=365)
    identity_preservation: Mapped[bool] = mapped_column(Boolean, default=True)
    status: Mapped[str] = mapped_column(String(20), default="active")  # active|deleting|deleted
    created_at: Mapped[datetime] = mapped_column(default=utcnow)
    updated_at: Mapped[datetime] = mapped_column(default=utcnow, onupdate=utcnow)


class CharacterMember(Base):
    __tablename__ = "character_members"
    __table_args__ = (UniqueConstraint("character_id", "user_id"),)
    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=new_id)
    character_id: Mapped[str] = mapped_column(ForeignKey("characters.id", ondelete="CASCADE"), index=True)
    user_id: Mapped[str] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), index=True)
    role: Mapped[str] = mapped_column(String(20), default="viewer")  # owner|editor|viewer


class ConsentRecord(Base):
    """Authorization for using a person's likeness. Scopes: face_reference, face_training, voice_reference, voice_training."""

    __tablename__ = "consent_records"
    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=new_id)
    character_id: Mapped[str] = mapped_column(ForeignKey("characters.id", ondelete="CASCADE"), index=True)
    scopes: Mapped[list] = mapped_column(default=list)
    subject_name: Mapped[str] = mapped_column(String(300))
    rights_holder: Mapped[str] = mapped_column(String(300))
    attested_by_id: Mapped[str] = mapped_column(ForeignKey("users.id"))
    attestation: Mapped[str] = mapped_column(Text)
    document_asset_id: Mapped[str | None] = mapped_column(ForeignKey("media_assets.id", ondelete="SET NULL"), default=None)
    valid_from: Mapped[datetime] = mapped_column(default=utcnow)
    valid_until: Mapped[datetime | None] = mapped_column(default=None)
    status: Mapped[str] = mapped_column(String(30), default="active")  # active|revoked|expired|pending_verification
    revoked_at: Mapped[datetime | None] = mapped_column(default=None)
    notes: Mapped[str] = mapped_column(Text, default="")
    created_at: Mapped[datetime] = mapped_column(default=utcnow)


class AgeProfile(Base):
    __tablename__ = "age_profiles"
    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=new_id)
    character_id: Mapped[str] = mapped_column(ForeignKey("characters.id", ondelete="CASCADE"), index=True)
    label: Mapped[str] = mapped_column(String(200))
    age_group: Mapped[str | None] = mapped_column(String(10), default=None)  # 20-29|30-39|...|70+
    approx_age: Mapped[float | None] = mapped_column(Float, default=None)  # derived from recording dates when known
    age_source: Mapped[str] = mapped_column(String(30), default="user")  # recording_date|user|unknown
    notes: Mapped[str] = mapped_column(Text, default="")
    status: Mapped[str] = mapped_column(String(20), default="empty")  # empty|building|ready|failed
    features: Mapped[dict] = mapped_column(default=dict)  # aggregated, non-identifying summary + confidences
    features_key: Mapped[str | None] = mapped_column(String(512), default=None)  # encrypted npz (textures, embeddings)
    created_at: Mapped[datetime] = mapped_column(default=utcnow)
    updated_at: Mapped[datetime] = mapped_column(default=utcnow, onupdate=utcnow)


class ReferenceMedia(Base):
    __tablename__ = "reference_media"
    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=new_id)
    character_id: Mapped[str] = mapped_column(ForeignKey("characters.id", ondelete="CASCADE"), index=True)
    age_profile_id: Mapped[str | None] = mapped_column(ForeignKey("age_profiles.id", ondelete="SET NULL"), default=None, index=True)
    dataset_id: Mapped[str | None] = mapped_column(ForeignKey("datasets.id", ondelete="CASCADE"), default=None, index=True)
    asset_id: Mapped[str] = mapped_column(ForeignKey("media_assets.id", ondelete="CASCADE"))
    kind: Mapped[str] = mapped_column(String(20))  # photo|video|voice
    recording_date: Mapped[str | None] = mapped_column(String(10), default=None)
    actor_age_at_recording: Mapped[float | None] = mapped_column(Float, default=None)
    portrayed_age: Mapped[float | None] = mapped_column(Float, default=None)  # fictional age, never used as actor age
    styling: Mapped[str] = mapped_column(String(30), default="natural")  # natural|makeup|prosthetic|digital|unknown
    source_title: Mapped[str] = mapped_column(String(500), default="")
    license: Mapped[str] = mapped_column(String(300), default="")
    provenance: Mapped[dict] = mapped_column(default=dict)
    status: Mapped[str] = mapped_column(String(20), default="uploaded")  # uploaded|analyzing|ready|failed
    analysis: Mapped[dict] = mapped_column(default=dict)
    created_at: Mapped[datetime] = mapped_column(default=utcnow)


class ReferenceFrame(Base):
    __tablename__ = "reference_frames"
    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=new_id)
    reference_id: Mapped[str] = mapped_column(ForeignKey("reference_media.id", ondelete="CASCADE"), index=True)
    character_id: Mapped[str] = mapped_column(ForeignKey("characters.id", ondelete="CASCADE"), index=True)
    frame_index: Mapped[int] = mapped_column(Integer)
    time_s: Mapped[float] = mapped_column(Float, default=0.0)
    face_index: Mapped[int] = mapped_column(Integer, default=0)
    track_index: Mapped[int] = mapped_column(Integer, default=0)
    quality: Mapped[float] = mapped_column(Float)
    metrics: Mapped[dict] = mapped_column(default=dict)
    pose: Mapped[dict] = mapped_column(default=dict)
    bbox: Mapped[list] = mapped_column(default=list)
    identity_score: Mapped[float | None] = mapped_column(Float, default=None)
    identity_cluster: Mapped[int | None] = mapped_column(Integer, default=None)
    crop_key: Mapped[str] = mapped_column(String(512))  # encrypted aligned face crop
    thumb_key: Mapped[str] = mapped_column(String(512))  # encrypted thumbnail
    data_key: Mapped[str] = mapped_column(String(512))  # encrypted npz: landmarks, embedding, uv texture
    selected: Mapped[bool | None] = mapped_column(Boolean, default=None)  # manual override: True include, False exclude
    auto_selected: Mapped[bool] = mapped_column(Boolean, default=False)
    review_status: Mapped[str] = mapped_column(String(20), default="unreviewed")  # unreviewed|confirmed|rejected|wrong_identity


class Dataset(Base):
    """A manifest-ingested, character-scoped collection of authorized media for analysis or training."""

    __tablename__ = "datasets"
    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=new_id)
    character_id: Mapped[str] = mapped_column(ForeignKey("characters.id", ondelete="CASCADE"), index=True)
    name: Mapped[str] = mapped_column(String(300))
    manifest: Mapped[dict] = mapped_column(default=dict)
    manifest_sha256: Mapped[str] = mapped_column(String(64))
    status: Mapped[str] = mapped_column(String(20), default="pending")  # pending|ingesting|ready|failed
    splits: Mapped[dict] = mapped_column(default=dict)  # split assignment by session group
    report: Mapped[dict] = mapped_column(default=dict)  # quality report
    created_at: Mapped[datetime] = mapped_column(default=utcnow)


class DatasetItem(Base):
    __tablename__ = "dataset_items"
    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=new_id)
    dataset_id: Mapped[str] = mapped_column(ForeignKey("datasets.id", ondelete="CASCADE"), index=True)
    reference_id: Mapped[str | None] = mapped_column(ForeignKey("reference_media.id", ondelete="CASCADE"), default=None)
    source_path: Mapped[str] = mapped_column(String(1000))
    session_group: Mapped[str] = mapped_column(String(200))  # scene/recording session; splits never cross groups
    split: Mapped[str | None] = mapped_column(String(10), default=None)  # train|val|test
    status: Mapped[str] = mapped_column(String(20), default="pending")
    error: Mapped[str | None] = mapped_column(Text, default=None)
    item_meta: Mapped[dict] = mapped_column(default=dict)
