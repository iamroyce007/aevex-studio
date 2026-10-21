"""Per-asset rights: what the rights holder actually permitted, activity by activity."""

from __future__ import annotations

from datetime import date, datetime

from sqlalchemy import ForeignKey, String, Text
from sqlalchemy.orm import Mapped, mapped_column

from aevex.core.db import Base, new_id, utcnow


class AssetRights(Base):
    __tablename__ = "asset_rights"
    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=new_id)
    asset_id: Mapped[str] = mapped_column(ForeignKey("media_assets.id", ondelete="CASCADE"), unique=True, index=True)
    source: Mapped[str] = mapped_column(Text, default="")  # where the media came from (URL, archive, production, self-recorded)
    copyright_owner: Mapped[str] = mapped_column(String(300), default="")  # "" = unknown
    license_type: Mapped[str] = mapped_column(String(60), default="unknown")
    permitted_uses: Mapped[list] = mapped_column(default=list)  # subset of services.rights.ACTIVITIES
    likeness_authorization: Mapped[str | None] = mapped_column(String(32), default=None)  # consent record id
    research_only: Mapped[bool] = mapped_column(default=False)
    commercial_use: Mapped[bool] = mapped_column(default=False)
    attribution: Mapped[str] = mapped_column(Text, default="")
    geographic_restrictions: Mapped[list] = mapped_column(default=list)  # allowed regions (ISO codes); [] = no restriction
    expires_on: Mapped[date | None] = mapped_column(default=None)
    basis: Mapped[str] = mapped_column(String(30), default="declared")  # declared|manifest|upload_default
    notes: Mapped[str] = mapped_column(Text, default="")
    recorded_by: Mapped[str | None] = mapped_column(ForeignKey("users.id"), default=None)
    recorded_at: Mapped[datetime] = mapped_column(default=utcnow, onupdate=utcnow)
