"""Generative references: AI-edited keyframes of a project's footage and the profile built from them."""

from __future__ import annotations

from datetime import datetime

from sqlalchemy import ForeignKey, String, Text
from sqlalchemy.orm import Mapped, mapped_column

from aevex.core.db import Base, new_id, utcnow


def new_generated_id() -> str:
    return "gen-" + new_id()


class GeneratedReference(Base):
    __tablename__ = "generated_references"
    id: Mapped[str] = mapped_column(String(40), primary_key=True, default=new_generated_id)
    project_id: Mapped[str] = mapped_column(ForeignKey("projects.id", ondelete="CASCADE"), index=True)
    status: Mapped[str] = mapped_column(String(20), default="queued")  # queued|running|ready|failed
    provider: Mapped[str] = mapped_column(String(40), default="google-gemini")
    model: Mapped[str] = mapped_column(String(80))
    prompt: Mapped[str] = mapped_column(Text)
    params: Mapped[dict] = mapped_column(default=dict)
    keyframes: Mapped[list] = mapped_column(default=list)
    model_key: Mapped[str | None] = mapped_column(String(512), default=None)
    error: Mapped[str | None] = mapped_column(Text, default=None)
    created_by: Mapped[str | None] = mapped_column(ForeignKey("users.id"), default=None)
    created_at: Mapped[datetime] = mapped_column(default=utcnow)
    finished_at: Mapped[datetime | None] = mapped_column(default=None)
