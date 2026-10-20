from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field, model_validator

DATE = r"^\d{4}(-\d{2}(-\d{2})?)?$"


class CharacterCreate(BaseModel):
    display_name: str = Field(min_length=1, max_length=200)
    description: str = ""
    birth_date: str | None = Field(None, pattern=r"^\d{4}-\d{2}-\d{2}$")
    birth_date_source: str | None = None
    retention_days: int = Field(365, ge=1, le=36500)
    identity_preservation: bool = True

    @model_validator(mode="after")
    def _source_required(self) -> "CharacterCreate":
        if self.birth_date and not self.birth_date_source:
            raise ValueError("birth_date_source is required when a birth date is given (verification provenance)")
        return self


class CharacterPatch(BaseModel):
    display_name: str | None = None
    description: str | None = None
    birth_date: str | None = Field(None, pattern=r"^\d{4}-\d{2}-\d{2}$")
    birth_date_source: str | None = None
    retention_days: int | None = Field(None, ge=1, le=36500)
    identity_preservation: bool | None = None


class CharacterOut(BaseModel):
    id: str
    display_name: str
    description: str
    birth_date: str | None
    birth_date_source: str | None
    retention_days: int
    identity_preservation: bool
    status: str
    created_at: datetime
    role: str
    consent: dict[str, bool]
    counts: dict[str, int]


class ConsentCreate(BaseModel):
    scopes: list[Literal["face_reference", "face_training", "voice_reference", "voice_training"]] = Field(min_length=1)
    subject_name: str = Field(min_length=1)
    rights_holder: str = Field(min_length=1)
    attestation: str = Field(min_length=20, description="Typed statement by the uploader describing the authorization")
    valid_until: datetime | None = None
    notes: str = ""


class AgeProfileCreate(BaseModel):
    label: str = Field(min_length=1, max_length=200)
    age_group: str | None = None
    approx_age: float | None = Field(None, ge=0, le=120)
    notes: str = ""


class ReferenceFramePatch(BaseModel):
    selected: bool | None = None
    review_status: Literal["unreviewed", "confirmed", "rejected", "wrong_identity"] | None = None


class MemberAdd(BaseModel):
    email: str
    role: Literal["viewer", "editor", "owner"] = "viewer"
