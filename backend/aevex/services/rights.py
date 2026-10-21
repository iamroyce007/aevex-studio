"""Rights evaluation, activity by activity.

Public visibility is not permission, and permission for one activity is not permission for all.
Each asset may carry an ``AssetRights`` record (what its rights holder permitted); every pipeline
step asks for exactly the activity it performs:

  view_analyze          detection, tracking, measurement, previews
  edit_transform        producing modified footage (renders/exports of a project)
  reference_storage     keeping derived references (aligned crops, age-profile models)
  dataset_preparation   assembling training datasets
  training              fitting character adapters
  model_distribution    sharing trained adapters outside this deployment
  commercial_deployment commercial use of outputs or models

Evaluation also applies expiry, research-only, commercial and regional restrictions. Assets without
a record are *undetermined*: callers decide whether that is acceptable for their activity (a user's
own project upload may be edited; training never proceeds on undetermined rights).
AEVEX records and enforces what users declare; it does not decide what the law allows.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

from pydantic import BaseModel, Field, field_validator
from sqlalchemy.orm import Session

from aevex.core.audit import audit
from aevex.models import AssetRights

ACTIVITIES = ("view_analyze", "edit_transform", "reference_storage", "dataset_preparation", "training",
              "model_distribution", "commercial_deployment")
LICENSE_TYPES = ("owned", "licensed", "cc0", "cc-by", "cc-by-sa", "cc-by-nc", "cc-by-nd", "public-domain", "consented-recording",
                 "research-exception", "other", "unknown")
# legacy manifest/upload permission words → activities
PERMISSION_WORDS = {
    "analysis": ("view_analyze",), "reference": ("view_analyze", "reference_storage"), "edit": ("edit_transform",),
    "training": ("dataset_preparation", "training"), "distribution": ("model_distribution",),
    "commercial": ("commercial_deployment",),
}


class RightsIn(BaseModel):
    source: str = ""
    copyright_owner: str = ""
    license_type: str = "unknown"
    permitted_uses: list[str] = Field(default_factory=list)
    likeness_authorization: str | None = None
    research_only: bool = False
    commercial_use: bool = False
    attribution: str = ""
    geographic_restrictions: list[str] = Field(default_factory=list)
    expires_on: date | None = None
    notes: str = ""

    @field_validator("permitted_uses")
    @classmethod
    def _uses(cls, v: list[str]) -> list[str]:
        bad = sorted(set(v) - set(ACTIVITIES))
        if bad:
            raise ValueError(f"unknown activities {bad}; use {list(ACTIVITIES)}")
        return sorted(set(v), key=ACTIVITIES.index)

    @field_validator("license_type")
    @classmethod
    def _lic(cls, v: str) -> str:
        if v not in LICENSE_TYPES:
            raise ValueError(f"license_type must be one of {list(LICENSE_TYPES)}")
        return v


@dataclass
class Decision:
    activity: str
    status: str  # permitted|not_permitted|undetermined
    reason: str

    @property
    def allowed(self) -> bool:
        return self.status == "permitted"


def uses_from_words(permissions: str) -> list[str]:
    out: list[str] = []
    for word in permissions.replace(",", "+").replace(" ", "+").lower().split("+"):
        out.extend(PERMISSION_WORDS.get(word.strip(), ()))
    return sorted(set(out), key=ACTIVITIES.index)


def evaluate(rec: AssetRights | None, activity: str, *, commercial: bool = False, region: str | None = None,
             today: date | None = None) -> Decision:
    if activity not in ACTIVITIES:
        raise ValueError(f"unknown activity {activity}")
    if rec is None:
        return Decision(activity, "undetermined", "no rights are recorded for this asset")
    today = today or date.today()
    if rec.expires_on is not None and rec.expires_on < today:
        return Decision(activity, "not_permitted", f"rights expired on {rec.expires_on.isoformat()}")
    if activity not in (rec.permitted_uses or []):
        return Decision(activity, "not_permitted", f"'{activity}' is not among the permitted uses "
                                                   f"({', '.join(rec.permitted_uses or []) or 'none'})")
    if (commercial or activity == "commercial_deployment") and (rec.research_only or not rec.commercial_use):
        return Decision(activity, "not_permitted", "commercial use is not permitted for this asset"
                        + (" (research only)" if rec.research_only else ""))
    if region and rec.geographic_restrictions and region.upper() not in {r.upper() for r in rec.geographic_restrictions}:
        return Decision(activity, "not_permitted", f"not permitted in region {region} (allowed: {', '.join(rec.geographic_restrictions)})")
    return Decision(activity, "permitted", f"permitted by {rec.license_type} rights" + (" (research only)" if rec.research_only else ""))


def rights_of(db: Session, asset_id: str | None) -> AssetRights | None:
    if not asset_id:
        return None
    from sqlalchemy import select

    return db.scalars(select(AssetRights).where(AssetRights.asset_id == asset_id)).first()


def check(db: Session, asset_id: str | None, activity: str, **kw) -> Decision:
    return evaluate(rights_of(db, asset_id), activity, **kw)


def summary(rec: AssetRights | None) -> dict:
    return {"recorded": rec is not None, **({} if rec is None else {
        "source": rec.source, "copyright_owner": rec.copyright_owner, "license_type": rec.license_type,
        "permitted_uses": rec.permitted_uses, "likeness_authorization": rec.likeness_authorization,
        "research_only": rec.research_only, "commercial_use": rec.commercial_use, "attribution": rec.attribution,
        "geographic_restrictions": rec.geographic_restrictions,
        "expires_on": rec.expires_on.isoformat() if rec.expires_on else None, "basis": rec.basis, "notes": rec.notes}),
        "activities": {a: evaluate(rec, a).status for a in ACTIVITIES}}


def set_rights(db: Session, asset_id: str, rights: RightsIn, *, user_id: str | None, basis: str = "declared",
               character_id: str | None = None) -> AssetRights:
    rec = rights_of(db, asset_id)
    if rec is None:
        rec = AssetRights(asset_id=asset_id)
        db.add(rec)
    for k, v in rights.model_dump().items():
        setattr(rec, k, v)
    rec.basis, rec.recorded_by = basis, user_id
    db.flush()
    audit(db, "rights.recorded", "media_asset", asset_id, actor_id=user_id, character_id=character_id,
          details={"permitted_uses": rec.permitted_uses, "license_type": rec.license_type, "research_only": rec.research_only,
                   "commercial_use": rec.commercial_use, "basis": basis}, commit=False)
    return rec
