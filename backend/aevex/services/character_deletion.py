"""'Delete Character Model & Associated Data': plan (dry run) and execution across every layer."""

from __future__ import annotations

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from aevex.core.audit import audit
from aevex.core.config import get_settings
from aevex.core.storage import get_storage
from aevex.models import (
    AdapterRecord,
    AgeProfile,
    Character,
    ConsentRecord,
    Dataset,
    DatasetItem,
    Job,
    MediaAsset,
    Preset,
    Project,
    ReferenceFrame,
    ReferenceMedia,
    TrainingRun,
)

PROFILE_PARAMS = {("reference", "age_profile"), ("reference", "secondary_profile"), ("voice", "reference_profile")}


def _count(db: Session, model, *where) -> int:
    return int(db.scalar(select(func.count()).select_from(model).where(*where)) or 0)


def dependent_projects(db: Session, character_id: str) -> list[dict]:
    adapter_ids = select(AdapterRecord.id).where(AdapterRecord.character_id == character_id)
    rows = db.scalars(select(Project).where((Project.character_id == character_id) | (Project.adapter_id.in_(adapter_ids)))).all()
    return [{"id": p.id, "name": p.name, "uses_adapter": p.adapter_id is not None} for p in rows]


def deletion_plan(db: Session, character: Character) -> dict:
    cid = character.id
    objects = get_storage().list_prefix(f"characters/{cid}/")
    return {
        "character": {"id": cid, "display_name": character.display_name},
        "will_delete": {
            "reference_media": _count(db, ReferenceMedia, ReferenceMedia.character_id == cid),
            "reference_frames": _count(db, ReferenceFrame, ReferenceFrame.character_id == cid),
            "age_profiles": _count(db, AgeProfile, AgeProfile.character_id == cid),
            "datasets": _count(db, Dataset, Dataset.character_id == cid),
            "adapters": _count(db, AdapterRecord, AdapterRecord.character_id == cid),
            "training_runs": _count(db, TrainingRun, TrainingRun.character_id == cid),
            "consent_records": _count(db, ConsentRecord, ConsentRecord.character_id == cid),
            "character_presets": _count(db, Preset, Preset.character_id == cid),
            "stored_objects": len(objects),
            "identity_embeddings": "all (encrypted identity index, per-frame embeddings, profile features)",
        },
        "active_jobs_to_cancel": _count(db, Job, Job.character_id == cid, Job.status.in_(("queued", "running"))),
        "dependent_projects": dependent_projects(db, cid),
        "kept": ["audit log entries (no media or embeddings)", "the shared base models (never modified)"],
        "backups": (f"Object-store backups/snapshots taken before deletion expire within {get_settings().backup_retention_days} days "
                    "under the documented backup schedule; this deletion cannot reach them sooner."),
    }


def delete_character(db: Session, character: Character, actor_id: str | None) -> dict:
    cid = character.id
    plan = deletion_plan(db, character)
    character.status = "deleting"
    db.commit()
    for job in db.scalars(select(Job).where(Job.character_id == cid, Job.status.in_(("queued", "running")))):
        job.cancel_requested = True
        if job.status == "queued":
            job.status = "cancelled"
    adapter_ids = [a.id for a in db.scalars(select(AdapterRecord).where(AdapterRecord.character_id == cid))]
    for p in db.scalars(select(Project).where((Project.character_id == cid) | (Project.adapter_id.in_(adapter_ids)))):
        p.character_id = None
        p.adapter_id = None
        doc = dict(p.edit_document or {})
        mods = doc.get("modules", {})
        for mod, param in PROFILE_PARAMS:
            if mod in mods and param in mods[mod].get("params", {}):
                mods[mod]["params"][param] = ""
        p.edit_document = doc
        for job in db.scalars(select(Job).where(Job.project_id == p.id, Job.status.in_(("queued", "running")))):
            job.cancel_requested = True
    db.commit()
    from aevex.pipeline.profiles import evict_character as evict_profiles

    evict_profiles(cid)  # loaded age-profile models leave process memory with the character
    try:  # evict any loaded adapter from worker memory (Phase 8 registry); no-op when unavailable
        from aevex.ml.identity_preservation.adapters import evict_character

        evict_character(cid)
    except ImportError:
        pass
    removed = get_storage().delete_prefix(f"characters/{cid}/")
    ds_ids = select(Dataset.id).where(Dataset.character_id == cid)
    db.query(DatasetItem).filter(DatasetItem.dataset_id.in_(ds_ids)).delete(synchronize_session=False)
    db.query(ReferenceFrame).filter(ReferenceFrame.character_id == cid).delete(synchronize_session=False)
    db.query(ReferenceMedia).filter(ReferenceMedia.character_id == cid).delete(synchronize_session=False)
    db.query(AdapterRecord).filter(AdapterRecord.character_id == cid).delete(synchronize_session=False)
    db.query(TrainingRun).filter(TrainingRun.character_id == cid).delete(synchronize_session=False)
    db.query(Dataset).filter(Dataset.character_id == cid).delete(synchronize_session=False)
    db.query(AgeProfile).filter(AgeProfile.character_id == cid).delete(synchronize_session=False)
    db.query(ConsentRecord).filter(ConsentRecord.character_id == cid).delete(synchronize_session=False)
    db.query(Preset).filter(Preset.character_id == cid).delete(synchronize_session=False)
    db.query(MediaAsset).filter(MediaAsset.character_id == cid).delete(synchronize_session=False)
    db.query(Job).filter(Job.character_id == cid).delete(synchronize_session=False)
    db.delete(character)
    db.commit()
    from aevex.services.frame_store import clear_cache

    clear_cache(f"characters/{cid}/")
    audit(db, "character.deleted", "character", cid, actor_id=actor_id, character_id=cid,
          details={"counts": plan["will_delete"], "stored_objects_removed": removed,
                   "projects_unbound": [p["id"] for p in plan["dependent_projects"]]})
    return {**plan, "status": "deleted", "stored_objects_removed": removed}


def delete_reference(db: Session, ref: ReferenceMedia, actor_id: str | None) -> None:
    cid, rid = ref.character_id, ref.id
    get_storage().delete_prefix(f"characters/{cid}/references/{rid}/")
    db.query(ReferenceFrame).filter(ReferenceFrame.reference_id == rid).delete(synchronize_session=False)
    asset = db.get(MediaAsset, ref.asset_id)
    db.delete(ref)
    if asset is not None:
        db.delete(asset)
    db.commit()
    audit(db, "reference.deleted", "reference_media", rid, actor_id=actor_id, character_id=cid)
    from aevex.pipeline.references import refresh_character

    refresh_character(cid)  # drops the deleted frames' embeddings from the identity index
