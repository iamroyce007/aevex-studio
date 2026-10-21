"""Model management: immutable base models, character adapters (disposable), Mode B training runs."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.orm import Session

from aevex.api.deps import job_out
from aevex.core.audit import audit
from aevex.core.db import get_db
from aevex.core.security import get_current_user, require_character
from aevex.ml.adapters.manager import MANAGER, IsolationError, delete_adapter
from aevex.models import AdapterRecord, BaseModelRecord, Dataset, DatasetItem, TrainingRun, User
from aevex.pipeline.training import FIXTURE_NOTICE, dataset_permits_training
from aevex.services.consent import ConsentError, require_consent
from aevex.services.jobs import create_job, enqueue

router = APIRouter(tags=["models"])


def _base_out(r: BaseModelRecord) -> dict:
    return {"id": r.id, "family": r.family, "version": r.version, "sha256": r.sha256, "license": r.license,
            "is_test_fixture": r.is_test_fixture, "registered_at": r.registered_at, "meta": r.meta or {},
            "notice": FIXTURE_NOTICE if r.is_test_fixture else None}


def _adapter_out(a: AdapterRecord) -> dict:
    return {"id": a.id, "character_id": a.character_id, "base_model_id": a.base_model_id, "base_model_sha256": a.base_model_sha256,
            "training_run_id": a.training_run_id, "dataset_id": a.dataset_id, "modality": a.modality, "adapter_type": a.adapter_type,
            "version": a.version, "sha256": a.sha256, "size_bytes": a.size_bytes, "license_status": a.license_status,
            "deployment_status": a.deployment_status, "is_test_fixture": a.is_test_fixture, "created_at": a.created_at,
            "deleted_at": a.deleted_at, "notice": FIXTURE_NOTICE if a.is_test_fixture else None}


def _run_out(r: TrainingRun, fixture: bool) -> dict:
    return {"id": r.id, "character_id": r.character_id, "dataset_id": r.dataset_id, "base_model_id": r.base_model_id,
            "base_model_sha256": r.base_model_sha256, "modality": r.modality, "status": r.status, "metrics": r.metrics or {},
            "best_epoch": r.best_epoch, "error": r.error, "job_id": r.job_id, "created_at": r.created_at,
            "finished_at": r.finished_at, "is_test_fixture": fixture, "notice": FIXTURE_NOTICE if fixture else None,
            "config": {k: v for k, v in (r.config or {}).items() if k != "rights"},
            "rights_attested": bool((r.config or {}).get("rights"))}


@router.get("/models")
def list_models(user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    return [_base_out(r) for r in db.scalars(select(BaseModelRecord).order_by(BaseModelRecord.id))]


@router.post("/models/{model_id:path}/verify")
def verify_model(model_id: str, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    if db.get(BaseModelRecord, model_id) is None:
        raise HTTPException(404, "model not registered")
    try:
        return MANAGER.verify_base(model_id)
    except IsolationError as exc:
        return {"model_id": model_id, "file_sha256_ok": False, "memory_unchanged": None, "error": str(exc)}


@router.get("/adapters")
def list_adapters(character_id: str, include_deleted: bool = False, user: User = Depends(get_current_user),
                  db: Session = Depends(get_db)):
    require_character(db, character_id, user)
    q = select(AdapterRecord).where(AdapterRecord.character_id == character_id)
    if not include_deleted:
        q = q.where(AdapterRecord.deployment_status != "deleted")
    return [_adapter_out(a) for a in db.scalars(q.order_by(AdapterRecord.created_at))]


@router.delete("/adapters/{adapter_id}")
def remove_adapter(adapter_id: str, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    a = db.get(AdapterRecord, adapter_id)
    if a is None or a.deployment_status == "deleted":
        raise HTTPException(404, "adapter not found")
    require_character(db, a.character_id, user, "owner")
    delete_adapter(db, a, user.id)
    db.commit()
    return _adapter_out(a)


class TrainingRequest(BaseModel):
    dataset_id: str
    base_model_id: str
    training_rights: bool = Field(description="the rights holder authorized training on this footage")
    likeness_rights: bool = Field(description="the subject authorized creating a model of their likeness")
    attestation: str = Field(min_length=10)
    train: dict = Field(default_factory=dict)


@router.post("/characters/{character_id}/training-runs", status_code=202)
def start_training(character_id: str, body: TrainingRequest, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    c = require_character(db, character_id, user, "owner")
    if not (body.training_rights and body.likeness_rights):
        raise HTTPException(403, "training requires explicit training and likeness rights")
    try:
        require_consent(db, c.id, "face_training")
    except ConsentError as exc:
        raise HTTPException(403, str(exc)) from exc
    ds = db.get(Dataset, body.dataset_id)
    if ds is None or ds.character_id != c.id:
        raise HTTPException(404, "dataset not found for this character")
    ok, why = dataset_permits_training(ds, db.scalars(select(DatasetItem).where(DatasetItem.dataset_id == ds.id)).all())
    if not ok:
        raise HTTPException(403, why)
    base = db.get(BaseModelRecord, body.base_model_id)
    if base is None:
        raise HTTPException(404, "base model not registered")
    run = TrainingRun(character_id=c.id, dataset_id=ds.id, base_model_id=base.id, base_model_sha256=base.sha256, modality="face",
                      workspace_prefix="", config={"train": body.train, "rights": {
                          "training_rights": True, "likeness_rights": True, "attestation": body.attestation, "by": user.id}})
    db.add(run)
    db.flush()
    run.workspace_prefix = f"characters/{c.id}/training/{run.id}/"
    job = create_job(db, "train_adapter", user_id=user.id, character_id=c.id, params={"run_id": run.id})
    run.job_id = job.id
    audit(db, "training.requested", "training_run", run.id, actor_id=user.id, character_id=c.id,
          details={"dataset_id": ds.id, "base_model_id": base.id, "is_test_fixture": base.is_test_fixture}, commit=False)
    db.commit()
    enqueue(job)
    return {"run": _run_out(run, base.is_test_fixture), "job": job_out(job)}


@router.get("/characters/{character_id}/training-runs")
def list_runs(character_id: str, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    require_character(db, character_id, user)
    runs = db.scalars(select(TrainingRun).where(TrainingRun.character_id == character_id).order_by(TrainingRun.created_at)).all()
    fixtures = {b.id: b.is_test_fixture for b in db.scalars(select(BaseModelRecord))}
    return [_run_out(r, fixtures.get(r.base_model_id, False)) for r in runs]


@router.get("/models/loaded")
def loaded_adapters(user: User = Depends(get_current_user)):
    return {"adapters": MANAGER.loaded()}
