from __future__ import annotations



from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel
from sqlalchemy import select
from sqlalchemy.orm import Session

from aevex.api.deps import job_out
from aevex.core.config import get_settings
from aevex.core.db import get_db
from aevex.core.security import get_current_user, require_character
from aevex.models import Dataset, DatasetItem, User
from aevex.services.jobs import create_job, enqueue

router = APIRouter(tags=["datasets"])


class IngestRequest(BaseModel):
    folder: str  # dataset folder name under the server's configured datasets directory
    export_faces: bool = False


@router.get("/characters/{character_id}/datasets")
def list_datasets(character_id: str, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    c = require_character(db, character_id, user)
    return [{"id": d.id, "name": d.name, "status": d.status, "created_at": d.created_at, "splits": d.splits, "report": d.report}
            for d in db.scalars(select(Dataset).where(Dataset.character_id == c.id).order_by(Dataset.created_at.desc()))]


@router.get("/datasets/{dataset_id}")
def get_dataset(dataset_id: str, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    d = db.get(Dataset, dataset_id)
    if d is None:
        raise HTTPException(404, "dataset not found")
    require_character(db, d.character_id, user)
    items = db.scalars(select(DatasetItem).where(DatasetItem.dataset_id == d.id)).all()
    return {"id": d.id, "name": d.name, "status": d.status, "manifest_sha256": d.manifest_sha256, "splits": d.splits,
            "report": d.report, "items": [{"id": i.id, "source_path": i.source_path, "session": i.session_group, "split": i.split,
                                           "status": i.status, "error": i.error, "reference_id": i.reference_id} for i in items]}


@router.post("/characters/{character_id}/datasets/ingest", status_code=202)
def ingest(character_id: str, body: IngestRequest, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    from aevex.ml.reference_analysis.manifest import file_sha256, load_manifest

    c = require_character(db, character_id, user, "editor")
    base = get_settings().datasets_dir.resolve()
    root = (base / body.folder).resolve()
    if base not in root.parents or not (root / "manifest.yaml").exists():
        raise HTTPException(404, "dataset folder not found under the configured datasets directory")
    try:
        manifest = load_manifest(root / "manifest.yaml")
    except Exception as exc:  # noqa: BLE001 - surface manifest problems to the user
        raise HTTPException(422, f"invalid manifest: {exc}") from exc
    if manifest.character_id != c.id:
        raise HTTPException(409, "manifest character_id does not match this character")
    d = Dataset(character_id=c.id, name=manifest.dataset, manifest=manifest.model_dump(mode="json"),
                manifest_sha256=file_sha256(root / "manifest.yaml"))
    db.add(d)
    db.commit()
    job = create_job(db, "dataset_ingest", character_id=c.id, user_id=user.id,
                     params={"root": str(root), "manifest": manifest.model_dump(mode="json"), "dataset_id": d.id,
                             "manifest_sha256": d.manifest_sha256, "export_faces": body.export_faces})
    enqueue(job)
    return {"dataset_id": d.id, "job": job_out(job)}


