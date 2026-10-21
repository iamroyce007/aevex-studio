"""Mode B: character adapter training on an immutable base model (job ``train_adapter``).

Preconditions, re-checked in the worker: active ``face_training`` consent, explicit training and
likeness rights attested on the run, a dataset of this character whose manifest intended use and
item permissions include training, and a base model whose file still matches its registered
SHA-256. Splits come from the dataset (session level, never crossing recording sessions).

The run is reported as succeeded only when training completed *and* the adapter beat the base model
on the validation split; otherwise it fails with the measured numbers. Runs on a test-fixture base
are labelled as such in the run, the adapter and every API response.
"""

from __future__ import annotations

import io

import cv2
import numpy as np
from sqlalchemy import select

from aevex.core.audit import audit
from aevex.core.db import session_scope, utcnow
from aevex.core.storage import get_storage
from aevex.ml.adapters import lora
from aevex.ml.adapters.manager import MANAGER, IsolationError, register_adapter
from aevex.ml.adapters.train import TrainConfig, samples, train
from aevex.ml.face_deaging.profile import frame_detail
from aevex.models import AdapterRecord, BaseModelRecord, Dataset, DatasetItem, ReferenceFrame, TrainingRun
from aevex.services.consent import require_consent
from aevex.services.jobs import JobCancelled, JobContext, job_handler

FIXTURE_NOTICE = "test-fixture base model: validates training infrastructure only; not an actor-specific de-aging model"


class TrainingError(RuntimeError):
    pass


def dataset_permits_training(ds: Dataset, items: list[DatasetItem]) -> tuple[bool, str]:
    uses = (ds.manifest or {}).get("intended_use", [])
    if "training" not in uses:
        return False, "the dataset manifest's intended_use does not include training"
    bad = [it.source_path for it in items if "training" not in str((it.item_meta or {}).get("permissions", ""))]
    if bad:
        return False, f"{len(bad)} item(s) are not licensed for training (e.g. {bad[0]})"
    from sqlalchemy.orm import object_session

    from aevex.models import ReferenceMedia
    from aevex.services.rights import check

    db = object_session(ds)
    for it in items:
        ref = db.get(ReferenceMedia, it.reference_id) if it.reference_id else None
        if ref is None:
            continue
        for activity in ("dataset_preparation", "training"):
            dec = check(db, ref.asset_id, activity)
            if not dec.allowed:
                return False, f"{it.source_path}: {activity} {dec.status} ({dec.reason})"
    return True, ""


def _split_frames(db, dataset_id: str) -> dict[str, list[tuple[str, str]]]:
    out: dict[str, list[tuple[str, str]]] = {"train": [], "val": [], "test": []}
    for it in db.scalars(select(DatasetItem).where(DatasetItem.dataset_id == dataset_id, DatasetItem.reference_id.is_not(None))):
        frames = db.scalars(select(ReferenceFrame).where(ReferenceFrame.reference_id == it.reference_id)).all()
        for f in frames:
            if f.review_status in ("rejected", "wrong_identity"):
                continue
            if f.selected is False:
                continue
            out.setdefault(it.split or "train", []).append((f.crop_key, f.data_key))
    return out


def _detail(crop_key: str, data_key: str):
    st = get_storage()
    crop = cv2.imdecode(np.frombuffer(st.get_bytes(crop_key), np.uint8), cv2.IMREAD_COLOR)
    with np.load(io.BytesIO(st.get_bytes(data_key))) as z:
        lm_src, lm_crop = z["landmarks"], z["landmarks_crop"]
    s = np.linalg.norm(lm_crop[263] - lm_crop[33]) / max(np.linalg.norm(lm_src[263, :2] - lm_src[33, :2]), 1e-6)
    d = frame_detail(crop, np.column_stack([lm_crop[:, :2], lm_src[:, 2] * s]).astype(np.float32))
    return None if d is None else (d[0], d[1], d[3])


def train_run_inline(run_id: str, *, user_id: str | None = None, on_progress=None, should_cancel=None) -> dict:
    progress = on_progress or (lambda f: None)
    with session_scope() as db:
        run = db.get(TrainingRun, run_id)
        cid, ds_id = run.character_id, run.dataset_id
        require_consent(db, cid, "face_training")
        rights = (run.config or {}).get("rights", {})
        if not (rights.get("training_rights") and rights.get("likeness_rights")):
            raise TrainingError("training and likeness rights were not attested for this run")
        ds = db.get(Dataset, ds_id) if ds_id else None
        if ds is None or ds.character_id != cid:
            raise TrainingError("the dataset does not belong to this character")
        ok, why = dataset_permits_training(ds, db.scalars(select(DatasetItem).where(DatasetItem.dataset_id == ds_id)).all())
        if not ok:
            raise TrainingError(why)
        base_rec = db.get(BaseModelRecord, run.base_model_id)
        if base_rec.sha256 != run.base_model_sha256:
            raise TrainingError("base model changed since the run was created")
        splits = _split_frames(db, ds_id)
        cfg = TrainConfig(**{k: v for k, v in (run.config or {}).get("train", {}).items() if k in TrainConfig.__dataclass_fields__})
        prefix, fixture, base_id = run.workspace_prefix, base_rec.is_test_fixture, base_rec.id
        run.status = "running"
    base = MANAGER.base(base_id).weights  # verifies the file SHA-256 and loads read-only arrays
    maps: dict[str, list] = {}
    total = sum(len(v) for v in splits.values()) or 1
    done = 0
    for split, items in splits.items():
        maps[split] = []
        for crop_key, data_key in items:
            d = _detail(crop_key, data_key)
            if d is not None:
                maps[split].append(d)
            done += 1
            progress(0.3 * done / total)
    if not maps.get("train") or not maps.get("val"):
        raise TrainingError(f"need usable frames in train and val splits (got train={len(maps.get('train', []))}, "
                            f"val={len(maps.get('val', []))})")
    xy = {k: samples(v, cfg.max_samples if k == "train" else cfg.max_samples // 4, cfg.seed + i)
          for i, (k, v) in enumerate(maps.items())}
    st = get_storage()

    def on_epoch(epoch: int, rec: dict, ad: lora.LoRA) -> None:
        st.put_bytes(f"{prefix}checkpoint_{epoch:03d}.npz", ad.to_bytes(), encrypt=True)
        progress(0.3 + 0.65 * (epoch + 1) / cfg.epochs)

    try:
        res = train(base, xy["train"], xy["val"], xy.get("test"), cfg, on_epoch, should_cancel)
    except InterruptedError as exc:
        raise JobCancelled() from exc
    metrics = {"base_val_loss": round(res.base_val, 6), "best_val_loss": round(res.best_val, 6), "best_epoch": res.best_epoch,
               "history": [{k: round(v, 6) if isinstance(v, float) else v for k, v in h.items()} for h in res.history],
               "test_loss": None if res.test is None else round(res.test, 6),
               "base_test_loss": None if res.base_test is None else round(res.base_test, 6),
               "frames": {k: len(v) for k, v in maps.items()}, "is_test_fixture": fixture}
    if fixture:
        metrics["notice"] = FIXTURE_NOTICE
    with session_scope() as db:
        run = db.get(TrainingRun, run_id)
        run.metrics, run.best_epoch, run.finished_at = metrics, res.best_epoch, utcnow()
        if not res.improved:
            run.status = "failed"
            run.error = (f"adapter did not improve on the base model (val {res.best_val:.5f} vs base {res.base_val:.5f}); "
                         "no adapter was registered")
            audit(db, "training.failed", "training_run", run_id, actor_id=user_id, character_id=cid, commit=False)
            return {"status": "failed", **metrics}
        ad = register_adapter(db, cid, db.get(BaseModelRecord, base_id), res.adapter, training_run_id=run_id,
                              dataset_id=ds_id, config={"rank": cfg.rank, "alpha": cfg.alpha, "objective": "detail_restoration"},
                              is_test_fixture=fixture)
        run.status = "succeeded"
        audit(db, "training.succeeded", "training_run", run_id, actor_id=user_id, character_id=cid,
              details={"adapter_id": ad.id, "is_test_fixture": fixture}, commit=False)
        return {"status": "succeeded", "adapter_id": ad.id, **metrics}


@job_handler("train_adapter", queue="vision")
def train_job(ctx: JobContext) -> dict:
    ctx.stage("Training character adapter (base model frozen)", 0.0, 1.0)
    run_id = ctx.params["run_id"]
    try:
        out = train_run_inline(run_id, user_id=ctx.user_id, on_progress=ctx.progress, should_cancel=ctx.cancel_requested)
    except (TrainingError, IsolationError, PermissionError, JobCancelled) as exc:
        with session_scope() as db:
            run = db.get(TrainingRun, run_id)
            if run is not None and run.status in ("queued", "running"):
                run.status = "cancelled" if isinstance(exc, JobCancelled) else "failed"
                run.error = str(exc) or type(exc).__name__
                run.finished_at = utcnow()
        raise
    if out["status"] != "succeeded":
        raise TrainingError(out.get("notice", "") + " adapter did not improve on the base model; nothing registered")
    return out


def adapters_of(db, character_id: str) -> list[AdapterRecord]:
    return db.scalars(select(AdapterRecord).where(AdapterRecord.character_id == character_id)).all()


def _production_base_status() -> tuple[str, str]:
    with session_scope() as db:
        prod = db.scalars(select(BaseModelRecord).where(BaseModelRecord.is_test_fixture.is_(False),
                                                        BaseModelRecord.family != "detail_net_fixture")).first()
    if prod is None:
        return "unavailable", ("no production face base model is registered (only test fixtures); "
                               "adapters on fixtures validate infrastructure and are ignored by renders")
    return "experimental", f"LoRA adapters on {prod.id}, composed per request and never merged"


from aevex.ml import features  # noqa: E402

features.register_dynamic("reference.adapter", _production_base_status)
features.register_dynamic("training.face", _production_base_status)
