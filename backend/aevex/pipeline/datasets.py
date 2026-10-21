"""Dataset ingestion job: manifest → validated, encrypted references → analysis → splits → report."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from sqlalchemy import select

from aevex.core.audit import audit
from aevex.core.db import session_scope
from aevex.core.storage import get_storage
from aevex.ml import features
from aevex.ml.age_conditioning.groups import group_for
from aevex.ml.reference_analysis.manifest import Manifest, assign_splits, file_sha256, resolve_items, write_lock
from aevex.models import AgeProfile, Character, Dataset, DatasetItem, ReferenceFrame, ReferenceMedia
from aevex.services.consent import ConsentError, require_consent
from aevex.services.jobs import JobContext, job_handler
from aevex.services.references import ReferenceError, create_reference

features.register("datasets.manifest_ingest", "available")


def validate_consent(db, manifest: Manifest, character: Character) -> None:
    """The consent record named in the manifest must be active for this character and cover every intended use."""
    from aevex.models import ConsentRecord
    from aevex.services.consent import active_consent

    scopes = {"face_reference"}
    if any(i.kind == "voice" for i in manifest.items):
        scopes.add("voice_reference")
    if "training" in manifest.intended_use:
        scopes.add("face_training")
        if "voice_reference" in scopes:
            scopes.add("voice_training")
    rec = db.get(ConsentRecord, manifest.consent_id)
    if rec is None or rec.character_id != character.id:
        raise ConsentError(f"consent {manifest.consent_id} not found for this character")
    missing = scopes - set(rec.scopes or [])
    if missing:
        raise ConsentError(f"consent {rec.id} does not cover {sorted(missing)}")
    for scope in scopes:
        active = active_consent(db, character.id, scope)
        if active is None or rec.status != "active":
            raise ConsentError(f"consent {rec.id} is not active for '{scope}'")


@job_handler("dataset_ingest", queue="vision")
def ingest_dataset(ctx: JobContext) -> dict:
    from aevex.pipeline.references import analyze_reference_inline

    root = Path(ctx.params["root"])
    manifest = Manifest.model_validate(ctx.params["manifest"])
    dataset_id = ctx.params["dataset_id"]
    export_faces = bool(ctx.params.get("export_faces"))
    items = resolve_items(manifest, root)
    sessions = assign_splits([it.session for it, _ in items], manifest.split, manifest.seed)
    ctx.stage("Validating and registering media", 0.0, 0.2)
    created: list[tuple[str, str, str]] = []  # (reference_id, split, session)
    errors: list[dict] = []
    with session_scope() as db:
        ch = db.get(Character, ctx.character_id)
        validate_consent(db, manifest, ch)
        ds = db.get(Dataset, dataset_id)
        ds.status = "ingesting"
        ds.splits = sessions
        for n, (it, path) in enumerate(items):
            item = DatasetItem(dataset_id=dataset_id, source_path=it.path, session_group=it.session, split=sessions[it.session],
                               item_meta={"sha256": file_sha256(path), **it.model_dump(exclude={"path"})})
            db.add(item)
            try:
                ref, _ = create_reference(db, ch, path, kind=it.kind, filename=path.name, user_id=ctx.user_id or ch.owner_id,
                                          license=it.license, recording_date=it.recording_date, portrayed_age=it.portrayed_age,
                                          styling=it.styling, source_title=it.source_title, dataset_id=dataset_id,
                                          provenance={"manifest_dataset": manifest.dataset, "permissions": it.permissions,
                                                      "session": it.session, "notes": it.notes})
                item.reference_id = ref.id
                item.status = "registered"
                from datetime import date as _date

                from aevex.services.rights import RightsIn, set_rights, uses_from_words

                set_rights(db, ref.asset_id, RightsIn(
                    source=it.source, copyright_owner=it.copyright_owner, license_type=it.license_type,
                    permitted_uses=it.permitted_uses if it.permitted_uses is not None else uses_from_words(it.permissions),
                    likeness_authorization=manifest.consent_id, research_only=it.research_only, commercial_use=it.commercial_use,
                    attribution=it.attribution, geographic_restrictions=it.geographic_restrictions,
                    expires_on=_date.fromisoformat(it.expires_on) if it.expires_on else None,
                    notes=f"manifest {manifest.dataset}: {it.license}"), user_id=ctx.user_id, basis="manifest",
                    character_id=ch.id)
                created.append((ref.id, sessions[it.session], it.session))
            except (ReferenceError, ConsentError) as exc:
                item.status = "rejected"
                item.error = str(exc)
                errors.append({"path": it.path, "error": str(exc)})
            db.commit()
            ctx.progress((n + 1) / len(items))
    ctx.stage("Analysing faces", 0.2, 0.9)
    face_refs = []
    with session_scope() as db:
        face_refs = [(rid, sp, ss) for rid, sp, ss in created if db.get(ReferenceMedia, rid).kind != "voice"]
    for k, (rid, _, _) in enumerate(face_refs):
        analyze_reference_inline(rid, user_id=ctx.user_id, on_progress=lambda f: ctx.progress((k + f) / max(len(face_refs), 1)),
                                 refresh=False)
    from aevex.pipeline.references import refresh_character

    refresh_character(ctx.character_id)
    ctx.stage("Writing report", 0.9, 1.0)
    report = dataset_report(dataset_id)
    report["rejected_items"] = errors
    with session_scope() as db:
        ds = db.get(Dataset, dataset_id)
        ds.report = report
        ds.status = "ready" if not errors or created else "failed"
        audit(db, "dataset.ingested", "dataset", dataset_id, actor_id=ctx.user_id, character_id=ctx.character_id,
              details={"items": len(items), "registered": len(created), "rejected": len(errors)}, commit=False)
    write_lock(root, {"dataset_id": dataset_id, "manifest_sha256": ctx.params.get("manifest_sha256"), "splits": sessions,
                      "report": report})
    if export_faces:
        export_local(dataset_id, root)
    return report


def dataset_report(dataset_id: str) -> dict:
    with session_scope() as db:
        refs = db.scalars(select(ReferenceMedia).where(ReferenceMedia.dataset_id == dataset_id)).all()
        items = {i.reference_id: i for i in db.scalars(select(DatasetItem).where(DatasetItem.dataset_id == dataset_id)) if i.reference_id}
        by_group: dict[str, Counter] = {}
        styling = Counter()
        missing_dates = 0
        for r in refs:
            g = group_for(r.actor_age_at_recording) or "unknown"
            frames = db.scalars(select(ReferenceFrame).where(ReferenceFrame.reference_id == r.id)).all()
            c = by_group.setdefault(g, Counter())
            c["references"] += 1
            c["frames"] += len(frames)
            c["usable_frames"] += sum(1 for f in frames if f.quality >= 0.05)
            c["selected_frames"] += sum(1 for f in frames if (f.selected if f.selected is not None else f.auto_selected))
            c["possible_other_person"] += sum(1 for f in frames if (f.identity_score or 1) < 0.5)
            split = items[r.id].split if r.id in items else None
            c[f"split_{split}"] += 1
            styling[r.styling] += 1
            missing_dates += r.recording_date is None
        warnings = []
        if missing_dates:
            warnings.append(f"{missing_dates} items lack recording dates; they cannot be placed in an age group automatically")
        if styling.get("makeup") or styling.get("prosthetic"):
            warnings.append("items with makeup/prosthetic styling are excluded from natural-appearance age profiles by default")
        return {"age_groups": {g: dict(c) for g, c in sorted(by_group.items())}, "styling": dict(styling), "warnings": warnings}


def export_local(dataset_id: str, root: Path) -> int:
    """Write decrypted aligned faces into the local dataset layout (age_groups/<group>/<split>/)."""
    st = get_storage()
    n = 0
    with session_scope() as db:
        refs = db.scalars(select(ReferenceMedia).where(ReferenceMedia.dataset_id == dataset_id)).all()
        items = {i.reference_id: i for i in db.scalars(select(DatasetItem).where(DatasetItem.dataset_id == dataset_id))}
        for r in refs:
            group = group_for(r.actor_age_at_recording) or "unknown"
            split = items[r.id].split if r.id in items else "train"
            split_dir = {"train": "training", "val": "validation", "test": "test"}[split]
            for f in db.scalars(select(ReferenceFrame).where(ReferenceFrame.reference_id == r.id)):
                if f.review_status in ("rejected", "wrong_identity"):
                    continue
                img = cv2.imdecode(np.frombuffer(st.get_bytes(f.crop_key), np.uint8), cv2.IMREAD_COLOR)
                for d in (root / "aligned_faces" / split_dir, root / "age_groups" / group / split_dir):
                    d.mkdir(parents=True, exist_ok=True)
                    cv2.imwrite(str(d / f"{f.id}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
                n += 1
    return n


def profile_for(db, character_id: str, group: str) -> AgeProfile | None:
    return db.scalar(select(AgeProfile).where(AgeProfile.character_id == character_id, AgeProfile.age_group == group))
