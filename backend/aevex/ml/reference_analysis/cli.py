"""`aevex datasets ...` commands for manifest-based, authorized dataset ingestion."""

from __future__ import annotations

import json
import sys
from pathlib import Path


def _user(db, email: str | None):
    from sqlalchemy import select

    from aevex.core.security import ensure_dev_user
    from aevex.models import User

    if email:
        u = db.scalar(select(User).where(User.email == email))
        if u is None:
            sys.exit(f"user {email} not found (create one with `aevex token {email}`)")
        return u
    return ensure_dev_user(db)


def _init(args) -> None:
    from sqlalchemy import select

    from aevex.core.config import get_settings
    from aevex.core.db import init_db, session_scope
    from aevex.ml.reference_analysis.manifest import slugify, write_layout
    from aevex.models import Character

    init_db()
    with session_scope() as db:
        user = _user(db, args.owner)
        ch = db.scalar(select(Character).where(Character.owner_id == user.id, Character.display_name == args.name,
                                               Character.status == "active"))
        if ch is None:
            if args.birth_date and not args.birth_date_source:
                sys.exit("--birth-date-source is required with --birth-date (record how the date was verified)")
            ch = Character(owner_id=user.id, display_name=args.name, birth_date=args.birth_date,
                           birth_date_source=args.birth_date_source, retention_days=args.retention_days)
            db.add(ch)
            db.commit()
        root = Path(args.root or get_settings().datasets_dir) / slugify(args.name)
        manifest = write_layout(root, args.name, ch.id)
        print(json.dumps({"character_id": ch.id, "dataset_root": str(root), "manifest": str(manifest),
                          "next": "record consent (`aevex datasets consent`), add licensed media to raw/, fill manifest.yaml"}, indent=2))


def _consent(args) -> None:
    from aevex.core.audit import audit
    from aevex.core.db import init_db, session_scope
    from aevex.models import Character, ConsentRecord

    init_db()
    if len(args.attestation) < 20:
        sys.exit("attestation must describe the authorization (>= 20 characters)")
    with session_scope() as db:
        user = _user(db, args.owner)
        ch = db.get(Character, args.character_id)
        if ch is None:
            sys.exit("character not found")
        rec = ConsentRecord(character_id=ch.id, scopes=args.scopes.split(","), subject_name=args.subject,
                            rights_holder=args.rights_holder, attested_by_id=user.id, attestation=args.attestation)
        db.add(rec)
        db.commit()
        audit(db, "consent.recorded", "consent", rec.id, actor_id=user.id, character_id=ch.id, details={"scopes": rec.scopes, "via": "cli"})
        print(json.dumps({"consent_id": rec.id, "scopes": rec.scopes}))


def _load(root: Path):
    from aevex.ml.reference_analysis.manifest import load_manifest, resolve_items

    manifest = load_manifest(root / "manifest.yaml")
    return manifest, resolve_items(manifest, root)


def _validate(args) -> None:
    from aevex.core.db import init_db, session_scope
    from aevex.ml.reference_analysis.manifest import assign_splits
    from aevex.models import Character
    from aevex.pipeline.datasets import validate_consent

    init_db()
    root = Path(args.root)
    manifest, items = _load(root)
    with session_scope() as db:
        ch = db.get(Character, manifest.character_id) if manifest.character_id else None
        if ch is None:
            sys.exit("manifest character_id is not in the registry (run `aevex datasets init`)")
        validate_consent(db, manifest, ch)
    splits = assign_splits([i.session for i, _ in items], manifest.split, manifest.seed)
    print(json.dumps({"ok": True, "items": len(items), "sessions": splits}, indent=2))


def _ingest(args) -> None:
    from aevex.core.db import init_db, session_scope
    from aevex.ml.reference_analysis.manifest import file_sha256
    from aevex.models import Character, Dataset
    from aevex.pipeline import register_all
    from aevex.services.jobs import create_job
    from aevex.services.jobs.runner import run_job, wait_for

    init_db()
    register_all()
    root = Path(args.root).resolve()
    manifest, _ = _load(root)
    with session_scope() as db:
        ch = db.get(Character, manifest.character_id)
        if ch is None:
            sys.exit("manifest character_id is not in the registry")
        user = _user(db, args.owner)
        ds = Dataset(character_id=ch.id, name=manifest.dataset, manifest=manifest.model_dump(mode="json"),
                     manifest_sha256=file_sha256(root / "manifest.yaml"))
        db.add(ds)
        db.commit()
        job = create_job(db, "dataset_ingest", character_id=ch.id, user_id=user.id,
                         params={"root": str(root), "manifest": manifest.model_dump(mode="json"), "dataset_id": ds.id,
                                 "manifest_sha256": ds.manifest_sha256, "export_faces": args.export_faces})
    run_job(job.id)
    done = wait_for(job.id, timeout=10)
    print(json.dumps({"dataset_id": ds.id, "status": done.status, "error": done.error, "report": done.result}, indent=2, default=str))


def add_dataset_commands(sub) -> None:
    d = sub.add_parser("datasets", help="authorized character dataset management").add_subparsers(dest="dcmd", required=True)
    i = d.add_parser("init", help="register a character and create its local dataset layout + manifest template")
    i.add_argument("name")
    i.add_argument("--birth-date")
    i.add_argument("--birth-date-source")
    i.add_argument("--retention-days", type=int, default=365)
    i.add_argument("--owner")
    i.add_argument("--root")
    i.set_defaults(fn=_init)
    c = d.add_parser("consent", help="record an authorization for a character")
    c.add_argument("character_id")
    c.add_argument("--scopes", required=True, help="comma list: face_reference,face_training,voice_reference,voice_training")
    c.add_argument("--subject", required=True)
    c.add_argument("--rights-holder", required=True)
    c.add_argument("--attestation", required=True)
    c.add_argument("--owner")
    c.set_defaults(fn=_consent)
    v = d.add_parser("validate")
    v.add_argument("root")
    v.set_defaults(fn=_validate)
    g = d.add_parser("ingest")
    g.add_argument("root")
    g.add_argument("--export-faces", action="store_true", help="also write decrypted aligned faces into the local layout")
    g.add_argument("--owner")
    g.set_defaults(fn=_ingest)
