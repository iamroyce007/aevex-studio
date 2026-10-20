"""`aevex` command line: serve, worker, models, tokens, datasets, characters."""

from __future__ import annotations

import argparse
import json
import sys


def _serve(args) -> None:
    import uvicorn

    uvicorn.run("aevex.main:app", host=args.host, port=args.port, reload=args.reload)


def _worker(args) -> None:
    from aevex.core.db import init_db
    from aevex.pipeline import register_all
    from aevex.services.jobs.celery_app import celery_app

    init_db()
    register_all()
    # One process per GPU/model set ("solo") is the norm for inference queues; prefork is unsafe on macOS
    # (Objective-C runtime + fork), so multi-slot workers use threads there.
    pool = args.pool or ("solo" if args.concurrency == 1 else ("threads" if sys.platform == "darwin" else "prefork"))
    argv = ["worker", "--loglevel=INFO", f"--queues={args.queues}", f"--concurrency={args.concurrency}", f"--pool={pool}"]
    if args.beat:
        argv.append("--beat")
    celery_app.worker_main(argv)


def _models(args) -> None:
    from aevex.ml.adapters import registry

    if args.action == "list":
        print(json.dumps(registry.catalogue(), indent=2))
        return
    for spec in registry.MODELS.values():
        if spec.optional and not args.include_optional:
            print(f"skip optional {spec.id} ({spec.license}); pass --include-optional after reviewing its licence")
            continue
        path = registry.download(spec.id)
        print(f"ok {spec.id} -> {path}")


def _token(args) -> None:
    from sqlalchemy import select

    from aevex.core.db import init_db, session_scope
    from aevex.core.security import create_api_token
    from aevex.models import User

    init_db()
    with session_scope() as db:
        user = db.scalar(select(User).where(User.email == args.email))
        if user is None:
            user = User(email=args.email, display_name=args.name or args.email, is_admin=args.admin)
            db.add(user)
            db.commit()
        print(create_api_token(db, user, args.label))


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="aevex")
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("serve")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8000)
    s.add_argument("--reload", action="store_true")
    s.set_defaults(fn=_serve)
    w = sub.add_parser("worker")
    w.add_argument("--queues", default="media,vision,audio,training")
    w.add_argument("--concurrency", type=int, default=1)
    w.add_argument("--beat", action="store_true")
    w.add_argument("--pool", choices=["solo", "threads", "prefork"])
    w.set_defaults(fn=_worker)
    m = sub.add_parser("models")
    m.add_argument("action", choices=["download", "list"])
    m.add_argument("--include-optional", action="store_true")
    m.set_defaults(fn=_models)
    t = sub.add_parser("token", help="create a user (if needed) and an API token")
    t.add_argument("email")
    t.add_argument("--name")
    t.add_argument("--label", default="cli")
    t.add_argument("--admin", action="store_true")
    t.set_defaults(fn=_token)
    try:
        from aevex.ml.reference_analysis.cli import add_dataset_commands

        add_dataset_commands(sub)
    except ModuleNotFoundError:
        pass
    args = p.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main(sys.argv[1:])
