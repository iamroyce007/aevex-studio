"""Idempotent startup seeding (built-in presets, accessories). Never seeds characters or identities."""

from __future__ import annotations

import logging

log = logging.getLogger("aevex.seed")


def seed_builtin() -> None:
    for name in ("aevex.services.presets_seed", "aevex.ml.cgi.seed"):
        try:
            mod = __import__(name, fromlist=["seed"])
        except ModuleNotFoundError as exc:
            if exc.name and name.startswith(exc.name):
                continue
            raise
        try:
            mod.seed()
        except Exception:  # noqa: BLE001 - seeding must never block startup
            log.exception("seeding %s failed", name)
