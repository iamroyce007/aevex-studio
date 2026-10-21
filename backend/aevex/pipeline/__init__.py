"""Job handlers (ingestion, analysis, rendering, references, voice, training). Importing registers them."""

from __future__ import annotations

_registered = False


def register_all() -> None:
    global _registered
    if _registered:
        return
    from aevex.pipeline import ingest  # noqa: F401

    for optional in ("analyze", "references", "profiles", "generative", "datasets", "render", "marks", "voice", "training", "evaluation"):
        try:
            __import__(f"aevex.pipeline.{optional}")
        except ModuleNotFoundError as exc:
            if not (exc.name and f"aevex.pipeline.{optional}".startswith(exc.name)):
                raise
    _registered = True

