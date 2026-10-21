"""API routers. Optional routers (added as phases land) are included when importable."""

from __future__ import annotations

import importlib

from fastapi import APIRouter

router = APIRouter()

for _name in (
    "system", "controls", "projects", "media", "jobs", "analysis", "preview", "marks", "renders", "characters",
    "references", "datasets", "models_registry", "generative", "voice", "accessories", "presets", "evaluation",
):
    try:
        _mod = importlib.import_module(f"aevex.api.{_name}")
    except ModuleNotFoundError as exc:
        if exc.name and f"aevex.api.{_name}".startswith(exc.name):
            continue
        raise
    router.include_router(_mod.router)
