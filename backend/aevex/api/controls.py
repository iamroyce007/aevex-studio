from __future__ import annotations

from fastapi import APIRouter

from aevex.ml.features import feature_status
from aevex.schemas.controls import registry_json

router = APIRouter(tags=["system"])


@router.get("/system/controls")
def controls() -> dict:
    """Every editor control with its range and the live status of the feature that implements it."""
    return {"modules": registry_json(), "features": feature_status()}
