from __future__ import annotations

from fastapi import APIRouter, Depends

from aevex.core.config import get_settings
from aevex.core.security import get_current_user
from aevex.ml.adapters import registry
from aevex.models import User
from aevex.schemas.api import Capabilities
from aevex.services.media_ingestion.capabilities import get_capabilities
from aevex.services.transcoding.presets import available_presets

router = APIRouter(tags=["system"])


@router.get("/health")
def health() -> dict:
    return {"status": "ok"}


@router.get("/system/capabilities", response_model=Capabilities)
def capabilities(user: User = Depends(get_current_user)) -> Capabilities:
    from aevex.ml.features import feature_status

    s = get_settings()
    return Capabilities(
        ffmpeg=get_capabilities().summary(),
        presets=available_presets(),
        models=registry.catalogue(),
        features=feature_status(),
        job_backend=s.job_backend,
        auth_mode=s.auth_mode,
    )
