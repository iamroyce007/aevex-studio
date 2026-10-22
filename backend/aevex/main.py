"""FastAPI application factory."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from aevex import __version__
from aevex.core.config import get_settings
from aevex.core.db import init_db


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    from aevex.pipeline import register_all

    register_all()
    from aevex.services.seed import seed_builtin

    seed_builtin()
    from aevex.services.jobs import recover_interrupted
    from aevex.services.renders import clean_live

    recover_interrupted()
    clean_live()
    yield


def create_app() -> FastAPI:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    s = get_settings()
    app = FastAPI(title="AEVEX Studio API", version=__version__, lifespan=lifespan)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=s.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
        expose_headers=["Content-Range", "Accept-Ranges", "Content-Length", "X-Aevex-Notes", "X-Aevex-Voice"],
    )
    from aevex.api import router

    app.include_router(router, prefix="/api")
    return app


app = create_app()
