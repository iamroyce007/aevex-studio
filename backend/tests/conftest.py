from __future__ import annotations

import os
import subprocess
import tempfile
from pathlib import Path

import pytest

# Isolate every test session: its own data dir, database and master key.
_TMP = Path(tempfile.mkdtemp(prefix="aevex-test-"))
os.environ.setdefault("AEVEX_DATA_DIR", str(_TMP / "var"))
os.environ.setdefault("AEVEX_ENV", "test")
os.environ.setdefault("AEVEX_JOB_BACKEND", "thread")

BACKEND = Path(__file__).resolve().parents[1]
REPO = BACKEND.parent
TESTDATA = REPO / "testdata" / "media"
MODELS = BACKEND / "models"


def ff(*args: str) -> None:
    proc = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", *args], capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg fixture failed: {' '.join(args)}\n{proc.stderr}")


@pytest.fixture(scope="session")
def media_dir() -> Path:
    d = _TMP / "media"
    d.mkdir(parents=True, exist_ok=True)
    return d


def have_models(*names: str) -> bool:
    return all((MODELS / n).exists() for n in names)


requires_face_models = pytest.mark.skipif(
    not have_models("face_landmarker.task", "selfie_multiclass_256x256.tflite"),
    reason="MediaPipe models not downloaded (aevex models download)",
)
requires_testdata = pytest.mark.skipif(not (TESTDATA / "mixkit-44031.mp4").exists(), reason="real-face test clips not present")
