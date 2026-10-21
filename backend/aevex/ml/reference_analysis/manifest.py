"""Manifest-based ingestion of locally supplied, licensed character datasets.

AEVEX never downloads or scrapes footage. A dataset is a folder ``datasets/<slug>/`` with ``raw/``
media supplied by the rights holder and ``manifest.yaml`` recording licence, permissions,
provenance, recording dates and the recording session of every file. Train/validation/test splits
are assigned per session group, so frames from one scene or session never leak across splits.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field, model_validator

DATE = r"^\d{4}(-\d{2}(-\d{2})?)?$"
USES = Literal["reference", "training"]


class ManifestItem(BaseModel):
    path: str
    kind: Literal["photo", "video", "voice"]
    session: str = Field(min_length=1, description="scene / recording session; split groups never cross sessions")
    license: str = Field(min_length=3)
    permissions: str = Field(min_length=3, description="what the rights holder authorized, e.g. 'reference+training'")
    recording_date: str | None = Field(None, pattern=DATE)
    source_title: str = ""
    styling: Literal["natural", "makeup", "prosthetic", "digital", "unknown"] = "unknown"
    portrayed_age: float | None = None
    notes: str = ""
    # structured rights (optional; 'permissions' words map to activities when permitted_uses is omitted)
    source: str = ""
    copyright_owner: str = ""
    license_type: str = "other"
    permitted_uses: list[str] | None = None
    research_only: bool = False
    commercial_use: bool = False
    attribution: str = ""
    geographic_restrictions: list[str] = Field(default_factory=list)
    expires_on: str | None = Field(None, pattern=r"^\d{4}-\d{2}-\d{2}$")


class Manifest(BaseModel):
    character: str = Field(min_length=1)
    character_id: str | None = None
    dataset: str = Field(min_length=1)
    consent_id: str = Field(min_length=1)
    intended_use: list[USES] = Field(default_factory=lambda: ["reference"])
    split: dict[str, float] = Field(default_factory=lambda: {"train": 0.8, "val": 0.1, "test": 0.1})
    seed: int = 1234
    items: list[ManifestItem] = Field(min_length=1)

    @model_validator(mode="after")
    def _check(self) -> "Manifest":
        if abs(sum(self.split.values()) - 1.0) > 1e-6 or set(self.split) != {"train", "val", "test"}:
            raise ValueError("split must define train/val/test fractions summing to 1")
        paths = [i.path for i in self.items]
        if len(paths) != len(set(paths)):
            raise ValueError("duplicate item paths")
        return self


def slugify(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_") or "character"


def load_manifest(path: Path) -> Manifest:
    data = yaml.safe_load(path.read_text())
    return Manifest.model_validate(data)


def resolve_items(manifest: Manifest, root: Path) -> list[tuple[ManifestItem, Path]]:
    raw = (root / "raw").resolve()
    out = []
    for it in manifest.items:
        p = (root / it.path).resolve()
        if raw not in p.parents:
            raise ValueError(f"{it.path}: dataset media must live under {raw}")
        if not p.is_file():
            raise FileNotFoundError(f"{it.path}: file not found")
        out.append((it, p))
    return out


def assign_splits(sessions: list[str], fractions: dict[str, float], seed: int) -> dict[str, str]:
    """Deterministic session-level split assignment (no session appears in two splits)."""
    groups = sorted(set(sessions), key=lambda g: hashlib.sha256(f"{seed}:{g}".encode()).hexdigest())
    n = len(groups)
    if n == 1:
        return {groups[0]: "train"}
    n_test = max(1, round(n * fractions["test"])) if n >= 3 else 0
    n_val = max(1, round(n * fractions["val"])) if n >= 3 else (1 if n == 2 else 0)
    out = {}
    for i, g in enumerate(groups):
        out[g] = "test" if i < n_test else ("val" if i < n_test + n_val else "train")
    return out


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


TEMPLATE = """# AEVEX dataset manifest. Fill in every field from your licence/consent paperwork.
# Media files go in ./raw/ . AEVEX never downloads or scrapes footage.
character: "{name}"
character_id: "{cid}"
dataset: "{name} archive"
consent_id: ""            # id of an ACTIVE consent record (face_reference; add face_training for training use)
intended_use: [reference] # add 'training' only with explicit training/likeness rights
split: {{train: 0.8, val: 0.1, test: 0.1}}
seed: 1234
items:
  # - path: raw/example_interview.mov
  #   kind: video                # photo | video | voice
  #   session: interview_1985    # scene or recording session (keeps splits leakage-free)
  #   recording_date: "1985-06"  # actual recording date (YYYY, YYYY-MM or YYYY-MM-DD)
  #   source_title: "..."
  #   license: "Licensed under agreement #..."
  #   permissions: "reference+training"
  #   styling: natural           # natural | makeup | prosthetic | digital | unknown
  #   portrayed_age: null        # fictional on-screen age, never used as the actor's age
"""


def write_layout(root: Path, name: str, character_id: str) -> Path:
    for sub in ("raw", "extracted_frames", "aligned_faces", "metadata", "age_groups", "training", "validation", "test"):
        (root / sub).mkdir(parents=True, exist_ok=True)
    manifest = root / "manifest.yaml"
    if not manifest.exists():
        manifest.write_text(TEMPLATE.format(name=name.replace('"', "'"), cid=character_id))
    return manifest


def write_lock(root: Path, data: dict) -> Path:
    out = root / "metadata" / "manifest.lock.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(data, indent=2, default=str))
    return out
