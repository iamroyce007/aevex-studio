"""Isolated adapter manager: immutable base models + disposable, per-request character adapters.

Guarantees (each covered by tests/test_model_isolation.py):
  * a base model loads only if its file still matches the SHA-256 recorded at registration; its
    arrays are made read-only in memory and fingerprinted, so any mutation is detectable;
  * adapters are composed per request into fresh arrays (lora.compose) — never merged into the
    base, no global "active adapter" state, so concurrent requests cannot see each other's adapter;
  * an adapter loads only if its record is available, its character is active, the matching
    training consent is active, its blob matches its SHA-256 and it was trained on this exact base;
  * cached adapters hold a short lease: every LEASE_S seconds the record, character and consent are
    re-validated, so deletion or revocation in another process takes effect without a restart;
  * evict_character() drops everything loaded for a character (called by character deletion).
"""

from __future__ import annotations

import hashlib
import os
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from aevex.ml.adapters import lora, network

LEASE_S = 2.0
MAX_ADAPTERS = 4


class IsolationError(RuntimeError):
    """A base model or adapter failed an integrity, consent or availability check."""


@dataclass
class LoadedBase:
    id: str
    sha256: str
    weights: dict[str, np.ndarray]
    fingerprint: str
    is_test_fixture: bool


@dataclass
class LoadedAdapter:
    id: str
    character_id: str
    base_model_id: str
    sha256: str
    lora: lora.LoRA
    is_test_fixture: bool
    checked_at: float


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class AdapterManager:
    def __init__(self, lease_s: float = LEASE_S, max_adapters: int = MAX_ADAPTERS):
        self.lease_s = lease_s
        self.max_adapters = max_adapters
        self._bases: dict[str, LoadedBase] = {}
        self._adapters: OrderedDict[str, LoadedAdapter] = OrderedDict()
        self._lock = threading.RLock()

    # ------------------------------------------------------------------ base models
    def base(self, model_id: str) -> LoadedBase:
        with self._lock:
            if model_id in self._bases:
                return self._bases[model_id]
        from aevex.core.db import session_scope
        from aevex.models import BaseModelRecord

        with session_scope() as db:
            rec = db.get(BaseModelRecord, model_id)
            if rec is None:
                raise IsolationError(f"base model {model_id} is not registered")
            path, expected, fixture = Path(rec.path), rec.sha256, rec.is_test_fixture
        if not path.exists() or sha256_file(path) != expected:
            raise IsolationError(f"base model {model_id} does not match its registered SHA-256; refusing to load")
        weights = network.load(path.read_bytes())
        for arr in weights.values():
            arr.flags.writeable = False
        lb = LoadedBase(model_id, expected, weights, lora.fingerprint(weights), fixture)
        with self._lock:
            return self._bases.setdefault(model_id, lb)

    def verify_base(self, model_id: str) -> dict:
        """Re-hash the file and the in-memory arrays: both must be exactly what was registered/loaded."""
        lb = self.base(model_id)
        from aevex.core.db import session_scope
        from aevex.models import BaseModelRecord

        with session_scope() as db:
            path = Path(db.get(BaseModelRecord, model_id).path)
        file_ok = path.exists() and sha256_file(path) == lb.sha256
        mem_ok = lora.fingerprint(lb.weights) == lb.fingerprint
        return {"model_id": model_id, "file_sha256_ok": file_ok, "memory_unchanged": mem_ok, "sha256": lb.sha256}

    # ------------------------------------------------------------------ adapters
    def _validate(self, adapter_id: str) -> tuple[str, str, str, str, str, bool]:
        from aevex.core.db import session_scope
        from aevex.models import AdapterRecord, Character
        from aevex.services.consent import ConsentError, require_consent

        with session_scope() as db:
            rec = db.get(AdapterRecord, adapter_id)
            if rec is None or rec.deployment_status != "available":
                raise IsolationError(f"adapter {adapter_id} is not available")
            ch = db.get(Character, rec.character_id)
            if ch is None or ch.status != "active":
                raise IsolationError(f"adapter {adapter_id}: character is not active")
            try:
                require_consent(db, rec.character_id, "voice_training" if rec.modality == "voice" else "face_training")
            except ConsentError as exc:
                raise IsolationError(f"adapter {adapter_id}: {exc}") from exc
            return rec.character_id, rec.base_model_id, rec.base_model_sha256, rec.storage_key, rec.sha256, rec.is_test_fixture

    def adapter(self, adapter_id: str) -> LoadedAdapter:
        now = time.monotonic()
        with self._lock:
            hit = self._adapters.get(adapter_id)
            if hit is not None and now - hit.checked_at < self.lease_s:
                self._adapters.move_to_end(adapter_id)
                return hit
        try:
            cid, base_id, base_sha, key, sha, fixture = self._validate(adapter_id)
        except IsolationError:
            self.unload(adapter_id)
            raise
        if hit is not None:
            hit.checked_at = now
            return hit
        base = self.base(base_id)
        if base.sha256 != base_sha:
            raise IsolationError(f"adapter {adapter_id} was trained on a different version of {base_id}")
        from aevex.core.storage import get_storage

        try:
            data = get_storage().get_bytes(key)
        except FileNotFoundError as exc:
            raise IsolationError(f"adapter {adapter_id}: stored weights are gone") from exc
        if sha256_bytes(data) != sha:
            raise IsolationError(f"adapter {adapter_id} does not match its SHA-256; refusing to load")
        la = LoadedAdapter(adapter_id, cid, base_id, sha, lora.LoRA.from_bytes(data), fixture, now)
        with self._lock:
            self._adapters[adapter_id] = la
            while len(self._adapters) > self.max_adapters:
                self._adapters.popitem(last=False)
        return la

    def infer(self, model_id: str, x: np.ndarray, adapter_id: str | None = None) -> np.ndarray:
        """One request: base weights (shared, read-only) + this request's adapter, composed locally."""
        base = self.base(model_id)
        ad = self.adapter(adapter_id) if adapter_id else None
        if ad is not None and ad.base_model_id != model_id:
            raise IsolationError(f"adapter {adapter_id} belongs to base model {ad.base_model_id}, not {model_id}")
        return network.forward(lora.compose(base.weights, ad.lora if ad else None), x)

    def unload(self, adapter_id: str) -> bool:
        with self._lock:
            return self._adapters.pop(adapter_id, None) is not None

    def evict_character(self, character_id: str) -> int:
        with self._lock:
            ids = [k for k, v in self._adapters.items() if v.character_id == character_id]
            for k in ids:
                del self._adapters[k]
            return len(ids)

    def loaded(self) -> list[dict]:
        with self._lock:
            return [{"adapter_id": a.id, "character_id": a.character_id, "base_model_id": a.base_model_id,
                     "is_test_fixture": a.is_test_fixture} for a in self._adapters.values()]

    def clear(self) -> None:
        with self._lock:
            self._adapters.clear()
            self._bases.clear()


MANAGER = AdapterManager()


def evict_character(character_id: str) -> int:
    return MANAGER.evict_character(character_id)


# ------------------------------------------------------------------ registration
def register_base_model(db, path: Path, *, family: str, version: str, license: str, is_test_fixture: bool,
                        meta: dict | None = None):
    """Register an immutable base model. The file is made read-only; a different file under an existing
    id is refused (publish a new version instead)."""
    from aevex.models import BaseModelRecord

    digest = sha256_file(path)
    model_id = f"{family}@{version}"
    rec = db.get(BaseModelRecord, model_id)
    if rec is not None:
        if rec.sha256 != digest:
            raise IsolationError(f"{model_id} is already registered with a different SHA-256; base models are immutable")
        return rec
    os.chmod(path, 0o444)
    rec = BaseModelRecord(id=model_id, family=family, version=version, path=str(path), sha256=digest, license=license,
                          is_test_fixture=is_test_fixture, meta=meta or {})
    db.add(rec)
    db.flush()
    return rec


def register_adapter(db, character_id: str, base_rec, adapter: lora.LoRA, *, modality: str = "face",
                     training_run_id: str | None = None, dataset_id: str | None = None, config: dict | None = None,
                     is_test_fixture: bool = False):
    """Store an adapter encrypted under the character's prefix and record it (never touches the base)."""
    from aevex.core.db import new_id
    from aevex.core.storage import get_storage
    from aevex.models import AdapterRecord

    aid = new_id()
    data = adapter.to_bytes()
    key = f"characters/{character_id}/adapters/{aid}.npz"
    get_storage().put_bytes(key, data, encrypt=True)
    rec = AdapterRecord(id=aid, character_id=character_id, base_model_id=base_rec.id, base_model_sha256=base_rec.sha256,
                        training_run_id=training_run_id, dataset_id=dataset_id, modality=modality, adapter_type="lora",
                        storage_key=key, sha256=sha256_bytes(data), size_bytes=len(data), config=config or {},
                        is_test_fixture=is_test_fixture or base_rec.is_test_fixture)
    db.add(rec)
    db.flush()
    return rec


def delete_adapter(db, rec, actor_id: str | None = None) -> None:
    """Dispose of one adapter: weights deleted from storage, record marked deleted, evicted from memory."""
    from aevex.core.audit import audit
    from aevex.core.db import utcnow
    from aevex.core.storage import get_storage

    rec.deployment_status = "deleting"
    db.flush()
    get_storage().delete(rec.storage_key)
    MANAGER.unload(rec.id)
    rec.deployment_status, rec.deleted_at = "deleted", utcnow()
    audit(db, "adapter.deleted", "adapter", rec.id, actor_id=actor_id, character_id=rec.character_id, commit=False)
