"""Object storage abstraction (local filesystem or S3-compatible), with optional envelope encryption.

Key layout (character data is always under a character-scoped prefix so it can be purged as a unit):
  projects/<project_id>/...                 project media, analysis, renders
  characters/<character_id>/references/...  encrypted reference media + derived crops
  characters/<character_id>/profiles/...    encrypted age-profile features / embeddings
  characters/<character_id>/datasets/...    encrypted training datasets
  characters/<character_id>/adapters/...    encrypted character adapters (never in the base registry)
"""

from __future__ import annotations

import hashlib
import os
import shutil
import tempfile
from abc import ABC, abstractmethod
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from aevex.core import crypto
from aevex.core.config import get_settings


@dataclass
class StoredObject:
    key: str
    size: int
    sha256: str
    encrypted: bool


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _check_key(key: str) -> str:
    if not key or key.startswith("/") or ".." in key.split("/"):
        raise ValueError(f"invalid storage key: {key!r}")
    return key


class Storage(ABC):
    @abstractmethod
    def _put_raw(self, key: str, src: Path) -> None: ...

    @abstractmethod
    def _get_raw(self, key: str, dst: Path) -> None: ...

    @abstractmethod
    def exists(self, key: str) -> bool: ...

    @abstractmethod
    def delete(self, key: str) -> None: ...

    @abstractmethod
    def delete_prefix(self, prefix: str) -> int: ...

    @abstractmethod
    def list_prefix(self, prefix: str) -> list[str]: ...

    @abstractmethod
    def local_path_if_plain(self, key: str) -> Path | None:
        """A directly readable local path for unencrypted objects on local storage (range streaming)."""

    def put_file(self, key: str, path: Path | str, *, encrypt: bool = False) -> StoredObject:
        key = _check_key(key)
        path = Path(path)
        digest = _sha256_file(path)
        size = path.stat().st_size
        if encrypt:
            with tempfile.NamedTemporaryFile(dir=get_settings().scratch_dir, delete=False) as tmp:
                with open(path, "rb") as src:
                    crypto.encrypt_stream(src, tmp)
            try:
                self._put_raw(key, Path(tmp.name))
            finally:
                os.unlink(tmp.name)
        else:
            self._put_raw(key, path)
        return StoredObject(key=key, size=size, sha256=digest, encrypted=encrypt)

    def put_bytes(self, key: str, data: bytes, *, encrypt: bool = False) -> StoredObject:
        with tempfile.NamedTemporaryFile(dir=get_settings().scratch_dir, delete=False) as tmp:
            tmp.write(data)
        try:
            return self.put_file(key, tmp.name, encrypt=encrypt)
        finally:
            os.unlink(tmp.name)

    @contextmanager
    def local_copy(self, key: str, suffix: str = "") -> Iterator[Path]:
        """Yield a plaintext local file for ``key``; temporary copies are removed afterwards."""
        key = _check_key(key)
        direct = self.local_path_if_plain(key)
        if direct is not None:
            yield direct
            return
        scratch = get_settings().scratch_dir
        fd, raw = tempfile.mkstemp(dir=scratch, suffix=".raw")
        os.close(fd)
        fd, plain = tempfile.mkstemp(dir=scratch, suffix=suffix or Path(key).suffix)
        os.close(fd)
        os.chmod(plain, 0o600)
        try:
            self._get_raw(key, Path(raw))
            with open(raw, "rb") as f:
                head = f.read(16)
            if crypto.is_encrypted_header(head):
                with open(raw, "rb") as src, open(plain, "wb") as dst:
                    crypto.decrypt_stream(src, dst)
            else:
                shutil.copyfile(raw, plain)
            yield Path(plain)
        finally:
            for p in (raw, plain):
                try:
                    os.unlink(p)
                except FileNotFoundError:
                    pass

    def get_bytes(self, key: str) -> bytes:
        with self.local_copy(key) as p:
            return Path(p).read_bytes()


class LocalStorage(Storage):
    def __init__(self, root: Path):
        self.root = root
        self.root.mkdir(parents=True, exist_ok=True)

    def _path(self, key: str) -> Path:
        return self.root / _check_key(key)

    def _put_raw(self, key: str, src: Path) -> None:
        dst = self._path(key)
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_name(dst.name + ".part")
        shutil.copyfile(src, tmp)
        os.replace(tmp, dst)

    def _get_raw(self, key: str, dst: Path) -> None:
        src = self._path(key)
        if not src.exists():
            raise FileNotFoundError(key)
        shutil.copyfile(src, dst)

    def exists(self, key: str) -> bool:
        return self._path(key).exists()

    def delete(self, key: str) -> None:
        try:
            self._path(key).unlink()
        except FileNotFoundError:
            pass

    def delete_prefix(self, prefix: str) -> int:
        base = self._path(prefix.rstrip("/"))
        if not base.exists():
            return 0
        if base.is_file():
            base.unlink()
            return 1
        n = sum(1 for p in base.rglob("*") if p.is_file())
        shutil.rmtree(base)
        return n

    def list_prefix(self, prefix: str) -> list[str]:
        base = self._path(prefix.rstrip("/"))
        if not base.exists():
            return []
        return sorted(str(p.relative_to(self.root)) for p in base.rglob("*") if p.is_file())

    def local_path_if_plain(self, key: str) -> Path | None:
        p = self._path(key)
        if not p.exists():
            raise FileNotFoundError(key)
        with open(p, "rb") as f:
            if crypto.is_encrypted_header(f.read(16)):
                return None
        return p


class S3Storage(Storage):
    def __init__(self):
        import boto3

        s = get_settings()
        self.bucket = s.s3_bucket
        self.sse = s.s3_sse
        self.client = boto3.client(
            "s3",
            endpoint_url=s.s3_endpoint_url,
            region_name=s.s3_region,
            aws_access_key_id=s.s3_access_key,
            aws_secret_access_key=s.s3_secret_key,
        )
        try:
            self.client.head_bucket(Bucket=self.bucket)
        except Exception:
            self.client.create_bucket(Bucket=self.bucket)

    def _put_raw(self, key: str, src: Path) -> None:
        extra = {"ServerSideEncryption": self.sse} if self.sse else None
        self.client.upload_file(str(src), self.bucket, key, ExtraArgs=extra)

    def _get_raw(self, key: str, dst: Path) -> None:
        self.client.download_file(self.bucket, key, str(dst))

    def exists(self, key: str) -> bool:
        try:
            self.client.head_object(Bucket=self.bucket, Key=key)
            return True
        except Exception:
            return False

    def delete(self, key: str) -> None:
        self.client.delete_object(Bucket=self.bucket, Key=key)

    def list_prefix(self, prefix: str) -> list[str]:
        keys: list[str] = []
        for page in self.client.get_paginator("list_objects_v2").paginate(Bucket=self.bucket, Prefix=prefix):
            keys.extend(obj["Key"] for obj in page.get("Contents", []))
        return keys

    def delete_prefix(self, prefix: str) -> int:
        keys = self.list_prefix(prefix)
        for i in range(0, len(keys), 1000):
            self.client.delete_objects(Bucket=self.bucket, Delete={"Objects": [{"Key": k} for k in keys[i : i + 1000]]})
        return len(keys)

    def local_path_if_plain(self, key: str) -> Path | None:
        return None

    def presigned_url(self, key: str, ttl: int) -> str:
        return self.client.generate_presigned_url("get_object", Params={"Bucket": self.bucket, "Key": key}, ExpiresIn=ttl)


@lru_cache
def get_storage() -> Storage:
    s = get_settings()
    if s.storage_backend == "s3":
        return S3Storage()
    return LocalStorage(s.storage_dir)
