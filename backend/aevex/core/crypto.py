"""Envelope encryption at rest for sensitive objects (references, voice, embeddings, crops).

Each object gets a random 256-bit data key; the data key is wrapped with the master key
(AES-256-GCM) and stored in the object header. Payload is chunked AES-256-GCM so multi-GB
reference videos stream through bounded memory. Chunk AAD binds the header, chunk index and a
final-chunk flag, so truncation, reordering and header tampering are detected.
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import os
import struct
from functools import lru_cache
from typing import BinaryIO

from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from aevex.core.config import get_settings

MAGIC = b"AEVXENC1"
CHUNK = 1 << 20


class DecryptionError(Exception):
    pass


@lru_cache
def _master_key() -> bytes:
    s = get_settings()
    if s.master_key:
        key = base64.b64decode(s.master_key)
    else:
        if s.env == "production":
            raise RuntimeError("AEVEX_MASTER_KEY must be set in production")
        path = s.data_dir / "master.key"
        if not path.exists():
            path.write_bytes(base64.b64encode(os.urandom(32)))
            os.chmod(path, 0o600)
        key = base64.b64decode(path.read_bytes())
    if len(key) != 32:
        raise RuntimeError("master key must be 32 bytes (base64 encoded)")
    return key


def master_key_id() -> str:
    return hashlib.sha256(_master_key()).hexdigest()[:16]


def _wrap(data_key: bytes) -> dict:
    nonce = os.urandom(12)
    ct = AESGCM(_master_key()).encrypt(nonce, data_key, b"aevex-key-wrap")
    return {"wrapped_key": base64.b64encode(nonce + ct).decode(), "key_id": master_key_id()}


def _unwrap(header: dict) -> bytes:
    if header.get("key_id") != master_key_id():
        raise DecryptionError("object was encrypted with a different master key")
    blob = base64.b64decode(header["wrapped_key"])
    return AESGCM(_master_key()).decrypt(blob[:12], blob[12:], b"aevex-key-wrap")


def encrypt_stream(src: BinaryIO, dst: BinaryIO) -> int:
    data_key = os.urandom(32)
    prefix = os.urandom(8)
    header = {"alg": "AES-256-GCM", "chunk": CHUNK, "nonce_prefix": base64.b64encode(prefix).decode(), **_wrap(data_key)}
    hbytes = json.dumps(header, sort_keys=True).encode()
    dst.write(MAGIC + struct.pack(">I", len(hbytes)) + hbytes)
    aes = AESGCM(data_key)
    written = 0
    idx = 0
    cur = src.read(CHUNK)
    while True:
        nxt = src.read(CHUNK) if cur else b""
        final = not nxt
        aad = hbytes + struct.pack(">I?", idx, final)
        ct = aes.encrypt(prefix + struct.pack(">I", idx), cur, aad)
        dst.write(struct.pack(">I", len(ct)) + ct)
        written += len(cur)
        idx += 1
        if final:
            break
        cur = nxt
    return written


def decrypt_stream(src: BinaryIO, dst: BinaryIO) -> int:
    if src.read(len(MAGIC)) != MAGIC:
        raise DecryptionError("not an AEVEX encrypted object")
    (hlen,) = struct.unpack(">I", src.read(4))
    hbytes = src.read(hlen)
    header = json.loads(hbytes)
    aes = AESGCM(_unwrap(header))
    prefix = base64.b64decode(header["nonce_prefix"])
    idx = 0
    total = 0
    pending = src.read(4)
    while pending:
        (clen,) = struct.unpack(">I", pending)
        ct = src.read(clen)
        pending = src.read(4)
        final = not pending
        try:
            pt = aes.decrypt(prefix + struct.pack(">I", idx), ct, hbytes + struct.pack(">I?", idx, final))
        except Exception as exc:  # InvalidTag
            raise DecryptionError(f"chunk {idx} failed authentication") from exc
        dst.write(pt)
        total += len(pt)
        idx += 1
    if idx == 0:
        raise DecryptionError("truncated object")
    return total


def encrypt_bytes(data: bytes) -> bytes:
    out = io.BytesIO()
    encrypt_stream(io.BytesIO(data), out)
    return out.getvalue()


def decrypt_bytes(blob: bytes) -> bytes:
    out = io.BytesIO()
    decrypt_stream(io.BytesIO(blob), out)
    return out.getvalue()


def is_encrypted_header(head: bytes) -> bool:
    return head.startswith(MAGIC)
