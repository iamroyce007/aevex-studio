"""Accessory catalogue: built-in glasses/sunglasses/hats plus the user's imported 3D models."""

from __future__ import annotations

import base64
from functools import lru_cache

import cv2
import numpy as np
from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from sqlalchemy import or_, select
from sqlalchemy.orm import Session

from aevex.core.db import get_db
from aevex.core.security import get_current_user
from aevex.core.storage import get_storage
from aevex.models import Accessory, User

router = APIRouter(tags=["accessories"])

FORMATS = {"glb": "glb", "gltf": "gltf", "obj": "obj", "stl": "stl"}
MAX_BYTES = 30 * 1024 * 1024
CATEGORIES = ("glasses", "sunglasses", "hat")


@lru_cache(maxsize=64)
def _thumbnail(accessory_id: str, version: str) -> str:
    """A small 3/4-view render of the accessory alone (PNG data URL)."""
    from aevex.ml.cgi.node import load_mesh
    from aevex.ml.cgi.render import Material, lock_transform, render
    from aevex.ml.face.mesh import canonical_mesh
    from aevex.ml.face.pose import Camera, HeadPose, project

    mesh = load_mesh(accessory_id)
    if mesh is None:
        return ""
    size = 192
    cam = Camera.approximate(size, size, 30.0)
    hat = mesh.category == "hat"
    pose = HeadPose(np.array([0.12, -0.45, 0.0]), np.array([0.0, 10.5 if hat else 2.6, 62.0 if hat else 31.0]), 0.0)
    lm, _ = project(canonical_mesh().vertices, pose, cam)
    lm = np.column_stack([lm, np.zeros(len(lm))])
    bg = np.full((size, size, 3), 0.17, np.float32)
    img, _ = render(bg, (0, 0), mesh, mesh.vertices, pose, cam, lm, 40.0, Material(**mesh.defaults),
                    lock=lock_transform(pose, cam, lm, mesh.category), skin=None, hair=None, occlusion=True, shadows=False)
    ok, buf = cv2.imencode(".png", np.clip(img * 255, 0, 255).astype(np.uint8))
    return "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode() if ok else ""


def _out(id_: str, name: str, category: str, builtin: bool, defaults: dict, version: str) -> dict:
    return {"id": id_, "name": name, "category": category, "builtin": builtin, "defaults": defaults,
            "thumbnail": _thumbnail(id_, version)}


@router.get("/accessories")
def list_accessories(user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    from aevex.ml.cgi.meshes import BUILTINS, builtin

    out = [_out(k, name, cat, True, builtin(k).defaults, "builtin") for k, (name, cat) in BUILTINS.items()]
    rows = db.scalars(select(Accessory).where(Accessory.builtin.is_(False), or_(Accessory.owner_id == user.id, Accessory.owner_id.is_(None)))
                      .order_by(Accessory.created_at))
    from aevex.ml.cgi.node import load_mesh

    for r in rows:
        mesh = load_mesh(r.id)
        out.append(_out(r.id, r.name, r.category, False, mesh.defaults if mesh else {}, str(r.created_at)))
    return out


@router.post("/accessories", status_code=201)
async def import_accessory(file: UploadFile = File(...), name: str = Form(""), category: str = Form("glasses"),
                           user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    """Import a GLB/glTF (embedded buffers)/OBJ/STL model; +Y up and +Z toward the viewer, like glTF."""
    from aevex.ml.cgi.meshes import from_model

    ext = (file.filename or "").rsplit(".", 1)[-1].lower()
    if ext not in FORMATS:
        raise HTTPException(415, "use a .glb, .gltf (embedded), .obj or .stl file")
    if category not in CATEGORIES:
        raise HTTPException(422, f"category must be one of {', '.join(CATEGORIES)}")
    data = await file.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "models are limited to 30 MB")
    try:
        mesh = from_model(data, FORMATS[ext], category)
    except Exception as exc:  # noqa: BLE001 - any parse failure is the file's problem
        raise HTTPException(422, f"could not read the model: {exc}") from exc
    row = Accessory(owner_id=user.id, name=(name or file.filename or "Imported model")[:200], category=category,
                    storage_key="", builtin=False, fit={"format": FORMATS[ext], "triangles": int(len(mesh.faces))})
    db.add(row)
    db.flush()
    row.storage_key = f"accessories/{row.id}.{ext}"
    get_storage().put_bytes(row.storage_key, data)
    db.commit()
    return _out(row.id, row.name, row.category, False, mesh.defaults, str(row.created_at))


@router.delete("/accessories/{accessory_id}", status_code=204)
def delete_accessory(accessory_id: str, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    row = db.get(Accessory, accessory_id)
    if row is None or row.builtin or (row.owner_id != user.id and not user.is_admin):
        raise HTTPException(404, "accessory not found")
    from aevex.ml.cgi.node import forget

    get_storage().delete(row.storage_key)
    db.delete(row)
    db.commit()
    forget(accessory_id)
