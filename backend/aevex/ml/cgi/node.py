"""CGI stage node: draws the document's accessories on each edited face (after appearance and geometry)."""

from __future__ import annotations

import threading

import numpy as np

from aevex.ml import features
from aevex.ml.cgi.meshes import BUILTINS, AccessoryMesh, builtin, from_model
from aevex.ml.cgi.render import Material, lock_transform, render
from aevex.ml.face.pose import Camera, estimate_pose
from aevex.pipeline.graph import FaceContext, Node, register_node

_imported: dict[str, AccessoryMesh] = {}
_lock = threading.Lock()


def load_mesh(accessory_id: str) -> AccessoryMesh | None:
    """A built-in by name, or an imported model by its id (cached)."""
    if accessory_id in BUILTINS:
        return builtin(accessory_id)
    with _lock:
        if accessory_id in _imported:
            return _imported[accessory_id]
    from aevex.core.db import session_scope
    from aevex.core.storage import get_storage
    from aevex.models import Accessory

    with session_scope() as db:
        row = db.get(Accessory, accessory_id)
        if row is None:
            return None
        key, category, fmt = row.storage_key, row.category, (row.fit or {}).get("format", "glb")
    mesh = from_model(get_storage().get_bytes(key), fmt, category)
    with _lock:
        _imported[accessory_id] = mesh
    return mesh


def forget(accessory_id: str) -> None:
    with _lock:
        _imported.pop(accessory_id, None)


def _light_side(ctx: FaceContext) -> float:
    """Horizontal light direction from the face's own shading (−1 light from image left … +1 right)."""
    from aevex.ml.imaging import ops

    cheeks = ctx.mask("cheeks")
    if (cheeks > 0.5).sum() < 40:
        return 0.0
    L = ops.bgr2lab(ctx.orig)[..., 0]
    cx = float(ctx.lm[[33, 133, 263, 362], 0].mean())
    xs = np.arange(L.shape[1])[None, :]
    left, right = (cheeks > 0.5) & (xs < cx), (cheeks > 0.5) & (xs >= cx)
    if left.sum() < 20 or right.sum() < 20:
        return 0.0
    return float(np.clip((np.median(L[right]) - np.median(L[left])) / 18.0, -0.8, 0.8))


def _exposure(ctx: FaceContext) -> float:
    """Scene exposure relative to a well-lit shot, from the whites of the eyes (similar for everyone, unlike
    skin); a neutral 1 when they are not visible enough to measure."""
    from aevex.ml.imaging import ops
    from aevex.ml.transforms import retouch

    sclera = ctx.mask("sclera") > 0.6
    if sclera.sum() < 12:
        return 1.0
    L = float(np.percentile(ops.bgr2lab(ctx.orig)[..., 0][sclera], 75))
    return float(np.clip(retouch.to_lin(L) / retouch.to_lin(82.0), 0.2, 1.4))


def apply(ctx: FaceContext, p: dict) -> None:
    items = [a for a in ctx.doc.accessories if a.enabled and (a.person is None or a.person == ctx.extras.get("person"))]
    if not items:
        return
    h, w = ctx.frame.shape[:2]
    cam = ctx.extras.get("camera")
    if cam is None or (cam.width, cam.height) != (w, h):
        cam = Camera.approximate(w, h)
    pose = ctx.face.pose or estimate_pose(ctx.face.landmarks, cam)
    state = ctx.extras.setdefault("temporal", {}).setdefault("cgi_lock", {})
    x0, y0, _, _ = ctx.roi
    skin = ctx.mask("face_skin")
    hair = ctx.mask("hair") if ctx.regions.seg is not None else None
    light_x = _light_side(ctx)
    exposure = _exposure(ctx)
    for inst in items:
        mesh = load_mesh(inst.accessory_id)
        if mesh is None:
            ctx.extras.setdefault("notes", []).append(f"accessory {inst.accessory_id} is not available")
            continue
        lock = lock_transform(pose, cam, ctx.face.landmarks, mesh.category)
        prev = state.get((ctx.face.track, mesh.category))
        if prev is not None and np.abs(prev[:, 2] - lock[:, 2]).max() < 0.05 * ctx.iod:  # settle sub-pixel jitter only
            lock = 0.5 * prev + 0.5 * lock
        state[(ctx.face.track, mesh.category)] = lock
        mat = Material(**{**mesh.defaults, **inst.material.model_dump(exclude_unset=True)})
        verts = mesh.transformed(inst.offset_cm, inst.rotation_deg, inst.scale)
        ctx.work, _ = render(ctx.work, (x0, y0), mesh, verts, pose, cam, ctx.face.landmarks, ctx.iod, mat, lock=lock,
                             skin=skin, hair=hair, exposure=exposure, light_x=light_x, occlusion=inst.occlusion,
                             shadows=inst.shadows, reflections=inst.reflections)


def active(p: dict) -> bool:
    return True


features.register("cgi.accessories", "available",
                  "procedural glasses, sunglasses and hats plus imported GLB/glTF/OBJ/STL; pose-locked perspective, "
                  "head/face/hair occlusion, contact shadow, lens tint and reflections (CPU rasteriser)")

NODE = register_node(Node("accessories", "accessories", "cgi", apply, always=True))
