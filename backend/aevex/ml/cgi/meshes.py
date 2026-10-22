"""Accessory meshes in canonical face coordinates (cm; x to image right, y up, z toward the camera,
the frame of ``assets/canonical_face_model.obj``).

Built-ins are procedural, so they are sized to the canonical face: lenses centred on the eyes, the
bridge on the nose bridge, temples running back to the ears; hats sit on the head above the
hairline. Every triangle carries a part label (frame / lens / temple / hat / brim) that selects
its material and how it is occluded. Imported models (GLB/glTF/OBJ/STL, +Y up and +Z forward like
glTF) are scaled and placed by category with the same anchors.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np

FRAME, LENS, TEMPLE, HAT, BRIM = 0, 1, 2, 3, 4
EYE_R = np.array([-3.155, 2.625, 3.465])  # mean of canonical landmarks 33/133
EYE_L = np.array([3.155, 2.625, 3.465])  # mean of 263/362
BRIDGE = np.array([0.0, 3.27, 5.24])  # landmark 168


@dataclass
class AccessoryMesh:
    vertices: np.ndarray  # (N, 3) cm, canonical
    faces: np.ndarray  # (M, 3) int
    parts: np.ndarray  # (M,) part label
    category: str
    defaults: dict = field(default_factory=dict)  # material defaults for this model

    def transformed(self, offset_cm=(0.0, 0.0, 0.0), rotation_deg=(0.0, 0.0, 0.0), scale: float = 1.0) -> np.ndarray:
        """Vertices after the instance's fit adjustments, about the model's anchor."""
        anchor = BRIDGE if self.category in ("glasses", "sunglasses") else np.array([0.0, 8.0, -2.0])
        rx, ry, rz = np.deg2rad(rotation_deg)
        cx, sx, cy, sy, cz, sz = np.cos(rx), np.sin(rx), np.cos(ry), np.sin(ry), np.cos(rz), np.sin(rz)
        r = (np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]]) @ np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
             @ np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]]))
        return (self.vertices - anchor) * scale @ r.T + anchor + np.asarray(offset_cm, float)


class _Builder:
    def __init__(self) -> None:
        self.v: list[np.ndarray] = []
        self.f: list[np.ndarray] = []
        self.p: list[np.ndarray] = []
        self.n = 0

    def add(self, verts: np.ndarray, faces: np.ndarray, part: int) -> None:
        self.v.append(np.asarray(verts, float))
        self.f.append(np.asarray(faces, int) + self.n)
        self.p.append(np.full(len(faces), part, np.int8))
        self.n += len(verts)

    def tube(self, path: np.ndarray, w: float, d: float, part: int, closed: bool = False, up=(0.0, 1.0, 0.0)) -> None:
        """Rectangular tube (width ``w`` across, depth ``d`` front–back) along ``path``."""
        path = np.asarray(path, float)
        n = len(path)
        tang = np.gradient(path, axis=0)
        if closed:
            tang = np.roll(path, -1, 0) - np.roll(path, 1, 0)
        tang /= np.linalg.norm(tang, axis=1, keepdims=True) + 1e-9
        side = np.cross(tang, np.asarray(up, float))
        bad = np.linalg.norm(side, axis=1) < 1e-6
        side[bad] = np.cross(tang[bad], [0.0, 0.0, 1.0])
        side /= np.linalg.norm(side, axis=1, keepdims=True) + 1e-9
        normal = np.cross(side, tang)
        corners = [(-w / 2, -d / 2), (w / 2, -d / 2), (w / 2, d / 2), (-w / 2, d / 2)]
        ring = np.stack([path + a * side + b * normal for a, b in corners], 1).reshape(-1, 3)
        faces = []
        segs = n if closed else n - 1
        for i in range(segs):
            j = (i + 1) % n
            for k in range(4):
                a, b = i * 4 + k, i * 4 + (k + 1) % 4
                c, e = j * 4 + (k + 1) % 4, j * 4 + k
                faces += [[a, b, c], [a, c, e]]
        if not closed:  # end caps
            faces += [[0, 2, 1], [0, 3, 2], [(n - 1) * 4, (n - 1) * 4 + 1, (n - 1) * 4 + 2], [(n - 1) * 4, (n - 1) * 4 + 2, (n - 1) * 4 + 3]]
        self.add(ring, np.array(faces), part)

    def disc(self, outline: np.ndarray, centre: np.ndarray, bulge: np.ndarray, part: int, rings: int = 5) -> None:
        """Filled outline (a lens), slightly domed by ``bulge`` (cm, along the lens normal) at the centre."""
        m = len(outline)
        verts = [centre + bulge]
        for r in range(1, rings + 1):
            t = r / rings
            verts += list(centre + (outline - centre) * t + bulge * (1 - t * t))
        verts = np.array(verts)
        faces = [[0, 1 + i, 1 + (i + 1) % m] for i in range(m)]
        for r in range(1, rings):
            a0, b0 = 1 + (r - 1) * m, 1 + r * m
            for i in range(m):
                j = (i + 1) % m
                faces += [[a0 + i, b0 + i, b0 + j], [a0 + i, b0 + j, a0 + j]]
        self.add(verts, np.array(faces), part)

    def surface(self, grid: np.ndarray, part: int, wrap_u: bool = False) -> None:
        """Quad grid (rows × cols × 3) → triangles."""
        rows, cols = grid.shape[:2]
        idx = np.arange(rows * cols).reshape(rows, cols)
        faces = []
        for i in range(rows - 1):
            for j in range(cols if wrap_u else cols - 1):
                jj = (j + 1) % cols
                a, b, c, d = idx[i, j], idx[i, jj], idx[i + 1, jj], idx[i + 1, j]
                faces += [[a, b, c], [a, c, d]]
        self.add(grid.reshape(-1, 3), np.array(faces), part)

    def mesh(self, category: str, defaults: dict) -> AccessoryMesh:
        return AccessoryMesh(np.concatenate(self.v), np.concatenate(self.f), np.concatenate(self.p), category, defaults)


def _lens_outline(shape: str, n: int = 56) -> np.ndarray:
    """Lens outline in lens-local cm (x outward from the nose, y up), centred on the eye."""
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    c, s = np.cos(t), np.sin(t)
    if shape == "round":
        return np.stack([2.25 * c, 2.25 * s], 1)
    if shape == "aviator":  # teardrop: wide top, deep outer-lower lobe
        x = 2.85 * np.sign(c) * np.abs(c) ** 0.8
        y = np.where(s > 0, 1.9 * np.sign(s) * np.abs(s) ** 0.9, 2.55 * s)
        return np.stack([x + 0.25 * (s < 0) * (c > 0) * -s, y - 0.2], 1)
    if shape == "wayfarer":  # trapezoid: wider at the brow line
        x = 2.7 * np.sign(c) * np.abs(c) ** 0.45
        y = 1.95 * np.sign(s) * np.abs(s) ** 0.6
        return np.stack([x * (1 + 0.08 * np.clip(y, 0, None)), y], 1)
    # classic rectangle with soft corners (superellipse)
    return np.stack([2.55 * np.sign(c) * np.abs(c) ** 0.35, 1.7 * np.sign(s) * np.abs(s) ** 0.35], 1)


def _glasses(shape: str, category: str, rim_w: float, rim_d: float, defaults: dict) -> AccessoryMesh:
    b = _Builder()
    wrap = np.deg2rad(6.0)  # face-form wrap of each lens
    for side, eye in ((-1, EYE_R), (1, EYE_L)):
        centre = np.array([eye[0] * 1.02, eye[1] + 0.05, BRIDGE[2] + 0.45])
        o = _lens_outline(shape)
        ex = np.array([np.cos(wrap) * side, 0.0, -np.sin(wrap)])  # outward, bending back
        pts = centre + o[:, :1] * ex + o[:, 1:2] * np.array([0.0, 1.0, 0.0])
        normal = np.cross(ex, [0.0, 1.0, 0.0])
        normal = normal / np.linalg.norm(normal) * np.sign(normal[2])  # toward the camera, turned slightly outward
        b.disc(pts - normal * 0.05, centre - normal * 0.05, normal * 0.18, LENS)
        b.tube(np.vstack([pts, pts[:1]]), rim_w, rim_d, FRAME, closed=False, up=normal)
        outer = pts[np.argmax(o[:, 0])]
        top_in = pts[np.argmin(np.abs(o[:, 0] + 2.0) + 3 * np.abs(o[:, 1] - o[:, 1].max() * 0.75))]
        # end piece and temple: hinge just behind the outer rim, back over the ear, then down behind it
        hinge = outer + np.array([side * 0.35, 0.15, -0.35])
        ear = np.array([side * 7.55, 2.35, -4.6])
        behind = np.array([side * 7.35, 0.6, -6.6])
        b.tube(np.array([outer, hinge]), 0.45, 0.35, FRAME)
        t = np.linspace(0, 1, 16)[:, None]
        straight = hinge + (ear - hinge) * t
        bend = ear + (behind - ear) * np.linspace(0, 1, 8)[1:, None] + np.sin(np.linspace(0, np.pi, 8)[1:, None]) * np.array([0, 0.3, -0.4])
        b.tube(np.vstack([straight, bend]), 0.38, 0.14, TEMPLE, up=(side, 0.0, 0.0))
        if side == -1:
            bridge_r = top_in
        else:
            bridge_l = top_in
    arc = np.array([bridge_r + (bridge_l - bridge_r) * u + np.array([0, 0.35 * np.sin(np.pi * u), 0.15 * np.sin(np.pi * u)])
                    for u in np.linspace(0, 1, 12)])
    b.tube(arc, rim_w, rim_d, FRAME)
    return b.mesh(category, defaults)


def _dome(b: _Builder, centre, radii, v0: float, v1: float, part: int, tilt_deg: float = 0.0, rows: int = 14, cols: int = 40,
          pinch: float = 0.0) -> np.ndarray:
    """Ellipsoid band between polar angles v0..v1 (0 = top), tilted back about x. Returns its bottom ring."""
    u = np.linspace(0, 2 * np.pi, cols, endpoint=False)
    v = np.linspace(v0, v1, rows)
    uu, vv = np.meshgrid(u, v)
    x = radii[0] * np.sin(vv) * np.sin(uu)
    y = radii[1] * np.cos(vv) - pinch * np.exp(-((np.sin(vv) * np.cos(uu)) ** 2) * 6) * (vv < 0.5)
    z = radii[2] * np.sin(vv) * np.cos(uu)
    tilt = np.deg2rad(tilt_deg)
    y2 = y * np.cos(tilt) - z * np.sin(tilt)
    z2 = y * np.sin(tilt) + z * np.cos(tilt)
    grid = np.stack([x, y2, z2], -1) + np.asarray(centre, float)
    b.surface(grid, part, wrap_u=True)
    return grid[-1]


def _brim(b: _Builder, ring: np.ndarray, out: np.ndarray, part: int, droop: np.ndarray) -> None:
    """Brim from ``ring`` outward by ``out`` (cm per ring point), with per-point vertical droop."""
    centre = ring.mean(0)
    d = ring - centre
    d[:, 1] = 0
    d /= np.linalg.norm(d, axis=1, keepdims=True) + 1e-9
    rows = 5
    grid = np.stack([ring + d * out[:, None] * (k / (rows - 1)) + np.array([0, 1, 0]) * droop[:, None] * (k / (rows - 1)) ** 2
                     for k in range(rows)])
    b.surface(grid, part, wrap_u=True)


def _cap() -> AccessoryMesh:
    b = _Builder()
    ring = _dome(b, (0.0, 7.0, -2.6), (9.2, 7.4, 10.7), 0.0, 1.62, HAT, tilt_deg=-10)
    u = np.linspace(0, 2 * np.pi, len(ring), endpoint=False)
    front = np.clip(np.cos(u), 0, None) ** 1.6 * (np.abs(np.sin(u)) < 0.75)  # visor only at the front
    _brim(b, ring, 7.5 * front, BRIM, -1.2 * front)
    return b.mesh("hat", {"frame_color": "#34507a", "metalness": 0.0, "roughness": 0.9})


def _fedora() -> AccessoryMesh:
    b = _Builder()
    ring = _dome(b, (0.0, 9.0, -2.7), (8.9, 9.5, 10.6), 0.0, 1.55, HAT, tilt_deg=-6, pinch=1.4)  # pinched crown
    u = np.linspace(0, 2 * np.pi, len(ring), endpoint=False)
    _brim(b, ring, np.full(len(ring), 6.2), BRIM, -0.9 + 1.6 * (np.cos(u) < -0.3))  # front dips, back turns up
    return b.mesh("hat", {"frame_color": "#7a6448", "metalness": 0.0, "roughness": 0.85})


def _beanie() -> AccessoryMesh:
    b = _Builder()
    ring = _dome(b, (0.0, 6.2, -2.7), (9.5, 9.6, 10.9), 0.0, 1.55, HAT, tilt_deg=-12)
    cuff = np.stack([ring * np.array([1.03, 1, 1.03]) + np.array([0, h, 0]) for h in (0.0, 2.6)])
    b.surface(cuff, HAT, wrap_u=True)
    return b.mesh("hat", {"frame_color": "#9a3f3f", "metalness": 0.0, "roughness": 1.0})


@lru_cache(maxsize=None)
def builtin(name: str) -> AccessoryMesh:
    metal = {"frame_color": "#b9b2a2", "metalness": 0.9, "roughness": 0.25, "lens_tint": "#2a2f36", "lens_opacity": 0.1}
    acetate = {"frame_color": "#151515", "metalness": 0.05, "roughness": 0.35, "lens_tint": "#2a2f36", "lens_opacity": 0.1}
    shades = {"frame_color": "#111111", "metalness": 0.05, "roughness": 0.3, "lens_tint": "#141619", "lens_opacity": 0.85}
    aviator = {"frame_color": "#c7a85e", "metalness": 0.95, "roughness": 0.2, "lens_tint": "#3a3428", "lens_opacity": 0.75}
    makers = {
        "glasses_classic": lambda: _glasses("classic", "glasses", 0.32, 0.38, acetate),
        "glasses_round": lambda: _glasses("round", "glasses", 0.14, 0.16, metal),
        "sunglasses_wayfarer": lambda: _glasses("wayfarer", "sunglasses", 0.5, 0.55, shades),
        "sunglasses_aviator": lambda: _glasses("aviator", "sunglasses", 0.12, 0.14, aviator),
        "hat_cap": _cap,
        "hat_fedora": _fedora,
        "hat_beanie": _beanie,
    }
    if name not in makers:
        raise KeyError(name)
    return makers[name]()


BUILTINS = {
    "glasses_classic": ("Classic glasses", "glasses"),
    "glasses_round": ("Round wire glasses", "glasses"),
    "sunglasses_wayfarer": ("Wayfarer sunglasses", "sunglasses"),
    "sunglasses_aviator": ("Aviator sunglasses", "sunglasses"),
    "hat_cap": ("Baseball cap", "hat"),
    "hat_fedora": ("Fedora", "hat"),
    "hat_beanie": ("Beanie", "hat"),
}

MAX_IMPORT_FACES = 150_000


def from_model(data: bytes, file_type: str, category: str) -> AccessoryMesh:
    """An imported model (+Y up, +Z toward the viewer), scaled and placed for ``category``."""
    import io

    import trimesh

    loaded = trimesh.load(io.BytesIO(data), file_type=file_type, force="mesh", process=True)
    if not isinstance(loaded, trimesh.Trimesh) or len(loaded.faces) == 0:
        raise ValueError("no triangles found in the model")
    if len(loaded.faces) > MAX_IMPORT_FACES:
        raise ValueError(f"model has {len(loaded.faces)} triangles; the limit is {MAX_IMPORT_FACES}")
    v = np.asarray(loaded.vertices, float)
    lo, hi = v.min(0), v.max(0)
    size = hi - lo
    if not np.all(np.isfinite(size)) or size.max() <= 0:
        raise ValueError("model has no extent")
    if category in ("glasses", "sunglasses"):
        s = 14.4 / size[0]  # frame width across the face
        v = (v - np.array([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, hi[2]])) * s + np.array([0.0, 2.8, BRIDGE[2] + 0.8])
        parts = np.full(len(loaded.faces), FRAME, np.int8)
        defaults = {"frame_color": "#151515", "metalness": 0.1, "roughness": 0.4, "lens_tint": "#2a2f36", "lens_opacity": 0.1}
    else:
        s = 21.0 / size[0]  # hat width
        v = (v - np.array([(lo[0] + hi[0]) / 2, lo[1], (lo[2] + hi[2]) / 2])) * s + np.array([0.0, 6.5, -2.6])
        parts = np.full(len(loaded.faces), HAT, np.int8)
        defaults = {"frame_color": "#2b2b2b", "metalness": 0.0, "roughness": 0.85}
    return AccessoryMesh(v, np.asarray(loaded.faces, int), parts, category, defaults)
