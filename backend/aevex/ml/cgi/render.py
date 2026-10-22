"""CPU renderer for accessories on a tracked face (OpenCV rasterisation, 2× supersampled).

Per face and frame:
  pose      the head pose (solvePnP on the canonical mesh) projects the accessory in perspective; a 2D
            similarity fitted from the projected canonical eyes/bridge/forehead to the tracked ones locks
            it onto this person's real face (no drift from the average-face model), lightly smoothed
  occlusion a vertex is hidden when it is behind the face surface (face-mesh depth buffer) or when the
            ray from the camera passes through the head (ellipsoid inside the temple line), so the far
            temple disappears as the head turns and the back of a brim goes behind the head; temples
            also go under segmented hair
  shading   Blinn–Phong in linear light with the light side estimated from the face's own shading and
            the exposure matched to the skin; metals take their specular tint from the base colour
  lenses    tint with opacity, Fresnel-weighted reflection of the (mirrored, blurred) scene and a
            specular highlight
  shadow    the frame/brim silhouette, offset away from the light and blurred, darkens the skin under it
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from aevex.ml.cgi.meshes import BRIDGE, BRIM, EYE_L, EYE_R, FRAME, HAT, LENS, TEMPLE, AccessoryMesh
from aevex.ml.face.mesh import canonical_mesh
from aevex.ml.face.pose import FLIP, Camera, HeadPose, project
from aevex.ml.imaging import ops

HEAD_C = np.array([0.0, 3.0, -3.4])  # occluding head ellipsoid (canonical cm): narrower than the temples
HEAD_R = np.array([7.05, 11.0, 9.4])
SS = 2  # supersampling factor
ANCHORS = (EYE_R, EYE_L, BRIDGE, canonical_mesh().vertices[10])  # eyes, nose bridge, forehead
ANCHOR_LM = ([33, 133], [263, 362], [168], [10])


@dataclass
class Material:
    frame_color: str = "#151515"
    metalness: float = 0.3
    roughness: float = 0.35
    lens_tint: str = "#2a2f36"
    lens_opacity: float = 0.15


def _srgb_to_lin(c: np.ndarray) -> np.ndarray:
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def _lin_to_srgb(c: np.ndarray) -> np.ndarray:
    c = np.clip(c, 0, 1)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * c ** (1 / 2.4) - 0.055)


def _hex_bgr_lin(color: str) -> np.ndarray:
    c = (color or "#000000").lstrip("#")
    rgb = np.array([int(c[i:i + 2], 16) / 255.0 for i in (0, 2, 4)])
    return _srgb_to_lin(rgb[::-1])


def lock_transform(pose: HeadPose, cam: Camera, lm_px: np.ndarray, category: str = "glasses") -> np.ndarray:
    """2×3 similarity taking projected canonical anchors onto the tracked ones (pose lock). Glasses lock to the
    eyes; hats also to the forehead they sit on."""
    src, _ = project(np.array(ANCHORS), pose, cam)
    dst = np.array([lm_px[idx, :2].mean(0) for idx in ANCHOR_LM])
    w = np.array([1.0, 1.0, 0.7, 1.0]) if category == "hat" else np.array([1.0, 1.0, 0.25, 0.05])
    ms, md = (src * w[:, None]).sum(0) / w.sum(), (dst * w[:, None]).sum(0) / w.sum()
    a, b = src - ms, dst - md
    num = (w * (a[:, 0] * b[:, 0] + a[:, 1] * b[:, 1])).sum()
    crs = (w * (a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0])).sum()
    den = (w * (a ** 2).sum(1)).sum() + 1e-9
    c, s = num / den, crs / den
    m = np.array([[c, -s, 0.0], [s, c, 0.0]])
    m[:, 2] = md - m[:, :2] @ ms
    return m


def camera_in_canonical(pose: HeadPose) -> np.ndarray:
    return (-pose.R.T @ pose.tvec) * FLIP


def head_occludes(points: np.ndarray, cam_origin: np.ndarray, shrink: float = 1.0) -> np.ndarray:
    """True where the camera ray to a point enters the head ellipsoid before reaching the point."""
    r = HEAD_R * shrink
    d = (points - cam_origin) / r
    o = (cam_origin - HEAD_C) / r
    a = (d * d).sum(1)
    b = 2 * (o * d).sum(1)
    c = (o * o).sum() - 1
    disc = b * b - 4 * a * c
    s1 = (-b - np.sqrt(np.maximum(disc, 0))) / (2 * a + 1e-12)
    return (disc > 0) & (s1 > 0) & (s1 < 0.995)


def face_depth(lm_px: np.ndarray, pose: HeadPose, cam: Camera, shape: tuple[int, int], origin: tuple[int, int]) -> np.ndarray:
    """Camera-space depth (cm) of the face surface per ROI pixel (inf off the face); tracked positions,
    canonical depths."""
    _, z = project(canonical_mesh().vertices, pose, cam)
    tris = canonical_mesh().triangles
    pts = np.round((lm_px[:468, :2] - origin) * 4).astype(np.int32)
    buf = np.full(shape, np.inf, np.float32)
    zt = z[tris].mean(1)
    for t in np.argsort(-zt):  # far to near: nearer surfaces overwrite
        cv2.fillConvexPoly(buf, pts[tris[t]], float(zt[t]), cv2.LINE_8, shift=2)
    return buf


def render(work: np.ndarray, roi_origin: tuple[int, int], mesh: AccessoryMesh, verts: np.ndarray, pose: HeadPose, cam: Camera,
           lm_px: np.ndarray, iod: float, mat: Material, *, lock: np.ndarray, skin: np.ndarray | None, hair: np.ndarray | None,
           exposure: float = 1.0, light_x: float = 0.0, occlusion: bool = True, shadows: bool = True,
           reflections: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Draw ``mesh`` (posed ``verts``) onto ``work`` (ROI, float BGR). Returns (image, coverage alpha)."""
    h, w = work.shape[:2]
    ox, oy = roi_origin
    uv, z = project(verts, pose, cam)
    uv = uv @ lock[:, :2].T + lock[:, 2] - np.array([ox, oy])
    tris = mesh.faces
    # visibility per vertex: in front of the camera, of the face surface and not behind the head
    vis = z > 1.0
    if occlusion:
        # a hat shell sits on the head, so only clearly-behind parts (the back of a brim) are hidden by it
        vis &= ~head_occludes(verts, camera_in_canonical(pose), 0.8 if mesh.category == "hat" else 1.0)
        fd = face_depth(lm_px, pose, cam, (h, w), (ox, oy))
        ui = np.clip(np.round(uv[:, 0]).astype(int), 0, w - 1)
        vi = np.clip(np.round(uv[:, 1]).astype(int), 0, h - 1)
        inside = (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h)
        vis &= ~(inside & (z > fd[vi, ui] + 0.35))
    tri_vis = vis[tris].all(1)
    # shading in camera space
    cam_v = (verts * FLIP) @ pose.R.T + pose.tvec
    e1, e2 = cam_v[tris[:, 1]] - cam_v[tris[:, 0]], cam_v[tris[:, 2]] - cam_v[tris[:, 0]]
    n = np.cross(e1, e2)
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    centre = cam_v[tris].mean(1)
    view = -centre / (np.linalg.norm(centre, axis=1, keepdims=True) + 1e-12)
    n *= np.sign((n * view).sum(1, keepdims=True) + 1e-12)  # thin shells: shade the side facing us
    light = np.array([light_x, -0.55, -0.85])
    light /= np.linalg.norm(light)
    half = light + view
    half /= np.linalg.norm(half, axis=1, keepdims=True) + 1e-12
    ndl = np.clip(n @ light, 0, 1)
    ndh = np.clip((n * half).sum(1), 0, 1)
    ndv = np.clip((n * view).sum(1), 0, 1)
    base = _hex_bgr_lin(mat.frame_color)
    rough = float(np.clip(mat.roughness, 0.02, 1.0))
    metal = float(np.clip(mat.metalness, 0, 1))
    shin = 2.0 + (1 - rough) ** 2 * 220
    spec_col = 0.04 * (1 - metal) + base * metal
    col = (base[None] * (0.32 + 0.6 * (1 - metal) * ndl[:, None]) + base[None] * metal * 0.35
           + spec_col[None] * (ndh[:, None] ** shin) * (1.6 - rough) * 1.5) * exposure
    col = _lin_to_srgb(col)
    lens_spec = (ndh ** 140) * 0.9
    fresnel = 0.04 + 0.96 * (1 - ndv) ** 5
    # rasterise at SS×, far to near
    H, W = h * SS, w * SS
    frame_l = np.zeros((H, W, 4), np.float32)  # B, G, R, alpha
    lens_l = np.zeros((H, W, 3), np.float32)  # alpha, specular, reflection weight
    temple_l = np.zeros((H, W), np.float32) if hair is not None else None
    pts = np.round(uv * SS * 16).astype(np.int32)  # 4-bit sub-pixel precision
    order = np.argsort(-z[tris].mean(1))
    lens_alpha = float(np.clip(mat.lens_opacity, 0, 1))
    for t in order:
        if not tri_vis[t]:
            continue
        p = pts[tris[t]]
        part = mesh.parts[t]
        if part == LENS:
            cv2.fillConvexPoly(lens_l, p, (max(lens_alpha, 0.02), float(lens_spec[t]), float(0.08 + 0.5 * fresnel[t])), cv2.LINE_8, shift=4)
        else:
            c = col[t]
            cv2.fillConvexPoly(frame_l, p, (float(c[0]), float(c[1]), float(c[2]), 1.0), cv2.LINE_8, shift=4)
            if temple_l is not None:
                cv2.fillConvexPoly(temple_l, p, 1.0 if part == TEMPLE else 0.0, cv2.LINE_8, shift=4)
    frame_l = cv2.resize(frame_l, (w, h), interpolation=cv2.INTER_AREA)
    lens_l = cv2.resize(lens_l, (w, h), interpolation=cv2.INTER_AREA)
    fa = frame_l[..., 3]
    if temple_l is not None:  # temples run under the hair at the sides of the head
        fa = fa * (1 - np.clip(hair, 0, 1) * cv2.resize(temple_l, (w, h), interpolation=cv2.INTER_AREA))
    la = lens_l[..., 0]
    frame_rgb = np.divide(frame_l[..., :3], frame_l[..., 3:4], out=np.zeros_like(frame_l[..., :3]), where=frame_l[..., 3:4] > 1e-4)
    out = work.copy()
    if shadows and skin is not None:
        hat_like = mesh.category == "hat"
        k = (0.12 if hat_like else 0.045) * iod
        sil = np.clip(fa + 0.5 * la, 0, 1)
        m = np.float32([[1, 0, -light_x * k], [0, 1, k]])
        sh = ops.gauss(cv2.warpAffine(sil, m, (w, h), borderMode=cv2.BORDER_CONSTANT), (0.06 if hat_like else 0.02) * iod)
        out *= (1 - (0.55 if hat_like else 0.35) * sh * np.clip(skin, 0, 1) * (1 - fa))[..., None]
    if la.max() > 0:
        tint = _lin_to_srgb(_hex_bgr_lin(mat.lens_tint) * exposure)
        lensed = out * (1 - la[..., None]) + tint[None, None] * la[..., None]
        if reflections:
            env = ops.gauss(cv2.flip(out, 1), 0.04 * iod)
            lensed = lensed + (env * lens_l[..., 2:3] + lens_l[..., 1:2]) * np.minimum(la * 8, 1)[..., None] * 0.6
        cover = np.minimum(la * 50, 1)[..., None]  # where a lens is drawn at all
        out = out * (1 - cover) + np.clip(lensed, 0, 1) * cover
    out = out * (1 - fa[..., None]) + frame_rgb * fa[..., None]
    return out.astype(np.float32), np.clip(fa + la, 0, 1)
