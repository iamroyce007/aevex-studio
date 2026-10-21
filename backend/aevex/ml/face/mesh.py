"""MediaPipe canonical face mesh (Apache-2.0, vendored in aevex/assets) and landmark topology.

Canonical space: centimetres, +X toward image right for a frontal face (subject's left), +Y up,
+Z toward the camera. Landmark index i (< 468) corresponds to canonical vertex i.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

ASSET = Path(__file__).resolve().parents[2] / "assets" / "canonical_face_model.obj"

# Contours (MediaPipe topology). "R" = subject's right (image left for a frontal face).
FACE_OVAL = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152, 148,
             176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109]
R_EYE = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246]
L_EYE = [263, 249, 390, 373, 374, 380, 381, 382, 362, 398, 384, 385, 386, 387, 388, 466]
R_EYE_UPPER = [33, 246, 161, 160, 159, 158, 157, 173, 133]
R_EYE_LOWER = [33, 7, 163, 144, 145, 153, 154, 155, 133]
L_EYE_UPPER = [263, 466, 388, 387, 386, 385, 384, 398, 362]
L_EYE_LOWER = [263, 249, 390, 373, 374, 380, 381, 382, 362]
R_IRIS_CENTER, R_IRIS = 468, [469, 470, 471, 472]
L_IRIS_CENTER, L_IRIS = 473, [474, 475, 476, 477]
R_BROW_UPPER = [70, 63, 105, 66, 107]
R_BROW_LOWER = [46, 53, 52, 65, 55]
L_BROW_UPPER = [300, 293, 334, 296, 336]
L_BROW_LOWER = [276, 283, 282, 295, 285]
LIPS_OUTER = [61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291, 375, 321, 405, 314, 17, 84, 181, 91, 146]
LIPS_INNER = [78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308, 324, 318, 402, 317, 14, 87, 178, 88, 95]
NOSE_TIP, NOSE_BRIDGE, MID_BROW, CHIN, FOREHEAD_TOP = 1, 6, 168, 152, 10
NOSTRILS = [[98, 97, 2, 326, 327, 294, 278, 344, 440, 275, 4, 45, 220, 115, 48, 64], ]
R_ALAR, L_ALAR = 129, 358
R_MOUTH, L_MOUTH = 61, 291
R_CHEEK, L_CHEEK = 205, 425
R_FACE_SIDE, L_FACE_SIDE = 234, 454
R_TEMPLE, L_TEMPLE = 127, 356
JAW = [234, 93, 132, 58, 172, 136, 150, 149, 176, 148, 152, 377, 400, 378, 379, 365, 397, 288, 361, 323, 454]
R_JOWL, L_JOWL = [172, 136, 150], [397, 365, 379]

# Landmarks that barely move with expression: used for pose estimation and identity-neutral alignment.
RIGID = [1, 4, 5, 6, 168, 197, 195, 33, 133, 263, 362, 127, 356, 234, 454, 10, 151, 9, 8, 107, 336, 70, 300,
         98, 327, 129, 358, 50, 280, 116, 345, 123, 352]
# 5-point layout for ArcFace/SFace alignment (image-left eye first).
FIVE_POINT = [(33, 133), (263, 362), (1,), (61,), (291,)]
ARCFACE_TEMPLATE = np.array(
    [[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366], [41.5493, 92.3655], [70.7299, 92.2041]], np.float32
)


@dataclass(frozen=True)
class CanonicalMesh:
    vertices: np.ndarray  # (468, 3) cm
    uv: np.ndarray  # (468, 2) in [0,1]
    triangles: np.ndarray  # (898, 3) int


@lru_cache
def canonical_mesh() -> CanonicalMesh:
    verts, uvs, faces = [], [], []
    vt_of: dict[int, int] = {}
    for line in ASSET.read_text().splitlines():
        parts = line.split()
        if not parts:
            continue
        if parts[0] == "v":
            verts.append([float(x) for x in parts[1:4]])
        elif parts[0] == "vt":
            uvs.append([float(x) for x in parts[1:3]])
        elif parts[0] == "f":
            corners = [[int(x) - 1 for x in p.split("/")[:2]] for p in parts[1:4]]
            faces.append([c[0] for c in corners])
            for vi, ti in corners:  # texcoord indices differ from vertex indices in this OBJ
                vt_of[vi] = ti
    v = np.asarray(verts, np.float32)
    uv_t = np.asarray(uvs, np.float32)
    uv = uv_t[[vt_of[i] for i in range(len(verts))]]  # per-vertex UV (the model has no UV seams)
    uv[:, 1] = 1.0 - uv[:, 1]  # OBJ v-up → image row-down
    return CanonicalMesh(v, uv, np.asarray(faces, np.int32))


def five_points(lm_px: np.ndarray) -> np.ndarray:
    return np.array([lm_px[list(ids), :2].mean(axis=0) for ids in FIVE_POINT], np.float32)


def interocular(lm_px: np.ndarray) -> float:
    r = lm_px[[33, 133], :2].mean(axis=0)
    l = lm_px[[263, 362], :2].mean(axis=0)
    return float(np.linalg.norm(r - l))
