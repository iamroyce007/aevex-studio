"""Head pose from landmarks via solvePnP against the canonical face mesh, with an approximate camera."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from aevex.core.config import get_settings
from aevex.ml.face.mesh import RIGID, canonical_mesh

# canonical (x right, y up, z toward camera) → OpenCV camera convention (x right, y down, z forward)
FLIP = np.array([1.0, -1.0, -1.0], np.float64)


@dataclass
class Camera:
    width: int
    height: int
    fy: float

    @property
    def K(self) -> np.ndarray:  # noqa: N802
        return np.array([[self.fy, 0, self.width / 2], [0, self.fy, self.height / 2], [0, 0, 1]], np.float64)

    @staticmethod
    def approximate(width: int, height: int, vfov_deg: float | None = None) -> "Camera":
        """Pinhole approximation (no calibration available for arbitrary footage)."""
        vfov = np.deg2rad(vfov_deg or get_settings().camera_vertical_fov_deg)
        return Camera(width, height, (height / 2) / np.tan(vfov / 2))


@dataclass
class HeadPose:
    rvec: np.ndarray  # (3,) Rodrigues, canonical(OpenCV-flipped) → camera
    tvec: np.ndarray  # (3,) cm
    error: float  # median reprojection error as a fraction of inter-ocular distance

    @property
    def R(self) -> np.ndarray:  # noqa: N802
        return cv2.Rodrigues(self.rvec)[0]

    def euler_deg(self) -> tuple[float, float, float]:
        """(yaw, pitch, roll) in degrees; yaw > 0 when the subject turns toward image right."""
        r = self.R
        yaw = np.degrees(np.arctan2(-r[2, 0], np.hypot(r[0, 0], r[1, 0])))
        pitch = np.degrees(np.arctan2(r[2, 1], r[2, 2]))
        roll = np.degrees(np.arctan2(r[1, 0], r[0, 0]))
        return float(yaw), float(pitch), float(roll)


def object_points(indices: list[int] | None = None) -> np.ndarray:
    v = canonical_mesh().vertices.astype(np.float64) * FLIP
    return v if indices is None else v[indices]


def estimate_pose(lm_px: np.ndarray, cam: Camera, prior: HeadPose | None = None) -> HeadPose:
    obj = object_points(RIGID)
    img = lm_px[RIGID, :2].astype(np.float64)
    if prior is not None:
        ok, rvec, tvec = cv2.solvePnP(obj, img, cam.K, None, prior.rvec.copy(), prior.tvec.copy(), True, cv2.SOLVEPNP_ITERATIVE)
    else:
        ok, rvec, tvec = cv2.solvePnP(obj, img, cam.K, None, flags=cv2.SOLVEPNP_SQPNP)
        if ok:
            ok, rvec, tvec = cv2.solvePnP(obj, img, cam.K, None, rvec, tvec, True, cv2.SOLVEPNP_ITERATIVE)
    if not ok:
        raise ValueError("pose estimation failed")
    proj, _ = cv2.projectPoints(obj, rvec, tvec, cam.K, None)
    iod = np.linalg.norm(lm_px[33, :2] - lm_px[263, :2]) + 1e-6
    err = float(np.median(np.linalg.norm(proj.reshape(-1, 2) - img, axis=1)) / iod)
    return HeadPose(rvec.reshape(3), tvec.reshape(3), err)


def project(points_canonical: np.ndarray, pose: HeadPose, cam: Camera) -> np.ndarray:
    """Project canonical-space points (cm) into image pixels; returns (N, 2) and camera-space depth (N,)."""
    obj = points_canonical.astype(np.float64) * FLIP
    cam_pts = obj @ pose.R.T + pose.tvec
    uv = cam_pts[:, :2] / cam_pts[:, 2:3] * cam.fy + np.array([cam.width / 2, cam.height / 2])
    return uv, cam_pts[:, 2]
