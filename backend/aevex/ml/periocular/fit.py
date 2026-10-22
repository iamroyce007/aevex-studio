"""Shared periocular shape fitted across many references of one person.

Each reference is a 2-D landmark set seen through its own camera (scaled orthographic, fitted on rigid anchors),
head pose, gaze, expression and image quality. One identity shape is shared by all of them:

  x_rv = s_r · P R_r (C_v + δ_v) + t_r        r = reference, v = vertex, C = canonical mesh, P = first two rows

Given the cameras this is linear in δ and each observation touches one vertex, so the normal equations are 3×3
per vertex and the posterior covariance comes out exactly. A Gaussian prior (δ ~ N(0, PRIOR_CM²)) keeps what the
references cannot see at the generic shape and reports it as unknown: a frontal photograph constrains width and
height, never depth; depth (prominence, how deep-set the eyes are) needs turned views.

What keeps expressions out of the identity shape: lid and brow vertices are weighted per reference by how neutral
that eye is (blink, squint, wide, up/down gaze, cheek raise), so squinting photographs never average into a
half-closed eye. What keeps bad photographs out: per-reference robust (Cauchy) reweighting on the residual, image
quality weights, and per-vertex visibility (MediaPipe invents the hidden side of a profile; it gets no weight).

Nothing here is a clinical measurement: depths are relative to the person's own eye width and to the generic mesh,
from uncalibrated photographs. Values come with a standard deviation and a confidence, and properties the
references do not constrain are reported as not estimated.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from typing import Callable

import numpy as np

from aevex.ml.face.landmarker import blendshape_index
from aevex.ml.face.mesh import RIGID, canonical_mesh

# Subject's right eye (image left in a frontal view) and left eye; MediaPipe topology, mirror-checked in tests.
GROUPS = {
    "R": {"upper": [33, 246, 161, 160, 159, 158, 157, 173, 133], "lower": [33, 7, 163, 144, 145, 153, 154, 155, 133],
          "upper1": [247, 30, 29, 27, 28, 56, 190], "lower1": [130, 25, 110, 24, 23, 22, 26, 112, 243],
          "upper2": [113, 225, 224, 223, 222, 221, 189], "lower2": [226, 31, 228, 229, 230, 231, 232, 233, 244],
          "lower3": [143, 111, 117, 118, 119, 120, 121, 128, 245], "brow_u": [70, 63, 105, 66, 107],
          "brow_l": [46, 53, 52, 65, 55]},
    "L": {"upper": [263, 466, 388, 387, 386, 385, 384, 398, 362], "lower": [263, 249, 390, 373, 374, 380, 381, 382, 362],
          "upper1": [467, 260, 259, 257, 258, 286, 414], "lower1": [359, 255, 339, 254, 253, 252, 256, 341, 463],
          "upper2": [342, 445, 444, 443, 442, 441, 413], "lower2": [446, 261, 448, 449, 450, 451, 452, 453, 464],
          "lower3": [372, 340, 346, 347, 348, 349, 350, 357, 465], "brow_u": [300, 293, 334, 296, 336],
          "brow_l": [276, 283, 282, 295, 285]},
}
OUTER, INNER = {"R": 33, "L": 263}, {"R": 133, "L": 362}
IRIS = {"R": (468, [469, 470, 471, 472]), "L": (473, [474, 475, 476, 477])}
LIDS = ("upper", "lower", "upper1", "lower1")  # move with blinks, squints, gaze and smiles
BROWS = ("brow_u", "brow_l")
EYE_CORNERS = set(OUTER.values()) | set(INNER.values())
ANCHORS = [v for v in RIGID if v not in EYE_CORNERS]
PERIOCULAR = sorted({v for side in GROUPS.values() for ids in side.values() for v in ids})
VERTS = sorted(set(ANCHORS) | set(PERIOCULAR))
IDX = {v: i for i, v in enumerate(VERTS)}

PRIOR_CM = 0.25  # how far a person's periocular shape typically departs from the generic mesh, per axis
NOISE_CM = 0.04  # floor on the per-axis landmark noise (canonical cm); the actual level is estimated
MIN_CONFIDENCE = 0.35  # below this a property is reported as not estimated
SPREAD_DEG = 25.0  # view-direction spread needed for full confidence in depth
GROUP_VIEWS = 4.0  # independent views one reference video (or photo session) is worth at most
SYSTEMATIC_CM = 0.05  # landmark bias that averaging never removes; caps every confidence below 1
IRIS_SYSTEMATIC = 1.5  # the same for the iris ring, in % of eye width


@dataclass
class EyeObservation:
    """One reference face: 2-D landmarks in its own pixels, its blendshapes, and an image-quality weight."""

    id: str
    landmarks: np.ndarray  # (468 or 478, ≥2)
    blendshapes: np.ndarray | None = None
    weight: float = 1.0
    meta: dict = field(default_factory=dict)


@dataclass
class Camera:
    s: float
    R: np.ndarray  # (3, 3): rows 0–1 project, row 2 points away from the camera
    t: np.ndarray  # (2,)

    @property
    def toward(self) -> np.ndarray:
        """Unit direction from the face toward the camera, in canonical coordinates."""
        return -self.R[2]

    def view(self) -> tuple[float, float]:
        """(yaw, pitch) in degrees: yaw > 0 shows the subject's left side, pitch > 0 views from above."""
        c = self.toward
        return float(np.degrees(np.arctan2(c[0], c[2]))), float(np.degrees(np.arctan2(c[1], np.hypot(c[0], c[2]))))


@lru_cache
def vertex_normals() -> np.ndarray:
    m = canonical_mesh()
    v, f = m.vertices.astype(np.float64), m.triangles
    fn = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    n = np.zeros_like(v)
    for k in range(3):
        np.add.at(n, f[:, k], fn)
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-9
    if n[[1, 4, 6, 168], 2].mean() < 0:  # outward = toward a frontal camera (+Z)
        n = -n
    return n


def fit_camera(x: np.ndarray, X: np.ndarray, w: np.ndarray | None = None) -> Camera:
    """Scaled-orthographic camera from 2-D points ``x`` (n, 2) and 3-D points ``X`` (n, 3): an affine fit,
    then the nearest scaled rotation."""
    w = np.ones(len(x)) if w is None else w
    Xh = np.column_stack([X, np.ones(len(X))]) * np.sqrt(w)[:, None]
    A, *_ = np.linalg.lstsq(Xh, x * np.sqrt(w)[:, None], rcond=None)  # (4, 2)
    M = A[:3].T  # (2, 3)
    U, S, Vt = np.linalg.svd(M, full_matrices=False)
    P = U @ Vt
    s = float(S.mean())
    mx, mX = (x * w[:, None]).sum(0) / w.sum(), (X * w[:, None]).sum(0) / w.sum()
    t = mx - s * P @ mX
    return Camera(s, np.vstack([P, np.cross(P[0], P[1])]), t)


def _b(blend: np.ndarray | None, name: str) -> float:
    if blend is None or len(blend) == 0:
        return 0.0
    try:
        return float(blend[blendshape_index(name)])
    except (ValueError, IndexError):
        return 0.0


def eye_state(blend: np.ndarray | None) -> dict[str, float]:
    """How far each eye and brow is from neutral, 0 (neutral) … 1. Both sides are combined: blendshape sides are
    not reliable enough to trust one eye's squint while the other squints too."""
    g = lambda *names: max(_b(blend, n) for n in names)  # noqa: E731
    lids = max(g("eyeBlinkLeft", "eyeBlinkRight"), g("eyeSquintLeft", "eyeSquintRight"), g("eyeWideLeft", "eyeWideRight"),
               g("eyeLookUpLeft", "eyeLookUpRight"), g("eyeLookDownLeft", "eyeLookDownRight"))
    lower = max(lids, g("cheekSquintLeft", "cheekSquintRight"), 0.7 * g("mouthSmileLeft", "mouthSmileRight"))
    brows = max(g("browInnerUp"), g("browDownLeft", "browDownRight"), g("browOuterUpLeft", "browOuterUpRight"))
    return {"lids": lids, "lower": lower, "brows": brows,
            "blink": g("eyeBlinkLeft", "eyeBlinkRight"), "squint": g("eyeSquintLeft", "eyeSquintRight"),
            "smile": g("mouthSmileLeft", "mouthSmileRight"),
            "look_up": g("eyeLookUpLeft", "eyeLookUpRight"), "look_down": g("eyeLookDownLeft", "eyeLookDownRight")}


def _neutral(v: float) -> float:
    return float(np.clip(1.0 - (v - 0.15) / 0.3, 0.0, 1.0))  # full weight below 0.15, none above 0.45


@lru_cache
def _group_of() -> dict[int, str]:
    out: dict[int, str] = {}
    for side in GROUPS.values():
        for g, ids in side.items():
            for v in ids:
                kind = "lids" if g in LIDS else "brows" if g in BROWS else "rest"
                if g in ("lower", "lower1") and kind == "lids":
                    kind = "lower"
                if out.get(v) not in ("lids", "lower"):  # canthi belong to both lids
                    out[v] = kind
    for v in EYE_CORNERS:  # the corners barely move when the lids close, so spacing and width stay measurable
        out[v] = "rest"
    return out


def observation_weights(ob: EyeObservation, cam: Camera) -> np.ndarray:
    """Per-vertex weight of one reference: quality × visibility × expression neutrality."""
    st = eye_state(ob.blendshapes)
    groups = _group_of()
    vis = vertex_normals()[VERTS] @ cam.toward
    w = np.clip((vis - 0.1) / 0.3, 0.0, 1.0) * ob.weight
    expr = {"lids": _neutral(st["lids"]), "lower": _neutral(st["lower"]), "brows": _neutral(st["brows"]), "rest": 1.0}
    w *= np.array([expr[groups.get(v, "rest")] for v in VERTS])
    return w


@dataclass
class EyeFit:
    shape: np.ndarray  # (len(VERTS), 3) fitted canonical coordinates
    cov: np.ndarray  # (len(VERTS), 3, 3) posterior covariance
    info: dict[str, np.ndarray]  # per reference: (len(VERTS), 3, 3) information it contributed
    cameras: dict[str, Camera]
    ref_weight: dict[str, float]  # robust weight (1 = fully trusted)
    residual: dict[str, float]  # RMS landmark residual, canonical cm
    noise: float

    def point(self, v: int) -> np.ndarray:
        return self.shape[IDX[v]]


def fit(obs: list[EyeObservation], *, iters: int = 5, prior_cm: float = PRIOR_CM) -> EyeFit:
    if not obs:
        raise ValueError("no references")
    C = canonical_mesh().vertices[VERTS].astype(np.float64)
    shape = C.copy()
    pts = {o.id: np.asarray(o.landmarks, np.float64)[VERTS, :2] for o in obs}
    # Image-quality weights rank references against each other; the absolute noise level is estimated from the
    # residuals below, so scaling every weight down as well would count low resolution twice.
    top = max(o.weight for o in obs) or 1.0
    # Frames of one video share its landmark biases (same light, lens, moment): together they count as at most
    # GROUP_VIEWS independent views, so a long clip cannot buy certainty that one photograph session cannot give.
    size: dict[str, int] = {}
    for o in obs:
        size[o.meta.get("group", o.id)] = size.get(o.meta.get("group", o.id), 0) + 1
    obs = [EyeObservation(o.id, o.landmarks, o.blendshapes,
                          o.weight / top * min(1.0, GROUP_VIEWS / size[o.meta.get("group", o.id)]), o.meta) for o in obs]
    anchor_rows = [IDX[v] for v in ANCHORS]
    robust = {o.id: 1.0 for o in obs}
    noise = NOISE_CM
    lam = 1.0 / prior_cm**2
    for _ in range(iters):
        cams, H_parts, b = {}, {}, np.zeros((len(VERTS), 3))
        for o in obs:
            x = pts[o.id]
            cams[o.id] = cam = fit_camera(x[anchor_rows], shape[anchor_rows])
            w = observation_weights(o, cam) * robust[o.id] / noise**2
            P = cam.R[:2]
            y = (x - cam.t) / cam.s  # observation in canonical units
            r = y - (C @ P.T)  # what δ must explain
            PtP = P.T @ P
            H_parts[o.id] = w[:, None, None] * PtP[None]
            b += w[:, None] * (r @ P)
        H = sum(H_parts.values()) + lam * np.eye(3)[None]
        cov = np.linalg.inv(H)
        delta = np.einsum("vij,vj->vi", cov, b)
        # A rotation, scale or shift of the whole shape is absorbed by the cameras; pin it to the generic mesh on
        # the rigid anchors, or noise lets the shape drift round and squash what is measured in the frontal plane.
        s, Rg, tg = _similarity(C[anchor_rows] + delta[anchor_rows], C[anchor_rows])
        shape = s * (C + delta) @ Rg.T + tg
        cov = s * s * np.einsum("ij,vjk,lk->vil", Rg, cov, Rg)
        H_parts = {k: np.einsum("ij,vjk,lk->vil", Rg, h, Rg) / (s * s) for k, h in H_parts.items()}
        # robust reweighting on each reference's own residual (the camera is refitted on the new shape next round)
        res = {}
        for o in obs:
            cam = cams[o.id]
            w = observation_weights(o, cam)
            e = (pts[o.id] - cam.t) / cam.s - shape @ cam.R[:2].T
            res[o.id] = float(np.sqrt((w * (e**2).sum(1)).sum() / max(w.sum(), 1e-9)))
        med = float(np.median(list(res.values())))
        c = max(2.5 * med, NOISE_CM)
        robust = {k: 1.0 / (1.0 + (v / c) ** 2) for k, v in res.items()}
        noise = max(NOISE_CM, med / np.sqrt(2))  # residuals are 2-D; the noise model is per axis
    return EyeFit(shape, cov, {k: v * 1.0 for k, v in H_parts.items()}, cams, robust, res, noise)


def _similarity(src: np.ndarray, dst: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """s, R, t minimising |s·R·src + t − dst| (Umeyama)."""
    ms, md = src.mean(0), dst.mean(0)
    a, b = src - ms, dst - md
    U, S, Vt = np.linalg.svd(b.T @ a)
    D = np.diag([1.0, 1.0, np.sign(np.linalg.det(U @ Vt))])
    R = U @ D @ Vt
    s = float((S * np.diag(D)).sum() / (a**2).sum())
    return s, R, md - s * R @ ms


# --- properties --------------------------------------------------------------------------------------------------

def _mean(S: Callable[[int], np.ndarray], ids: list[int]) -> np.ndarray:
    return np.mean([S(v) for v in ids], axis=0)


# Widths are measured in the frontal plane: that is what a front view shows and constrains (a 3-D width would also
# depend on corner depth, which only turned views can tell).
def _width(S, side: str) -> float:
    return float(np.linalg.norm((S(OUTER[side]) - S(INNER[side]))[:2]))


def _biocular(S) -> float:
    return float(np.linalg.norm((S(OUTER["R"]) - S(OUTER["L"]))[:2]))


def _sided(side: str) -> dict[str, tuple[Callable, str, str]]:
    G = GROUPS[side]
    lid_c = lambda S: (_mean(S, G["upper"][3:6]) + _mean(S, G["lower"][3:6])) / 2  # noqa: E731
    pct = lambda f: (lambda S: 100.0 * f(S) / _biocular(S))  # noqa: E731
    return {
        "eye_width": (pct(lambda S: _width(S, side)), "%", "shape"),
        "inclination": (lambda S: float(np.degrees(np.arctan2(S(OUTER[side])[1] - S(INNER[side])[1],
                                                               abs(S(OUTER[side])[0] - S(INNER[side])[0])))), "°", "shape"),
        "eyelid_opening": (lambda S: 100.0 * float(_mean(S, G["upper"][3:6])[1] - _mean(S, G["lower"][3:6])[1]) / _width(S, side),
                           "%", "shape"),
        "brow_height": (pct(lambda S: float(_mean(S, G["brow_l"][1:4])[1] - _mean(S, G["upper"][3:6])[1])), "%", "shape"),
        # depth: Z toward the camera, relative to the person's own eye width
        "eye_prominence": (pct(lambda S: float(lid_c(S)[2] - S(G["lower3"][0])[2])), "%", "depth"),
        "eye_depth": (pct(lambda S: float(_mean(S, G["brow_l"][1:4])[2] - lid_c(S)[2])), "%", "depth"),
        "upper_lid_fullness": (pct(lambda S: float(_mean(S, G["upper1"][2:5])[2]
                                                   - (_mean(S, G["brow_l"][1:4])[2] + _mean(S, G["upper"][3:6])[2]) / 2)), "%", "depth"),
        "lower_lid_fullness": (pct(lambda S: float(_mean(S, G["lower1"][3:6])[2]
                                                   - (_mean(S, G["lower"][3:6])[2] + _mean(S, G["lower2"][3:6])[2]) / 2)), "%", "depth"),
        "tear_trough": (pct(lambda S: float(_mean(S, G["lower2"][6:8])[2]
                                            - (_mean(S, G["lower1"][6:8])[2] + _mean(S, G["lower3"][6:8])[2]) / 2)), "%", "depth"),
    }


def property_functions() -> dict[str, tuple[Callable, str, str]]:
    out = {"eye_spacing": (lambda S: 100.0 * float(np.linalg.norm((S(INNER["R"]) - S(INNER["L"]))[:2])) / _biocular(S), "%", "shape")}
    for side in ("R", "L"):
        for k, v in _sided(side).items():
            out[f"{k}.{side}"] = v
    return out


LABELS = {
    "eye_spacing": "Eye spacing (inner corners, % of outer-corner width)",
    "eye_width": "Eye width", "inclination": "Eye inclination (outer corner up)", "eyelid_opening": "Eyelid opening (neutral)",
    "brow_height": "Brow height above the lid", "eye_prominence": "Eye prominence (lid ahead of the lateral orbital rim)",
    "eye_depth": "Eye depth (brow ridge ahead of the lid)", "upper_lid_fullness": "Upper-eyelid fullness",
    "lower_lid_fullness": "Lower-eyelid fullness (bags)", "tear_trough": "Tear trough (negative = hollow)",
    "iris_size": "Iris diameter (% of eye width)",
}


def properties(f: EyeFit) -> dict[str, dict]:
    """Each property's value, standard deviation, prior spread, confidence and the references behind it."""
    S = f.point
    C = canonical_mesh().vertices.astype(np.float64)
    generic = C.__getitem__
    out = {}
    eps = 1e-3
    # Depth from views a few degrees apart is within reach of perspective and landmark bias, which the model does
    # not include: depth confidence needs view directions at least SPREAD_DEG apart for full credit.
    dirs = [c.toward for k, c in f.cameras.items() if f.ref_weight.get(k, 0) > 0.3]
    spread = max((np.degrees(np.arccos(np.clip(a @ b, -1, 1))) for a in dirs for b in dirs), default=0.0)
    depth_credit = float(np.clip(spread / SPREAD_DEG, 0, 1))
    for name, (fn, unit, kind) in property_functions().items():
        val = fn(S)
        g = np.zeros((len(VERTS), 3))
        base = f.shape.copy()
        for v in _touched(fn):
            i = IDX[v]
            for a in range(3):
                f.shape[i, a] += eps
                g[i, a] = (fn(S) - val) / eps
                f.shape[i, a] = base[i, a]
        var = float(np.einsum("vi,vij,vj->", g, f.cov, g)) + SYSTEMATIC_CM**2 * float((g**2).sum())
        prior = float(PRIOR_CM**2 * (g**2).sum())
        conf = float(np.clip(1.0 - np.sqrt(var / max(prior, 1e-12)), 0.0, 1.0)) * (depth_credit if kind == "depth" else 1.0)
        u = np.einsum("vij,vj->vi", f.cov, g)
        share = {k: float(np.einsum("vi,vij,vj->", u, Hk, u)) for k, Hk in f.info.items()}
        tot = sum(share.values()) or 1.0
        out[name] = {"value": round(val, 2), "std": round(float(np.sqrt(var)), 2), "generic": round(fn(generic), 2),
                     "unit": unit, "kind": kind, "confidence": round(conf, 3), "estimated": conf >= MIN_CONFIDENCE,
                     "evidence": sorted(({"id": k, "share": round(s / tot, 3)} for k, s in share.items() if s / tot >= 0.01),
                                        key=lambda e: -e["share"])}
    # natural asymmetry is reported (left minus right), never removed by default
    for name in [k[:-2] for k in out if k.endswith(".L")]:
        a, b = out[f"{name}.L"], out[f"{name}.R"]
        std = float(np.hypot(a["std"], b["std"]))
        conf = min(a["confidence"], b["confidence"])
        out[f"{name}.asymmetry"] = {"value": round(a["value"] - b["value"], 2), "std": round(std, 2), "generic": 0.0,
                                    "unit": a["unit"], "kind": a["kind"], "confidence": conf, "estimated": conf >= MIN_CONFIDENCE,
                                    "evidence": []}
    return out


def iris_size(obs: list[EyeObservation], f: EyeFit) -> dict:
    """Iris diameter as a share of eye width, measured in 2-D on near-frontal, open-eyed references with iris
    landmarks (it is a ratio of image distances, so only views facing the camera count)."""
    vals, wts, ids = [], [], []
    size: dict[str, int] = {}
    for o in obs:
        size[o.meta.get("group", o.id)] = size.get(o.meta.get("group", o.id), 0) + 1
    for o in obs:
        lm = np.asarray(o.landmarks)
        if lm.shape[0] < 478 or o.id not in f.cameras:
            continue
        yaw, pitch = f.cameras[o.id].view()
        st = eye_state(o.blendshapes)
        w = (o.weight * f.ref_weight.get(o.id, 1.0) * _neutral(st["lids"]) * float(abs(yaw) < 20 and abs(pitch) < 20)
             * min(1.0, GROUP_VIEWS / size[o.meta.get("group", o.id)]))
        if w <= 0.05:
            continue
        for side in ("R", "L"):
            c, ring = IRIS[side]
            d = 2 * np.linalg.norm(lm[ring, :2] - lm[c, :2], axis=1).mean()
            vals.append(100.0 * d / max(np.linalg.norm(lm[OUTER[side], :2] - lm[INNER[side], :2]), 1e-6))
            wts.append(w)
            ids.append(o.id)
    if not vals:
        return {"value": None, "std": None, "unit": "%", "kind": "appearance", "confidence": 0.0, "estimated": False,
                "evidence": [], "generic": None}
    v, w = np.array(vals), np.array(wts)
    order = np.argsort(v)
    cw = np.cumsum(w[order]) / w.sum()
    med = float(v[order][np.searchsorted(cw, 0.5)])
    mad = float(np.median(np.abs(v - med))) * 1.4826
    n_eff = w.sum() ** 2 / (w**2).sum()
    std = float(np.hypot(max(mad, 1.0) / np.sqrt(n_eff), IRIS_SYSTEMATIC))
    conf = float(np.clip(1.0 - std / 4.0, 0.0, 1.0) * min(1.0, n_eff / 3.0))
    share: dict[str, float] = {}
    for i, wi in zip(ids, w):
        share[i] = share.get(i, 0.0) + float(wi)
    return {"value": round(med, 2), "std": round(float(std), 2), "unit": "%", "kind": "appearance", "generic": None,
            "confidence": round(conf, 3), "estimated": conf >= MIN_CONFIDENCE,
            "evidence": sorted(({"id": k, "share": round(s / w.sum(), 3)} for k, s in share.items()), key=lambda e: -e["share"])}


def _touched(fn: Callable) -> list[int]:
    """Vertices a property reads (found by recording which ones it asks for)."""
    seen: list[int] = []
    C = canonical_mesh().vertices

    def rec(v: int) -> np.ndarray:
        seen.append(v)
        return C[v]

    fn(rec)
    return sorted(set(seen))
