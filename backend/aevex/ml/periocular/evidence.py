"""Per-reference eye-region assessment, task ranking and coverage.

Each reference is judged for what it can tell about the eyes: a sharp profile says a lot about prominence and
nothing about eye spacing; a squinting frontal says nothing about the eyelid opening. Makeup is not guessed from
pixels: it comes from the styling the user recorded for the reference, and ages come only from recording dates.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import cv2
import numpy as np

from aevex.ml.periocular.fit import GROUPS, INNER, OUTER, Camera, EyeObservation, eye_state

TASKS = {
    "shape": "Eye spacing, width and inclination",
    "depth": "Eye prominence and depth",
    "lids": "Eyelid contour and crease",
    "volume": "Under-eye volume and tear trough",
    "iris": "Iris appearance",
}
# which fitted properties each task's references inform (for the evidence viewer and exclusions)
TASK_OF = {"eye_spacing": "shape", "eye_width": "shape", "inclination": "shape", "brow_height": "shape",
           "eyelid_opening": "lids", "upper_lid_fullness": "lids", "eye_prominence": "depth", "eye_depth": "depth",
           "lower_lid_fullness": "volume", "tear_trough": "volume", "iris_size": "iris"}
VIEWS = {"front": "Front-facing", "three_quarter_left": "Left three-quarter", "three_quarter_right": "Right three-quarter",
         "profile_left": "Left profile", "profile_right": "Right profile", "looking_up": "Looking upward",
         "looking_down": "Looking downward"}
EXPRESSIONS = {"neutral": "Neutral eyes", "smile": "Smiling", "squint": "Squinting or narrowed", "blink": "Blinking"}


@dataclass
class EyeQuality:
    eye_px: float  # mean eye width in source pixels (resolution)
    sharpness: float  # 0..1, eye-region detail at a fixed scale
    exposure: float  # mean eye-region luminance 0..1
    clipping: float  # share of clipped eye-region pixels
    side_light: float  # |left − right| periocular luminance 0..1 (side lighting)
    glasses: float | None  # 0..1 accessory over the eye ring (segmentation), None when not measured
    styling: str  # as recorded by the user: natural | makeup | prosthetic | digital | unknown

    def to_dict(self) -> dict:
        return {k: (round(float(v), 4) if isinstance(v, float) else v) for k, v in asdict(self).items()}


def _ring(lm: np.ndarray, side: str, scale: float) -> np.ndarray:
    G = GROUPS[side]
    pts = lm[G["upper2"] + G["lower2"] + G["brow_l"], :2]
    c = pts.mean(0)
    return (c + (pts - c) * scale).astype(np.float32)


def measure(img: np.ndarray, lm_px: np.ndarray, *, seg_other: np.ndarray | None = None, styling: str = "unknown") -> EyeQuality:
    """Eye-region quality of one image. ``lm_px`` are landmarks in ``img`` pixels; ``seg_other`` the segmenter's
    accessory probability over the same image, if it was run."""
    h, w = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    widths, sharp, lum, clip = [], [], [], []
    for side in ("R", "L"):
        o, i = lm_px[OUTER[side], :2], lm_px[INNER[side], :2]
        ew = float(np.linalg.norm(o - i))
        widths.append(ew)
        # eye region resampled so the eye is 64 px wide: sharpness is then comparable across resolutions
        x0, y0 = np.floor(np.minimum(o, i) - ew * np.array([0.4, 0.5])).astype(int)
        x1, y1 = np.ceil(np.maximum(o, i) + ew * np.array([0.4, 0.5])).astype(int)
        x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, w), min(y1, h)
        if x1 - x0 < 4 or y1 - y0 < 4:
            continue
        patch = gray[y0:y1, x0:x1]
        k = 64.0 / max(ew, 1.0)
        patch = cv2.resize(patch, None, fx=k, fy=k, interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_CUBIC)
        sharp.append(float(cv2.Laplacian(patch.astype(np.float32), cv2.CV_32F).var()))
        lum.append(float(patch.mean()) / 255)
        clip.append(float(((patch <= 2) | (patch >= 253)).mean()))
    ring_l = []
    for side in ("R", "L"):
        m = np.zeros((h, w), np.uint8)
        cv2.fillConvexPoly(m, cv2.convexHull(_ring(lm_px, side, 1.0)).astype(np.int32), 1)
        ring_l.append(float(gray[m > 0].mean()) / 255 if m.any() else 0.0)
    glasses = None
    if seg_other is not None:
        m = np.zeros((h, w), np.uint8)
        for side in ("R", "L"):
            cv2.fillConvexPoly(m, cv2.convexHull(_ring(lm_px, side, 1.25)).astype(np.int32), 1)
            cv2.fillConvexPoly(m, cv2.convexHull(lm_px[GROUPS[side]["upper"] + GROUPS[side]["lower"], :2].astype(np.int32)), 0)
        glasses = float((seg_other[m > 0] > 0.5).mean()) if m.any() else 0.0
    s = float(np.median(sharp)) if sharp else 0.0
    return EyeQuality(float(np.mean(widths)), float(np.clip(s / 150.0, 0, 1)), float(np.mean(lum)) if lum else 0.0,
                      float(np.mean(clip)) if clip else 0.0, abs(ring_l[0] - ring_l[1]), glasses, styling)


def image_weight(q: EyeQuality) -> float:
    """How much a reference's eye landmarks can be trusted (feeds the fit's per-reference weight)."""
    res = float(np.clip((q.eye_px - 12) / 28, 0.1, 1.0))  # 12 px eyes are barely usable, 40 px+ is full weight
    sharp = 0.3 + 0.7 * q.sharpness
    expo = float(np.clip(1.0 - abs(q.exposure - 0.45) / 0.45, 0.2, 1.0)) * (1.0 - min(q.clipping * 3, 0.8))
    glasses = 1.0 - 0.8 * (q.glasses or 0.0)
    return res * sharp * expo * glasses


def view_of(cam: Camera) -> str:
    yaw, pitch = cam.view()
    if pitch > 15:
        return "looking_down"  # seen from above
    if pitch < -15:
        return "looking_up"
    a = abs(yaw)
    side = "left" if yaw > 0 else "right"  # the subject's side that faces the camera
    return "front" if a < 15 else f"three_quarter_{side}" if a < 45 else f"profile_{side}"


def expression_of(blend: np.ndarray | None) -> str:
    st = eye_state(blend)
    if st["blink"] > 0.5:
        return "blink"
    if st["squint"] > 0.35:
        return "squint"
    if st["smile"] > 0.35:
        return "smile"
    return "neutral"


def task_scores(q: EyeQuality, cam: Camera, blend: np.ndarray | None, best_weight: float | None = None) -> dict[str, float]:
    """0..1 usefulness of one reference for each reconstruction task, relative to the best reference of the set
    when ``best_weight`` is given (resolution as such is reported separately by ``coverage``)."""
    yaw, pitch = cam.view()
    st = eye_state(blend)
    base = image_weight(q) / (best_weight if best_weight else 1.0)
    a = np.radians(min(abs(yaw), 90.0))
    open_eyes = float(np.clip(1.0 - (st["lids"] - 0.15) / 0.3, 0, 1))
    calm_lower = float(np.clip(1.0 - (st["lower"] - 0.15) / 0.3, 0, 1))
    frontal = float(np.cos(a) ** 4) * float(np.clip(1 - abs(pitch) / 30, 0, 1))
    no_glasses = 1.0 - (q.glasses or 0.0)
    return {k: round(float(v), 4) for k, v in {
        "shape": base * frontal * (0.5 + 0.5 * open_eyes),
        "depth": base * float(np.sin(a)) * (0.6 + 0.4 * open_eyes),
        "lids": base * float(np.cos(a) ** 2) * open_eyes * no_glasses * float(np.clip(q.eye_px / 40, 0.2, 1)),
        "volume": base * calm_lower * float(np.cos(a) > 0.4) * (0.7 + 0.3 * float(np.clip(q.side_light / 0.15, 0, 1))),
        "iris": base * frontal * open_eyes * no_glasses,
    }.items()}


def coverage(entries: list[dict]) -> dict:
    """Counts per view and expression (references with a usable weight), and what to add where it is thin.
    ``entries`` carry ``view``, ``expression`` and ``tasks``."""
    usable = [e for e in entries if max(e["tasks"].values(), default=0) > 0.1]
    views = {k: sum(e["view"] == k for e in usable) for k in VIEWS}
    expr = {k: sum(e["expression"] == k for e in usable) for k in EXPRESSIONS}
    best = {t: round(max((e["tasks"][t] for e in usable), default=0.0), 3) for t in TASKS}
    requests = []
    if not views["front"]:
        requests.append("Add a sharp front-facing photograph with relaxed, open eyes (eye spacing, shape and eyelids).")
    elif best["lids"] < 0.3:
        requests.append("Add a higher-resolution front-facing photograph with open eyes and no glasses (eyelid contour and crease).")
    for side in ("left", "right"):
        if not views[f"three_quarter_{side}"] and not views[f"profile_{side}"]:
            requests.append(f"Add a {side} three-quarter or {side} profile photograph (prominence and depth of the {side} eye).")
    if not expr["neutral"]:
        requests.append("Add a photograph with a neutral expression (eyelid opening and under-eye volume).")
    if best["iris"] < 0.2:
        requests.append("Add a close, sharp front-facing photograph without glasses (iris).")
    px = [e["quality"]["eye_px"] for e in usable if e.get("quality")]
    if px and max(px) < 25:
        requests.append(f"The references are small (eyes about {max(px):.0f} px wide at best): closer photographs would "
                        "make every eye estimate more reliable.")
    return {"references": len(entries), "usable": len(usable), "views": views, "expressions": expr,
            "best_per_task": best, "requests": requests, "sufficient": not requests}


def observation(id_: str, lm_px: np.ndarray, blend: np.ndarray | None, q: EyeQuality, extra_weight: float = 1.0) -> EyeObservation:
    return EyeObservation(id_, lm_px, blend, image_weight(q) * extra_weight, {"quality": q.to_dict()})
