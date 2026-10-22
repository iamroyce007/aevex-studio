"""Generative de-aging references.

An image model (e.g. Google's Nano Banana) edits only a handful of keyframes — the best frame of each
shot — into a younger version of the same person. Every result is re-tracked and identity-checked
against its original; accepted results become an appearance profile (UV wrinkle/pore/chroma maps and
a frontal contour) that the reference de-aging engine transfers onto *every* frame. So the look comes
from the generative model, while expressions, lip sync, lighting, head motion and temporal stability
come from the real footage and AEVEX's tracking (no per-frame generation, no flicker, few API calls).
"""

from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import cv2
import numpy as np

from aevex.ml.face_deaging.profile import ProfileBuilder, ProfileModel

CROP = 1024


@dataclass
class KeyframeResult:
    frame: int
    accepted: bool
    reason: str = ""
    identity_similarity: float | None = None
    original: np.ndarray | None = None  # aligned crop sent to the model
    generated: np.ndarray | None = None  # model output (same crop geometry)


@dataclass
class GeneratedProfile:
    model: ProfileModel | None
    keyframes: list[KeyframeResult] = field(default_factory=list)


def build_prompt(years_younger: int, target_age: int | None = None, extra: str = "") -> str:
    target = f" so they look about {target_age} years old" if target_age else f" so they look about {years_younger} years younger"
    return (
        "Edit this photo of a real person" + target + ". Keep it unmistakably the same person: identical facial features, "
        "eye shape and colour, nose, mouth, ears, facial hair style, expression, head pose, gaze, mouth opening, lighting, "
        "colour grading, camera angle, framing and background. Make the change through natural youthful skin and structure: "
        "fewer and shallower wrinkles, tighter skin, less sagging around the jaw, cheeks and eyes, fuller healthy facial "
        "volume, even skin tone, and keep real skin texture with visible pores. No makeup, no beauty filter, no plastic "
        "or airbrushed look, no change of identity. Do not add, remove or change jewellery, earrings, nose pins, necklaces, "
        "glasses, headwear, clothing or any accessory: keep exactly what is in this photo. Photorealistic, same resolution "
        "and sharpness."
        + (f" {extra.strip()}" if extra.strip() else "")
    )


def select_keyframes(analysis, track: int, cuts: np.ndarray, per_shot: int = 1, max_total: int = 8,
                     min_gap_s: float = 1.0) -> list[int]:
    """Best frames of the tracked face per shot: sharp/visible (quality), frontal, neutral expression."""
    from aevex.ml.face.landmarker import _DEFAULT_NAMES

    frames = analysis.track_frames(track)
    if len(frames) == 0:
        return []
    shot_id = np.cumsum(cuts.astype(int))
    jaw, smile_l, smile_r = (_DEFAULT_NAMES.index(n) for n in ("jawOpen", "mouthSmileLeft", "mouthSmileRight"))
    scored: dict[int, list[tuple[float, int]]] = {}
    for f in frames:
        i = analysis.observation(int(f), track)
        if i is None:
            continue
        rv = analysis.obs_rvec[i].astype(np.float64)
        rot, _ = cv2.Rodrigues(rv)
        yaw = abs(np.degrees(np.arctan2(-rot[2, 0], np.hypot(rot[2, 1], rot[2, 2])))) if np.any(rv) else 0.0
        bs = analysis.obs_blend[i]
        expr = float(max(bs[jaw], bs[smile_l], bs[smile_r])) if len(bs) == 52 else 0.0
        score = float(analysis.obs_quality[i]) * np.exp(-(yaw / 25.0) ** 2) * (1.0 - 0.6 * expr)
        scored.setdefault(int(shot_id[int(f)]), []).append((score, int(f)))
    picks: list[tuple[float, int]] = []
    for cands in scored.values():
        cands.sort(reverse=True)
        chosen: list[int] = []
        for sc, f in cands:
            t = float(analysis.frame_times[f])
            if all(abs(t - float(analysis.frame_times[c])) >= min_gap_s for c in chosen):
                chosen.append(f)
                picks.append((sc, f))
            if len(chosen) >= per_shot:
                break
    picks.sort(reverse=True)
    return sorted(f for _, f in picks[:max_total])


def face_crop(frame: np.ndarray, lm_px: np.ndarray, size: int = CROP) -> tuple[np.ndarray, np.ndarray]:
    """Square crop around the face with forehead/hair and chin margin; returns (crop, 2x3 frame→crop affine)."""
    p = lm_px[:468, :2]
    x0, y0 = p.min(0)
    x1, y1 = p.max(0)
    side = 1.8 * max(x1 - x0, y1 - y0)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2 - 0.08 * (y1 - y0)
    s = size / side
    m = np.array([[s, 0, size / 2 - s * cx], [0, s, size / 2 - s * cy]], np.float32)
    img = frame if frame.dtype == np.uint8 else (frame >> 8).astype(np.uint8)
    crop = cv2.warpAffine(img, m, (size, size), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)
    return crop, m


def generate_profile(items: list[tuple[int, np.ndarray, np.ndarray]], prompt: str, edit: Callable[[np.ndarray, str], np.ndarray],
                     *, parallel: int = 4, min_identity: float = 0.40,
                     on_progress: Callable[[float], None] | None = None) -> GeneratedProfile:
    """items: (frame index, frame image, 478 landmarks in frame pixels). ``edit`` is the image model call."""
    from aevex.ml.face.identity import SFaceEmbedder, cosine
    from aevex.ml.face.tracker import FaceTracker

    crops = [(f, *face_crop(img, lm), lm) for f, img, lm in items]
    done = [0]

    def call(c):
        f, crop, m, lm = c
        try:
            gen = edit(crop, prompt)
            err = None
        except Exception as exc:  # noqa: BLE001 - reported per keyframe; quota/auth errors are re-raised below
            gen, err = None, exc
        done[0] += 1
        if on_progress:
            on_progress(0.8 * done[0] / max(len(crops), 1))
        return f, crop, m, lm, gen, err

    with ThreadPoolExecutor(max_workers=max(1, parallel)) as pool:
        results = list(pool.map(call, crops))
    from aevex.services.genai.gemini import GeminiNotConfigured, GeminiQuotaError

    for *_, err in results:
        if isinstance(err, (GeminiQuotaError, GeminiNotConfigured)):
            raise err  # nothing will succeed; report the account problem once, clearly
    try:
        embedder = SFaceEmbedder()
    except Exception:  # noqa: BLE001 - identity check unavailable: keep results but say so
        embedder = None
    builder = ProfileBuilder()
    out: list[KeyframeResult] = []
    for f, crop, m, lm, gen, err in results:
        if gen is None:
            out.append(KeyframeResult(f, False, f"model error: {err}", original=crop))
            continue
        gen = cv2.resize(gen, (crop.shape[1], crop.shape[0]), interpolation=cv2.INTER_AREA if gen.shape[0] > crop.shape[0] else cv2.INTER_CUBIC)
        obs = FaceTracker().process(0, gen)
        if not obs:
            out.append(KeyframeResult(f, False, "no face found in the generated image", original=crop, generated=gen))
            continue
        g_lm = obs[0].landmarks
        lm_crop = np.column_stack([lm[:, :2] @ m[:, :2].T + m[:, 2], lm[:, 2] * m[0, 0]]).astype(np.float32)
        sim = None
        if embedder is not None:
            sim = float(cosine(embedder.embed(crop, lm_crop), embedder.embed(gen, g_lm)))
            if sim < min_identity:
                out.append(KeyframeResult(f, False, f"identity drifted (similarity {sim:.2f} < {min_identity})", sim, crop, gen))
                continue
        if not builder.add(gen, g_lm, weight=1.0):
            out.append(KeyframeResult(f, False, "too little visible skin in the generated face", sim, crop, gen))
            continue
        out.append(KeyframeResult(f, True, "", sim, crop, gen))
    model = builder.finish() if any(k.accepted for k in out) else None
    if on_progress:
        on_progress(1.0)
    return GeneratedProfile(model, out)
