"""Google Gemini image models ("Nano Banana") via the Gemini API Interactions endpoint.

One call edits one image: the prompt and a JPEG go in, an edited image comes back (Google adds a
SynthID watermark to every generated image). The key comes from ``AEVEX_GEMINI_API_KEY`` (repository
``.env``). Image models have no free-tier quota: a key without billing gets HTTP 429 with
"limit: 0", reported as ``GeminiQuotaError`` with the upgrade link, never retried.
"""

from __future__ import annotations

import base64
import time
from typing import Any

import cv2
import httpx
import numpy as np

from aevex.core.config import get_settings


class GeminiError(RuntimeError):
    pass


class GeminiNotConfigured(GeminiError):
    pass


class GeminiQuotaError(GeminiError):
    pass


class GeminiRefusal(GeminiError):
    """The model returned no image (safety refusal or a text-only answer)."""


def configured() -> bool:
    return bool(get_settings().gemini_api_key)


def _find_image(obj: Any) -> str | None:
    """Base64 data of the last image block in an Interactions (or legacy generateContent) response."""
    if isinstance(obj, dict):
        out = obj.get("output_image")
        if isinstance(out, dict) and out.get("data"):
            return out["data"]
        found = None
        steps = obj.get("steps")
        if isinstance(steps, list):
            for step in steps:
                for block in (step.get("content") or []) if isinstance(step, dict) else []:
                    if isinstance(block, dict) and block.get("type") == "image" and block.get("data"):
                        found = block["data"]
            if found:
                return found
        for cand in obj.get("candidates") or []:  # legacy generateContent shape
            for part in ((cand or {}).get("content") or {}).get("parts") or []:
                inline = part.get("inlineData") or part.get("inline_data")
                if inline and inline.get("data"):
                    found = inline["data"]
        if found:
            return found
        for v in obj.values():
            if isinstance(v, (dict, list)):
                f = _find_image(v)
                if f:
                    found = f
        return found
    if isinstance(obj, list):
        found = None
        for v in obj:
            f = _find_image(v)
            if f:
                found = f
        return found
    return None


def _text(obj: dict) -> str:
    t = obj.get("output_text")
    if isinstance(t, str):
        return t
    return ""


def edit_image(img_bgr: np.ndarray, prompt: str, *, model: str | None = None, aspect_ratio: str = "1:1",
               image_size: str = "1K", transport: httpx.BaseTransport | None = None, retries: int = 2) -> np.ndarray:
    """Edit ``img_bgr`` (uint8 BGR) with ``prompt``; returns the generated image (uint8 BGR)."""
    s = get_settings()
    if not s.gemini_api_key:
        raise GeminiNotConfigured("no Gemini API key: set AEVEX_GEMINI_API_KEY in the repository .env file")
    ok, buf = cv2.imencode(".jpg", img_bgr, [cv2.IMWRITE_JPEG_QUALITY, 95])
    if not ok:
        raise GeminiError("could not encode the image")
    body: dict[str, Any] = {
        "model": model or s.gemini_image_model,
        "input": [{"type": "text", "text": prompt},
                  {"type": "image", "mime_type": "image/jpeg", "data": base64.b64encode(buf.tobytes()).decode()}],
        "response_format": {"type": "image", "mime_type": "image/jpeg", "aspect_ratio": aspect_ratio, "image_size": image_size},
    }
    headers = {"x-goog-api-key": s.gemini_api_key, "Content-Type": "application/json"}
    with httpx.Client(transport=transport, timeout=s.gemini_timeout_s) as client:
        for attempt in range(retries + 1):
            r = client.post(f"{s.gemini_api_base}/interactions", headers=headers, json=body)
            if r.status_code == 400 and "response_format" in r.text and "response_format" in body:
                body.pop("response_format")  # older model revisions take the image format from the input
                continue
            if r.status_code == 429:
                msg = _error_message(r)
                if "limit: 0" in msg or attempt == retries:
                    raise GeminiQuotaError(msg + ("" if "upgrade" in msg.lower() else
                                                  " (image models need a paid Gemini API tier: https://ai.dev/rate-limit)"))
                time.sleep(2.0 * (attempt + 1))
                continue
            if r.status_code in (500, 502, 503, 504) and attempt < retries:
                time.sleep(1.5 * (attempt + 1))
                continue
            if r.status_code in (401, 403):
                raise GeminiError(f"Gemini rejected the API key ({r.status_code}): {_error_message(r)}")
            if r.status_code >= 400:
                raise GeminiError(f"Gemini error {r.status_code}: {_error_message(r)}")
            data = r.json()
            b64 = _find_image(data)
            if not b64:
                raise GeminiRefusal("the model returned no image" + (f": {_text(data)[:300]}" if _text(data) else ""))
            out = cv2.imdecode(np.frombuffer(base64.b64decode(b64), np.uint8), cv2.IMREAD_COLOR)
            if out is None:
                raise GeminiError("the returned image could not be decoded")
            return out
    raise GeminiError("Gemini request failed after retries")


def _error_message(r: httpx.Response) -> str:
    try:
        err = r.json().get("error") or {}
        return str(err.get("message") or err)[:500]
    except ValueError:
        return r.text[:500]
