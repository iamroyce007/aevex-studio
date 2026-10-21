"""Generative references (Google Gemini "Nano Banana") — client parsing, safeguards and propagation.

TEST STAND-IN NOTICE: Google's API is never called here. HTTP responses are mocked, and the image
model is replaced by a local stand-in (an edge-preserving smoothing filter on the face crop, or a
different stock person to test identity rejection). Results say nothing about Gemini's quality.
"""

from __future__ import annotations

import base64
import json
import time

import cv2
import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient

from tests.conftest import TESTDATA, ff, requires_face_models, requires_testdata

from aevex.core.config import get_settings
from aevex.services.genai import gemini


def _jpeg_b64(img):
    return base64.b64encode(cv2.imencode(".jpg", img)[1].tobytes()).decode()


@pytest.fixture
def key(monkeypatch):
    monkeypatch.setattr(get_settings(), "gemini_api_key", "test-key-not-real")


def test_client_parses_every_response_shape_and_reports_account_problems(key):
    img = np.full((64, 64, 3), 120, np.uint8)
    out = np.full((64, 64, 3), 30, np.uint8)
    shapes = [{"output_image": {"type": "image", "data": _jpeg_b64(out)}},
              {"steps": [{"type": "thought", "content": []}, {"type": "model_output", "content": [{"type": "text", "text": "ok"},
                                                                                              {"type": "image", "data": _jpeg_b64(out)}]}]},
              {"candidates": [{"content": {"parts": [{"inlineData": {"mimeType": "image/jpeg", "data": _jpeg_b64(out)}}]}}]}]
    for shape in shapes:
        seen = {}

        def handler(req, shape=shape):
            seen["body"] = json.loads(req.content)
            seen["key"] = req.headers["x-goog-api-key"]
            return httpx.Response(200, json=shape)

        res = gemini.edit_image(img, "younger", transport=httpx.MockTransport(handler))
        assert res.shape == out.shape and abs(int(res.mean()) - 30) < 3
        assert seen["key"] == "test-key-not-real" and seen["body"]["input"][1]["type"] == "image"
    free = httpx.MockTransport(lambda r: httpx.Response(429, json={"error": {"message": "Rate limit exceeded (limit: 0 input tokens per minute on Free Tier). Please upgrade your tier"}}))
    with pytest.raises(gemini.GeminiQuotaError, match="limit: 0"):
        gemini.edit_image(img, "x", transport=free)
    refusal = httpx.MockTransport(lambda r: httpx.Response(200, json={"output_text": "I can't edit this image."}))
    with pytest.raises(gemini.GeminiRefusal, match="can't edit"):
        gemini.edit_image(img, "x", transport=refusal)
    calls = []

    def strict(req):
        body = json.loads(req.content)
        calls.append("response_format" in body)
        if "response_format" in body:
            return httpx.Response(400, json={"error": {"message": "Unknown field response_format"}})
        return httpx.Response(200, json=shapes[0])

    gemini.edit_image(img, "x", transport=httpx.MockTransport(strict))
    assert calls == [True, False]  # retried without the optional field


def test_unconfigured_key_is_explained(monkeypatch):
    monkeypatch.setattr(get_settings(), "gemini_api_key", None)
    with pytest.raises(gemini.GeminiNotConfigured, match=".env"):
        gemini.edit_image(np.zeros((8, 8, 3), np.uint8), "x")


def standin_younger(crop, prompt, model=None):
    """LOCAL STAND-IN for the image model: smooths skin texture while keeping the same face and framing."""
    return cv2.bilateralFilter(crop, 9, 40, 9)


@pytest.fixture(scope="module")
def client():
    from aevex.main import create_app

    with TestClient(create_app()) as c:
        yield c


def wait(client, jid, timeout=600):
    end = time.time() + timeout
    while time.time() < end:
        j = client.get(f"/api/jobs/{jid}").json()
        if j["status"] in ("succeeded", "failed", "cancelled"):
            return j
        time.sleep(0.3)
    raise TimeoutError(jid)


@pytest.fixture(scope="module")
def project(client, media_dir):
    clip = media_dir / "gen_clip.mp4"
    ff("-i", str(TESTDATA / "mixkit-33539.mp4"), "-t", "4", "-an", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(clip))
    with open(clip, "rb") as f:
        p = client.post("/api/projects", files={"file": (clip.name, f)}, data={"name": "generative"}).json()
    assert wait(client, p["active_jobs"][0]["id"])["status"] == "succeeded"
    end = time.time() + 300
    while client.get(f"/api/projects/{p['id']}").json()["status"] != "ready" and time.time() < end:
        time.sleep(0.5)
    return p["id"]


@requires_face_models
@requires_testdata
def test_generated_keyframes_become_a_profile_that_changes_the_footage(client, project, key, monkeypatch):
    import aevex.pipeline.generative as G

    monkeypatch.setattr(G, "EDITOR", standin_younger)
    url = f"/api/projects/{project}/generative-references"
    assert client.post(url, json={"acknowledge_external_processing": False}).status_code == 403
    r = client.post(url, json={"acknowledge_external_processing": True, "years_younger": 25, "max_keyframes": 3})
    assert r.status_code == 202, r.text
    assert wait(client, r.json()["job"]["id"])["status"] == "succeeded"
    g = client.get(url).json()[0]
    assert g["status"] == "ready" and any(k["accepted"] for k in g["keyframes"])
    k0 = next(k for k in g["keyframes"] if k["accepted"])
    assert k0["identity_similarity"] > 0.4
    img = client.get(k0["generated_url"])
    assert img.status_code == 200 and img.headers["content-type"] == "image/jpeg"
    assert client.get(k0["generated_url"].replace("sig=", "sig=0")).status_code == 403
    # applying the generated profile through the reference engine changes the preview
    doc = {"modules": {"reference": {"params": {"age_profile": g["id"], "reference_strength": 100, "wrinkle_reduction": 100,
                                                "texture_preservation": 30}}}}
    before = client.post(f"/api/projects/{project}/preview", json={"frame": 40, "view": "before", "document": doc})
    after = client.post(f"/api/projects/{project}/preview", json={"frame": 40, "view": "after", "document": doc})
    assert after.status_code == 200 and "reference" in after.headers["X-Aevex-Notes"]
    a = cv2.imdecode(np.frombuffer(before.content, np.uint8), cv2.IMREAD_COLOR).astype(int)
    b = cv2.imdecode(np.frombuffer(after.content, np.uint8), cv2.IMREAD_COLOR).astype(int)
    assert (np.abs(a - b).max(axis=2) > 3).sum() > 2000
    assert client.delete(f"/api/generative-references/{g['id']}").status_code == 204


@requires_face_models
@requires_testdata
def test_identity_drift_is_rejected_and_quota_errors_fail_clearly(client, project, key, monkeypatch):
    import aevex.pipeline.generative as G

    other = None
    from aevex.services.media_ingestion.probe import probe
    from aevex.services.transcoding.frames import FrameDecoder

    p = TESTDATA / "mixkit-44031.mp4"
    for fr in FrameDecoder(p, probe(p), depth=8):
        if fr.index == 120:
            other = fr.image
            break

    def different_person(crop, prompt, model=None):  # LOCAL STAND-IN: returns someone else
        return cv2.resize(other[:, 280:1000], (crop.shape[1], crop.shape[0]))

    monkeypatch.setattr(G, "EDITOR", different_person)
    url = f"/api/projects/{project}/generative-references"
    r = client.post(url, json={"acknowledge_external_processing": True, "max_keyframes": 2})
    j = wait(client, r.json()["job"]["id"])
    g = client.get(url).json()[0]
    assert g["status"] == "failed" and all(not k["accepted"] for k in g["keyframes"])
    assert any("identity" in k["reason"] or "no face" in k["reason"] for k in g["keyframes"])

    def free_tier(crop, prompt, model=None):
        raise gemini.GeminiQuotaError("limit: 0 on Free Tier (image models need a paid Gemini API tier)")

    monkeypatch.setattr(G, "EDITOR", free_tier)
    r = client.post(url, json={"acknowledge_external_processing": True, "max_keyframes": 2})
    j = wait(client, r.json()["job"]["id"])
    assert j["status"] == "failed" and "paid" in (j["error"] or "")
    assert client.get(url).json()[0]["status"] == "failed"
