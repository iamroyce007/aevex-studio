"""Rights are evaluated per activity; permission for one activity is not permission for all."""

from __future__ import annotations

import time
from datetime import date, timedelta

import pytest
from fastapi.testclient import TestClient

from tests.conftest import TESTDATA, ff, requires_testdata

from aevex.services.rights import RightsIn, evaluate, uses_from_words


class _Rec:
    def __init__(self, **kw):
        r = RightsIn(**kw)
        for k, v in r.model_dump().items():
            setattr(self, k, v)


def test_activities_are_separate_and_restrictions_apply():
    ref_only = _Rec(license_type="licensed", permitted_uses=["view_analyze", "reference_storage"])
    assert evaluate(ref_only, "reference_storage").allowed
    for a in ("training", "dataset_preparation", "model_distribution", "commercial_deployment", "edit_transform"):
        assert evaluate(ref_only, a).status == "not_permitted"
    research = _Rec(license_type="research-exception", permitted_uses=["view_analyze", "training"], research_only=True)
    assert evaluate(research, "training").allowed and "research only" in evaluate(research, "training").reason
    assert not evaluate(research, "training", commercial=True).allowed
    expired = _Rec(license_type="licensed", permitted_uses=["training"], expires_on=date.today() - timedelta(days=1))
    assert "expired" in evaluate(expired, "training").reason
    regional = _Rec(license_type="licensed", permitted_uses=["edit_transform"], geographic_restrictions=["IN"])
    assert evaluate(regional, "edit_transform", region="IN").allowed
    assert not evaluate(regional, "edit_transform", region="US").allowed
    assert evaluate(None, "training").status == "undetermined"  # public visibility ≠ permission
    assert uses_from_words("reference+training") == ["view_analyze", "reference_storage", "dataset_preparation", "training"]
    with pytest.raises(ValueError):
        RightsIn(permitted_uses=["everything"])


@pytest.fixture(scope="module")
def client():
    from aevex.main import create_app

    with TestClient(create_app()) as c:
        yield c


def wait(client, job_id, timeout=300):
    deadline = time.time() + timeout
    while time.time() < deadline:
        j = client.get(f"/api/jobs/{job_id}").json()
        if j["status"] in ("succeeded", "failed", "cancelled"):
            return j
        time.sleep(0.3)
    raise TimeoutError(job_id)


@requires_testdata
def test_project_editing_follows_recorded_rights(client, media_dir):
    clip = media_dir / "rights_clip.mp4"
    ff("-i", str(TESTDATA / "mixkit-33539.mp4"), "-t", "1.5", "-an", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(clip))
    with open(clip, "rb") as f:
        p = client.post("/api/projects", files={"file": (clip.name, f)}, data={"name": "rights"}).json()
    assert wait(client, p["active_jobs"][0]["id"])["status"] == "succeeded"
    src = client.get(f"/api/projects/{p['id']}").json()["source"]["id"]
    r = client.get(f"/api/assets/{src}/rights").json()
    assert r["recorded"] is False and r["activities"]["edit_transform"] == "undetermined"
    # analysis-only rights: editing/exporting is refused with the reason
    put = client.put(f"/api/assets/{src}/rights", json={"source": "stock library", "copyright_owner": "Mixkit",
                                                       "license_type": "licensed", "permitted_uses": ["view_analyze"]})
    assert put.status_code == 200 and put.json()["activities"]["edit_transform"] == "not_permitted"
    ex = client.post(f"/api/projects/{p['id']}/export", json={"options": {"preset": "mp4_h264", "quality": "draft"}})
    assert ex.status_code == 403 and "edit_transform" in ex.json()["detail"]
    # editing permitted, research only: export works and provenance records it
    client.put(f"/api/assets/{src}/rights", json={"license_type": "licensed", "permitted_uses": ["view_analyze", "edit_transform"],
                                                  "research_only": True})
    deadline = time.time() + 120
    while client.get(f"/api/projects/{p['id']}").json()["status"] != "ready" and time.time() < deadline:
        time.sleep(0.3)
    j = client.post(f"/api/projects/{p['id']}/renders", json={"document": {"modules": {"skin": {"params": {"smoothing": 30}}}},
                                                              "options": {"preset": "mp4_h264", "quality": "draft"}})
    assert j.status_code == 202, j.text
    assert wait(client, j.json()["id"], 600)["status"] == "succeeded"
    prov = client.get(f"/api/projects/{p['id']}/assets", params={"kind": "provenance"}).json()[-1]
    data = client.get(prov["url"]).json()
    assert data["source_rights"]["research_only"] is True and data["source_rights"]["edit_transform"] == "permitted"
