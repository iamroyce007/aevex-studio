"""Phase 8 acceptance: immutable base models, disposable character adapters, zero influence.

TEST FIXTURE NOTICE: the base model here is ``DetailNet`` with seeded random weights, registered with
``is_test_fixture=True``; the adapters are seeded random LoRA factors or trained on stock-footage
fixtures. They exercise the isolation machinery only and are not actor-specific de-aging models.
"""

from __future__ import annotations

import json
import re
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest

from tests.conftest import requires_face_models, requires_testdata
from tests.test_references import client, make_character, media, upload, wait  # noqa: F401 - fixtures

from aevex.core.db import session_scope
from aevex.core.storage import get_storage
from aevex.ml.adapters import lora, network
from aevex.ml.adapters.manager import (MANAGER, AdapterManager, IsolationError, register_adapter, register_base_model)
from aevex.models import AdapterRecord, BaseModelRecord

REPO = Path(__file__).resolve().parents[2]


def consent_all(client, cid, scopes=("face_reference", "face_training")):  # noqa: F811
    payload = {"scopes": list(scopes), "subject_name": "Stock model (fixture)", "rights_holder": "Mixkit licence (test)",
               "attestation": "Infrastructure test: stock footage stands in for an authorized subject; training permitted."}
    r = client.post(f"/api/characters/{cid}/consents", data={"payload": json.dumps(payload)})
    assert r.status_code == 201, r.text
    return r.json()["id"]


def random_adapter(base, seed):
    ad = lora.init(base, network.LAYERS, rank=4, alpha=4.0, seed=seed)
    rng = np.random.default_rng(seed + 100)
    ad.factors = {k: (a, rng.normal(0, 0.3, b.shape).astype(np.float32)) for k, (a, b) in ad.factors.items()}
    return ad


@pytest.fixture(scope="module")
def world(client, tmp_path_factory):  # noqa: F811
    path = network.create_fixture(tmp_path_factory.mktemp("models") / "detail_net_fixture.npz", 0)
    with session_scope() as db:
        bid = register_base_model(db, path, family="detail_net_fixture", version="1.0.0-test",
                                  license="generated test fixture", is_test_fixture=True).id
    chars, adapters = {}, {}
    for name in ("A", "B"):
        c = make_character(client, f"Test Subject {name}8 (stock footage fixture)")
        consent_all(client, c["id"])
        chars[name] = c
    base = network.load(path.read_bytes())
    with session_scope() as db:
        brec = db.get(BaseModelRecord, bid)
        for name, seed in (("A", 1), ("B", 2), ("A2", 3), ("B2", 4)):
            cid = chars[name[0]]["id"]
            adapters[name] = register_adapter(db, cid, brec, random_adapter(base, seed), is_test_fixture=True).id
    X = network.features(*np.random.default_rng(7).normal(0, 0.03, (2, 40, 40)).astype(np.float32))[0]
    yield {"base_id": bid, "path": path, "chars": chars, "adapters": adapters, "X": X}
    for c in client.get("/api/characters").json():  # leave the registry as we found it (empty)
        assert client.delete(f"/api/characters/{c['id']}", params={"confirm": c["display_name"]}).status_code == 200


def test_base_model_is_checksum_verified_immutable_and_read_only(world, tmp_path):
    lb = MANAGER.base(world["base_id"])
    with pytest.raises(ValueError):
        lb.weights["w1"][0, 0] = 1.0  # base arrays are read-only in memory
    v = MANAGER.verify_base(world["base_id"])
    assert v["file_sha256_ok"] and v["memory_unchanged"]
    assert not (world["path"].stat().st_mode & 0o222)  # file made read-only at registration
    # a modified file under a registered id is refused, and an id cannot be re-registered with other bytes
    copy = tmp_path / "copy.npz"
    shutil.copyfile(world["path"], copy)
    with session_scope() as db:
        mid = register_base_model(db, copy, family="detail_net_fixture", version="tamper-test", license="test",
                                  is_test_fixture=True).id
    copy.chmod(0o644)
    copy.write_bytes(copy.read_bytes()[:-8] + b"\x00" * 8)
    with pytest.raises(IsolationError, match="SHA-256"):
        AdapterManager().base(mid)
    with session_scope() as db, pytest.raises(IsolationError, match="immutable"):
        register_base_model(db, copy, family="detail_net_fixture", version="tamper-test", license="test", is_test_fixture=True)


def test_zero_influence_load_unload_delete_sequence(client, world):  # noqa: F811
    m = AdapterManager(lease_s=0)  # re-validate on every request
    bid, X, ads = world["base_id"], world["X"], world["adapters"]
    baseline = m.infer(bid, X)
    fp = m.base(bid).fingerprint
    out_a = m.infer(bid, X, ads["A"])
    assert not np.allclose(out_a, baseline)
    m.unload(ads["A"])
    assert np.array_equal(m.infer(bid, X), baseline)  # bit-identical after unloading A
    out_b = m.infer(bid, X, ads["B"])
    assert not np.allclose(out_b, out_a) and not np.allclose(out_b, baseline)
    assert np.array_equal(m.infer(bid, X), baseline)  # B loaded, base requests unaffected
    assert np.array_equal(m.infer(bid, X, ads["A"]), out_a)  # A reproducible, B not leaked into it
    # delete adapter A (disposable): weights gone from storage, no further access, others unaffected
    with session_scope() as db:
        key_a = db.get(AdapterRecord, ads["A"]).storage_key
    assert client.delete(f"/api/adapters/{ads['A']}").status_code == 200
    assert not get_storage().exists(key_a)
    with pytest.raises(IsolationError):
        m.infer(bid, X, ads["A"])
    assert np.array_equal(m.infer(bid, X, ads["B"]), out_b)
    assert np.array_equal(m.infer(bid, X), baseline)
    assert m.base(bid).fingerprint == fp and m.verify_base(bid)["memory_unchanged"]


def test_concurrent_requests_never_cross_talk(world):
    m = AdapterManager(lease_s=60)
    bid, X, ads = world["base_id"], world["X"], world["adapters"]
    choices = [None, ads["A2"], ads["B"], ads["B2"]]
    expected = {c: m.infer(bid, X, c) for c in choices}
    assert len({e.tobytes() for e in expected.values()}) == len(choices)
    rng = np.random.default_rng(0)
    plan = [choices[i] for i in rng.integers(0, len(choices), 200)]
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(lambda c: (c, m.infer(bid, X, c)), plan))
    assert all(np.array_equal(out, expected[c]) for c, out in results)
    assert m.verify_base(bid)["memory_unchanged"]


def test_revoked_training_consent_and_character_deletion_block_adapters(client, world):  # noqa: F811
    m = AdapterManager(lease_s=0)
    bid, X, ads, chars = world["base_id"], world["X"], world["adapters"], world["chars"]
    baseline = m.infer(bid, X)
    assert m.infer(bid, X, ads["B2"]) is not None
    cons = [c for c in client.get(f"/api/characters/{chars['B']['id']}/consents").json() if c["status"] == "active"]
    for c in cons:
        client.post(f"/api/consents/{c['id']}/revoke")
    with pytest.raises(IsolationError, match="consent"):
        m.infer(bid, X, ads["B2"])
    assert not any(a["character_id"] == chars["B"]["id"] for a in MANAGER.loaded())
    consent_all(client, chars["B"]["id"])
    MANAGER.infer(bid, X, ads["B2"])  # loaded in the shared manager again
    done = client.delete(f"/api/characters/{chars['B']['id']}", params={"confirm": chars["B"]["display_name"]}).json()
    assert done["status"] == "deleted"
    assert not any(a["character_id"] == chars["B"]["id"] for a in MANAGER.loaded())  # evicted from memory
    for name in ("B", "B2"):
        with pytest.raises(IsolationError):
            m.infer(bid, X, ads[name])
    assert get_storage().list_prefix(f"characters/{chars['B']['id']}/") == []
    assert np.array_equal(m.infer(bid, X), baseline)
    assert np.array_equal(m.infer(bid, X, ads["A2"]), AdapterManager().infer(bid, X, ads["A2"]))


@requires_face_models
@requires_testdata
def test_training_requires_rights_and_reports_fixture_runs_honestly(client, media, world, tmp_path, monkeypatch):  # noqa: F811
    import yaml

    from aevex.core.config import get_settings
    from aevex.ml.features import feature_status

    c = make_character(client, "Test Subject T (stock footage fixture)")
    cid = c["id"]
    consent_id = consent_all(client, cid)
    monkeypatch.setattr(get_settings(), "datasets_dir", tmp_path)

    def dataset(folder, intended_use, permissions):
        root = tmp_path / folder
        (root / "raw").mkdir(parents=True)
        items = []
        for i, session in enumerate(["s1", "s2", "s3", "s4", "s5", "s6"]):
            dst = root / "raw" / f"frame_{i}.jpg"
            dst.write_bytes(media["a_photo"].read_bytes())
            items.append({"path": f"raw/frame_{i}.jpg", "kind": "photo", "session": session, "license": "fixture licence",
                          "permissions": permissions, "recording_date": "1992-01-01", "styling": "natural"})
        (root / "manifest.yaml").write_text(yaml.safe_dump({
            "character": c["display_name"], "character_id": cid, "dataset": folder, "consent_id": consent_id,
            "intended_use": intended_use, "items": items}))
        r = client.post(f"/api/characters/{cid}/datasets/ingest", json={"folder": folder})
        assert r.status_code == 202, r.text
        assert wait(client, r.json()["job"]["id"])["status"] == "succeeded"
        return r.json()["dataset_id"]

    ref_only = dataset("ref_only", ["reference"], "reference")
    trainable = dataset("trainable", ["reference", "training"], "reference+training")
    req = {"base_model_id": world["base_id"], "training_rights": True, "likeness_rights": True,
           "attestation": "fixture: stock footage licensed for this infrastructure test", "train": {"epochs": 8}}
    url = f"/api/characters/{cid}/training-runs"
    assert client.post(url, json={**req, "dataset_id": trainable, "likeness_rights": False}).status_code == 403
    assert client.post(url, json={**req, "dataset_id": ref_only}).status_code == 403  # not licensed for training
    r = client.post(url, json={**req, "dataset_id": trainable})
    assert r.status_code == 202, r.text
    assert r.json()["run"]["is_test_fixture"] and "not an actor-specific" in r.json()["run"]["notice"]
    job = wait(client, r.json()["job"]["id"], timeout=600)
    run = client.get(url).json()[-1]
    assert run["is_test_fixture"] and run["metrics"]["history"]
    if run["status"] == "succeeded":
        assert job["status"] == "succeeded"
        assert run["metrics"]["best_val_loss"] < run["metrics"]["base_val_loss"]
        ads = client.get("/api/adapters", params={"character_id": cid}).json()
        assert len(ads) == 1 and ads[0]["is_test_fixture"] and ads[0]["training_run_id"] == run["id"]
    else:  # honest failure: nothing registered, the reason carries the numbers
        assert job["status"] == "failed" and "did not improve" in (run["error"] or "")
        assert client.get("/api/adapters", params={"character_id": cid}).json() == []
    assert get_storage().list_prefix(f"characters/{cid}/training/{run['id']}/")  # per-epoch checkpoints
    st = feature_status()
    assert st["reference.adapter"]["status"] == "unavailable" and "test fixtures" in st["reference.adapter"]["reason"]


def test_no_actor_is_hardcoded_anywhere_in_source():
    pattern = re.compile(r"rajini|kamal|haasan|hassan", re.I)
    roots = [REPO / "backend" / "aevex", REPO / "frontend" / "src", REPO / "frontend" / "app", REPO / "backend" / "scripts"]
    hits = []
    for root in roots:
        if not root.exists():
            continue
        for f in root.rglob("*"):
            if f.is_file() and f.suffix in {".py", ".ts", ".tsx", ".js", ".json", ".yaml", ".yml", ".toml", ".css", ".html"}:
                if pattern.search(f.read_text(errors="ignore")):
                    hits.append(str(f.relative_to(REPO)))
    assert hits == []
