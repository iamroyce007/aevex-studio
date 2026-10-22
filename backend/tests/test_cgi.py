"""Phase 10: CGI accessories — pose lock on real footage, head occlusion, locality, import, API."""

from __future__ import annotations

import io

import numpy as np
import pytest
from fastapi.testclient import TestClient

from aevex.ml.cgi.meshes import BUILTINS, EYE_L, EYE_R, TEMPLE, builtin, from_model
from aevex.ml.cgi.render import head_occludes, camera_in_canonical, lock_transform
from aevex.ml.face.pose import Camera, HeadPose, estimate_pose, project
from tests.conftest import TESTDATA, requires_face_models, requires_testdata


def _pose(yaw_deg: float, pitch_deg: float = 0.0) -> HeadPose:
    import cv2

    r = cv2.Rodrigues(np.array([np.deg2rad(pitch_deg), np.deg2rad(yaw_deg), 0.0]))[0]
    return HeadPose(cv2.Rodrigues(r)[0].reshape(3), np.array([0.0, 0.0, 55.0]), 0.0)


def test_builtins_are_sized_to_the_canonical_face():
    for name in BUILTINS:
        m = builtin(name)
        assert len(m.faces) > 500 and m.parts.shape == (len(m.faces),)
        width = np.ptp(m.vertices[:, 0])
        assert (14.0 < width < 17.0) if m.category != "hat" else (17.0 < width < 32.0), (name, width)


def test_far_temple_hides_behind_the_head_as_it_turns():
    m = builtin("glasses_classic")
    temple = m.faces[m.parts == TEMPLE].ravel()
    far = np.unique(temple[m.vertices[temple, 0] < 0])  # the subject's right temple
    near = np.unique(temple[m.vertices[temple, 0] > 0])
    front = _pose(0.0)
    turned = _pose(70.0)  # turned so the subject's right side faces away
    hidden_front = head_occludes(m.vertices[far], camera_in_canonical(front)).mean()
    hidden_far = head_occludes(m.vertices[far], camera_in_canonical(turned)).mean()
    hidden_near = head_occludes(m.vertices[near], camera_in_canonical(turned)).mean()
    assert hidden_front < 0.1 and hidden_far > 0.5 and hidden_near < 0.1, (hidden_front, hidden_far, hidden_near)


def test_lock_is_identity_when_tracked_points_match_the_model():
    from aevex.ml.face.mesh import canonical_mesh

    cam = Camera.approximate(1280, 720)
    pose = _pose(20.0, 5.0)
    lm, _ = project(canonical_mesh().vertices, pose, cam)
    m = lock_transform(pose, cam, np.column_stack([lm, np.zeros(len(lm))]))
    assert np.allclose(m[:, :2], np.eye(2), atol=0.02) and np.abs(m[:, 2]).max() < 3.0


def test_import_scales_a_model_to_the_face():
    import trimesh

    box = trimesh.creation.box(extents=(140.0, 45.0, 10.0))  # millimetres, as many exports are
    data = box.export(file_type="glb")
    m = from_model(data, "glb", "glasses")
    assert abs(np.ptp(m.vertices[:, 0]) - 14.4) < 0.05
    with pytest.raises(ValueError):
        from_model(b"not a model", "stl", "glasses")


@requires_testdata
@requires_face_models
def test_glasses_stay_locked_to_the_eyes_through_motion():
    """Pose-lock reprojection: the accessory frame's eye anchors land on the tracked eyes in every frame, without
    jitter (lens centres sit ~2 cm in front of the eyes, so they rightly show parallax as the head turns)."""
    from aevex.ml.face.tracker import FaceTracker
    from aevex.services.media_ingestion.probe import probe
    from aevex.services.transcoding.frames import FrameDecoder

    p = TESTDATA / "mixkit-44031.mp4"
    dec = FrameDecoder(p, probe(p), depth=8)
    cam = Camera.approximate(dec.width, dec.height)
    tracker, prior, errs, resid = FaceTracker(), None, [], []
    anchors = np.array([EYE_R, EYE_L])
    for fr in dec:
        obs = tracker.process(fr.index, fr.image)
        if obs:
            lm = obs[0].landmarks
            prior = estimate_pose(lm, cam, prior)
            lock = lock_transform(prior, cam, lm)
            uv, _ = project(anchors, prior, cam)
            uv = uv @ lock[:, :2].T + lock[:, 2]
            eyes = np.array([lm[[33, 133], :2].mean(0), lm[[263, 362], :2].mean(0)])
            iod = np.linalg.norm(eyes[1] - eyes[0])
            errs.append(np.linalg.norm(uv - eyes, axis=1).max() / iod)
            resid.append(((uv - eyes) / iod).ravel())
        if fr.index >= 60:
            break
    errs = np.array(errs)
    assert len(errs) > 40
    assert np.median(errs) < 0.04 and errs.max() < 0.08, (np.median(errs), errs.max())
    jitter = np.abs(np.diff(np.array(resid), axis=0)).max()
    assert jitter < 0.03, jitter  # the lock moves with the eyes, not on its own


@requires_testdata
@requires_face_models
def test_accessories_render_locally_and_through_the_api(media_dir):
    import cv2

    from tests.conftest import ff
    from aevex.ml.face.segmenter import head_crop_box, shared_segmenter
    from aevex.ml.face.tracker import FaceTracker
    from aevex.pipeline.graph import FaceFrame, has_stage_work, load_modules, process_face
    from aevex.schemas.edit import EditDocument
    from aevex.services.media_ingestion.probe import probe
    from aevex.services.transcoding.frames import FrameDecoder

    load_modules()
    p = TESTDATA / "mixkit-44031.mp4"
    dec = FrameDecoder(p, probe(p), depth=8)
    tracker = FaceTracker()
    for fr in dec:
        obs = tracker.process(fr.index, fr.image)
        if obs and fr.index >= 5:
            break
    img, o = fr.image, obs[0]
    seg = shared_segmenter().segment(img, head_crop_box(o.landmarks, img.shape[1], img.shape[0]))
    doc = EditDocument.model_validate({"accessories": [{"id": "a", "accessory_id": "sunglasses_wayfarer"}]})
    assert has_stage_work(doc, "cgi")
    out, ctx = process_face(img, FaceFrame(5, 0, o.landmarks, o.blendshapes), doc, seg, extras={}, stages=("cgi",))
    diff = np.abs(out.astype(int) - img.astype(int)).max(2) > 12
    eyes = o.landmarks[[33, 133, 263, 362], :2]
    iod = np.linalg.norm(eyes[:2].mean(0) - eyes[2:].mean(0))
    ys, xs = np.nonzero(diff)
    assert len(xs) > 500
    dist = np.hypot(xs - eyes[:, 0].mean(), ys - eyes[:, 1].mean()) / iod
    assert np.percentile(dist, 99) < 2.2  # glasses and their shadow, nowhere else
    # a person-specific accessory leaves other people alone
    other = EditDocument.model_validate({"accessories": [{"id": "a", "accessory_id": "hat_cap", "person": "p9"}]})
    out2, _ = process_face(img, FaceFrame(5, 0, o.landmarks, o.blendshapes), other, seg, extras={"person": "p1"}, stages=("cgi",))
    assert np.array_equal(out2, img)

    from aevex.main import create_app

    with TestClient(create_app()) as client:
        cat = client.get("/api/accessories").json()
        assert {a["id"] for a in cat} >= set(BUILTINS) and all(a["thumbnail"].startswith("data:image/png") for a in cat)
        import trimesh

        glb = trimesh.creation.cylinder(radius=110, height=90).export(file_type="glb")
        r = client.post("/api/accessories", files={"file": ("tophat.glb", io.BytesIO(glb), "model/gltf-binary")},
                        data={"name": "Top hat", "category": "hat"})
        assert r.status_code == 201, r.text
        hat = r.json()
        assert hat["category"] == "hat" and not hat["builtin"]
        assert client.post("/api/accessories", files={"file": ("x.txt", b"hello")}, data={"category": "hat"}).status_code == 415
        assert client.delete(f"/api/accessories/{hat['id']}").status_code == 204
        assert hat["id"] not in {a["id"] for a in client.get("/api/accessories").json()}
