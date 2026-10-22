"""Eye Reconstruction Studio: direction, iris kept, 3D behaviour, blinks, locality, visibility, reference, stability."""

from __future__ import annotations

import numpy as np
import pytest

from aevex.ml.eye_reconstruction.node import _points, visibility
from aevex.ml.face.landmarker import _DEFAULT_NAMES
from aevex.ml.face.mesh import canonical_mesh
from aevex.ml.periocular import fit as F
from aevex.pipeline.eyes import EyeShape
from aevex.pipeline.graph import FaceFrame, process_face
from aevex.schemas.edit import EditDocument
from tests.test_face_geometry import close, disp, frontal, grab, requires_face_models, requires_testdata, turned  # noqa: F401

pytestmark = [requires_face_models, requires_testdata]


def run(face, params, sides=None, blend=None, extras=None, stages=("appearance", "geometry")):
    img, ff, seg = face
    state = {"params": params}
    if sides:
        state.update(link_sides=False, **sides)
    if blend:
        b = np.array(ff.blendshapes, np.float32).copy()
        for k, v in blend.items():
            b[_DEFAULT_NAMES.index(k)] = v
        ff = FaceFrame(ff.frame_index, ff.track, ff.landmarks, b, ff.pose, ff.presence)
    doc = EditDocument.model_validate({"modules": {"eye_reconstruction": state}})
    return process_face(img, ff, doc, seg, extras=dict(extras or {}), stages=stages)


def outward(ctx, side):
    return -ctx.regions.ex if side == "R" else ctx.regions.ex


def test_zero_is_the_original(close):
    out, ctx = run(close, {})
    assert np.array_equal(out, close[0]) and "geometry_disp" not in ctx.extras


def test_spacing_moves_the_whole_eye_and_keeps_the_iris(close):
    _, ctx = run(close, {"naturalness": 0}, sides={"right": {"eye_spacing": 100}, "left": {}})
    P = _points("R")
    m, iris = disp(ctx, P["margin"]), disp(ctx, P["iris"])
    assert (m @ outward(ctx, "R")).mean() > 0.02 * ctx.iod
    # the eye moves as a unit: lids and iris together, the iris ring not stretched
    assert np.abs(iris.mean(0) - m.mean(0)).max() < 0.25 * np.linalg.norm(m.mean(0))
    assert np.linalg.norm(iris - iris.mean(0), axis=1).max() < 0.15 * np.linalg.norm(iris.mean(0))
    other = np.linalg.norm(disp(ctx, _points("L")["margin"]), axis=1).mean()
    assert other < 0.15 * np.linalg.norm(m.mean(0))  # the other eye stays


def test_inclination_raises_the_outer_corner(close):
    _, ctx = run(close, {"inclination": 100, "naturalness": 0})
    for side, (outer, inner) in {"R": (33, 133), "L": (263, 362)}.items():
        d = disp(ctx, [outer, inner]) @ ctx.regions.ey  # ey points down the face
        assert d[0] < -0.005 * ctx.iod and d[0] < d[1], side


def test_prominence_is_3d(frontal, turned):
    def size(face):
        _, ctx = run(face, {"eye_prominence": 100, "naturalness": 0})
        ids = _points("R")["margin"] + _points("L")["margin"]
        return np.linalg.norm(disp(ctx, ids), axis=1).max() / ctx.iod

    # forward from the front is nearly invisible; on a turned head it is a sideways shift
    assert size(turned) > 2.0 * size(frontal) and size(turned) > 0.01


def test_eyelid_opening_follows_blinks(close):
    _, ctx = run(close, {"eyelid_opening": -100, "naturalness": 0})
    up = _points("R")["up_lid"][2:5] + _points("L")["up_lid"][2:5]
    lowered = (disp(ctx, up) @ ctx.regions.ey).mean()
    assert lowered > 0.01 * ctx.iod  # the upper lid comes down
    _, blink = run(close, {"eyelid_opening": -100, "naturalness": 0}, blend={"eyeBlinkLeft": 1.0, "eyeBlinkRight": 1.0})
    if "geometry_disp" in blink.extras:
        assert abs((disp(blink, up) @ blink.regions.ey).mean()) < 0.15 * lowered  # a closed eye stays closed


def test_mouth_nose_and_background_stay(close):
    from aevex.ml.face import mesh as M

    img = close[0]
    out, ctx = run(close, {k: 100 for k in ("eye_prominence", "eye_spacing", "upper_lid_fullness", "lower_lid_fullness",
                                            "brow_ridge", "orbital_contour")} | {"naturalness": 0})
    assert np.linalg.norm(disp(ctx, M.LIPS_OUTER), axis=1).max() < 0.01 * ctx.iod
    assert np.linalg.norm(disp(ctx, [1, 4]), axis=1).max() < 0.02 * ctx.iod
    lm = ctx.face.landmarks[:468, :2]
    yy, xx = np.mgrid[0:img.shape[0], 0:img.shape[1]]
    centre, half = lm.mean(0), np.ptp(lm, axis=0).max() / 2
    far = np.hypot(xx - centre[0], yy - centre[1]) > half + 0.8 * ctx.iod
    assert np.array_equal(out[far], img[far])


def test_an_eye_turned_away_fades_out():
    a = np.radians(70)
    r = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
    assert visibility(np.eye(3), "R") > 0.9 and visibility(np.eye(3), "L") > 0.9
    v = sorted([visibility(r, "R"), visibility(r, "L")])
    assert v[0] == 0.0 and v[1] > 0.5  # the far eye is never drawn through the nose


class _Fits:
    def __init__(self, shape):
        self.shape = shape

    def get(self, track):
        return self.shape


def _shapes(change):
    C = canonical_mesh().vertices[F.VERTS].astype(np.float64)
    vid = EyeShape(C.copy(), np.full(C.shape, 0.05))
    ref = C.copy()
    change(ref)
    return {"p": EyeShape(ref, np.full(C.shape, 0.05))}, _Fits(vid)


def test_reference_moves_soft_tissue_toward_the_profile(close):
    def fuller_lower_lids(X):  # synthetic profile: fuller lower lids (forward, canonical +Z)
        for side in "RL":
            for v in F.GROUPS[side]["lower1"][3:6] + F.GROUPS[side]["lower2"][3:6]:
                X[F.IDX[v], 2] += 0.15
                X[F.IDX[v], 1] -= 0.08

    shapes, fits = _shapes(fuller_lower_lids)
    p = {"age_profile": "p", "reference_influence": 100, "naturalness": 0}
    _, ctx = run(close, p, extras={"eye_shapes": shapes, "eye_video": fits})
    moved = np.linalg.norm(disp(ctx, _points("R")["lower_full"] + _points("L")["lower_full"]), axis=1).mean()
    assert moved > 0.005 * ctx.iod
    _, none = run(close, {**p, "reference_influence": 0}, extras={"eye_shapes": shapes, "eye_video": fits})
    assert "geometry_disp" not in none.extras


def test_reference_never_changes_spacing(close):
    def wider(X):  # a profile whose eyes sit further apart (lens, noise or a different person): not followed
        for side, sign in (("R", -1), ("L", 1)):
            G = F.GROUPS[side]
            for v in set(G["upper"] + G["lower"]):
                X[F.IDX[v], 0] += sign * 0.3

    shapes, fits = _shapes(wider)
    _, ctx = run(close, {"age_profile": "p", "reference_influence": 100, "naturalness": 0},
                 extras={"eye_shapes": shapes, "eye_video": fits})
    if "geometry_disp" in ctx.extras:
        for side in "RL":
            m = disp(ctx, _points(side)["margin"]).mean(0)
            assert abs(m @ outward(ctx, side)) < 0.004 * ctx.iod, side


def test_eye_edit_is_stable_across_a_short_clip():
    import io

    from aevex.ml.face.tracker import FaceTracker
    from aevex.pipeline.analysis_store import Analysis, AnalysisBuilder
    from aevex.pipeline.render import FrameEditor
    from aevex.services.media_ingestion.probe import probe
    from aevex.services.transcoding.frames import FrameDecoder
    from tests.conftest import TESTDATA

    p = TESTDATA / "mixkit-44031.mp4"
    dec = FrameDecoder(p, probe(p), depth=8)
    tr, b, frames = FaceTracker(), AnalysisBuilder(dec.width, dec.height), []
    for fr in dec:
        b.add_frame(fr.time, fr.pts, 0.0)
        for o in tr.process(fr.index, fr.image):
            b.add_obs(fr.index, o.track_id, o.landmarks, o.presence, o.blendshapes, np.zeros(3), np.zeros(3), 0.0, 1.0)
        frames.append((fr.time, fr.image))
        if fr.index == 24:
            break
    with np.load(io.BytesIO(b.to_bytes())) as z:
        a = Analysis({k: z[k] for k in z.files})
    doc = EditDocument.model_validate({"modules": {"eye_reconstruction": {"params": {"eye_spacing": 80, "naturalness": 0}}}})
    ed = FrameEditor(a, doc, dec.width, dec.height)
    rel = []
    for t, img in frames:
        _, ctxs = ed.edit(img, t)
        c = ctxs[-1]
        rel.append(np.linalg.norm(disp(c, [33, 263]), axis=1).mean() / c.iod)
    rel = np.array(rel)
    assert rel.mean() > 0.01 and rel.std() / rel.mean() < 0.1  # same edit on every frame: no pulsing
    assert ed.extras["eye_video"].get(0) is not None  # this person's own eye shape was fitted from the video


@pytest.mark.parametrize("key", ["upper_lid_fullness", "eye_depth", "lower_lid_fullness"])
def test_soft_tissue_controls_also_change_the_light(close, key):
    img = close[0]
    out, _ = run(close, {key: 100, "naturalness": 0}, stages=("appearance",))
    changed = np.abs(out.astype(int) - img.astype(int)).max(2) > 1
    assert changed.sum() > 100


def test_evaluation_catches_iris_pulsing_and_delayed_blinks():  # synthetic landmark sequences
    from aevex.pipeline.evaluation import checks, eye_metrics

    C = canonical_mesh().vertices[:, :2] * [40, -40] + [500, 400]
    rng = np.random.default_rng(0)
    iris = {468: (C[[33, 133]].mean(0)), 473: (C[[263, 362]].mean(0))}

    def frame(open_, iris_r=6.0):
        lm = np.vstack([C, np.zeros((10, 2))]) + rng.normal(0, 0.15, (478, 2))
        for top, bottom in ((159, 145), (386, 374)):
            mid = (C[top] + C[bottom]) / 2
            lm[top], lm[bottom] = mid + (C[top] - mid) * open_, mid + (C[bottom] - mid) * open_
        for c, ring in ((468, [469, 470, 471, 472]), (473, [474, 475, 476, 477])):
            lm[c] = iris[c]
            lm[ring] = iris[c] + iris_r * np.array([[1, 0], [0, 1], [-1, 0], [0, -1]])
        return lm

    blink = [1.0] * 10 + [0.6, 0.15, 0.6] + [1.0] * 10
    orig = [frame(o) for o in blink]
    m = eye_metrics(orig, [frame(o) for o in blink])
    assert m["blink_correlation"] > 0.95 and m["eye_shape_jitter"] < 1.3 and checks(m)["iris_size_jitter"]["ok"]
    pulsing = eye_metrics(orig, [frame(o, 6.0 + 0.8 * (i % 2)) for i, o in enumerate(blink)])
    assert not checks(pulsing)["iris_size_jitter"]["ok"]
    late = eye_metrics(orig, [frame(o) for o in blink[3:] + [1.0] * 3])  # the blink arrives three frames late
    assert not checks(late)["blink_correlation"]["ok"]


def test_lashes_travel_with_the_lid(close):
    from aevex.ml.eye_reconstruction.node import lash_tips

    _, ctx = run(close, {"eyelid_opening": -100, "naturalness": 0})
    P = _points("R")
    tips, _ = lash_tips(ctx.lm, P, ctx.iod)
    d = ctx.extras["geometry_disp"]
    at = lambda pts: d[np.round(pts[:, 1]).astype(int), np.round(pts[:, 0]).astype(int)]  # noqa: E731
    lid, tip = disp(ctx, P["up_lid"])[2:5], at(tips)[2:5]
    assert np.linalg.norm(lid, axis=1).mean() > 0.005 * ctx.iod
    assert np.linalg.norm(tip - lid, axis=1).mean() < 0.35 * np.linalg.norm(lid, axis=1).mean()  # not stretched


def test_the_nose_stays_when_a_turned_eye_moves(turned):
    _, ctx = run(turned, {"eye_prominence": 100, "eye_spacing": -100, "naturalness": 0})
    eye = np.linalg.norm(disp(ctx, _points("R")["margin"] + _points("L")["margin"]), axis=1).max()
    nose = np.linalg.norm(disp(ctx, [168, 6, 197, 195]), axis=1).max()
    assert eye > 0.01 * ctx.iod and nose < 0.25 * eye


def test_video_vs_profile_suggests_under_eye_values_only_beyond_uncertainty():  # synthetic property values
    from aevex.pipeline.eyes import video_vs_profile

    def props(lower, trough, spacing):
        return {"lower_lid_fullness.R": {"value": lower, "std": 0.3, "estimated": True},
                "tear_trough.R": {"value": trough, "std": 0.3, "estimated": True},
                "eye_spacing": {"value": spacing, "std": 0.5, "estimated": True}}

    c = video_vs_profile(props(3.0, -2.0, 40.0), props(1.0, -0.5, 40.2))
    assert c["under_eye"] == {"puffiness": 50, "hollows": 38}
    assert c["properties"]["eye_spacing"]["z"] is not None and abs(c["properties"]["eye_spacing"]["z"]) < 2
    assert video_vs_profile(props(1.2, -0.6, 40.0), props(1.0, -0.5, 40.0))["under_eye"] == {}
