"""Phase 5 acceptance: every edit module is localized, mode-correct and keyframable."""

from __future__ import annotations

import numpy as np
import pytest

from tests.conftest import TESTDATA, requires_face_models, requires_testdata

from aevex.ml.face.segmenter import MultiClassSegmenter, head_crop_box
from aevex.ml.face.tracker import FaceTracker
from aevex.pipeline.graph import FaceFrame, load_modules, process_face
from aevex.pipeline.keyframes import evaluate, module_params
from aevex.schemas.edit import EditDocument
from aevex.services.media_ingestion.probe import probe
from aevex.services.transcoding.frames import FrameDecoder

pytestmark = [requires_face_models, requires_testdata]
load_modules()


@pytest.fixture(scope="module")
def face():
    p = TESTDATA / "mixkit-33539.mp4"
    tr = FaceTracker()
    for fr in FrameDecoder(p, probe(p)):
        obs = tr.process(fr.index, fr.image)
        if fr.index == 175:
            break
    img, o = fr.image, obs[0]
    seg = MultiClassSegmenter().segment(img, head_crop_box(o.landmarks, img.shape[1], img.shape[0]))
    return img, FaceFrame(175, 0, o.landmarks, o.blendshapes), seg


def run(face, modules):
    img, ff, seg = face
    out, ctx = process_face(img, ff, EditDocument.model_validate({"modules": modules}), seg)
    return img, out, ctx


def changed(img, out, thr=2):
    return np.abs(out.astype(np.int16) - img.astype(np.int16)).max(axis=2) > thr


def in_roi(ctx, mask):
    full = np.zeros(ctx.frame.shape[:2], np.float32)
    x0, y0, x1, y1 = ctx.roi
    full[y0:y1, x0:x1] = mask
    return full


def test_under_eye_is_local_and_visible(face):
    img, out, ctx = run(face, {"under_eye": {"params": {"puffiness": 90, "dark_circles": 80, "hollows": 80, "wrinkles": 80}}})
    ch = changed(img, out)
    zone = in_roi(ctx, np.maximum(ctx.mask("under_eye"), ctx.mask("orbital_contour")))
    assert ch.sum() > 500
    assert (ch & (zone < 0.01)).sum() / ch.sum() < 0.02  # >98% of changed pixels inside the under-eye zone
    eyes = in_roi(ctx, ctx.mask("eyes")) > 0.5
    assert (ch & eyes).sum() == 0  # eye opening (iris, sclera, lid motion) untouched


def test_skin_details_stay_on_skin_and_preserve_protects(face):
    params = {"pigmentation_mode": "remove", "dark_spots": 90, "post_acne_marks": 90, "redness": 60, "pores_mode": "reduce",
              "pores": 60, "uneven_texture": 50}
    img, out, ctx = run(face, {"skin_details": {"params": params}})
    ch = changed(img, out)
    skin = in_roi(ctx, ctx.mask("face_skin"))
    assert ch.sum() > 300 and (ch & (skin < 0.01)).sum() / ch.sum() < 0.02
    beard = in_roi(ctx, ctx.mask("facial_hair")) > 0.7
    assert (ch & beard).sum() / max(beard.sum(), 1) < 0.05  # facial hair is not retouched
    # 'preserve' pigmentation + aggressive pores: spots must be protected from the pore/texture filter
    keep = {**params, "pigmentation_mode": "preserve"}
    _, out2, ctx2 = run(face, {"skin_details": {"params": keep}})
    assert ctx2.protect.max() > 0.5


def test_keyframes_interpolate_per_frame():
    doc = EditDocument.model_validate({"modules": {"under_eye": {"params": {
        "puffiness": {"keyframes": [{"frame": 0, "value": 60}, {"frame": 100, "value": 40}]},
        "dark_circles": {"keyframes": [{"frame": 10, "value": 0, "interp": "hold"}, {"frame": 20, "value": 50}]}}}}})
    assert module_params(doc, "under_eye", 0)["puffiness"] == 60
    assert module_params(doc, "under_eye", 50)["puffiness"] == pytest.approx(50)
    assert module_params(doc, "under_eye", 500)["puffiness"] == 40
    assert module_params(doc, "under_eye", 15)["dark_circles"] == 0
    assert module_params(doc, "under_eye", 20)["dark_circles"] == 50
    assert evaluate(30.0, 7) == 30.0


def test_every_control_has_an_operation_or_explicit_status():
    """No slider without a real effect: each control's feature is implemented or explicitly labelled."""
    from aevex.ml.features import feature_status
    from aevex.schemas.controls import all_features

    status = feature_status()
    missing = [f for f in all_features() if f not in status]
    assert not missing, f"controls without an implementation or explicit status: {missing}"


def outside_share(ch, zone):
    return (ch & (zone < 0.01)).sum() / max(ch.sum(), 1)


def test_skin_retouch_stays_on_skin_and_keeps_pores(face):
    from aevex.ml.imaging import ops
    from aevex.ml.transforms import retouch

    img, out, ctx = run(face, {"skin": {"params": {"smoothing": 80, "blemish_reduction": 60, "pore_preservation": 70,
                                                    "highlight_preservation": 0}}})
    ch = changed(img, out)
    assert ch.sum() > 1000 and outside_share(ch, in_roi(ctx, ctx.mask("face_skin"))) < 0.02
    # mid band (blemish scale) drops; fine band (pores) mostly survives
    sel = ctx.mask("cheeks") > 0.8
    L0, L1 = ops.bgr2lab(ctx.orig)[..., 0], ops.bgr2lab(ctx.work)[..., 0]
    b0, b1 = retouch.split(L0, ctx.iod), retouch.split(L1, ctx.iod)
    assert b1.mid[sel].std() < 0.6 * b0.mid[sel].std()
    assert b1.fine[sel].std() > 0.6 * b0.fine[sel].std()


def test_skin_tone_covers_face_and_neck_together(face):
    img, out, ctx = run(face, {"skin": {"params": {"tone_warmth": 60, "tone_brightness": 30}}})
    ch = changed(img, out)
    zone = in_roi(ctx, np.maximum(ctx.mask("face_skin"), ctx.mask("neck")))
    assert outside_share(ch, zone) < 0.02
    assert (ch & (in_roi(ctx, ctx.mask("neck")) > 0.8)).sum() > 200  # the neck follows the face


def test_wrinkle_reduction_is_regional_and_directional(face):
    from aevex.ml.imaging import ops
    from aevex.ml.transforms import retouch

    def crease_energy(ctx, img_roi):
        L = ops.bgr2lab(img_roi)[..., 0]
        sel = ctx.mask("forehead") > 0.8
        return float((retouch.crease_depth(L, ctx.iod, 0.012) + retouch.crease_depth(L, ctx.iod, 0.03))[sel].mean())

    img, out, ctx = run(face, {"age": {"params": {"forehead": 90}}})
    ch = changed(img, out)
    assert ch.sum() > 300 and outside_share(ch, in_roi(ctx, ctx.mask("forehead"))) < 0.02
    base = crease_energy(ctx, ctx.orig)
    assert crease_energy(ctx, ctx.work) < 0.7 * base
    _, _, older = run(face, {"age": {"params": {"overall": 70}}})
    assert crease_energy(older, older.work) > base  # positive overall deepens existing lines


def test_eye_edits_stay_in_the_eye_opening(face):
    from aevex.ml.transforms.eyes import openness

    img, out, ctx = run(face, {"eyes": {"params": {"iris_color": "#3a8f5a", "iris_color_strength": 90, "whitening": 70}}})
    assert min(openness(ctx.lm, "R"), openness(ctx.lm, "L")) > 0.16
    ch = changed(img, out)
    assert ch.sum() > 100 and outside_share(ch, in_roi(ctx, ctx.mask("eyes"))) < 0.01
    iris = in_roi(ctx, ctx.mask("iris")) > 0.5
    assert (ch & iris).sum() > 0.3 * iris.sum()


def test_eye_edits_fade_out_when_the_lid_closes(face):
    img, ff, seg = face
    lm = ff.landmarks.copy()
    for up, lo in ((159, 145), (386, 374)):  # collapse both lid gaps to a blink
        mid = (lm[up] + lm[lo]) / 2
        lm[[up, lo]] = mid
    blink = FaceFrame(ff.frame_index, ff.track, lm, ff.blendshapes)
    out, ctx = process_face(img, blink, EditDocument.model_validate(
        {"modules": {"eyes": {"params": {"iris_color_strength": 100, "whitening": 100}}}}), seg)
    assert changed(img, out).sum() == 0


def test_hair_edits_stay_on_hair(face):
    img, out, ctx = run(face, {"hair": {"params": {"color": "#3b2a1f", "color_strength": 80, "grey_intensity": -60}}})
    ch = changed(img, out)
    hair = in_roi(ctx, ctx.mask("hair"))
    assert ch.sum() > 2000 and outside_share(ch, hair) < 0.01
    skin = in_roi(ctx, ctx.mask("face_skin")) > 0.8
    assert (ch & skin).sum() / max(skin.sum(), 1) < 0.02


def test_neck_retouch_stays_below_the_jaw(face):
    img, out, ctx = run(face, {"neck": {"params": {"wrinkle_reduction": 90, "smoothing": 70}}})
    ch = changed(img, out)
    assert ch.sum() > 200 and outside_share(ch, in_roi(ctx, ctx.mask("neck"))) < 0.01
    _, out0, _ = run(face, {"neck": {"params": {"wrinkle_reduction": 90, "rejuvenation": 0}}})
    assert changed(img, out0).sum() == 0  # rejuvenation is the master intensity


class _OneFaceAnalysis:
    """Minimal analysis stand-in: one track whose landmarks are given per frame (pixels)."""

    def __init__(self, frames: list[np.ndarray]):
        self.frames = frames
        self.frame_count = len(frames)

    def observation(self, frame, track):
        return frame if track == 0 else None

    def landmarks_px(self, i, w, h):
        return self.frames[i]


def _cheek_stroke(ctx, img, mode, side="R"):
    c = ctx.face.landmarks[205 if side == "R" else 425, :2]
    h, w = img.shape[:2]
    return {"id": f"s-{mode}", "frame": 0, "mode": mode, "radius": 0.12, "feather": 0.3,
            "points": [((c[0] - 8) / w, c[1] / h), ((c[0] + 8) / w, c[1] / h)]}


def _doc_with_masks(face, params, masks):
    from aevex.ml.feature_tracking.masks import anchor_document

    img, ff, _ = face
    doc = EditDocument.model_validate({"modules": {"skin": {"params": params, "masks": masks}}})
    anchor_document(doc, _OneFaceAnalysis([ff.landmarks]), img.shape[1], img.shape[0])
    return doc


def test_manual_masks_add_subtract_protect(face):
    load_modules()
    img, ff, seg = face
    params = {"smoothing": 90, "highlight_preservation": 0}
    ff0 = FaceFrame(0, 0, ff.landmarks, ff.blendshapes)
    _, _, ctx = run(face, {"skin": {"params": params}})
    r_cheek = in_roi(ctx, ctx.mask("cheeks")) * (np.arange(img.shape[1])[None, :] < ff.landmarks[1, 0])
    l_cheek = in_roi(ctx, ctx.mask("cheeks")) * (np.arange(img.shape[1])[None, :] > ff.landmarks[1, 0])
    sel_r, sel_l = r_cheek > 0.8, l_cheek > 0.8

    for mode in ("subtract", "add", "protect"):
        doc = _doc_with_masks(face, params, [_cheek_stroke(ctx, img, mode)])
        assert all(a.get("track") == 0 for a in doc.modules["skin"].masks[0].anchors)
        out, _ = process_face(img, ff0, doc, seg)
        ch = changed(img, out, thr=1)
        right, left = (ch & sel_r).mean() / sel_r.mean(), (ch & sel_l).mean() / sel_l.mean()
        if mode == "add":
            assert right > 0.1 and left < 0.02  # only the painted patch of the cheek is retouched
        else:
            assert right < 0.6 * left and left > 0.3  # painted cheek shielded, the other one retouched


def test_manual_mask_follows_the_face():
    """A stroke anchored on one frame is rebuilt from another frame's landmarks: it moves with the face."""
    from aevex.ml.feature_tracking.masks import anchor_document, stroke_mask
    from aevex.pipeline.graph import FaceContext

    p = TESTDATA / "mixkit-33539.mp4"
    tr = FaceTracker()
    lms = {}
    for fr in FrameDecoder(p, probe(p)):
        obs = tr.process(fr.index, fr.image)
        if fr.index in (100, 175) and obs:
            lms[fr.index] = (fr.image, obs[0].landmarks)
        if fr.index == 175:
            break
    (img_a, lm_a), (img_b, lm_b) = lms[100], lms[175]
    h, w = img_a.shape[:2]
    mole = lm_a[50, :2]  # a cheek point on frame A
    doc = EditDocument.model_validate({"modules": {"skin": {"params": {}, "masks": [
        {"id": "m", "frame": 0, "mode": "protect", "radius": 0.05, "points": [(mole[0] / w, mole[1] / h)]}]}}})
    anchor_document(doc, _OneFaceAnalysis([lm_a]), w, h)
    ctx = FaceContext(img_b, FaceFrame(175, 0, lm_b, None), doc)
    m = stroke_mask(ctx, doc.modules["skin"].masks[0])
    ys, xs = np.nonzero(m > 0.5)
    centre = np.array([xs.mean() + ctx.roi[0], ys.mean() + ctx.roi[1]])
    assert np.linalg.norm(centre - lm_b[50, :2]) < 0.03 * ctx.iod  # re-located on the same skin point


def test_temporal_stabilisation_reduces_edit_flicker():
    """Motion-compensated flicker of the correction layer is lower with stabilisation than without."""
    import io

    from aevex.pipeline.analysis_store import Analysis, AnalysisBuilder
    from aevex.pipeline.render import FrameEditor
    from aevex.ml.temporal.metrics import correction_flicker

    p = TESTDATA / "mixkit-33539.mp4"
    dec = FrameDecoder(p, probe(p), depth=8)
    tr, b, frames = FaceTracker(), AnalysisBuilder(dec.width, dec.height), []
    for fr in dec:
        b.add_frame(fr.time, fr.pts, 0.0)
        for o in tr.process(fr.index, fr.image):
            b.add_obs(fr.index, o.track_id, o.landmarks, o.presence, o.blendshapes, np.zeros(3), np.zeros(3), 0.0, 1.0)
        frames.append((fr.time, fr.image))
        if fr.index == 15:
            break
    with np.load(io.BytesIO(b.to_bytes())) as z:
        a = Analysis({k: z[k] for k in z.files})

    def flicker(stabilise, strength):
        doc = EditDocument.model_validate({"modules": {
            "skin": {"params": {"smoothing": 70}}, "age": {"params": {"forehead": 80}},
            "temporal": {"params": {"strength": strength, "landmark_smoothing": 50}}}})
        ed = FrameEditor(a, doc, dec.width, dec.height)
        outs, rois = [], []
        for t, img in frames:
            out, ctxs = ed.edit(img, t, stabilise=stabilise)
            outs.append(out)
            rois.append(ctxs[0].roi)
        return correction_flicker([f for _, f in frames], outs, rois)

    raw, stable = flicker(False, 0), flicker(True, 90)
    assert stable < 0.85 * raw, (raw, stable)
