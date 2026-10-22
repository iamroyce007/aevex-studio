"""Per-face processing graph: appearance nodes → (temporal correction layer) → geometry → CGI.

Every node receives a ``FaceContext`` that owns the face ROI (float32 BGR), lazily built region masks,
a *protect* mask (feature "preserve" + manual protect strokes) that limits every appearance edit, and
helpers for Lab/frequency work. Nodes only ever modify masked pixels; there is no global filtering.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from functools import cached_property

import cv2
import numpy as np

from aevex.ml.face.pose import HeadPose
from aevex.ml.face.regions import FaceRegions
from aevex.ml.face.segmenter import Segmentation
from aevex.ml.imaging import ops
from aevex.pipeline.keyframes import module_params
from aevex.schemas.edit import EditDocument


@dataclass
class FaceFrame:
    frame_index: int
    track: int
    landmarks: np.ndarray  # (478, 3) pixels in the frame being processed (temporally stabilised when rendering)
    blendshapes: np.ndarray
    pose: HeadPose | None = None
    presence: float = 1.0


@dataclass
class Node:
    id: str
    module: str
    stage: str  # appearance|geometry|cgi
    apply: Callable[["FaceContext", dict], None]
    needs_segmentation: bool = False
    active: Callable[[dict], bool] = lambda p: True
    sided: bool = False
    always: bool = False  # runs whenever its stage runs (e.g. the geometry solver), independent of doc modules


NODES: list[Node] = []
ORDER = [
    "skin_details", "marks", "under_eye", "age", "skin", "reference", "neck", "eyes", "eyebrows", "eyelashes", "hair",
    "face_geometry_appearance", "cheek_contour_appearance", "eye_reconstruction_appearance", "firmness_texture", "brush_local", "eyebrows_shape", "under_eye_geometry",
    "firmness_geometry", "reference_geometry", "face_geometry", "cheek_contour", "eye_reconstruction", "brush_lift", "geometry", "accessories",
]


def register_node(node: Node) -> Node:
    NODES[:] = [n for n in NODES if n.id != node.id] + [node]
    NODES.sort(key=lambda n: ORDER.index(n.id) if n.id in ORDER else len(ORDER))
    return node


class FaceContext:
    def __init__(self, frame: np.ndarray, face: FaceFrame, doc: EditDocument, seg: Segmentation | None = None,
                 extras: dict | None = None):
        self.frame = frame
        self.face = face
        self.doc = doc
        self.frame_index = face.frame_index
        self.regions = FaceRegions(frame.shape, face.landmarks, seg)
        self.regions.attach_image(frame)
        x0, y0, x1, y1 = self.regions.roi
        self.roi = (x0, y0, x1, y1)
        self.orig = ops.to_float(frame[y0:y1, x0:x1])
        self.work = self.orig.copy()
        self.iod = self.regions.iod_full
        self.lm = face.landmarks[:, :2] - np.array([x0, y0], np.float32)  # ROI-local full-res landmarks
        self.protect = np.zeros(self.regions.roi_shape, np.float32)
        self.extras = extras or {}
        self.applied: list[str] = []
        self.geometry: dict[str, np.ndarray] = {}  # control-point displacements contributed by nodes

    # -- params / masks -------------------------------------------------------------------
    def params(self, module: str, side: str | None = None) -> dict | None:
        return module_params(self.doc, module, self.frame_index, side)

    def mask(self, name: str) -> np.ndarray:
        return self.regions.full(name)

    def blend_shape(self, name: str) -> float:
        from aevex.ml.face.landmarker import _DEFAULT_NAMES

        bs = self.face.blendshapes
        return float(bs[_DEFAULT_NAMES.index(name)]) if bs is not None and len(bs) == 52 else 0.0

    @cached_property
    def skin_ref(self) -> dict:
        """Robust Lab statistics of this person's cheek skin (reference for tone corrections)."""
        lab = ops.bgr2lab(self.orig)
        m = self.mask("cheeks")
        if (m > 0.5).sum() < 20:
            m = self.mask("face_skin")
        sel = m > 0.5
        if sel.sum() < 10:
            return {"L": 60.0, "a": 12.0, "b": 15.0}
        return {"L": float(np.median(lab[..., 0][sel])), "a": float(np.median(lab[..., 1][sel])),
                "b": float(np.median(lab[..., 2][sel])), "L_std": float(lab[..., 0][sel].std())}

    # -- compositing ------------------------------------------------------------------------
    def commit(self, edited: np.ndarray, mask: np.ndarray, box: tuple[int, int, int, int] | None = None,
               respect_protect: bool = True) -> None:
        """Blend ``edited`` into the working ROI (optionally only inside ``box``) under ``mask``."""
        if box is None:
            box = (0, 0, self.work.shape[1], self.work.shape[0])
        x0, y0, x1, y1 = box
        m = mask
        if respect_protect:
            m = m * (1.0 - self.protect[y0:y1, x0:x1])
        self.work[y0:y1, x0:x1] = ops.feather_composite(self.work[y0:y1, x0:x1], edited, np.clip(m, 0, 1))

    def crop_box(self, mask: np.ndarray, pad_rel: float = 0.08) -> tuple[int, int, int, int] | None:
        return ops.bbox_of(mask, int(pad_rel * self.iod) + 2)

    def result(self) -> np.ndarray:
        out = self.frame.copy()
        x0, y0, x1, y1 = self.roi
        out[y0:y1, x0:x1] = ops.from_float(self.work, self.frame.dtype)
        return out


def nodes_for(doc: EditDocument, stage: str = "appearance") -> list[Node]:
    out = []
    for n in NODES:
        if n.stage != stage:
            continue
        if n.always:
            out.append(n)
            continue
        state = doc.modules.get(n.module)
        if state is None or not state.enabled:
            if n.module not in ("marks",) or not doc.features:
                continue
        out.append(n)
    return out


def needs_segmentation(doc: EditDocument) -> bool:
    return any(n.needs_segmentation for d in doc.edit_variants() for n in nodes_for(d, "appearance") + nodes_for(d, "geometry"))


def has_stage_work(doc: EditDocument, stage: str) -> bool:
    """True when a non-'always' node of ``stage`` is enabled (an always-node alone has nothing to do)."""
    if stage == "cgi" and any(a.enabled for a in doc.accessories):
        return True
    return any(not n.always for d in doc.edit_variants() for n in nodes_for(d, stage))


def process_face(frame: np.ndarray, face: FaceFrame, doc: EditDocument, seg: Segmentation | None = None,
                 extras: dict | None = None, stages: tuple[str, ...] = ("appearance",)) -> tuple[np.ndarray, FaceContext]:
    ctx = FaceContext(frame, face, doc, seg, extras)
    _build_protect(ctx)
    for stage in stages:
        for node in nodes_for(doc, stage):
            p = ctx.params(node.module) or {}
            if not node.active(p) and not (node.sided and any(
                    node.active(ctx.params(node.module, side) or {}) for side in ("left", "right"))):
                continue
            gate = _gate(ctx, node.module) if stage == "appearance" else None
            before = ctx.work.copy() if gate is not None else None
            node.apply(ctx, p)
            if gate is not None:
                ctx.work = before + (ctx.work - before) * gate[..., None]
            ctx.applied.append(node.id)
    return ctx.result(), ctx


def _gate(ctx: FaceContext, module: str) -> np.ndarray | None:
    """Combined manual-mask weight for a module's appearance effect (None = unrestricted)."""
    gate = None
    for hook in GATE_HOOKS:
        g = hook(ctx, module)
        if g is not None:
            gate = g if gate is None else gate * g
    return gate


def _build_protect(ctx: FaceContext) -> None:
    """Protected pixels: features in 'preserve' mode (or flagged protect) and manual protect strokes."""
    for hook in PROTECT_HOOKS:
        hook(ctx)


PROTECT_HOOKS: list[Callable[[FaceContext], None]] = []
GATE_HOOKS: list[Callable[[FaceContext, str], np.ndarray | None]] = []


def load_modules() -> None:
    """Import every node module so it registers itself."""
    import importlib

    for name in ("skin_details", "skin_marks", "under_eye", "transforms.skin", "transforms.age", "transforms.eyes",
                 "transforms.hair", "transforms.neck", "eyebrows", "eyelashes", "facial_firmness", "face_geometry", "cheek_contour", "eye_reconstruction", "brush", "geometry_deformation",
                 "face_deaging", "feature_tracking.masks", "cgi.node"):
        try:
            importlib.import_module(f"aevex.ml.{name}.node" if "." not in name else f"aevex.ml.{name}")
        except ModuleNotFoundError as exc:
            target = f"aevex.ml.{name}.node" if "." not in name else f"aevex.ml.{name}"
            if not (exc.name and target.startswith(exc.name)):
                raise


def resize_mask(m: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    return m if m.shape == shape else cv2.resize(m, (shape[1], shape[0]), interpolation=cv2.INTER_LINEAR)
