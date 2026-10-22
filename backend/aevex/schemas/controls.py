"""Control registry: every editor control, its range/default, and the feature implementing it.

This is the contract between UI and processing. The frontend renders inspectors from it; the
EditDocument validates against it; ``tests/test_controls.py`` asserts each control's feature has a
registered operation (or is explicitly unavailable), so no slider exists without a real effect.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

MODES = ["remove", "reduce", "preserve", "enhance", "reference_match"]


@dataclass
class Control:
    id: str
    label: str
    kind: str = "slider"  # slider|bipolar|color|select|toggle|number|profile
    min: float = 0
    max: float = 100
    default: float | str | bool = 0
    feature: str = ""
    group: str = ""
    keyframable: bool = True
    options: list[str] = field(default_factory=list)
    unit: str = ""
    help: str = ""


def S(id, label, feature, group="", default=0, help="", **kw) -> Control:  # noqa: N802 - terse registry DSL
    return Control(id, label, "slider", 0, 100, default, feature, group, help=help, **kw)


def B(id, label, feature, group="", default=0, lo=-100, hi=100, help="", **kw) -> Control:  # noqa: N802
    return Control(id, label, "bipolar", lo, hi, default, feature, group, help=help, **kw)


def C(id, label, feature, group="", default="#6b4a2b", **kw) -> Control:  # noqa: N802
    return Control(id, label, "color", default=default, feature=feature, group=group, keyframable=False, **kw)


def M(id, label, feature, group="", default="reduce", **kw) -> Control:  # noqa: N802
    return Control(id, label, "select", default=default, feature=feature, group=group, keyframable=False, options=MODES, **kw)


@dataclass
class Module:
    id: str
    label: str
    panel: str  # core|advanced|reference|voice|output
    controls: list[Control]
    description: str = ""
    sided: bool = False  # independent left/right parameter sets (eyebrows)


def _brow_controls() -> list[Control]:
    g = "Eyebrows"
    return [
        S("thickness", "Thickness", "eyebrows.density", g),
        S("density", "Density", "eyebrows.density", g),
        S("sparse_fill", "Sparse-area filling", "eyebrows.density", g),
        S("tail_reconstruction", "Tail reconstruction", "eyebrows.density", g),
        B("length", "Length", "eyebrows.shape", g),
        B("arch", "Arch", "eyebrows.shape", g),
        B("lift", "Shape lift", "eyebrows.shape", g),
        S("symmetry", "Symmetry", "eyebrows.shape", g),
        C("color", "Color", "eyebrows.color", g, default="#2b1d14"),
        S("color_strength", "Color strength", "eyebrows.color", g),
        S("grey_recolor", "Grey eyebrow recolouring", "eyebrows.color", g),
        S("strand_preservation", "Strand preservation", "eyebrows.density", g, default=80),
        S("reference_match", "Historical match", "reference.micro_detail", g),
    ]


MODULES: list[Module] = [
    Module("skin", "Skin", "core", [
        S("smoothing", "Skin smoothing", "skin.retouch", "Texture"),
        S("pore_preservation", "Pore preservation", "skin.retouch", "Texture", default=70),
        S("texture_enhancement", "Texture enhancement", "skin.retouch", "Texture"),
        S("blemish_reduction", "Blemish reduction", "skin.retouch", "Texture"),
        S("dark_circles", "Under-eye dark circles", "skin.retouch", "Tone"),
        S("pigmentation", "Pigmentation correction", "skin.retouch", "Tone"),
        B("tone_warmth", "Skin warmth", "skin.tone", "Tone"),
        B("tone_brightness", "Skin brightness", "skin.tone", "Tone"),
        B("tone_saturation", "Skin saturation", "skin.tone", "Tone"),
        S("highlight_preservation", "Natural highlights", "skin.retouch", "Texture", default=70),
    ], "Frequency-separated, mask-limited retouching. No global blur."),
    Module("age", "Wrinkles & Age", "core", [
        S("forehead", "Forehead wrinkles", "age.wrinkles", "Regions"),
        S("crows_feet", "Crow's feet", "age.wrinkles", "Regions"),
        S("smile_lines", "Smile lines", "age.wrinkles", "Regions"),
        S("nasolabial", "Nasolabial folds", "age.wrinkles", "Regions"),
        S("under_eye", "Under-eye wrinkles", "age.wrinkles", "Regions"),
        S("cheek_texture", "Cheek texture", "age.wrinkles", "Regions"),
        B("overall", "Overall age appearance", "age.overall", "Global", help="Negative = younger. Texture-based; not a biological age model."),
        S("generative_refinement", "Generative refinement", "generative.refinement", "Global"),
    ]),
    Module("eyes", "Eyes", "core", [
        C("iris_color", "Iris color", "eyes.iris", "Iris", default="#4a7bd0"),
        S("iris_color_strength", "Iris color strength", "eyes.iris", "Iris"),
        B("iris_brightness", "Iris brightness", "eyes.iris", "Iris"),
        S("contrast", "Eye contrast", "eyes.clarity", "Eye"),
        S("whitening", "Eye whitening", "eyes.sclera", "Eye"),
        S("under_eye_shadows", "Under-eye shadows", "under_eye.tone", "Eye"),
        S("refinement", "Eye-region refinement", "eyes.clarity", "Eye"),
    ]),
    Module("hair", "Hair", "core", [
        C("color", "Hair color", "hair.recolor", "Color", default="#3b2a1f"),
        S("color_strength", "Color strength", "hair.recolor", "Color"),
        B("grey_intensity", "Grey hair intensity", "hair.grey", "Color", help="Negative removes grey, positive adds it."),
        B("shine", "Hair shine", "hair.finish", "Finish"),
        B("texture", "Hair texture", "hair.finish", "Finish"),
        S("density", "Hair density", "hair.density", "Experimental"),
        B("hairline", "Hairline adjustment", "hair.hairline", "Experimental"),
        Control("hairstyle", "Hairstyle replacement", "select", default="none", feature="hair.hairstyle_replacement",
                group="Experimental", keyframable=False, options=["none"]),
    ]),
    Module("neck", "Neck", "core", [
        S("wrinkle_reduction", "Neck wrinkle reduction", "neck.retouch"),
        S("smoothing", "Neck skin smoothing", "neck.retouch"),
        S("texture_preservation", "Texture preservation", "neck.retouch", default=70),
        S("pigmentation", "Neck pigmentation", "neck.retouch"),
        S("rejuvenation", "Rejuvenation intensity", "neck.retouch", default=100),
    ], "Neck masks come from body-skin segmentation below the jawline, not face landmarks."),
    Module("under_eye", "Under Eyes", "advanced", [
        S("puffiness", "Puffiness / bags", "under_eye.relief", "Under Eyes"),
        S("dark_circles", "Dark circles (pigment)", "under_eye.tone", "Under Eyes"),
        S("shadow_correction", "Shadow correction (geometry)", "under_eye.tone", "Under Eyes"),
        S("hollows", "Tear-trough hollows", "under_eye.relief", "Under Eyes"),
        S("wrinkles", "Under-eye wrinkles", "under_eye.creases", "Under Eyes"),
        S("fine_creases", "Fine creases", "under_eye.creases", "Under Eyes"),
        S("pigmentation", "Under-eye pigmentation", "under_eye.tone", "Under Eyes"),
        B("texture", "Under-eye skin texture", "under_eye.creases", "Under Eyes"),
        S("crows_feet", "Crow's feet", "under_eye.creases", "Under Eyes"),
        S("orbital_contour", "Lower orbital contour", "under_eye.relief", "Under Eyes"),
        S("tightening", "Lower eyelid tightening", "geometry.deformation", "Under Eyes"),
        S("reference_match", "Historical match", "reference.micro_detail", "Under Eyes"),
    ], "Separates pigment (chromatic) from geometric shadow (achromatic) before correcting."),
    Module("skin_details", "Skin Details", "advanced", [
        M("acne_mode", "Active acne mode", "skin_details.acne", "Acne"),
        S("acne", "Active acne", "skin_details.acne", "Acne"),
        M("scars_mode", "Scars mode", "skin_details.scars", "Scars"),
        S("scars_ice_pick", "Ice-pick scars", "skin_details.scars", "Scars"),
        S("scars_boxcar", "Boxcar scars", "skin_details.scars", "Scars"),
        S("scars_rolling", "Rolling scars", "skin_details.scars", "Scars"),
        M("pigmentation_mode", "Pigmentation mode", "skin_details.pigmentation", "Pigmentation"),
        S("post_acne_marks", "Post-acne pigmentation", "skin_details.pigmentation", "Pigmentation"),
        S("dark_spots", "Dark spots / age spots", "skin_details.pigmentation", "Pigmentation"),
        S("redness", "Redness", "skin_details.pigmentation", "Pigmentation"),
        S("discoloration", "Minor discoloration", "skin_details.pigmentation", "Pigmentation"),
        M("pores_mode", "Pores mode", "skin_details.texture", "Pores"),
        S("pores", "Enlarged pores", "skin_details.texture", "Pores"),
        S("uneven_texture", "Uneven texture", "skin_details.texture", "Pores"),
        S("bumps", "Small bumps", "skin_details.texture", "Pores"),
        S("texture_preservation", "Texture preservation", "skin_details.texture", "Pores", default=80),
        S("reference_match", "Historical match", "reference.micro_detail", "Pores"),
    ], "Localized defect maps + texture-preserving reconstruction; never a global blur."),
    Module("marks", "Marks", "advanced", [
        Control("protect_identity", "Protect identity-defining marks", "toggle", default=True, feature="marks.tracking", keyframable=False),
        M("moles_mode", "Moles", "marks.editing", "Marks", default="preserve"),
        M("warts_mode", "Warts / skin tags", "marks.editing", "Marks", default="reduce"),
        M("freckles_mode", "Freckles", "marks.editing", "Marks", default="preserve"),
        M("birthmarks_mode", "Birthmarks", "marks.editing", "Marks", default="preserve"),
        M("spots_mode", "Spots / small imperfections", "marks.editing", "Marks", default="reduce"),
        S("amount", "Default amount", "marks.editing", "Marks", default=80),
    ], "Each detected mark has a persistent ID and its own mode; see the marks list."),
    Module("eyebrows", "Eyebrows", "advanced", _brow_controls(), sided=True),
    Module("eyelashes", "Eyelashes", "advanced", [
        S("upper_darkness", "Upper darkness", "eyelashes.lashline", "Upper"),
        S("upper_definition", "Upper definition", "eyelashes.lashline", "Upper"),
        S("upper_density", "Upper density", "eyelashes.strands", "Upper"),
        S("upper_length", "Upper length", "eyelashes.strands", "Upper"),
        S("upper_curl", "Upper curl", "eyelashes.strands", "Upper"),
        S("lower_darkness", "Lower darkness", "eyelashes.lashline", "Lower"),
        S("lower_density", "Lower density", "eyelashes.strands", "Lower"),
        S("lower_length", "Lower length", "eyelashes.strands", "Lower"),
        S("sparse_reconstruction", "Sparse lash reconstruction", "eyelashes.strands", "Lower"),
    ]),
    Module("firmness", "Skin Firmness", "advanced", [
        S("nasolabial_folds", "Nasolabial folds", "firmness.texture", "Folds & volume"),
        S("marionette_lines", "Marionette lines", "firmness.texture", "Folds & volume"),
        S("jowl_shadows", "Jowl shadows", "firmness.texture", "Folds & volume"),
        S("volume", "Facial volume (light)", "firmness.texture", "Folds & volume"),
        S("loose_skin", "Loose skin texture", "firmness.texture", "Folds & volume"),
        S("cheek_lift", "Cheek lift", "geometry.deformation", "Contour"),
        S("jowls", "Jowl tightening", "geometry.deformation", "Contour"),
        S("jawline", "Jawline definition", "geometry.deformation", "Contour"),
        S("lower_face", "Lower-face lift", "geometry.deformation", "Contour"),
        S("double_chin", "Double-chin adjustment", "geometry.deformation", "Contour"),
        S("neck_tightening", "Neck tightening", "geometry.deformation", "Contour"),
        S("brow_lift", "Brow-area lift", "geometry.deformation", "Contour"),
        S("contour_refinement", "Contour refinement", "geometry.deformation", "Contour"),
        S("generative_refinement", "Generative texture refinement", "generative.refinement", "Contour"),
    ], "Texture refinement and geometry reshaping are separate systems; geometry is bounded and expression-aware."),
    Module("face_geometry", "Face Geometry", "geometry", [
        Control("mode", "Mode", "select", default="hybrid", feature="geometry.face_shape", group="Mode", keyframable=False,
                options=["hybrid", "geometry", "appearance"],
                help="Geometry warps the shape; Appearance changes light/shadow only; Hybrid combines both."),
        B("chin_width", "Chin width", "geometry.face_shape", "Chin"),
        B("chin_length", "Chin length", "geometry.face_shape", "Chin"),
        B("chin_projection", "Chin projection", "geometry.face_shape", "Chin", help="Forward/back; visible as the head turns."),
        B("chin_roundness", "Chin roundness", "geometry.face_shape", "Chin", help="Negative = rounded, positive = angular."),
        S("chin_taper", "Chin taper", "geometry.face_shape", "Chin"),
        S("chin_symmetry", "Chin symmetry", "geometry.face_shape", "Chin"),
        B("chin_cleft", "Chin cleft depth", "geometry.face_volume", "Chin"),
        B("chin_jaw_transition", "Chin-to-jaw transition", "geometry.face_shape", "Chin", help="Negative = soft, positive = defined."),
        B("lower_face_width", "Lower-face width", "geometry.face_shape", "Chin"),
        B("v_square", "V-shape ↔ square", "geometry.face_shape", "Chin", help="Negative = V-shaped, positive = square."),
        B("cheekbone_width", "Cheekbone width", "geometry.face_shape", "Cheekbones"),
        B("cheekbone_height", "Cheekbone height", "geometry.face_shape", "Cheekbones"),
        B("cheekbone_prominence", "Cheekbone prominence", "geometry.face_volume", "Cheekbones"),
        B("cheekbone_projection", "Cheekbone projection", "geometry.face_shape", "Cheekbones"),
        B("cheek_fullness", "Cheek fullness", "geometry.face_volume", "Cheeks"),
        B("midface_volume", "Midface volume", "geometry.face_volume", "Cheeks"),
        B("hollow_cheeks", "Hollow cheeks", "geometry.face_volume", "Cheeks", help="Negative fills hollows, positive deepens them."),
        B("buccal_fullness", "Buccal fullness", "geometry.face_shape", "Cheeks"),
        S("cheek_symmetry", "Cheek symmetry", "geometry.face_shape", "Cheeks"),
        B("cheek_contour", "Cheek contour definition", "geometry.face_volume", "Cheeks"),
        S("volume_restoration", "Age-related volume restoration", "geometry.face_volume", "Cheeks"),
        S("sagging_reduction", "Cheek sagging reduction", "geometry.face_shape", "Cheeks"),
        S("geometry_strength", "Geometry strength", "geometry.face_shape", "Advanced", default=100),
        S("identity_preservation", "Identity preservation", "geometry.face_shape", "Advanced", default=70,
          help="Caps how far any point may move."),
        S("reference_match", "Reference matching", "geometry.reference_match", "Advanced",
          help="Moves the jaw/chin/cheek contour toward the selected age profile's measured frontal contour."),
        S("temporal_stabilization", "Temporal stabilization", "temporal.stabilizer", "Advanced", default=70),
    ], "Shape (warp) and volume (light/shadow) edits on the tracked 3D-aware mesh. Eyes, lips and nose are pinned.",
       sided=True),
    Module("cheek_contour", "Face Fat & Contouring", "geometry", [
        B("cheek_fat", "Overall cheek fat", "geometry.cheek_contour", "Fullness", help="Negative reduces fullness; the cheekbones stay."),
        B("buccal", "Buccal fullness", "geometry.cheek_contour", "Fullness", help="Between the cheekbone and the jaw."),
        B("midface", "Midface fullness", "geometry.cheek_contour", "Fullness"),
        B("lower_cheek", "Lower-cheek fullness", "geometry.cheek_contour", "Fullness"),
        B("puffiness", "Facial puffiness", "geometry.cheek_contour", "Fullness"),
        S("cheekbone_definition", "Cheekbone definition", "geometry.cheek_contour", "Definition"),
        S("jawline_definition", "Jawline definition", "geometry.cheek_contour", "Definition"),
        S("face_slim", "Overall face fat reduction", "geometry.cheek_contour", "Lower face",
          help="Reduces every region below together: cheeks, jowls, chin, double chin and neck."),
        B("jowl_fat", "Jowl fat", "geometry.cheek_contour", "Lower face", help="Negative slims the jowls over the jaw line."),
        B("chin_fat", "Chin fat", "geometry.cheek_contour", "Lower face", help="Negative slims the soft chin pad; the chin bone stays."),
        S("double_chin", "Double chin reduction", "geometry.cheek_contour", "Lower face",
          help="Compresses the tissue under the chin into the jaw edge, smooths the fold and shades a defined jaw."),
        S("neck_fat", "Neck fat reduction", "geometry.cheek_contour", "Lower face", help="Narrows the upper neck below the jaw angles."),
        S("naturalness", "Naturalness", "geometry.cheek_contour", "Advanced", default=60,
          help="Higher values soften strong settings and cap how far any point moves."),
    ], "Region-wise facial fat: cheeks, jowls, chin, double chin and neck, with cheekbone and jawline definition. "
       "An appearance approximation from landmarks, not a fat measurement.", sided=True),
    Module("eye_reconstruction", "Eye Reconstruction", "geometry", [
        Control("age_profile", "Eye reference (age profile)", "profile", default="", feature="geometry.eye_reconstruction",
                group="Reference", keyframable=False,
                help="Uses the profile's multi-reference eye model. Only age-related soft tissue follows it; spacing and tilt never do."),
        S("reference_influence", "Reference influence", "geometry.eye_reconstruction", "Reference",
          help="How far toward the profile's eyes, weighted by how confident each part of its eye model is."),
        B("eye_prominence", "Eye prominence", "geometry.eye_reconstruction", "Geometry",
          help="Moves the eye forward or back in 3D: subtle from the front, visible as the head turns."),
        B("eye_depth", "Eye depth (deep-set)", "geometry.eye_reconstruction", "Geometry"),
        B("eye_spacing", "Eye spacing", "geometry.eye_reconstruction", "Geometry"),
        B("inclination", "Eye inclination", "geometry.eye_reconstruction", "Geometry", help="Positive raises the outer corner."),
        B("eyelid_opening", "Eyelid opening", "geometry.eye_reconstruction", "Geometry",
          help="Blinks still close fully. Opening is limited: what was under the lid was never filmed."),
        B("upper_lid_fullness", "Upper-eyelid fullness", "geometry.eye_reconstruction", "Geometry"),
        B("lower_lid_fullness", "Lower-eyelid fullness", "geometry.eye_reconstruction", "Geometry"),
        B("brow_ridge", "Brow ridge prominence", "geometry.eye_reconstruction", "Geometry"),
        B("orbital_contour", "Orbital contour", "geometry.eye_reconstruction", "Geometry", help="Negative hollows the rim under the eye."),
        S("naturalness", "Naturalness", "geometry.eye_reconstruction", "Geometry", default=60),
    ], "3D eye-region geometry projected through the head pose; the iris is never resized and blinks stay natural.",
       sided=True),
    Module("reference", "Reference De-Aging", "reference", [
        Control("age_profile", "Reference age profile", "profile", default="", feature="reference.deaging", keyframable=False),
        Control("secondary_profile", "Blend with profile", "profile", default="", feature="reference.deaging", keyframable=False),
        Control("adapter", "Character model (Mode B adapter)", "profile", default="", feature="reference.adapter", keyframable=False,
                help="Optional per-project LoRA adapter of this character; loaded per request, never merged into the base model."),
        Control("target_age", "Target age", "number", min=1, max=110, default=0, feature="reference.deaging",
                help="Creative control interpolating between age profiles; not a biological age guarantee."),
        S("reference_strength", "Reference strength", "reference.deaging", default=60),
        S("identity_preservation", "Identity preservation", "reference.deaging", default=80),
        S("wrinkle_reduction", "Wrinkle reduction", "reference.deaging", default=60),
        S("texture_preservation", "Skin texture preservation", "reference.deaging", default=70),
        S("geometry_preservation", "Geometry preservation", "reference.deaging", default=90),
        S("hairline_strength", "Hairline reference strength", "hair.hairline"),
        S("temporal_stability", "Temporal stability", "temporal.stabilizer", default=70),
        S("generative_refinement", "Generative refinement", "generative.refinement"),
    ]),
    Module("voice", "Voice", "voice", [
        Control("mode", "Mode", "select", default="dsp", feature="voice.dsp", keyframable=False, options=["dsp", "neural"]),
        B("voice_age", "Voice age", "voice.dsp", help="Negative = younger. Drives the parameters below."),
        Control("pitch", "Pitch", "bipolar", -12, 12, 0, "voice.dsp", unit="st"),
        Control("formant", "Formant shift", "bipolar", -15, 15, 0, "voice.dsp", unit="%"),
        B("brightness", "Vocal brightness", "voice.dsp"),
        B("breathiness", "Breathiness", "voice.dsp"),
        S("roughness_reduction", "Roughness reduction", "voice.dsp"),
        S("tremor_reduction", "Tremor reduction", "voice.dsp"),
        S("clarity", "Vocal clarity", "voice.dsp"),
        S("intensity", "Transformation intensity", "voice.dsp", default=100),
        Control("dialogue_separation", "Separate dialogue from background", "toggle", default=False,
                feature="voice.separation", keyframable=False),
        Control("reference_profile", "Voice reference", "profile", default="", feature="voice.reference", keyframable=False),
        S("reference_strength", "Reference strength", "voice.reference", default=50),
    ]),
    Module("brush", "Brush adjustments", "brush", [
        S("strength", "Overall brush strength", "brush.local", default=100),
    ], "Paint effects exactly where you want them; strokes follow the face."),
    Module("temporal", "Temporal", "output", [
        S("strength", "Temporal stabilization", "temporal.stabilizer", default=60),
        S("landmark_smoothing", "Landmark smoothing", "temporal.stabilizer", default=50),
        S("scene_cut_sensitivity", "Scene-cut sensitivity", "temporal.scene_cuts", default=50),
    ]),
]

MODULE_INDEX: dict[str, Module] = {m.id: m for m in MODULES}


def control_index(module_id: str) -> dict[str, Control]:
    return {c.id: c for c in MODULE_INDEX[module_id].controls}


def registry_json() -> list[dict]:
    return [{**asdict(m), "controls": [asdict(c) for c in m.controls]} for m in MODULES]


def all_features() -> set[str]:
    return {c.feature for m in MODULES for c in m.controls if c.feature}
