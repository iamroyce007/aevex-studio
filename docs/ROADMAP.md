# AEVEX Studio roadmap and checklist: specs 9–19

Last updated: 2026-10-22.

**Scope.** This is the working checklist for every specification received after the original six.
- **Specs 1–8 (Phases 0–12)** are in [IMPLEMENTATION_PLAN.md](IMPLEMENTATION_PLAN.md) and are done
  or labelled.
- **How the checklist is kept.** Items are ticked only when the named test passes or the change was
  checked in the running app. Each workstream ends by updating this file,
  [IMPLEMENTATION_PLAN.md](IMPLEMENTATION_PLAN.md) and
  [ACCEPTANCE_MATRIX.md](ACCEPTANCE_MATRIX.md).

Legend:
- `[x]` done, with the evidence named;
- `[~]` partly done (what is missing is said);
- `[ ]` not started.

## Overview

| # | Spec | Workstream | Status |
|---|---|---|---|
| 14 | Wobble, neck blur, ornament ghosting, temporal instability | A1 | 🔄 core fixes done; diagnostics and neck layer open |
| 15 | Photorealistic de-aging without plastic smoothing | A2 | ⏳ root causes found, nothing built |
| 11 | Cheek fat reduction and facial slimming | B | 🔄 engine, tests and presets done; overlay and reference matching open |
| 12 | Smart selective rendering, frame reuse, minimal quality loss | C | ⏳ |
| 10 | Photo-based 3D facial reconstruction | D | ⏳ (shared-identity fitting proven on the eye region, I) |
| 16 | Identity-preserving reference-guided facial reconstruction | D (D-R items) | ⏳ much infrastructure exists (profiles, rights, adapters, Gemini) |
| 9 | Body reconstruction, belly fat and body structure editor | E | ⏳ |
| 17 | Follicle-level hair and strand-aware grooming | G | ⏳ |
| 18 | Multi-angle detection, side profiles, pose-consistent editing | H | 🔄 3D-aware geometry to ~45° exists; audit and profile work open |
| 19 | Multi-reference eye reconstruction and periocular modelling | I | 🔄 Phases 1–5 done; 6–10 partly. Open: strand brows/lashes (G), profile footage beyond 45°, highlight and double-edge checks |
| 13 | Complete project audit and benchmarks | F | ⏳ runs last |

## Working rules

- **Real processing only.** No decorative sliders, simulated previews or invented benchmark numbers.
  Anything approximate is labelled experimental, with the reason.
- **Licences first.** Each model's licence and Apple Silicon support are checked before it is
  integrated. Non-commercial models are optional, off by default and labelled.
- **M1 Mac mini (8 GB) is the target.**
  - One heavy job at a time.
  - Lazy model loading and bounded frame buffers.
  - Proxies for preview, source resolution for export.
  - Remote GPU work is never started automatically.
- **Consent and rights apply everywhere.** Reference photos, body profiles, eye models and 3D
  reconstructions use the existing activity-level rights and consent records, are encrypted at rest,
  and are deleted with the character.
- **No inferred facts about people.** No ages from appearance, no clinical measurements from
  uncalibrated photos. Inferred values carry uncertainty and are never shown as observed.
- **Done means its tests pass.** Accuracy tests use synthetic data with a known answer (labelled as
  such); footage tests use the licensed stock clips and check consistency.

## Order

1. **A1/A2: fix what is wrong in real output** (wobble, neck and jewellery, plastic skin). Every
   render is affected.
2. **B and I: finish the half-built modules** (cheek contouring, eye reconstruction Phase 4 onward).
3. **C: selective rendering.** The largest speed and quality win: a 4-minute clip re-encoded 4,173
   untouched frames.
4. **H: multi-angle.** Needed before D, G and the later phases of I can claim profile support.
5. **D: 3D face reconstruction and reference-guided reconstruction.** Generalises the eye fitter to
   the whole face.
6. **G: hair grooming.** Depends on H (attachment across angles) and D (geometry).
7. **E: body editing.** The largest new subsystem.
8. **F: the audit.** Runs last, so it measures the finished system.

---

## A1. Temporal stability, neck quality and ornament protection (spec 14)

### Root causes found and fixed
- [x] **Chin and cheek size pulsing.** Smile and jaw blendshapes that scale edits were raw per frame.
  Now One-Euro filtered per track and reset at cuts (`pipeline/render.py`).
- [x] **Geometry jumps.** The fold guard snapped the field down for one frame. It now tightens over
  ≥ 3 frames and releases over ~8 s; it acts instantly only at hard limits (Jacobian 0.3, 75 %
  stretch). `test_geometry.py` stability test.
- [x] **Edits settling after a cut.** The guard starts each shot at the scale it needs, and temporal
  state is cleared at cuts.
- [x] **Wobble from pins.** Pin falloff multiplied over pin points, so it compounded and changed per
  frame. It now uses the nearest pin (`geometry_deformation/field.py`).
- [x] **Beards dragged as occluders.** Facial hair moves with the face; only hair in front of the face
  (`regions.face_occluders`) stops the warp.
- [x] **Ornament mask** (`regions.ornaments`). Combines:
  - the segmenter's accessory class;
  - a neck pixel test (colour far from the person's skin, or metal glint, with fine contrast), in a
    zone reaching past the neck edge where chains rest.
  `test_ornaments.py::test_a_chain_on_the_neck_is_detected`: > 60 % of a thin chain is found, and
  < 6 % false positives on bare necks.
- [x] **Necklaces smeared by neck edits.** Neck edits run on a jewellery-free fill, then the original
  chain is composited back. No edit, texture cover or crease fill touches it. `test_ornaments.py`
  (chain unchanged ≤ 3 levels; no gold in the adjacent skin).
- [x] **Necklaces dragged or ghosted by reshaping.** Jewellery is treated as a layer:
  - it is taken out and the skin beneath is warped;
  - fill is used only where hidden skin moves into view;
  - the chain is put back exactly as filmed.
  `test_reshaping_does_not_drag_the_chain`.
- [x] **Ornaments transferred from references.** Profile building excludes ornaments, and the Gemini
  prompt forbids adding or removing jewellery.

### Open
- [ ] **Neck blur.** Remove neck smoothing from presets ("Strong de-age" sets 60). Depends on A2's
  wrinkle-only attenuation.
- [ ] **Neck as its own layer.** Edge-aware neck/jaw boundary; original neck kept unless a neck edit is
  active; colour match at the boundary.
- [ ] **Smoothing.** Smooth the per-side visibility weights and identity caps. Add a geometry
  confidence fade to every geometry module (cheek contouring already has one).
- [ ] **Texture swimming.** Choose texture-cover sources in face-UV space with temporal hysteresis.
- [ ] **Diagnostics.**
  - Frame inspector: contour jitter ratio, neck high-frequency energy, ornament overlap, over a window
    around flagged frames.
  - Debug overlays: landmarks, neck mask, ornament mask, field magnitude, tracking confidence,
    difference.
- [ ] **Reference-only ornament test.** A synthetic pendant in the reference frames only; zero
  pendant pixels in the output.

### Acceptance targets
- Contour jitter ratio ≤ 1.2.
- Zero reference-only ornament pixels.
- Target ornaments unchanged (≤ 3 levels). Met in `test_ornaments.py`.
- Neck high-frequency energy ≥ 0.9 of the original where no neck edit is active.

## A2. Photorealistic de-aging without plastic skin (spec 15)

### Root causes found
- `skin.smoothing` attenuates mid and low bands across the face. "Strong de-age" sets it to 55 and
  neck smoothing to 60.
- `age.py` fades the mid band by 0.4 across whole forehead and smile-line regions, not just on
  wrinkles.
- `cheek_texture` and the "young" path attenuate the mid band on all skin.
- Already right:
  - fine-band re-injection keeps pores;
  - texture cover restores grain on filled lines, scars and wrinkles.

### Checklist
- [ ] **1. Measure.** High-frequency energy ratio, local spectrum, LPIPS (if CPU-feasible) and flicker
  for the current presets on stock clips.
- [ ] **2. Wrinkle maps instead of region fades.** Elongated, oriented, depth- and scale-aware maps:
  - forehead lines horizontal;
  - crow's feet radial;
  - nasolabial folds along the fold;
  - neck lines horizontal.
  Isotropic structure (pores, freckles) is left alone.
- [ ] **3. Skin Realism panel and presets.** Controls: wrinkle reduction, texture preservation, pore
  detail, fine-line retention, imperfection retention, reference texture influence, reconstruction
  strength, original blend, naturalness. Presets: Natural De-Aging (default), Historical Reference
  Match, Minimal Retouch, Advanced Reconstruction. Old documents map onto the new controls.
- [ ] **4. Expression-aware attenuation.** Keep the energy above each region's neutral during smiles,
  brow raises and squints.
- [ ] **5. Temporal stability.** Wrinkle maps stabilised in face-UV space.
- [ ] **6. Reference texture statistics.** Per-region power spectra from authorised references,
  matched to the camera's sharpness and noise. Reference skin is never pasted.
- [ ] **7. Benchmark.** Visual sheets at 100 % and 200 %.

**Acceptance:**
- deep-crease energy −50 % or more, with the fine band within 10 %;
- pores unchanged;
- expression lines appear and fade;
- flicker no worse than the current edit.

## B. Cheek fat reduction and facial slimming (spec 11)

- [x] **Engine** (`aevex/ml/cheek_contour/`). A sided module:
  - **Controls:** cheek fat, buccal, midface, lower cheek, puffiness, cheekbone and jawline
    definition, naturalness.
  - **Zones:** soft tissue only (upper, mid, lower); the zygomatic arch is untouched.
  - **Limits:** a tanh "natural" limiter and a travel cap.
  - **Motion:** smile and jaw damping; the mouth corners are skipped; low tracking confidence fades
    the effect.
  - **Appearance:** submalar shadow and highlights.
- [x] **Tests.** `test_cheek_contour.py` (6):
  - zero is the identity;
  - the contour moves inward while the cheekbones stay;
  - eyes, lips and nose are pinned;
  - background beyond 0.8 eye-distance is bit-identical;
  - left and right are independent;
  - naturalness softens the effect;
  - poor tracking suspends it.
- [x] **Editor.** Shape section, plus Subtle, Moderate and Defined presets that touch only this
  module.
- [x] **Region-wise facial fat** (requested 2026-10-22). The module is now "Face Fat & Contouring".
  - **Lower-face controls:**
    - jowl fat and chin fat (bipolar);
    - double chin reduction: compresses the tissue under the chin into the jaw edge, flattens the
      fold's crease and highlight, and shades a defined jaw onto the neck;
    - neck fat reduction;
    - overall face fat reduction, which slims every region together.
  - **"Defined jaw" preset** (double chin → defined jawline).
  - **Behaviour:** open-mouth damping. The under-chin band tapers at its ends so it does not shear the
    neck, and 100 stays within the fold guard on near-frontal faces.
  - **Tests:** `test_cheek_contour.py` (10).
  - **Side fix, jewellery detection:** it marked collar and beard edges as jewellery, which ghosted
    them during warps. A chain must now be a thin off-skin line enclosed by skin-coloured pixels, and
    lone specks are ignored.
- [ ] **Cheek-zone mask overlay** in the viewport.
- [ ] **Reference matching.** Move the cheek-level contour toward the age profile's, with a strength
  control, damped for turned heads. Thinner is never assumed to be younger.
- [ ] **Before/after sheets** on stock clips; acceptance-matrix row.
- [ ] **Browser walkthrough** of the section and presets.

## C. Smart selective rendering and quality-preserving export (spec 12)

**Current state.** Every render decodes and re-encodes every frame. Frames without edited people
skip processing but are still decoded and encoded.

- [ ] **1. Render planner.** A per-frame modification map from:
  - analysis: which edited people are visible;
  - the document: modules after keyframes, brush strokes, accessories, eye and cheek edits;
  - temporal lead-ins.
  Each frame is classed as unmodified, compositing-only, geometry or full appearance.
- [ ] **2. GOP-aware smart copy.**
  - ffprobe packet scan (keyframes, B-frames, open GOP, codec parameters).
  - Unmodified closed-GOP ranges are stream-copied; modified ranges are re-encoded with matching
    parameters.
  - The parts are joined with concat and validated: timestamps, decodability, frame count, A/V sync.
  - Anything that does not match falls back to a full encode, with the reason stated.
- [ ] **3. Export modes.** Smart copy; visually lossless (CRF ≤ 12, 10-bit when the source is);
  mathematically lossless (FFV1 or `-qp 0`); intermediate (ProRes 422 HQ / 4444). Each states what
  it preserves. Unedited audio is copied.
- [ ] **4. Content-addressed ROI cache.** Keyed by source, frame, document subset and model versions.
  Atomic writes, checksums, LRU size cap, invalidation per module.
- [ ] **5. Preview path.** Viewport-range renders, obsolete-preview cancellation, proxy resolution.
  Exports always read source frames (tested).
- [ ] **6. Diagnostics.** Frames processed, cached, copied and encoded; time; peak memory.

**Acceptance:**
- no edits gives a bit-identical copy;
- with 5 % edited, only those frames are processed;
- an unedited second face stays pixel-identical;
- a repeated export hits the cache;
- a slider change invalidates only its frames;
- B-frame, VFR and HDR sources are preserved;
- cancelling leaves no corrupt cache;
- PSNR/SSIM is measured on untouched regions.

## D. 3D facial reconstruction (spec 10) and reference-guided reconstruction (spec 16)

**Licences.**

| Option | Status |
|---|---|
| FLAME | Model needs registration; licence terms to check |
| DECA, EMOCA, MICA | Research-only |
| 3DDFA-V2 | MIT code, but depends on the research-only Basel Face Model |
| MediaPipe canonical mesh + Face Landmarker | Apache-2.0 (default) |

**Fitter to reuse.** Workstream I's periocular fitter (`ml/periocular/fit.py`) already does
shared-identity multi-view fitting on the MediaPipe topology:
- per-reference cameras;
- exact per-vertex posterior covariance;
- expression gating, robust reweighting and visibility weights;
- per-property confidence and evidence.
D extends it from 159 eye-region vertices to all 468.

### Spec 10: reconstruction from photos
- [~] **Ingestion and quality.** References, rights, consent, identity clustering, pose bins and frame
  review exist. Still needed:
  - HEIC/RAW decoding;
  - duplicate detection;
  - an occlusion check (hands, hair, glasses);
  - a whole-face coverage report (the eye coverage report exists).
- [ ] **Whole-face shared-identity fit.** Laplacian and symmetry priors; blendshape expression offsets
  per photo; reprojection error per view. Scale is reported as relative.
- [ ] **Texture.** UV atlas, visibility and quality weights, exposure normalisation, seams, confidence
  maps, approximate albedo. Inferred regions are marked as such.
- [ ] **Hair, brows and lashes** as labelled layers (with G).
- [ ] **Age-specific comparisons** between profiles, with confounders listed.
- [ ] **Viewer.** React Three Fiber: orbit, wireframe, textured and normal views, lighting presets,
  reprojection onto each source photo.
- [ ] **Mesh editing** through the Face Geometry vectors.
- [ ] **Export** GLB, glTF and OBJ with maps, landmarks, cameras and a report; re-load tested.
- [~] **Isolation.** Per-character encrypted storage and cascade deletion exist. Base-model checksums
  exist for adapters.

### Spec 16: applying a reconstruction to video
- [x] **Reference dataset management.** Characters, consent, rights per activity, references, frame
  review, identity clustering, retention.
- [x] **Reference content isolation.** Ornaments are masked out of profiles; generative prompts forbid
  accessories.
- [~] **Natural skin texture.** Texture cover, plus A2.
- [~] **Pose and expression transfer.** The target video drives pose and expression in every module.
  Still needed: a whole-face reconstruction to drive.
- [~] **Generative refinement.** Optional Gemini keyframes propagated by tracking (an outbound service,
  acknowledged per use).
- [x] **Character-specific adapters.** Isolated and integrity-checked infrastructure (Phase 8;
  test-fixture base only).
- [ ] **Apply the fitted identity shape to the target video.** Per-frame geometry deltas, pose-projected,
  with expression-aware lids and mouth.
- [ ] **Confidence-aware strength.** Uncertain properties fall back to the target video's own shape.
- [ ] **Preview** of the reconstructed appearance before rendering.
- [ ] **End-to-end acceptance** (spec 16 §17, 12 steps) on authorised or stock footage.

## E. Body geometry and belly/waist contouring (spec 9)

**Licences.**

| Option | Status |
|---|---|
| MediaPipe Pose | Apache-2.0 |
| Selfie multiclass segmenter | Apache-2.0; already separates clothes from skin |
| SMPL / SMPL-X | Non-commercial |
| YOLO-pose | AGPL; not used |

**Default:** a 2D silhouette engine, never presented as 3D.

- [ ] **1. Tracking.** Pose Landmarker per person, matched to face tracks; One-Euro filtered in a
  torso-local frame; resets at cuts; view type detected.
- [ ] **2. Regions.** Torso, waist, abdomen, love handles, chest, shoulders, arms, hips and legs.
  Clothing versus skin; loose garments flagged as uncertain.
- [ ] **3. Deformation.** Silhouette-normal fields per control in a torso-local frame, reusing the RBF
  field, fold guard and stretch bound; limb-local radial scaling.
- [ ] **4. Clothing-aware warping.** Garment texture moves with the field and folds are kept.
- [ ] **5. Background protection.** Person mask; exposed background from temporal propagation, else
  inpainting; line-residual checks.
- [ ] **6. Temporal behaviour.** Shot-constant parameters, pose-aware fields, keyframes.
- [ ] **7. Reference body profiles.** Proportions normalised for posture and focal length. "Younger"
  never means "slimmer".
- [ ] **8. Editor.** Body Geometry workspace, skeleton overlay, left/right editing, presets.
- [ ] **9. Selective rendering.** Each body edit declares its ROI (with C).

**Acceptance:**
- track the person;
- reduce the belly, with the shirt following;
- background undistorted;
- stable in motion;
- independent waist control;
- resolution and audio kept;
- measured benchmarks.

## G. Follicle-level hair and strand-aware grooming (spec 17)

**Existing.** Eyebrow and eyelash modules (2D, landmark-anchored), a hair colour module, and a
facial-hair mask in `regions`. Beards are not segmented as their own class.

- [ ] **Phase 1. Audit** the hair-related code and models, with a licence check on hair segmentation
  and strand models.
- [ ] **Phase 2. Hair analysis.** Segmentation (beard, moustache, brows, lashes, scalp) and orientation
  fields from structure tensors and Gabor filters.
- [ ] **Phase 3. Persistent groom.** Strands extracted from the orientation field and stored in face-UV
  space per character. Strands are never re-generated per frame.
- [ ] **Phase 4. Beard and moustache.** Density, length, direction and shape; skin restored where hair
  is removed.
- [ ] **Phase 5. Eyebrows and eyelashes** as strands; lashes attached to the lid margins (shared with
  I-7).
- [ ] **Phase 6. Scalp hair and hairline** shape edits.
- [ ] **Phase 7. Historical reference-guided hair profiles.**
- [ ] **Phase 8. Attachment to 3D face geometry** (needs D and H).
- [ ] **Phase 9. Rendering and temporal stabilisation.** No floating or flickering hairs.
- [ ] **Phase 10. Selective rendering and benchmarks.**

**Acceptance:** spec 17 §20 (13 steps), from a photo through to a moving video. Flat colour fills are
not acceptable, and nothing is claimed to be medically accurate.

## H. Multi-angle detection, side profiles and pose-consistent editing (spec 18)

**Existing.**
- PnP head pose; Face Geometry and cheek edits are 3D-aware (canonical mesh projected per frame).
- Per-side visibility weights.
- Track grouping across cuts.
- Tested to about 45° yaw (`test_face_geometry.py::test_projection_is_3d_aware`).
- Accessory temple occlusion at 70° (`test_cgi.py`).
- Beyond ~60° MediaPipe landmarks degrade; this has not been evaluated.

- [ ] **Phase 1. Audit.** Detection recall and landmark error against yaw on stock clips. Only mixkit-4738
  turns far (−4° to 54°); more turning footage is needed.
- [ ] **Phase 2. Multi-angle pose.** Fallback detection for profiles; pose smoothing across the
  front-to-profile transition; track continuity through rotations.
- [~] **Phase 3. Canonical 3D edits.** Done for Face Geometry, cheek contouring, CGI and the eye fit.
  Still to do: firmness and the under-eye edits.
- [ ] **Phase 4. Pose-consistent de-aging and skin** in profile.
- [ ] **Phase 5. Persistent facial-hair grooms across angles** (with G).
- [ ] **Phase 6. Visibility-aware rendering.** Hidden regions are never edited or rendered through the
  nose or face.
- [ ] **Phase 7. Stable front-to-profile transitions.** No geometry popping; confidence fades.
- [ ] **Phase 8. Benchmark on real turning sequences.**

## I. Multi-reference eye reconstruction and periocular modelling (spec 19)

### Phase 1. Audit (done 2026-10-22)
- **Eyes module:** appearance only (iris colour, contrast, whitening); iris edits gated by blinks.
- **Under-eye module:** bags, tear trough, crow's feet, lower-lid tightening, texture cover.
- **Eyebrows and eyelashes:** 2D modules.
- **Geometry engines:** pin the eyes.
- **Age profiles:** UV appearance per age.
- **Not present:** nothing estimated eye geometry, prominence or depth.
- **Reusable data:** reference frames already store landmarks and blendshapes, so fitting needs no
  re-analysis.

### Checklist
- [x] **Phase 2. Multi-reference eye analysis** (`ml/periocular/evidence.py`). Per reference:
  - **Measured:** eye resolution, scale-normalised sharpness, exposure, clipping, side lighting,
    glasses or accessories over the eyes (segmenter), view, and expression (neutral, smile, squint,
    blink).
  - **Recorded, never guessed:** makeup comes from the user-recorded styling, and ages from recording
    dates.
  - **Task ranking:** shape, depth, lids, under-eye volume, iris.
  - **Coverage report:** counts per view and expression, and requests for the angles and photographs
    that are missing.
- [x] **Phase 3. Shared periocular fit** (`ml/periocular/fit.py`).
  - **Model:** one identity shape across all references, each with its own scaled-orthographic
    camera, pose and quality weight.
  - **Expressions:** blink, squint, wide, gaze and smile gate the lids and brows, so squints never
    average into a half-closed eye. The eye corners stay measurable.
  - **Robustness:** robust reweighting, so one bad photograph is outvoted.
  - **Visibility:** hidden-side landmarks get no weight.
  - **Gauge:** Procrustes-pinned to the generic mesh.
  - **Correlation:** frames of one video count as at most four views.
  - **Systematic floor:** confidence never reaches 100 %.
  - **Depth:** needs views at least 25° apart.
- [x] **Properties with uncertainty**, relative to the person's own eye width, not clinical:
  - **Shape:** eye spacing, width, inclination, brow height, eyelid opening.
  - **Depth:** prominence, depth under the brow, upper- and lower-lid fullness, tear trough.
  - **Iris:** size (2D, frontal and open eyes only).
  - **Asymmetry:** left minus right, kept as filmed.
  - Each property reports its standard deviation, confidence and the generic value.
  - Below 35 % confidence it is "not estimated", and the generic shape stays.
- [x] **Evidence.** Each property lists the references behind it, with information shares. A property
  resting mostly on one reference is flagged. References can be excluded per property and the fit
  reruns. Exclusions survive rebuilds.
- [x] **Storage and privacy.**
  - The report is encrypted at rest (`characters/{id}/profiles/{id}/eyes.json`).
  - The database holds only confidences, counts and requests.
  - It is built with the profile, checked for consent and rights, and deleted with the character.
- [x] **API.** `GET /age-profiles/{id}/eyes` and `PUT /age-profiles/{id}/eyes/exclusions`.
- [x] **UI.** An Eyes panel per profile (Characters → Age profiles), with coverage chips, requests,
  right/left values with ± and confidence, evidence thumbnails and per-property exclusion. Checked in
  the browser with a stock-footage fixture.
- [x] **Tests.** `test_periocular.py` (10):
  - groups mirror correctly;
  - noiseless views give an exact recovery;
  - depth needs turned views, and frontal-only data says so;
  - the error is unbiased and the uncertainty never over-confident;
  - squints do not close the eye;
  - a bad photograph is outvoted;
  - evidence points to the right references;
  - coverage asks for the missing angles;
  - a turning stock clip is consistent across halves and gains depth confidence;
  - the full API path: build, read, exclude, rebuild, delete.
- [x] **Phase 4. Eye Reconstruction Studio and rendering** (`ml/eye_reconstruction/node.py`). A sided
  module in the Features tab.
  - **Geometry controls:** prominence, depth (deep-set), spacing, inclination, eyelid opening, upper-
    and lower-lid fullness, brow ridge, orbital contour, naturalness.
  - **3D, not a 2D bulge:** every control is a displacement along the face's own axes, projected
    through each frame's head pose. Prominence is nearly invisible from the front and shows as the
    head turns (`test_prominence_is_3d`).
  - **The eye moves as a unit:** lids and iris move together for spacing, tilt and prominence, and the
    iris is never resized. This uses new *carried* groups in the deformation solver
    (`geometry_deformation/field.py`), which ignore the shared eye pins and honour only their own.
    Every other module still cannot drag the eyes.
  - **Lids and blinks:** lid reshaping is scaled by the current openness, so blinks and squints still
    close fully; the iris centre is held while a lid moves. Opening is capped, because what was under
    the lid was never filmed.
  - **Soft tissue and light:** the sulcus, lower lid, brow ridge and orbital rim move as soft tissue.
    Fullness, depth and the brow also shade the light, with fine detail re-injected.
  - **Reference guidance:**
    - Choose an age profile and a reference influence. The profile's fitted shape is compared with
      this person's own eye shape, fitted from the video by the same multi-view fitter
      (`VideoEyeFits`, cached per project).
    - The difference is weighted by both fits' per-vertex confidence.
    - Only age-related soft tissue and prominence follow the reference. Spacing and tilt never do
      (`test_reference_never_changes_spacing`).
  - **Visibility:** an eye turned away fades out, so it is never drawn through the nose, and poor
    tracking pauses the module.
  - **Editor:**
    - age-profile pickers (also used by Reference De-Aging) instead of raw ID boxes;
    - a summary of what the chosen profile's eye model supports, plus its coverage requests.
  - **Tests:** `test_eye_reconstruction.py` (13):
    - zero is the identity;
    - spacing moves the whole eye and keeps the iris, and the other eye stays;
    - inclination;
    - prominence is 3D;
    - eyelid opening follows blinks;
    - mouth, nose and background stay;
    - a turned-away eye fades;
    - the reference moves soft tissue and never spacing;
    - stable across a clip, with the video eye fit made;
    - fullness and depth also change the light.
  - Before/after sheets checked by eye: no tearing at the lid margins, lashes intact, iris unstretched.
- [~] **Phase 5. Historical age profiles.**
  - **Done:** `GET /characters/{id}/eyes/comparison` and an "Eyes across age profiles" table on the
    Age profiles tab.
    - Changes are called out only beyond 2× the combined uncertainty, and only between estimated
      values.
    - Stable anatomy (spacing, width, tilt, iris) is kept apart: a difference there is reported as a
      lens, coverage or identity problem, never as ageing.
    - Reference guidance follows age-related soft tissue only (Phase 4).
    - Test: `test_profile_comparison_separates_age_change_from_stable_anatomy`.
    - Crow's feet and skin elasticity come from the profile's UV appearance through Reference
      De-Aging.
  - **Also done:** `GET /projects/{id}/eyes?track=&profile=` fits this person's eyes from the video
    and compares them with the profile.
    - Under the Eye Reconstruction module the editor lists the differences beyond 2× uncertainty.
    - A button applies suggested Under Eyes values (puffiness, hollows) where the person's lower lids
      are fuller or their tear troughs deeper than at the profile's age.
    - Test: `test_video_vs_profile_suggests_under_eye_values_only_beyond_uncertainty`.
- [~] **Phase 6. Texture and microdetail.**
  - **Done:** eye-region shading re-injects fine detail; under-eye texture cover and pore re-injection
    already existed.
  - **Also done:** an "Eye detail kept" check in the render quality report (eye-region sharpness,
    edited ÷ original, ≥ 0.85).
  - **Open:** specular-highlight stability.
- [~] **Phase 7. Eyebrows and eyelashes.**
  - **Done:** lashes stay attached to the lid margin. Lash-tip anchors get the margin's move, so they
    travel with lid edits instead of stretching (`test_lashes_travel_with_the_lid`). Brows move with
    brow-ridge and depth edits.
  - **Open:** strand-level brows and lashes (with G Phase 5).
- [~] **Phase 8. Pose-consistent eye rendering in profile.**
  - **Done:** pose-projected 3D edits; visibility fade for an eye turned away.
  - **Also done:** the nose ridge is pinned for eye moves, so a turned head's far eye never drags the
    nose (`test_the_nose_stays_when_a_turned_eye_moves`).
  - **Open:** profile (> 45°) tests on real footage (with H).
- [~] **Phase 9. Temporal stability.**
  - **Done:**
    - the eye shapes are fixed per video and profile, so nothing is refitted per frame;
    - pose smoothing;
    - blink gating;
    - `test_eye_edit_is_stable_across_a_short_clip` (edit size varies < 10 %).
  - **Also done:** the render quality check measures eye-shape jerk, iris-size spread and blink
    timing (correlation of the eyelid-opening series) against the original. Test:
    `test_evaluation_catches_iris_pulsing_and_delayed_blinks`, where a pulsing iris and a blink 3
    frames late both fail.
  - **Also done:**
    - gaze correlation and gaze and blink lag (cross-correlation, within one frame) in the quality
      report;
    - gaze is compared after a 5-frame average, and only where the eyes clearly move more than
      re-tracking noise. Unsmoothed, the stock clips showed the metric was measuring landmark noise.
  - **Open:** a double-lid-edge detector.
- [~] **Phase 10. Benchmark.** `scripts/benchmarks/eye_benchmark.py OUT.json CLIP…` runs a fixed eye
  edit through the real renderer and reports, per yaw range:
  - tracked frames and visibility;
  - eye-shape and iris jitter, blink and gaze correlation and lag, landmark jitter, eye detail;
  - render speed and peak memory.

  Measured on stock clips (1280×720, 120 frames, with a user render running alongside):

  | Clip | Yaw | Eye checks | Speed / memory |
  |---|---|---|---|
  | mixkit-44031 | 15–30° | all pass: gaze 0.99, blinks 0.99, eye detail 0.95, shape jitter 1.00, iris 0.95 | 1.4 fps, 1.1 GB |
  | mixkit-33277 | 30–45° | all pass: gaze 0.94, eye detail 0.87, shape jitter 0.95, iris 1.02 | 1.3 fps, 1.2 GB |
  | mixkit-4738 | 0–45° | faces too small to re-track: not measurable | — |

  - **Open:** run on authorised footage turning beyond 45°, to profile.

**Spec 19 acceptance (§20).**
- **Met:** 1 (multiple references), 3 (multi-view prominence), 4 (lid and eyeball relationship kept:
  the unit moves together, the iris is unscaled), 5 (blinks and gaze from the target), 8 (no
  beautification: edits are user-set or follow the person's own references), 9 (no frame-to-frame
  change), 10 (uncertainty exposed) and 11 (integrated with the geometry engine, profiles and the
  editor).
- **Partly met:** 2, 6, 7 and 12. These need real multi-angle footage (Phase 10) and strand
  brows/lashes (Phase 7).

## F. Complete audit and benchmarks (spec 13)

- [ ] **Feature classification.** Each feature is verified, partial, experimental, UI-only, missing or
  broken, with file paths and test evidence.
- [ ] **Measurements.**
  - Quality: identity, reprojection, landmark variance, flow consistency, SSIM/PSNR, LPIPS/VMAF if
    available.
  - Rendering at 0/5/25/50/100 % edited (after C).
  - M1 memory and swap.
  - Video validation.
- [ ] **Capability comparison** with professional tools, documented versus measured.
- [ ] **Reports:** `PROJECT_AUDIT.md`, `AI_CAPABILITY_ASSESSMENT.md`, `FACIAL_QUALITY_BENCHMARK.md`,
  `RENDERING_PERFORMANCE.md`, `M1_MEMORY_BENCHMARK.md`, `VIDEO_QUALITY_VALIDATION.md`,
  `PROFESSIONAL_TOOL_COMPARISON.md`, `OPTIMIZATION_ROADMAP.md`. Scripts in
  `backend/scripts/benchmarks/`.

**Known facts to carry in.**
- **Profile** (1280×720, large face, under load):
  - Gaussian blurs 28 % (since reduced 5–15× for wide kernels);
  - segmentation 17 %;
  - full-frame masks ~25 %;
  - texture cover 11 %.
- **User clip render:** 7,272 frames at 1080p, 3,099 of them edited; 2.6 fps on face-heavy stretches.

---

## Sizes and dependencies

| Workstream | Size | Depends on |
|---|---|---|
| A1 stability / neck / ornaments (rest) | S | — |
| A2 skin realism | M | A1 masks |
| B cheek contouring (rest) | S | — |
| I eyes, remaining phases | M | H for profiles, G for lashes and brows, footage for Phase 10 |
| C selective rendering | L | — |
| H multi-angle | L | — |
| D 3D + reference-guided reconstruction | XL | I's fitter, H |
| G hair grooming | XL | D, H |
| E body editing | XL | C (ROI planner), A1 (occlusion layers) |
| F audit | L | everything else, for the final numbers |

Each workstream ends with:
1. a commit and push;
2. this checklist, `IMPLEMENTATION_PLAN.md` and `ACCEPTANCE_MATRIX.md` updated;
3. a short report of what works, what is experimental, and what needs a remote GPU.
