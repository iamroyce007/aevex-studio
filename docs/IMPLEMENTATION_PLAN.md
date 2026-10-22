# Implementation plan

The six AEVEX specifications are merged into one phased plan, executed in order. A phase is
**done** only when its acceptance tests pass. Features that cannot work in a given environment
(missing GPU, unlicensed weights) are shipped as clearly labelled *unavailable/experimental*, never
as working.

Legend: ✅ done (tests pass) · 🔄 in progress · ⏳ planned

| Phase | Scope | Acceptance | Status |
|---|---|---|---|
| 0 | Repository research, architecture, licence matrix | `docs/REPOSITORY_EVALUATION.md`, `docs/ARCHITECTURE.md` | ✅ |
| 1 | Media engine | `tests/test_media_engine.py` (41 tests) | ✅ |
| 2 | Platform core: API, jobs, auth, audit | `tests/test_api_platform.py` + Celery/Redis run | ✅ |
| 3 | Face analysis | `tests/test_face_analysis.py`, `tests/test_regions.py` | ✅ |
| 4 | Characters, consent, references, datasets | `tests/test_references.py` | ✅ |
| 5 | Deterministic face edits + keyframes + temporal | Per-module mask-locality + flicker tests (`tests/test_edits.py`) | ✅ |
| 6 | Facial firmness & geometry | Lip/eye/nose pinning, fold-free field, locality (`tests/test_geometry.py`) | ✅ |
| 7 | Reference-guided de-aging (Mode A) | Synthetic-profile infrastructure tests (`tests/test_reference_deaging.py`) | ✅ (experimental) |
| 8 | Model registry, isolated adapters, training (Mode B) | Zero-influence + concurrency + integrity tests (`tests/test_model_isolation.py`) | ✅ (infrastructure; test-fixture base only) |
| 9 | Voice engine | Timing/sync/pitch/formant/locality/consent tests (`tests/test_voice.py`) | ✅ (DSP; neural unavailable) |
| 10 | CGI accessories | Pose-lock reprojection, occlusion, import (`tests/test_cgi.py`) | ✅ (CPU rasteriser) |
| 11 | Editor UI | Browser walkthrough of every panel | ✅ (`frontend/`) |
| 12 | Evaluation, acceptance matrix, deployment | Metric tests, `docs/ACCEPTANCE_MATRIX.md`, Compose files | ✅ (Compose not run here: no Docker) |

Specifications received after Phase 12 (specs 9–19) are tracked as a checklist in
[ROADMAP.md](ROADMAP.md), the living plan. Status on 2026-10-22:

| Workstream | Spec | Status |
|---|---|---|
| A1 Stability, neck, ornaments | 14 | 🔄 wobble, fold-guard, pin and jewellery fixes done (`test_ornaments.py`, `test_geometry.py`); diagnostics and neck layer open |
| A2 Skin realism | 15 | ⏳ |
| B Cheek contouring | 11 | 🔄 engine, presets and `test_cheek_contour.py` done; overlay and reference matching open |
| C Selective rendering | 12 | ⏳ |
| D 3D + reference-guided reconstruction | 10, 16 | ⏳ (reuses I's fitter; reference infrastructure exists) |
| E Body editing | 9 | ⏳ |
| G Hair grooming | 17 | ⏳ |
| H Multi-angle / profiles | 18 | 🔄 3D-aware edits to ~45°; audit open |
| I Eye reconstruction | 19 | 🔄 Phases 1–4 done (fit, evidence, Eye Reconstruction module in renders), Phase 5 comparison done; strand brows/lashes and real-footage benchmark open (`test_periocular.py`, `test_eye_reconstruction.py`) |
| F Audit and benchmarks | 13 | ⏳ last |

## Phase details

**1. Media engine.**
- Ingests MP4/MOV/MKV/AVI/WebM/MPG/M4V/WMV/FLV/TS/M2TS/MXF/GIF, stills, image-sequence ZIPs and
  audio files. Codecs: H.264/HEVC/AV1/VP8/VP9/ProRes/DNxHR.
- Capability detection against the installed FFmpeg.
- VFR timestamps preserved exactly; rotation applied once.
- HDR10/HLG kept at 10-bit, or tone-mapped on request.
- Interlaced sources are deinterlaced; audio channels are preserved.
- Frame-exact proxies.
- Export presets: MP4 H.264/H.265, WebM VP9/AV1, MOV ProRes/DNxHR, MKV FFV1.
- Verified A/V sync for full exports and clips.

**2. Platform core.**
- Projects and uploads with validation; signed range-streaming URLs.
- Celery/Redis jobs with progress and cancellation, plus an in-process fallback.
- Users, tokens, project/character roles; audit log; encrypted sensitive storage.

**3. Face analysis.**
- MediaPipe 478 landmarks + blendshapes.
- Multi-face tracking with identity association (SFace); scene cuts.
- Head pose by solvePnP on the canonical mesh.
- Hair/face/body-skin segmentation on head crops.
- Region masks: face, under-eye sub-zones, folds, brows, lash lines, neck.

**4. Characters and references.**
- Character registry; the app works with zero characters.
- Scoped consent records, enforced by the API and the workers.
- Encrypted reference photo/video/voice upload.
- Manifest-based dataset ingestion with provenance and session-grouped splits.
- Reference frame extraction and quality ranking: size, sharpness, blur, exposure, occlusion,
  expression, head angle.
- Identity consistency within the character only.
- Age groups from recording dates; manual review.

**5. Deterministic face edits.** In spec priority order:
1. Keyframe engine and mesh-anchored manual masks.
2. Under-eye: bags, hollows, dark circles vs shadow separation, creases, crow's feet.
3. Acne, pigmentation and scars (remove / reduce / preserve / enhance).
4. Moles, warts and marks as persistent tracked features, with an identity-protect default.
5. Eyebrows: density, colour, grey recolouring, shape and symmetry.
6. Eyelashes: darkness, definition, density/length/curl strands.
7. Skin, wrinkles, eyes, hair and neck from the core spec.
8. Temporal stabilisation: flow-gated correction layer, landmark filtering.

Status notes (honest labels, mirrored in the features ledger):
- Experimental: eyebrow density strands, eyelash strands, overall age appearance (heuristic, not a
  learned age model), adding grey hair (smooth ashy blend; strand-level greying needs a generative model).
- Unavailable: hair density, hairline, hairstyle replacement, generative refinement (no validated,
  licensed generative model is integrated).
- Flicker is measured as motion-compensated change of the correction layer
  (`aevex/ml/temporal/metrics.py`); stabilisation must lower it (regression test).

**6. Firmness and geometry.**
- Texture side: folds, jowl shadows, volume by light.
- Geometry side: an expression-aware deformation field (cheek lift, jowls, jawline, lower face,
  double chin, neck, brow and lower eyelid), with eyes, iris, lips and nose pinned.
- Status: geometry is labelled experimental. It is a bounded 2D landmark-driven field (≤ 0.06·IOD,
  ≤ 30 % local stretch, Jacobian > 0.5). Turned-away sides move less (foreshortening), smiles and
  jaw opening damp the lift. It is not a 3D facial model.

**6b. Face Geometry editor (chin, cheekbones, cheeks).** `aevex/ml/face_geometry/`, tests in
`tests/test_face_geometry.py`, the "Geometry" tab in the editor.
- **Shape:**
  - Every control is a canonical-mesh displacement (cm, along the face's own axes), projected
    through a per-frame similarity fit of the mesh to the frame's 3D landmarks (temporally smoothed).
    Projection therefore appears as the head turns, and sizes stay constant while the actor talks.
  - Lips, eyes and nose are pinned with adaptive falloff, and hair in front of the face is held.
  - Smiles and jaw opening damp edits; identity preservation caps travel.
  - A temporally stable fold guard keeps stacked edits orientation-preserving.
- **Volume:** lighting-relative highlight/shadow on skin only (beards untouched). Geometry,
  Appearance and Hybrid modes.
- **Other:** independent left/right editing, chin and cheek symmetry, and reference matching to the
  selected age profile's frontal contour (2D only: projection is not recoverable from 2D references).
- **Status:** `geometry.face_shape` is experimental (MediaPipe canonical mesh, Apache-2.0; FLAME is
  not used, its licence is non-commercial). Generative refinement and remote-GPU 3D reconstruction
  are not integrated.

**7. Reference-guided de-aging (Mode A).**
- UV-space appearance transfer from age profiles, keeping current lighting and expressions.
- Target-age interpolation between profiles.
- Reference matching for under-eye, brows, marks and texture.

As built:
- **Profile build** (`build_age_profile` job, consent-checked in the worker): uses only the
  profile's selected frames, excluding rejected or wrong-identity frames and makeup, prosthetic or
  digital styling ("unknown" styling counts half).
  - Each frame is unwrapped to the canonical-mesh UV atlas, with depth-ordered occlusion.
  - Each frame is registered to the best frame by optical flow in UV.
  - Bands are stored divided by local illumination. Wrinkle band and chroma pattern are averaged;
    the pore band is taken from the best view per texel.
  - The model is encrypted under the character's prefix.
- **Transfer:**
  - The current frame is measured in UV exactly like the references, and the profile is
    flow-registered to it.
  - Only the difference (profile − current) is rendered back, re-scaled by the frame's own
    illumination, so a same-age profile changes almost nothing.
  - An SFace identity guard backs the edit off below a similarity floor.
  - Geometry preservation < 100 nudges the face contour toward the profile's frontal contour
    (experimental).
- **Historical match** sliders (under-eye, skin details, brows) take their amounts from the
  profile's lighting-relative micro-detail stats, smoothed per track.
- **Status:** `reference.deaging` is labelled experimental. It has only been validated with
  synthetic, clearly labelled profiles; real archival references of a consenting subject are needed
  to evaluate quality.

**8. Isolation and training (Mode B).**
- Immutable SHA-256-verified base models.
- Character-scoped adapters with per-request adapter context; nothing is merged into base weights.
- "Delete Character Model & Associated Data", with dependency preview.
- Training scripts: manifests, leakage-free splits, checkpoints, early stopping, versioning.
- Zero-influence regression test. It uses a labelled test-fixture model; actor training needs a
  GPU, a licensed base model and training consent.

As built (`aevex/ml/adapters/`, `aevex/pipeline/training.py`, `aevex/api/models_registry.py`):
- **Base models:** registered with their SHA-256 and the file made read-only. A changed file is
  refused at load, and an id can't be re-registered with other bytes. Arrays are read-only in
  memory and fingerprinted (`POST /models/{id}/verify`).
- **Adapters:** LoRA factors composed per request into fresh arrays, with no global "active
  adapter".
  - Each load checks record status, active character, training consent, blob SHA-256 and base
    version.
  - A 2 s lease re-validates in every process, and revocation and deletion evict immediately in
    the API process.
  - `DELETE /adapters/{id}` disposes of one adapter. Character deletion removes all of them.
- **Training:** requires explicit training and likeness rights plus `face_training` consent
  (checked in the API and the worker), and a manifest with training in its intended use and item
  permissions.
  - Uses session-level splits, encrypted per-epoch checkpoints and early stopping.
  - It succeeds only if the adapter beats the base on validation (test loss reported). Otherwise
    the run fails with its numbers and nothing is registered.
- **Status:** only the generated test-fixture base exists. `reference.adapter` and
  `training.face` report *unavailable* until a production base model is registered, renders
  ignore fixture adapters, and every API response for fixture runs/adapters carries the notice.

**9. Voice.**
- WORLD-vocoder DSP rejuvenation: pitch with contour preservation, formants, brightness,
  breathiness, roughness/tremor, clarity.
- VAD-gated processing with timing preserved exactly.
- Optional dialogue separation.
- Reference-guided parameter estimation; A/B preview.
- Neural conversion only as a consent-gated isolated service.

As built (`aevex/ml/voice/dsp.py`, `aevex/pipeline/voice.py`, `aevex/api/voice.py`):
- **Speech handling:** WORLD (DIO + StoneMask, CheapTrick, D4C) runs on detected speech only. Pauses
  are bit-identical and every segment keeps its exact sample length, so lip sync cannot drift.
  Mono is processed as is, stereo through mid/side (side untouched), and multichannel on the
  centre channel only.
- **Controls:** pitch, formant warp, spectral tilt, aperiodicity, jitter/shimmer smoothing,
  4–8 Hz tremor removal, presence clarity and loudness-envelope matching. Voice age is a macro over
  these; intensity scales every change.
- **Reference guidance:** parameters come from the character's voice references, analysed only
  with `voice_reference` consent.
- **Outputs:** an A/B preview endpoint, and renders mux the processed dialogue in place of the
  original.
- **Labels:** every response says this is DSP, not identity-preserving neural de-aging. Neural
  conversion and dialogue separation report unavailable; a neural request leaves the audio
  unchanged with a note.

**10. CGI.**
- Procedural glasses, sunglasses and hats, plus custom GLB import.
- Pose-smoothed perspective rendering with head/face occlusion, shadows and reflections.

Status (`aevex/ml/cgi/`, `api/accessories.py`):
- **Catalogue:** 7 built-ins (classic, round wire, wayfarer, aviator; cap, fedora, beanie) built
  procedurally in canonical-face cm; GLB/glTF/OBJ/STL import, auto-scaled by category; thumbnails.
- **Pose lock:** solvePnP head pose for perspective, then a 2D similarity fitted from the projected
  canonical eyes (and forehead for hats) to the tracked ones. Lens anchors stay within 4 % of eye
  distance through a moving clip; only sub-pixel jitter is smoothed.
- **Occlusion:** face-mesh depth buffer (the nose hides the far lens rim); a head ellipsoid inside the
  temple line hides the far temple as the head turns and the back of a brim; temples go under
  segmented hair.
- **Look:** Blinn–Phong in linear light; light side from the face's own shading; exposure from the
  whites of the eyes; tinted lenses with Fresnel reflection and highlights; offset, blurred contact
  shadow on the skin.
- **Editor:** Features tab → Accessories (add, colours, lens darkness, shine, metal, fit, shadow,
  reflections, occlusion, who wears it).
- **Limits:** CPU rasteriser with flat shading; no hand occlusion; hats don't model hair volume.

**11. Editor.**
- Viewer with before/after, face overlay, timeline and keyframes.
- Panels: module inspectors, Advanced Face Details, Historical References, Voice Studio, Character
  Library, Character Training, Model Management, Export and render queue.

Status (`frontend/`, Next.js 15 + Tailwind 4 + Zustand + TanStack Query + Radix). Walked through in the browser:

**Editor**
- **Media:** upload with progress, and live before/after/split/mesh/mask preview.
- **Animation:** keyframes per control (◆ add/remove, linear/ease/hold, auto-key once animated,
  timeline markers).
- **Masks and marks:** mesh-anchored mask painting (add/subtract/protect per module), and a skin
  marks panel (detect, then per-mark remove/reduce/preserve/enhance) with an on-frame overlay.
- **Faces and presets:** face-track selection, presets (including geometry presets) and the
  Face Geometry tab with left/right editing.
- **Voice and rights:** voice A/B audition, and a footage Rights panel (activity-level).
- **Output:** autosave; preview and full renders with playable/downloadable results.

**Other pages**
- **Characters:** list and create (birth date only with a stated source); consent records
  (scopes, attestation, optional document, revoke); references (upload with licence, styling and
  structured rights; analysis status; delete); frame review (include/exclude, confirm/wrong
  identity, flagged filter); age profiles (create, build model, coverage and skipped-frame
  reasons); models & training (adapters with delete, runs with metrics and fixture notices,
  rights-gated training form); audit log; deletion with a dependency preview and typed
  confirmation.
- **Models:** base models with SHA-256 integrity verification, adapters loaded in the API process,
  and model-dependent feature statuses.

**12. Evaluation and deployment.**
- Visual metrics: flicker, landmark stability, identity, sharpness, mask boundary, expression.
- Audio metrics: intelligibility proxy, pitch/formant change, prosody correlation, A/V offset.
- Human rating UI and an acceptance matrix (profiles, low light, fast motion, blinking, talking,
  skin tones, facial hair, glasses).
- Docker Compose (CPU and GPU) and final documentation.

Status:
- **Evaluation job** (`pipeline/evaluation.py`, `api/evaluation.py`): flicker, re-tracked landmark
  jitter, identity, sharpness, seam and expression on sampled frames of the edited people; A/V
  offset, pitch/prosody and a band-envelope intelligibility proxy when the voice changed.
- **Reports and ratings:** reports carry pass/fail checks; 1–5 human ratings per criterion are stored
  beside them (Export tab).
- **Acceptance matrix:** `docs/ACCEPTANCE_MATRIX.md`, with untested scenarios marked as such.
- **Deployment:** `docker-compose.yml` (API, Celery worker, Redis, editor; shared data volume) and
  `docker-compose.gpu.yml`.
- **Docs:** `docs/MODELS_AND_LICENSES.md`, `docs/PRIVACY_AND_CONSENT.md`.

**People, rendering and texture (added after Phase 11).**
- **People:** face tracks are grouped into people by SFace embeddings, with co-occurring tracks never
  merged; prominent people are listed and small or brief faces folded away. Each person can be
  edited or left alone, renamed, merged, discarded, or given their own edits (whole-clip settings
  such as stability and voice stay shared).
- **Rendering:**
  - one render per project (a new one replaces a running one);
  - interrupted jobs are recorded after a restart;
  - every render streams HLS while it runs, so the editor plays it up to the rendered frame;
  - every render stores a playable copy next to the download.
- **Texture cover:** removed lines, wrinkles, scars and spots take texture cloned from the person's
  clean skin nearby (face-anchored offsets, contrast-matched) instead of staying smooth.

**Eye reconstruction, Phases 1–3 (spec 19; see ROADMAP.md, workstream I).**
- **Fit** (`ml/periocular/fit.py`): a shared periocular shape fitted across all of an age profile's
  references. Each reference has its own camera.
- **Weighting:** expression-gated lids, robust reweighting, visibility, and a cap on how much one
  video counts.
- **Uncertainty:** exact per-vertex uncertainty. Depth is reported only when views differ by 25° or
  more.
- **Evidence** (`ml/periocular/evidence.py`): per-reference eye quality, view, expression and task
  ranking, plus a coverage report that asks for the missing angles.
- **Pipeline** (`pipeline/eyes.py`): built with each profile and encrypted at rest; per-property
  exclusions are kept.
- **API and UI:** `GET /age-profiles/{id}/eyes`, `PUT …/eyes/exclusions`, and the Eyes panel on the
  Age profiles tab.
- **Phase 4:** the Eye Reconstruction module renders the edits into video. Pose-projected 3D eye geometry
  moves the eye as a unit, the iris is never resized and blinks are kept; reference guidance follows
  only age-related soft tissue.
- **Phase 5:** a comparison of eye properties across age profiles.
