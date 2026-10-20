# Open-source repository evaluation (October 2026)

Method: each repository was shallow-cloned (large binaries skipped) and its source tree, README,
LICENSE files, dependency manifests and model-download code were read. Repository metadata
(last push, archive state, stars) came from the GitHub API, and model-card licences from the
Hugging Face API. **None of the ten projects was executed in this evaluation.** Most require CUDA
or pin old torch/numpy builds, so their capabilities are reported from source inspection, not
from runs. Only components actually integrated into AEVEX are claimed as working, and each of
those has its own test in `backend/tests`.

Licence statements here describe what the repositories declare. They are not legal advice: the
licences of weights and of the datasets they were trained on must be cleared by counsel before
commercial use.

## 1. Findings per repository

### luchaoqi/mytimemachine — *Personalized Facial Age Transformation* (SIGGRAPH 2025 / TOG)
* **State**: last commit 2026-02-02, 61 stars, not archived. Training + inference code released
  2025-08. The personalised dataset is **not** released.
* **Implemented**: StyleGAN2/pSp-based personalised aging on ~50 aligned images of one person
  (`scripts/train.py`, `training/coach_aging_*.py`), a *Blender* module that blends a global aging
  prior (SAM) with personalised latents (`models/blender.py`), and reference-guided inference over
  images (`scripts/reference_guided_inference.py`).
* **Not implemented in the repo**: video editing. The paper's "extendable to temporally consistent
  video editing" has no code here. A grep for video/temporal/optical-flow returns nothing.
* **Compatibility**: CUDA is hard-coded (`.cuda()` in 13 places). StyleGAN2 custom ops are
  JIT-compiled CUDA kernels. The conda environment pins CUDA 12.1/12.3 toolchains. It cannot run
  on CPU/MPS without patching.
* **Licence**: code MIT, but every required checkpoint is non-commercial or evaluation-only.
  StyleGAN2 is FFHQ-trained (NVIDIA source licence, non-commercial; FFHQ is BY-NC-SA). The SAM age
  prior and pSp are FFHQ-derived. IR-SE50 identity loss was trained on MS1M. The DEX VGG age
  classifier is under the bundled *InterDigital Limited Software Evaluation License* (research and
  evaluation only, explicitly no commercial use).
* **Verdict**: **architectural reference.** Its *global prior + personalised adapter + age-dependent
  blend* design directly informs AEVEX's isolated character adapters. Allowed at most as a
  research-only sidecar for non-commercial evaluation.

### facefusion/facefusion
* **State**: very active (last commit 2026-09-30, 30k stars). Python, ONNX Runtime 1.30, numpy 2.4,
  OpenCV-headless 5.0, Gradio 5.50. This is the closest dependency match to the AEVEX core
  environment.
* **Implemented**: face swap, deep swap, age modifier (`fran`, `styleganex_age`), face enhancer
  (GFPGAN/CodeFormer/GPEN/RestoreFormer++), expression restorer and face editor (LivePortrait ONNX),
  lip sync, frame enhance/colourise, background removal, voice extraction (UVR-MDX), NSFW content
  gate, job queue, FFmpeg/ffprobe builders.
* **Licence**: `LICENSE.md` contains only the line "OpenRAIL-AS license" and a copyright. Use-based
  restrictions apply, and the full terms are not in the repo. Model licences are declared per model
  in source (`__metadata__`). Of 90 models: InsightFace detectors/recogniser/inswapper,
  GPEN, wav2lip, SimSwap, BRIA RMBG and several upscalers are **non-commercial**. CodeFormer and
  StyleGANEX are S-Lab-1.0 (non-commercial). XSeg and yolo_face are GPL-3.0.
* **Notable components**:
  * `fran`: an ONNX conversion of ry-lu/pytorch-face-reaging-network, an unofficial MIT
    re-implementation of Disney's production re-aging network. Its weights were trained on a
    Kaggle "aged synthetic images" set generated per the paper, i.e. with an FFHQ/SAM pipeline,
    so provenance is unclear. The author states it is *"noticeably worse with turning old people to
    young."*
  * `bisenet_resnet_18/34`: yakhyo code is MIT, but the weights are trained on CelebAMask-HQ
    (non-commercial research data).
  * `live_portrait`: MIT. `uvr_mdxnet`: MIT. `yunet`: MIT.
* **Verdict**: **architectural reference + selective model reuse through AEVEX adapters** after
  per-model licence clearance. Never integrate face swapping or lip-sync processors: identity
  replacement contradicts identity-preserving de-aging and is a misuse vector.

### gerwang/facial-detail-manipulation — SEMM (ECCV 2022)
* **State**: last commit 2023-11-24, unmaintained. **No licence file**, so all rights are reserved.
* **Implemented**: 3D displacement-map ("detail") reconstruction and editing — expression, age,
  interactive wrinkle-line editing — rendered through Blender. It edits 3D detail maps, not
  photoreal video frames.
* **Compatibility**: Python 3.7, torch 1.9.0, pytorch3d 0.6.2, Blender 3.2, CUDA, the ibug face
  libraries, and the FaceScape bilinear model (non-commercial; access by application).
* **Verdict**: **reference only.** It validates AEVEX's choice to do wrinkle editing in a canonical
  UV parameterisation.

### axidex/Face-Retouching
* **State**: 0 stars, last commit 2026-07-03. GPL-3.0 C++ with pybind11, dlib and wavelib
  submodules.
* **Implemented**: single-image FabSoften (CVPRW 2020) re-implementation: GMM skin model, guided
  feathering, dynamic smoothing, wavelet texture restoration; CLI + GoogleTest. It has no
  temporal/video handling.
* **Licence**: GPL-3.0. It uses the dlib 68-point predictor (trained on iBUG 300-W,
  non-commercial) and BiSeNet weights (CelebAMask-HQ caveat).
* **Verdict**: **algorithm reference only.** AEVEX implements its own frequency-separated,
  texture-restoring retouch in Python; no GPL code is linked or copied.

### KlingAIResearch/LivePortrait (redirected from KwaiVGI/LivePortrait)
* **State**: active (last commit 2026-06-02, 19k stars).
* **Implemented**: implicit-keypoint portrait animation, stitching/retargeting (eyes, lips),
  video-to-video, Gradio app; an animals mode via X-Pose.
* **Compatibility**: torch 2.3.0, numpy 1.26.4 (numpy < 2), onnxruntime-gpu 1.18, Gradio 5.1;
  macOS requirements use torch CPU/MPS. These pins conflict with the AEVEX core environment
  (numpy 2.x).
* **Licence**: code MIT; weights MIT on Hugging Face (KlingTeam/LivePortrait). **But** the default
  cropper uses InsightFace detection/106-point landmarks (non-commercial), and X-Pose (animals) is
  non-commercial.
* **Verdict**: **adapt in an isolated service.** Replace the InsightFace cropper with MediaPipe
  crops. Use it for expression/performance restoration after geometry edits and as an
  expression-consistency evaluator. It is not used for identity changes.

### facebookresearch/sam2
* **State**: default-branch commit 2024-12-15 (repository pushed 2026-05-30), 20k stars, 489 open
  issues.
* **Implemented**: promptable image and video segmentation with memory propagation
  (`sam2_video_predictor.py`). The optional CUDA connected-components extension is not required.
* **Compatibility**: torch ≥ 2.5.1, torchvision ≥ 0.20.1, Python ≥ 3.10. It runs on CPU/MPS (slowly)
  and CUDA (fast).
* **Licence**: code **and** checkpoints Apache-2.0, confirmed on the HF model cards for
  sam2.1-hiera-tiny/large.
* **Verdict**: **integrate as an isolated inference service** for manual mask refinement and
  click-to-segment features (moles, scars, beard), plus mask propagation.

### google-ai-edge/mediapipe
* **State**: very active (commit 2026-10-20). Version 1.1.1 wheels are `py3-none` for macOS arm64
  and Linux x86_64/aarch64. The Tasks API is unchanged (`FaceLandmarker`, `ImageSegmenter`). The
  legacy `mp.solutions` namespace is gone in 1.x.
* **Licence**: Apache-2.0. Models (Face Landmarker v2, selfie multiclass) are Apache-2.0 per their
  model cards; re-check each card when adding models.
* **Verdict**: **integrate directly** (core landmarking, blendshapes, segmentation). **Verified in
  AEVEX tests.**

### Plachtaa/seed-vc
* **State**: **archived 2025-04-20.** GPL-3.0.
* **Implemented**: zero-shot voice conversion, singing VC, and a V2 AR+CFM model with accent
  conversion.
* **Compatibility**: `requirements.txt` pins torch 2.4.0 *and* nightly cu126 builds in the same
  file (conflicting), plus numpy 1.26.4, funasr and modelscope. Hugging Face weights carry no
  licence metadata.
* **Risk**: zero-shot speaker conversion is a voice-cloning capability.
* **Verdict**: **not recommended.** At most an evaluation-only, process-isolated GPL service gated by
  voice-likeness consent.

### RVC-Project/Retrieval-based-Voice-Conversion-WebUI
* **State**: active (commit 2026-08-04, 39k stars). MIT, with a Chinese-language addendum disclaiming
  responsibility for output.
* **Implemented**: per-speaker training (about 10 minutes of audio) and retrieval-based inference
  (ContentVec/HuBERT features, RMVPE/FCPE pitch, faiss index), plus a realtime GUI. The fairseq
  dependency has been removed.
* **Compatibility**: Python 3.12, torch 2.4.1 (pinned for DirectML), **numpy < 2**, Gradio 3.14 /
  setuptools < 81. These conflict with the AEVEX core.
* **Licence**: MIT code. Hugging Face `lj1995/VoiceConversionWebUI` weights are MIT. Pretraining
  data provenance should be confirmed.
* **Verdict**: **adapt as an isolated voice-adapter service.** A trained RVC model is exactly a
  disposable, per-character artifact. It may only be trained or used with an active voice-likeness
  consent.

### alperenuzun/basic-virtual-tryon-glasses
* **State**: README badge says MIT but there is **no LICENSE file**. Last commit 2026-02-08.
  `package.json` still lists React 16 / three 0.113 / clmtrackr while the README says MediaPipe.
* **Implemented**: webcam AR sunglasses — procedural model, face-mesh occluder, adaptive EMA
  smoothing, orthographic camera with landmark-derived rotation.
* **Verdict**: **reference only.** Its orthographic projection is wrong for cinematic close-ups.
  AEVEX uses a perspective camera, solvePnP pose against the canonical mesh and a depth occluder.

## 2. Integration matrix

| Repository | Code licence | Weights / data | Commercial use | Env conflicts with core | Decision | AEVEX module |
|---|---|---|---|---|---|---|
| MediaPipe | Apache-2.0 | Apache-2.0 | Yes | none | **Integrate directly** | `ml/face` |
| SAM 2 | Apache-2.0 | Apache-2.0 | Yes | torch ≥ 2.5 | **Isolated service** | `services/inference/sam2` |
| LivePortrait | MIT | MIT (InsightFace cropper NC) | Yes, if the cropper is replaced | numpy < 2, torch 2.3 | **Adapt, isolated service** | `ml/geometry_deformation` (expression restore) |
| RVC WebUI | MIT | MIT (verify data) | Likely, with consent | numpy < 2, torch 2.4.1 | **Adapt, isolated service** | `ml/voice_conversion` adapters |
| FaceFusion | OpenRAIL-AS (header only) | Mixed, many NC | Per model | small | **Reference + vetted ONNX reuse** | adapters (BiSeNet, UVR-MDX, FRAN for research) |
| MyTimeMachine | MIT | Non-commercial / evaluation-only | No | CUDA-only, conda | **Reference** (research sidecar at most) | `ml/age_conditioning` design |
| seed-vc | GPL-3.0 | unspecified | Copyleft + unclear | conflicting pins, archived | **Not recommended** | — |
| facial-detail-manipulation | none | FaceScape NC | No | py3.7 / torch 1.9 | **Reference only** | UV-space wrinkle design |
| Face-Retouching | GPL-3.0 | dlib/BiSeNet NC data | Copyleft | C++ build | **Algorithm reference** | `ml/transforms/skin` (independent impl.) |
| try-on glasses | unclear | — | Unclear | JS | **Reference only** | `ml/cgi` (own implementation) |

## 3. Unified inference architecture (validated changes)

1. **Core environment** (`backend`, Python 3.11): FFmpeg, MediaPipe, ONNX Runtime models
   (SFace identity, optional BiSeNet, optional UVR-MDX), NumPy/Numba image and DSP code,
   WORLD vocoder. No torch.
2. **Isolated inference services** (`services/inference/<name>`), each with its own lockfile and
   container, all speaking one small HTTP protocol (`/health`, `/info`, `/infer`) with file
   handles on a shared scratch volume:
   * `trainer` (torch + LoRA) — actor-adapter training and adapter-isolated inference;
   * `sam2` — interactive masks and propagation;
   * `liveportrait` — expression restoration and evaluation;
   * `rvc` — character voice adapters (consent-gated);
   * `generative` — Diffusers refinement (licence-gated).
   No torch-based project shares the core interpreter, so their numpy/torch pins never collide.
3. **Immutable base models** live in a content-addressed registry (SHA-256 verified at load,
   read-only mounts in containers). **Character adapters** are separate artifacts under
   character-scoped prefixes, are never merged, and are selected explicitly per project.
4. **Age conditioning**: AEVEX's trainable face model is a FRAN-style age-conditioned delta U-Net,
   independently implemented. No licensed production base weights exist yet. Until they do, only
   the adapter/isolation infrastructure is exercised, using a clearly labelled *test-fixture* base
   model.

## 4. Phased plan

See [IMPLEMENTATION_PLAN.md](IMPLEMENTATION_PLAN.md) for status. Order: media engine →
face analysis → deterministic regional edits (under-eye, skin detail, marks, brows, lashes) →
reference ingestion and frame ranking → reference-guided non-generative de-aging → adapter
registry with isolation tests → DSP voice → isolated neural services → evaluation suite → GPU
hardening.
