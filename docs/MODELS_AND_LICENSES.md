# Models and licences

AEVEX Studio is mostly classical computer vision and signal processing. It runs on a CPU. The only
learned models it uses are small, permissively licensed ones for **finding and tracking faces**. None
of them generate faces.

Generative output comes from one place: Google Gemini, used only for **generative reference
keyframes**. It is opt-in, needs your own API key, and asks for an acknowledgement before any frame
leaves the machine.

`aevex models download` fetches the models; `aevex models list` shows their sources and licences.

## Bundled models

| Model | Used for | Licence | Commercial use |
|---|---|---|---|
| MediaPipe Face Landmarker | 478 landmarks, 52 blendshapes, head pose | Apache-2.0 | Yes |
| MediaPipe Selfie Multiclass | Hair, face-skin, body-skin and clothes segmentation | Apache-2.0 | Yes |
| OpenCV SFace | Identity embedding (consistency checks, grouping faces into people, evaluation) | Apache-2.0 | Yes |
| OpenCV YuNet | Face detection for small or distant faces | MIT | Yes |
| BiSeNet face parsing (optional) | Finer brow/eye/lip/hair masks | MIT code; weights trained on CelebAMask-HQ (non-commercial data) | **Review first**; off unless `--include-optional` |

**Canonical face mesh.** `backend/aevex/assets/canonical_face_model.obj` comes from MediaPipe
(Apache-2.0). It is the shared coordinate frame for pose, the face-geometry editor, UV profiles and
CGI accessories.

## What AEVEX does not ship

- **No face-swap, re-enactment or face-generation networks.** De-aging, retouching and reshaping are
  deterministic image operations on the person's own pixels.
- **No neural voice conversion or voice cloning.** Voice edits are WORLD-vocoder DSP (pitch, formants,
  tremor, breathiness) on detected speech only. Actor-specific voice models would need explicit
  voice-likeness authorisation; none is included.
- **No pretrained actor-specific adapters.** The adapter system (LoRA, per-character, isolated) ships
  with a clearly labelled test-fixture base model only.

## Generative service: Google Gemini (optional)

Gemini image models (`gemini-nano-banana-2.1`, `gemini-3.1-flash-lite-image`) generate reference
keyframes that the deterministic engine then follows. Use is governed by Google's API terms and your
account's quota; free-tier keys may have no image quota.

- **What is sent:** selected face crops, and only after the request is acknowledged in the editor.
- **What is stored:** results are kept per project as "generated references", labelled with provider
  and model, and listed in each render's provenance file.

## Third-party software (main dependencies)

| Component | Licence |
|---|---|
| FastAPI, Pydantic, SQLAlchemy, Uvicorn | MIT |
| Celery, Redis client | BSD |
| NumPy, SciPy | BSD |
| OpenCV (contrib) | Apache-2.0 |
| MediaPipe, ONNX Runtime | Apache-2.0 / MIT |
| PyAV, FFmpeg | BSD / LGPL-2.1+ |
| pyworld (WORLD vocoder) | MIT (WORLD: modified BSD) |
| trimesh, shapely | MIT / BSD |
| cryptography | Apache-2.0 / BSD |
| Next.js, React, TanStack Query, Zustand, Radix UI, lucide-react, Tailwind CSS | MIT (lucide: ISC) |
| hls.js | Apache-2.0 |

The Docker images use Debian's FFmpeg build (LGPL/GPL components as packaged by Debian). If you
redistribute images, check the FFmpeg configuration you ship.

## Outputs

Every render embeds `comment=Contains AI-assisted visual and/or audio modifications made with AEVEX
Studio.` and `aevex_ai_modified=true` in its metadata. It is accompanied by a provenance JSON
recording:

- a hash of the edit document;
- the modules used;
- base-model checksums;
- any generative references;
- the footage-rights summary.

Software licences say nothing about the footage you edit. Rights for media, likeness and voice are
recorded per asset in AEVEX (see [PRIVACY_AND_CONSENT.md](PRIVACY_AND_CONSENT.md)).
