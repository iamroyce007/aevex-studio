# AEVEX Studio — Architecture

AEVEX Studio is a non-destructive, AI-assisted video transformation and CGI studio for
cosmetic facial edits, reference-guided de-aging, voice rejuvenation and 3D accessories.
This document is the single architecture reference for all three product specifications
(core studio, video/voice/reference de-aging, facial micro-detail engine). Implementation
status per feature lives in [IMPLEMENTATION_PLAN.md](IMPLEMENTATION_PLAN.md); model and
dependency licensing in [MODELS_AND_LICENSES.md](MODELS_AND_LICENSES.md); consent, privacy
and provenance in [PRIVACY_AND_CONSENT.md](PRIVACY_AND_CONSENT.md).

## 1. System overview

```
 Browser (Next.js editor)
   │  REST (JSON) + signed media URLs (HTTP range)
   ▼
 FastAPI (aevex.main) ──────────── PostgreSQL (metadata, edit documents, audit log)
   │  enqueue                       Object storage: local FS or S3/MinIO
   ▼                                (sensitive classes encrypted at rest, AES-256-GCM envelope)
 Celery (Redis broker) ── queues: media | vision | audio
   │
   ▼
 Workers: FFmpeg/ffprobe · PyAV (NUT pipe framing) · MediaPipe · ONNX Runtime · NumPy/Numba · OpenCV · WORLD vocoder
```

* **API process** — CRUD, uploads, validation, signed media streaming, *single-frame interactive
  previews* (low latency, served from cached decoded frames + stored analysis).
* **Workers** — long-running jobs: ingestion/probing, proxy creation, face analysis, reference
  analysis, renders, voice processing, evaluation, retention purges. Jobs report stage +
  progress to the DB and honour cooperative cancellation. `JOB_BACKEND=thread` runs the same job
  functions in-process for zero-dependency local development.
* **Frontend** — Next.js App Router, Zustand (editor state, undo/redo), TanStack Query (server
  state, job polling), shadcn/Radix UI, React Three Fiber (accessory fitting preview).

## 2. Repository layout

```
backend/aevex/
  core/            config, db, auth & signed URLs, encryption at rest, audit, storage
  models/          SQLAlchemy ORM
  schemas/         Pydantic: API contracts + the EditDocument (non-destructive edit model)
  api/             FastAPI routers
  services/
    media_ingestion/   ffprobe probing, FFmpeg capability detection, format matrix, validation,
                       image / GIF / image-sequence ingestion
    transcoding/       frame decoder/encoder (FFmpeg ⇄ NUT ⇄ NumPy), export presets, proxies,
                       audio extraction & remux, colour/HDR metadata
    jobs/              Celery app, task wrappers, progress + cancellation
  ml/
    adapters/          model registry (paths, licences, availability, download)
    face/              landmarker, segmenter, tracker, identity embedders, pose, canonical mesh, regions, quality
    temporal/          One-Euro filters, optical flow, scene cuts, delta stabiliser
    imaging/           shared image ops (guided filter, frequency bands, Lab, compositing), Numba rasteriser
    transforms/        core modules: skin, age/wrinkles, eyes, hair, neck
    facial_details/    orchestration of the Advanced Face Details panel
    under_eye/ acne/ scars/ skin_marks/ eyebrows/ eyelashes/ sagging_skin/ facial_firmness/
    feature_tracking/ texture_reconstruction/ geometry_deformation/ reference_matching/
    reference_analysis/ reference_selection/ identity_preservation/ face_deaging/ age_conditioning/
    voice_analysis/ voice_deaging/ voice_conversion/ audio_separation/ audio_synchronization/
    cgi/               procedural accessory assets, GLB loading, software rasteriser renderer
    evaluation/        visual + audio metrics, human evaluation records
  pipeline/          processing graph, keyframe evaluation, analysis / render / preview drivers
frontend/            Next.js editor
docs/                architecture, plan, licences, privacy
```

The spec's `ml/` and `services/` monorepo folders map to `backend/aevex/ml/*` and
`backend/aevex/services/*` so they stay importable as one Python package.

## 3. Media engine

### 3.1 Probing and capability detection
* `ffprobe -show_format -show_streams` (+ first-frame side data for HDR mastering metadata, +
  packet timestamps over a window for VFR detection) → `MediaInfo`.
* `ffmpeg -encoders/-decoders/-muxers/-demuxers/-filters/-hwaccels` parsed once →
  `FFmpegCapabilities`. Export presets and decode paths are resolved against it; nothing assumes
  an encoder exists.
* A container/codec compatibility matrix decides whether audio can be stream-copied into the
  export container or must be transcoded (e.g. PCM → AAC for MP4, AAC → Opus for WebM).

### 3.2 Ingestion paths
| Input | Path |
|---|---|
| Any container/codec the system FFmpeg can decode (MP4, MOV, MKV, AVI, WebM, MPG, M4V, WMV, FLV, TS/MTS/M2TS, MXF, GIF; H.264, HEVC, AV1, VP8/9, ProRes, DNxHD/HR …) | decoded directly |
| Image sequence (ZIP of numbered PNG/JPEG/TIFF/…) | extracted, naturally sorted, transcoded to a lossless FFV1/MKV mezzanine at a user-given frame rate |
| Stills (JPEG, PNG, WebP, TIFF) | reference photos; decoded with FFmpeg/OpenCV, EXIF orientation applied |
| Audio (WAV, MP3, AAC, FLAC, AIFF, M4A, OGG) | probed; used as voice references or replacement tracks |

Validation: allowed container family, decodable video stream, a successful first-frame decode,
size/duration limits, and a warning list (VFR, interlaced, HDR, odd dimensions, missing audio).

### 3.3 Frame I/O with exact timestamps
```
decode:  ffmpeg -copyts -start_at_zero [-ss t] -i SRC -map 0:v:0 -vf [bwdif,]scale=…:in_color_matrix=…,format=bgr24|bgr48le
                -fps_mode passthrough -c:v rawvideo -f nut pipe:1   ──►  NUT demux (PyAV) ──► (pts, ndarray)
encode:  (pts, ndarray) ──► NUT mux (PyAV) ──► ffmpeg -itsoffset t0 -f nut -i pipe:0 -i AUDIO … -fps_mode passthrough <preset> OUT
```
* NUT carries a per-frame timestamp, so **variable frame rate is preserved exactly** and every
  decoded frame maps 1:1 to an output frame. Arbitrary rates (23.976, 59.94, 24, 25, 30, 60 …)
  need no special handling.
* All timestamps live on one **normalised timeline**: seconds relative to the source's format
  start. Analysis frame times, proxies, previews and exports all use it, which keeps audio in sync.
* FFmpeg autorotates during decode, so rotation metadata is applied once; outputs carry upright
  pixels and no rotation flag.
* High bit-depth sources (10/12-bit, ProRes, DNxHR HQX, HDR) decode to 16-bit (`bgr48le`); HDR
  transfer/primaries and mastering/CLL metadata are re-attached on export (HEVC Main10 / ProRes);
  an explicit `tonemap_sdr` option exists when the requested codec cannot carry HDR.
* Interlaced material is deinterlaced (`bwdif`, frame-rate preserving) when probed as interlaced.
* Memory is bounded: frames stream one at a time; only face ROIs are converted to float32.

### 3.4 Proxies and exports
* **Proxy** (proxy editing for large files): H.264, long side ≤ 1920 (≤ 1280 for > 4K), short GOP
  for scrubbing, every frame and timestamp preserved so proxy frame *i* ≡ source frame *i*.
  Analysis runs on the proxy decode (landmarks are resolution-normalised); final renders read the
  source.
* **Export presets** (resolved against capabilities): MP4 H.264, MP4 H.265 (Main/Main10), WebM
  VP9 (or AV1), MOV ProRes 422/HQ/4444, MOV/MXF DNxHR, MKV FFV1 lossless. Options: CRF/bitrate,
  encoder speed, resolution (aspect-preserving), frame rate (`source` keeps VFR timestamps;
  explicit rates use CFR conversion), audio codec/bitrate/channel layout (default: preserve),
  HDR mode, AI-disclosure metadata.

## 4. Face analysis

Per project, an **analysis job** decodes the proxy and stores `analysis.npz`:
frame times, scene-cut flags, and per face-track per frame: 478 landmarks (x, y, z), MediaPipe
blendshapes (52), facial transformation matrix, bbox and detection presence.

* **Landmarks**: MediaPipe Face Landmarker (VIDEO mode, up to `MAX_FACES`).
* **Tracking / identity association**: Hungarian matching on bbox IoU + landmark-shape distance,
  track re-identification after occlusions and cuts with an identity embedding
  (SFace ONNX by default, InsightFace ArcFace optional, appearance signature fallback).
* **Head pose**: solvePnP of the MediaPipe canonical face mesh (468 vertices, cm) against rigid
  landmarks, using an approximate pinhole camera (configurable vertical FOV; default 63°, matching
  MediaPipe's face-geometry environment). Pose drives 3D-aware deformation and CGI.
* **Segmentation**: MediaPipe selfie-multiclass (hair / face-skin / body-skin / clothes / other) run
  on a head-centred crop for resolution; optional BiSeNet face-parsing adapter (ONNX); optional SAM 2
  adapter for user-guided masks.
* **Region masks** are built per frame from landmarks in a face-local frame (handles roll, scale,
  yaw foreshortening) intersected with segmentation: face skin, forehead, under-eye sub-zones
  (bag, tear trough, lid crease band, lower orbital contour), crow's feet, nasolabial,
  marionette, cheeks, jowls, jawline band, eyes/iris/sclera, brows, lash lines, lips, hair, neck.
  The **neck** uses body-skin segmentation below the jawline rather than face landmarks.

## 5. The edit document and processing graph

### 5.1 EditDocument
A versioned JSON document per project (Pydantic `EditDocument`), never applied destructively:

```jsonc
{
  "version": 3,
  "targets": {"track_ids": [0]},
  "modules": {
    "skin":       {"enabled": true, "params": {"smoothing": 35, "pore_preservation": 70, …}, "masks": [ … ]},
    "under_eye":  {"enabled": true, "params": {"bags": {"keyframes": [{"frame": 0, "value": 60}, {"frame": 240, "value": 40}]}, …}},
    "eyebrows":   {"enabled": true, "params": {"left": {…}, "right": {…}, "link_sides": true}},
    …
  },
  "features": {"<feature-id>": {"mode": "preserve|reduce|remove|enhance|reference_match", "amount": 80, "protect": true}},
  "reference": {"age_profile_ids": ["…"], "target_age": 30, "reference_strength": 60, …},
  "accessories": [ … ],
  "voice": {"enabled": false, "mode": "dsp", …},
  "temporal": {"strength": 60},
  "export": {"preset": "mp4_h264", …}
}
```

* **Keyframes** — every numeric parameter is either a scalar or `{"keyframes": [...]}` with
  `linear | hold | ease` interpolation, evaluated per frame (`pipeline/keyframes.py`).
* **Manual masks / brushes** — strokes painted on any frame are converted to *mesh-anchored*
  coordinates (canonical-mesh triangle + barycentric weights; face-local affine coordinates outside
  the mesh) so they propagate automatically with tracking. Per-frame correction keyframes fix
  tracking failures.
* **People** — `people` groups face tracks into persons (suggested from SFace embeddings, never
  merging tracks seen in the same frame), each edited or not, optionally with its own `modules`;
  `discarded` lists tracks to ignore. `targets.track_ids` is derived from it. `EditDocument.for_track`
  gives each face its person's edits (whole-clip modules such as temporal and voice stay shared).
* **Feature-level edits** — detected skin marks (moles, warts, freckles, birthmarks, skin tags,
  spots, scars) have persistent IDs, mesh anchors, size/colour descriptors and an
  `identity_defining` flag; each gets its own mode/amount and an optional *protect* mask that all
  other skin filters respect.

### 5.2 Per-frame processing graph (render & preview)
```
decode frame ─► face state (temporal-stabilised landmarks, pose, visibility) ─► lazy mask cache
  ─► APPEARANCE stage (operate on face ROI, float32, frequency bands)
        skin-details (acne/scars/pigment/pores) → skin marks → under-eye → wrinkles/age
        → skin tone/smoothing → reference texture transfer → neck → eyes → eyebrows → eyelashes → hair
  ─► temporal delta stabilisation (flow-warped previous correction layer, consistency-gated)
  ─► GEOMETRY stage (single combined deformation field: firmness, lifting, brow/eyelid tightening)
  ─► CGI stage (accessories: pose-smoothed, occlusion, shadows, reflections)
  ─► composite ─► encode
```
Every node implements `Node.apply(ctx)`; nodes declare the masks they need, so the cache builds
each mask once per frame. The protect mask (feature *preserve*) is applied when compositing every
appearance node. Edits only ever touch masked ROIs — there is no global blur anywhere.

### 5.3 Renders and live playback
Each project has one render at a time: a new request cancels a running one.
- **Live stream:** the encoder writes the final file and, as a second output of the same ffmpeg
  process, an HLS stream (H.264, ≤ 1280 px, 1 s fMP4 segments) into `scratch/live/<job>/`.
  `GET /api/live/<job>/<user>/<exp>/<sig>/…` serves it with a per-job signed path. The editor plays
  it with hls.js up to the frame rendered so far, synced with the original.
- **When finished:** the stream is remuxed into a playable MP4, kept beside the download.
- **After a restart:** jobs from a previous process are recorded as interrupted (thread backend).

### 5.4 Temporal consistency
* Landmarks: optical-flow (pyramidal LK) prediction fused with detections + One-Euro filtering;
  eyelid/mouth landmarks use more responsive settings so blinks and speech are preserved.
* Pose: One-Euro on translation, filtered quaternion for rotation.
* Masks and the appearance correction layer: DIS optical flow warp of the previous frame,
  forward-backward consistency gating (prevents ghosting), blend weight set by
  `temporal.strength`.
* Scene cuts (histogram + luminance-difference detector, stored at analysis time) reset all
  temporal state.

## 6. Reference-guided de-aging

```
upload (photos / videos / voice) ─► consent check ─► encrypted storage ─► reference analysis job
  face detection → landmarks → quality metrics (size, sharpness, exposure, occlusion, expression,
  head angle, motion blur) → tracking → identity clustering (within the character only)
  → frame ranking → aligned crops + UV-space textures + attribute features ─► age profile
```
* **Age profiles** group references of one character at one approximate age. Each stores
  aggregated features: frontalised landmark proportions, eye/nose/jaw/cheek descriptors, skin
  colour and multi-band texture energy, wrinkle density per region, hairline height, brow density,
  facial-hair estimate, mark locations in UV space, and a median UV-space skin texture. Each
  feature carries a confidence; low-resolution or blurry archival sources produce low-confidence
  features that the engine down-weights or ignores.
* **Face de-aging engine (non-generative prototype)**: current-face texture is unwrapped to the
  canonical UV space through the tracked mesh; mid-frequency (age texture, wrinkles) and chroma
  are transferred from the reference profile while the current low-frequency shading (scene
  lighting) and expressions are kept; the edited UV layer is re-projected through the same mesh.
  Optional bounded geometry correction moves jaw/cheek contours toward reference proportions as a
  static, expression-independent offset. A target age interpolates between age profiles.
* **Optional generative refinement** sits behind the `GenerativeRefiner` adapter (Diffusers
  inpainting / reference-conditioned models). It is disabled unless the dependencies, weights and
  licence acknowledgement are present, and is labelled experimental in the UI.
* Identity similarity (SFace) is reported as one metric among several; it is never presented as
  proof of identity preservation.

## 7. Voice engine

* **Mode A — DSP rejuvenation** (always available): WORLD vocoder analysis (F0, spectral envelope,
  aperiodicity) → speaker-global parameter estimation → pitch shift with contour preservation,
  formant (envelope) warping, spectral tilt/brightness, aperiodicity (breathiness), jitter/tremor
  smoothing (roughness), envelope peak sharpening (clarity) → WORLD resynthesis, frame-synchronous
  so duration and timing are unchanged. Only speech regions are processed (VAD), with crossfades.
* **Reference-guided DSP**: parameters are estimated from analysis of authorised historical
  recordings (F0 distribution, formants, spectral tilt, HNR, jitter, speaking rate).
* **Mode B — neural conversion**: `VoiceConversionModel` adapter interface; enabled only when a
  licensed model is installed *and* an active voice-consent record exists. Otherwise the UI states
  it is unavailable. Generic pitch shifting is never labelled as neural de-aging.
* **Dialogue separation**: optional Demucs adapter; without it, processing applies to the full
  mix and the UI warns.
* Processed dialogue is time-aligned sample-for-sample, recombined with the background stem and
  muxed with the processed video.

## 8. CGI accessories
**Models.** Built-ins are generated procedurally in canonical face space (cm): two glasses, two
sunglasses, cap, fedora and beanie. Each triangle carries a part label (frame, lens, temple, hat,
brim). Imported GLB, glTF, OBJ and STL models are scaled and placed by category.

**Rendering, per face and frame** (`aevex/ml/cgi/`):
- **Pose and lock:** the solvePnP head pose projects the model in perspective. A 2D similarity,
  fitted from the projected canonical eyes (and forehead for hats) to the tracked landmarks, locks it
  to the real face. Only sub-pixel jitter is smoothed.
- **Rasterising:** OpenCV, far to near, 2× supersampled.
- **Occlusion:** a face-mesh depth buffer, a head ellipsoid inside the temple line, and the hair
  mask for temples.
- **Shading:** Blinn–Phong in linear light. The light side comes from the face's own shading and the
  exposure from the whites of the eyes.
- **Lenses:** tint, Fresnel-weighted mirrored-scene reflection and highlights.
- **Shadow:** an offset, blurred contact shadow on the skin.

Accessories are part of the edit document and can be limited to one person.

## 9. Security, consent and provenance
* Users, API tokens, project members and character members with roles (owner/editor/viewer).
  `AUTH_MODE=dev` maps unauthenticated requests to a local admin for development only.
* Media URLs are short-lived HMAC-signed links (so `<video>` tags work without headers).
* Reference media, voice recordings, embeddings, aligned crops and derived features are stored
  encrypted (per-object data keys wrapped by `AEVEX_MASTER_KEY`); S3 server-side encryption is
  also requested. TLS is terminated by the deployment's reverse proxy.
* Consent records (scope: face/voice, rights holder, attestation, optional signed release,
  validity window). Reference-guided face edits, voice conversion and reference analysis require an
  active consent of the right scope, enforced in API **and** workers.
* Retention per character with a periodic purge; explicit deletion of derived embeddings/caches;
  audit events for every reference upload, analysis, use in a render, download and deletion.
* Exports can embed AI-modification disclosure metadata and a provenance sidecar (inputs hashes,
  operations, model versions, consent IDs).
* No feature searches or matches identities outside a character's own authorised media.
