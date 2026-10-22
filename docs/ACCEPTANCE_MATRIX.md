# Acceptance matrix

What has been verified, how, and what has not. "Tested" means an automated test in `backend/tests`
passes on real footage, or on synthetic data where stated. Everything else is labelled as it is.
The test clips are seven short stock clips (Mixkit, one to four faces, indoor and outdoor), which is
not a broad benchmark.

Run `POST /projects/{id}/evaluations` (the Export tab's quality check) on your own renders to measure
the same things on your footage.

| Scenario | Status | Evidence / notes |
|---|---|---|
| Frontal talking head | Tested | `test_edits.py` (mask locality, wrinkle direction, pores kept), `test_face_geometry.py` |
| Turned head / profile | Tested (≤ ~45°) | Geometry 3-D projection test on a turned clip; accessory temple occlusion at 70° (`test_cgi.py`). Full profiles: landmarking degrades, not evaluated |
| Fast motion | Partly tested | Flicker with vs without stabilisation (`test_temporal_stabilisation_reduces_edit_flicker`); one clip |
| Blinking | Tested | Iris edits gated by blink (`test_edits.py`); accessory lock holds through blinks (`test_cgi.py` clip) |
| Talking / jaw motion | Tested | Lower-face lift damped by jaw opening; voice timing, sync and locality (`test_voice.py`) |
| Smiling / expressions | Tested | Smile-aware fold fill and expression-line retention; evaluation measures blendshape change |
| Several people, cuts | Tested | Track grouping across a cut, co-occurrence split, per-person edits and discarding (`test_people_renders.py`) |
| Skin tones | Partly tested | Clips include darker and lighter skin; tone, under-eye and texture-cover tests pass on both kinds of clip. No systematic study |
| Low light / noise | Not evaluated | No low-light test clip. Texture cover clones existing grain, but noise handling is unmeasured |
| Facial hair | Not evaluated | Beards are not segmented separately; skin edits may reach stubble |
| Real glasses on the subject | Not evaluated | Under-eye and eye edits do not model lens refraction or frames |
| Hands in front of the face | Known limitation | No hand segmentation; brush and module masks follow the face, and CGI temples can draw over a hand |
| Hats / headwear (CGI) | Tested (pose lock) | Lens anchors within 4 % of eye distance across a moving clip; no hair-volume fitting, so adjust *Fit* for big hair |
| Imported 3D accessories | Tested | GLB import, scaling, catalogue and deletion (`test_cgi.py`) |
| Jewellery on the neck | Tested (synthetic chain) | Detected; untouched by neck edits; not dragged by reshaping (`test_ornaments.py`). Reference-only pendant test still open |
| Cheek contouring | Tested | Inward contour, pinned features, untouched background, sides, confidence (`test_cheek_contour.py`) |
| Eye reconstruction from references | Partly tested | Multi-view fit on synthetic views with a known answer; consistency on one turning stock clip; API path (`test_periocular.py`). Eye edits in video: unit moves, iris unscaled, blinks kept, 3D prominence, stable over a clip (`test_eye_reconstruction.py`). No authorised multi-angle footage |
| Live render playback | Tested | Signed HLS stream, end marker, playable copy, one render at a time (`test_people_renders.py`) |
| Server restart mid-render | Tested | Interrupted jobs are recorded as failed with a clear message (`test_people_renders.py`) |
| Long clips (minutes) | Exercised, not benchmarked | A 4-min 1080p multi-person clip renders end to end; speed depends on face size (≈1–10 fps on an M1) |
| Docker Compose | Written, not run here | `docker-compose.yml` / `docker-compose.gpu.yml`; Docker was not available on the development machine |

## Evaluation metrics (per render)

Thresholds are starting points, calibrated on synthetic cases; tune them on your own footage.

| Metric | Check | Meaning |
|---|---|---|
| `identity` | ≥ 0.6 | SFace cosine similarity, original vs edited |
| `sharpness` | ≥ 0.7 | Face Laplacian variance, edited ÷ original |
| `seam` | ≤ 0.27 | Boundary gradient of the edit; a 4 px feather scores ~0.22, a hard edge ~0.31 |
| `flicker` | ≤ 1.5 | Motion-compensated change of the correction layer (8-bit levels) |
| `landmark_jitter` | ≤ 1.3 | Re-tracked landmark acceleration, edited ÷ original |
| `expression` | ≤ 0.08 | Mean change of 12 expression blendshapes |
| `eye_shape_jitter` | ≤ 1.3 | Eye-width jerk from re-tracked landmarks, edited ÷ original |
| `iris_size_jitter` | ≤ 1.3 | Spread of the iris-diameter ratio, edited ÷ original (an iris must not pulse) |
| `blink_correlation` | ≥ 0.9 | Eyelid-opening series, edited vs original (blinks stay where they were); only when the clip blinks |
| `blink_lag_frames`, `gaze_lag_frames` | \|x\| ≤ 1 | Cross-correlation lag of blinks and gaze, edited vs original |
| `gaze_correlation` | ≥ 0.9 | Iris position within the eye opening (5-frame average), edited vs original; only when the eyes move beyond re-tracking noise |
| `eye_detail` | ≥ 0.85 | Eye-region sharpness (creases, lashes, iris), edited ÷ original |
| `av_offset_ms` | \|x\| ≤ 20 | Audio envelope lag against the original |
| `intelligibility` | ≥ 0.8 | Band-envelope correlation (a STOI-like proxy, not STOI) |

Human ratings (1–5 for realism, identity, temporal stability, naturalness and lip sync) are stored
next to each report. The metrics are measurements, not proof of realism.
