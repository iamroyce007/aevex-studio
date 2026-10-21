"""Voice Mode A: parametric transformation of dialogue with the WORLD vocoder (DSP, not neural).

Only detected speech is re-synthesised; everything else is passed through bit-exactly, and every
processed segment keeps its exact sample length, so timing and lip sync cannot drift. Per segment:
  f0, spectral envelope (sp) and aperiodicity (ap) are analysed (DIO + StoneMask, CheapTrick, D4C);
  pitch        f0 × 2^(st/12)
  formant      sp frequency axis warped by (1 + %/100) (vocal-tract length cue)
  brightness   spectral tilt above 1 kHz (± up to 6 dB at Nyquist)
  breathiness  aperiodicity raised/lowered (more/less noise in the voice source)
  roughness    jitter (cycle-to-cycle f0) and shimmer (frame energy) smoothing; negative adds them
  tremor       4–8 Hz modulation removed from log f0 and log energy; negative adds a 5.5 Hz tremor
  clarity      presence region (≈3 kHz) lift and less aperiodicity there
  loudness     the processed segment follows the original loudness envelope
'voice age' is a macro that sets these parameters; 'intensity' scales every change. Without dialogue
separation (not integrated), background sound inside speech segments is re-synthesised too.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from scipy import signal

FRAME_MS = 5.0


@dataclass
class VoiceParams:
    pitch_st: float = 0.0
    formant_pct: float = 0.0
    brightness: float = 0.0  # −1..1
    breathiness: float = 0.0  # −1..1
    roughness_reduction: float = 0.0  # −1..1 (negative adds roughness)
    tremor_reduction: float = 0.0  # −1..1 (negative adds tremor)
    clarity: float = 0.0  # 0..1
    intensity: float = 1.0  # 0..1

    def scaled(self) -> VoiceParams:
        k = float(np.clip(self.intensity, 0, 1))
        return VoiceParams(self.pitch_st * k, self.formant_pct * k, self.brightness * k, self.breathiness * k,
                           self.roughness_reduction * k, self.tremor_reduction * k, self.clarity * k, 1.0)

    def is_identity(self) -> bool:
        s = self.scaled()
        return all(abs(v) < 1e-6 for k, v in asdict(s).items() if k != "intensity")


def from_controls(p: dict, reference: dict | None = None) -> VoiceParams:
    """Editor controls (+ optional reference-derived deltas) → parameters. Voice age drives the macro."""
    g = lambda k, d=0.0: float(p.get(k, d) if p.get(k) not in (None, "") else d)  # noqa: E731
    age = g("voice_age") / 100.0
    young, old = max(-age, 0.0), max(age, 0.0)
    vp = VoiceParams(
        pitch_st=g("pitch") + 1.5 * young - 1.0 * old,
        formant_pct=g("formant") + 5.0 * young - 3.0 * old,
        brightness=g("brightness") / 100 + 0.3 * young - 0.3 * old,
        breathiness=g("breathiness") / 100 - 0.2 * young + 0.3 * old,
        roughness_reduction=g("roughness_reduction") / 100 + 0.6 * young - 0.5 * old,
        tremor_reduction=g("tremor_reduction") / 100 + 0.6 * young - 0.4 * old,
        clarity=g("clarity") / 100 + 0.3 * young,
        intensity=g("intensity", 100) / 100,
    )
    if reference:
        for k, v in reference.items():
            setattr(vp, k, getattr(vp, k) + v)
    vp.brightness, vp.breathiness = float(np.clip(vp.brightness, -1, 1)), float(np.clip(vp.breathiness, -1, 1))
    vp.roughness_reduction = float(np.clip(vp.roughness_reduction, -1, 1))
    vp.tremor_reduction = float(np.clip(vp.tremor_reduction, -1, 1))
    vp.clarity = float(np.clip(vp.clarity, 0, 1))
    vp.pitch_st, vp.formant_pct = float(np.clip(vp.pitch_st, -12, 12)), float(np.clip(vp.formant_pct, -20, 20))
    return vp


# ------------------------------------------------------------------------------------- analysis
def analyze(x: np.ndarray, fs: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    import pyworld as pw

    xd = np.ascontiguousarray(x, np.float64)
    f0, t = pw.dio(xd, fs, frame_period=FRAME_MS, f0_floor=60.0, f0_ceil=800.0)
    f0 = pw.stonemask(xd, f0, t, fs)
    sp = pw.cheaptrick(xd, f0, t, fs)
    ap = pw.d4c(xd, f0, t, fs)
    return f0, sp, ap, t


def speech_regions(x: np.ndarray, fs: int, pad_s: float = 0.08, merge_s: float = 0.25, min_s: float = 0.12
                   ) -> list[tuple[int, int]]:
    """Speech = voiced frames (DIO) plus energetic frames next to them; merged, padded sample ranges."""
    import pyworld as pw

    if len(x) < fs // 10:
        return []
    hop = int(fs * FRAME_MS / 1000)
    f0, _ = pw.dio(np.ascontiguousarray(x, np.float64), fs, frame_period=FRAME_MS, f0_floor=60.0, f0_ceil=800.0)
    n = len(f0)
    frames = np.lib.stride_tricks.sliding_window_view(np.pad(x, (0, hop * n + hop)), hop)[::hop][:n]
    e = 10 * np.log10(np.mean(frames ** 2, axis=1) + 1e-12)
    floor = np.percentile(e, 10)
    voiced = f0 > 0
    if not voiced.any():
        return []
    ref = np.percentile(e[voiced], 50)
    loud = e > max(floor + 10, ref - 25)
    near = np.convolve(voiced.astype(float), np.ones(int(0.2 * 1000 / FRAME_MS)), "same") > 0
    active = voiced | (loud & near)
    regions, start = [], None
    for i, a in enumerate(np.r_[active, False]):
        if a and start is None:
            start = i
        elif not a and start is not None:
            regions.append([start, i])
            start = None
    merged: list[list[int]] = []
    gap = int(merge_s * 1000 / FRAME_MS)
    for r in regions:
        if merged and r[0] - merged[-1][1] <= gap:
            merged[-1][1] = r[1]
        else:
            merged.append(r)
    pad = int(pad_s * fs)
    out = []
    for a, b in merged:
        s, t = max(a * hop - pad, 0), min(b * hop + pad, len(x))
        if t - s >= min_s * fs:
            out.append((s, t))
    return out


# ----------------------------------------------------------------------------------- modification
def _voiced_runs(f0: np.ndarray) -> list[tuple[int, int]]:
    v = np.r_[False, f0 > 0, False].astype(int)
    d = np.diff(v)
    return list(zip(np.nonzero(d == 1)[0], np.nonzero(d == -1)[0]))


def _band(x: np.ndarray, lo: float, hi: float, rate: float) -> np.ndarray:
    if len(x) < 40:
        return np.zeros_like(x)
    b, a = signal.butter(2, [lo / (rate / 2), hi / (rate / 2)], "band")
    return signal.filtfilt(b, a, x, padlen=min(3 * max(len(a), len(b)), len(x) - 1))


def _tremor_band(lf: np.ndarray, rate: float) -> np.ndarray:
    """4–8 Hz component of a log-f0 run. Frame-level pitch-tracker spikes are median-filtered out first
    and the result is bounded, so removing it never injects artefacts."""
    return np.clip(_band(signal.medfilt(lf, 5), 4.0, 8.0, rate), -0.06, 0.06)


def modify(f0: np.ndarray, sp: np.ndarray, ap: np.ndarray, fs: int, vp: VoiceParams, seed: int = 0
           ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    vp = vp.scaled()
    f0, sp, ap = f0.copy(), sp.copy(), ap.copy()
    rate = 1000.0 / FRAME_MS
    rng = np.random.default_rng(seed)
    nbin = sp.shape[1]
    freqs = np.linspace(0, fs / 2, nbin)
    loge = np.log(sp.sum(1) + 1e-12)
    r, t = vp.roughness_reduction, vp.tremor_reduction
    for a, b in _voiced_runs(f0):
        lf = np.log(f0[a:b])
        if r > 0 and b - a >= 7:
            lf = lf + r * (signal.medfilt(lf, 7) - lf)
        elif r < 0:
            lf = lf + abs(r) * 0.012 * signal.savgol_filter(rng.normal(0, 1, b - a), min(5, (b - a) // 2 * 2 + 1) if b - a >= 5 else 1, 1) \
                if b - a >= 5 else lf
        if t > 0 and b - a >= 80:
            lf = lf - t * _tremor_band(lf, rate)
        elif t < 0:
            lf = lf + abs(t) * 0.02 * np.sin(2 * np.pi * 5.5 * np.arange(b - a) / rate)
        f0[a:b] = np.exp(lf)
    target_e = loge.copy()
    if r > 0:
        target_e = target_e + r * (signal.medfilt(loge, 5) - loge) * (f0 > 0)
    if t > 0:
        for a, b in _voiced_runs(f0):
            if b - a >= 80:
                target_e[a:b] -= t * _band(loge[a:b], 4.0, 8.0, rate)
    sp *= np.exp(target_e - loge)[:, None]
    if vp.pitch_st:
        f0 = f0 * 2 ** (vp.pitch_st / 12)
    if vp.formant_pct:
        alpha = 1 + vp.formant_pct / 100
        src = np.clip(freqs / alpha, 0, fs / 2)
        sp = np.stack([np.interp(src, freqs, row) for row in sp])
    gain_db = np.zeros(nbin)
    if vp.brightness:
        octs = np.log2(np.maximum(freqs, 1000) / 1000) / max(np.log2(fs / 2 / 1000), 1e-6)
        gain_db += 6 * vp.brightness * octs
    if vp.clarity:
        gain_db += 4 * vp.clarity * np.exp(-0.5 * (np.log2(np.maximum(freqs, 1) / 3000) / 0.5) ** 2)
        ap = ap * (1 - 0.3 * vp.clarity * np.exp(-0.5 * (np.log2(np.maximum(freqs, 1) / 2500) / 0.7) ** 2))[None, :]
    if gain_db.any():
        sp *= (10 ** (gain_db / 10))[None, :]
    if vp.breathiness:
        p = 1 - 0.6 * vp.breathiness if vp.breathiness > 0 else 1 + 1.5 * abs(vp.breathiness)
        ap = np.clip(ap, 1e-6, 1) ** p
    return f0, sp, np.clip(ap, 0, 1)


def _envelope(x: np.ndarray, fs: int, win_s: float = 0.03) -> np.ndarray:
    w = max(int(win_s * fs), 1)
    return np.sqrt(np.convolve(x * x, np.ones(w) / w, "same") + 1e-10)


def process_segment(x: np.ndarray, fs: int, vp: VoiceParams, seed: int = 0) -> np.ndarray:
    import pyworld as pw

    f0, sp, ap, _ = analyze(x, fs)
    f0, sp, ap = modify(f0, sp, ap, fs, vp, seed)
    y = pw.synthesize(f0, sp, ap, fs, FRAME_MS)
    y = np.pad(y, (0, max(len(x) - len(y), 0)))[:len(x)]
    gain = np.clip(_envelope(x, fs) / _envelope(y, fs), 0.25, 4.0)
    gain = np.convolve(gain, np.ones(int(0.02 * fs)) / int(0.02 * fs), "same")
    return (y * gain).astype(np.float32)


def process(audio: np.ndarray, fs: int, vp: VoiceParams, *, regions: list[tuple[int, int]] | None = None,
            fade_s: float = 0.02) -> tuple[np.ndarray, dict]:
    """(samples, channels) float32 → processed copy + report. Dialogue channel: mono as is, stereo via
    mid/side (side untouched), ≥3 channels: centre channel (index 2, film/broadcast order)."""
    audio = np.asarray(audio, np.float32)
    if audio.ndim == 1:
        audio = audio[:, None]
    out = audio.copy()
    ch = audio.shape[1]
    if ch == 1:
        voice = audio[:, 0]
    elif ch == 2:
        voice, side = 0.5 * (audio[:, 0] + audio[:, 1]), 0.5 * (audio[:, 0] - audio[:, 1])
    else:
        voice = audio[:, 2]
    report = {"sample_rate": fs, "channels": ch, "dialogue_channel": "mono" if ch == 1 else ("mid" if ch == 2 else "centre"),
              "params": asdict(vp.scaled()), "segments": 0, "speech_seconds": 0.0}
    if vp.is_identity():
        return out, report
    regions = speech_regions(voice, fs) if regions is None else regions
    new = voice.copy()
    fade = max(int(fade_s * fs), 1)
    for k, (s, t) in enumerate(regions):
        seg = process_segment(voice[s:t], fs, vp, seed=k)
        w = np.ones(t - s, np.float32)
        n = min(fade, (t - s) // 2)
        if n > 0:
            ramp = np.linspace(0, 1, n, dtype=np.float32)
            w[:n], w[-n:] = ramp, ramp[::-1]
        new[s:t] = voice[s:t] + w * (seg - voice[s:t])
    if ch == 1:
        out[:, 0] = new
    elif ch == 2:
        out[:, 0], out[:, 1] = new + side, new - side
    else:
        out[:, 2] = new
    report.update(segments=len(regions), speech_seconds=round(sum(t - s for s, t in regions) / fs, 3),
                  regions=[(round(s / fs, 3), round(t / fs, 3)) for s, t in regions][:200])
    return out, report


# ----------------------------------------------------------------------------- measurements
def voice_stats(x: np.ndarray, fs: int, max_s: float = 60.0) -> dict:
    """Speaker measurements on speech: f0 level/range, spectral tilt and centroid, harmonicity, jitter,
    shimmer and tremor index. Used for reference-guided parameters and the evaluation report."""
    regions = speech_regions(x, fs)
    if not regions:
        return {}
    chunks, total = [], 0
    for s, t in regions:
        chunks.append(x[s:t])
        total += t - s
        if total > max_s * fs:
            break
    f0s, tilts, cents, hnrs, jit, shim, trem = [], [], [], [], [], [], []
    rate = 1000.0 / FRAME_MS
    for c in chunks:
        f0, sp, ap, _ = analyze(c, fs)
        v = f0 > 0
        if v.sum() < 10:
            continue
        f0s.append(f0[v])
        freqs = np.linspace(0, fs / 2, sp.shape[1])
        spec = 10 * np.log10(sp[v].mean(0) + 1e-12)
        band = (freqs > 1000) & (freqs < min(8000, fs / 2))
        tilts.append(np.polyfit(np.log2(freqs[band] / 1000), spec[band], 1)[0])
        low = freqs < 4000
        pw_ = sp[v][:, low].mean(0)
        cents.append(float((freqs[low] * pw_).sum() / (pw_.sum() + 1e-12)))
        hnrs.append(float(1 - ap[v][:, low].mean()))
        for a, b in _voiced_runs(f0):
            if b - a >= 10:
                lf = np.log(f0[a:b])
                jit.append(float(np.mean(np.abs(np.diff(lf)))))
                le = np.log(sp[a:b].sum(1) + 1e-12)
                shim.append(float(np.mean(np.abs(np.diff(le)))))
            if b - a >= 80:
                trem.append(float(np.std(_tremor_band(np.log(f0[a:b]), rate))))
    if not f0s:
        return {}
    allf = np.concatenate(f0s)
    out = {"f0_median_hz": float(np.median(allf)),
           "f0_range_st": float(12 * np.log2(np.percentile(allf, 90) / np.percentile(allf, 10))),
           "tilt_db_per_oct": float(np.median(tilts)), "centroid_hz": float(np.median(cents)), "harmonicity": float(np.median(hnrs)),
           "speech_seconds": round(total / fs, 2)}
    if jit:
        out["jitter"], out["shimmer"] = float(np.median(jit)), float(np.median(shim))
    if trem:
        out["tremor"] = float(np.median(trem))
    return {k: round(v, 5) for k, v in out.items()}


def reference_deltas(current: dict, ref: dict, strength: float) -> dict:
    """Parameter deltas moving the current voice's measurements toward the reference's."""
    s = float(np.clip(strength, 0, 1))
    d: dict[str, float] = {}
    if current.get("f0_median_hz") and ref.get("f0_median_hz"):
        d["pitch_st"] = float(np.clip(12 * np.log2(ref["f0_median_hz"] / current["f0_median_hz"]), -6, 6)) * s
    if current.get("centroid_hz") and ref.get("centroid_hz"):
        d["formant_pct"] = float(np.clip(100 * (ref["centroid_hz"] / current["centroid_hz"] - 1), -15, 15)) * s
    if "tilt_db_per_oct" in current and "tilt_db_per_oct" in ref:
        d["brightness"] = float(np.clip((ref["tilt_db_per_oct"] - current["tilt_db_per_oct"]) / 6, -1, 1)) * s
    if "harmonicity" in current and "harmonicity" in ref:
        d["breathiness"] = float(np.clip(2 * (current["harmonicity"] - ref["harmonicity"]), -1, 1)) * s
    for key, param in (("jitter", "roughness_reduction"), ("tremor", "tremor_reduction")):
        if current.get(key) and key in ref:
            d[param] = float(np.clip(1 - ref[key] / current[key], -1, 1)) * s
    return d
