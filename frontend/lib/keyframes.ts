import type { ParamValue } from "./api";

export type Interp = "linear" | "hold" | "ease";
export interface Keyframe { frame: number; value: number; interp: Interp }
export interface Animated { keyframes: Keyframe[] }
export type Stored = ParamValue | Animated;

export const isAnimated = (v: unknown): v is Animated =>
  typeof v === "object" && v !== null && Array.isArray((v as Animated).keyframes);

/** Mirrors aevex.pipeline.keyframes.evaluate so the UI shows exactly what the renderer will use. */
export function evaluate(v: Stored | undefined, frame: number): ParamValue | undefined {
  if (!isAnimated(v)) return v;
  const k = v.keyframes;
  if (!k.length) return undefined;
  if (frame <= k[0].frame) return k[0].value;
  if (frame >= k[k.length - 1].frame) return k[k.length - 1].value;
  for (let i = 0; i < k.length - 1; i++) {
    const a = k[i], b = k[i + 1];
    if (a.frame <= frame && frame <= b.frame) {
      if (a.interp === "hold") return a.value;
      let t = (frame - a.frame) / Math.max(b.frame - a.frame, 1);
      if (a.interp === "ease") t = t * t * (3 - 2 * t);
      return a.value + (b.value - a.value) * t;
    }
  }
  return k[k.length - 1].value;
}

/** Set/replace the keyframe at ``frame`` (turning a static value into an animation when needed). */
export function setKey(v: Stored | undefined, frame: number, value: number, fallback: number, interp: Interp = "linear"): Animated {
  const keys = isAnimated(v) ? [...v.keyframes] : [];
  if (!isAnimated(v) && keys.length === 0 && typeof (v ?? fallback) === "number" && frame !== 0) {
    keys.push({ frame: 0, value: Number(v ?? fallback), interp });
  }
  const i = keys.findIndex((k) => k.frame === frame);
  const kf = { frame, value, interp: i >= 0 ? keys[i].interp : interp };
  if (i >= 0) keys[i] = kf; else keys.push(kf);
  keys.sort((a, b) => a.frame - b.frame);
  return { keyframes: keys };
}

export function removeKey(v: Animated, frame: number): Stored | undefined {
  const keys = v.keyframes.filter((k) => k.frame !== frame);
  if (keys.length === 0) return undefined;
  if (keys.length === 1) return keys[0].value;
  return { keyframes: keys };
}

/** Every keyframed frame in a document (timeline markers). */
export function keyFrames(doc: { modules: Record<string, { params: Record<string, unknown>; left?: Record<string, unknown> | null; right?: Record<string, unknown> | null }> }): number[] {
  const out = new Set<number>();
  for (const m of Object.values(doc.modules)) {
    for (const dict of [m.params, m.left ?? {}, m.right ?? {}]) {
      for (const v of Object.values(dict)) if (isAnimated(v)) v.keyframes.forEach((k) => out.add(k.frame));
    }
  }
  return [...out].sort((a, b) => a - b);
}
