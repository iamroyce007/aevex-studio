"use client";

import { create } from "zustand";
import type { ParamValue } from "./api";
import type { Stored } from "./keyframes";

export interface ModuleState {
  enabled: boolean;
  params: Record<string, Stored>;
  left?: Record<string, Stored> | null;
  right?: Record<string, Stored> | null;
  link_sides?: boolean;
  masks?: MaskStroke[];
}
export type Side = "both" | "left" | "right";
export interface MaskStroke {
  id: string; frame: number; mode: "add" | "subtract" | "protect"; points: [number, number][]; radius: number; feather: number;
  target?: string; amount?: number; anchors?: unknown[];
}
export interface FeatureEdit { mode: "remove" | "reduce" | "preserve" | "enhance" | "reference_match"; amount: number; protect: boolean }
export interface EditDoc {
  version?: number; targets?: { track_ids: number[] }; modules: Record<string, ModuleState>;
  features?: Record<string, FeatureEdit>; [k: string]: unknown;
}

export type View = "compare" | "side" | "before" | "after" | "mesh" | "masks" | "split";
export type Tool = "view" | "brush";
export const BRUSH_EFFECTS = ["smooth", "wrinkles", "heal", "lighten", "darken", "warm", "cool", "saturate", "desaturate",
                              "sharpen", "lift", "protect", "erase"] as const;
export type BrushEffect = (typeof BRUSH_EFFECTS)[number];

interface EditorState {
  doc: EditDoc;
  dirty: boolean;
  past: EditDoc[];
  future: EditDoc[];
  lastRecord: number;
  frame: number;
  view: View;
  tool: Tool;
  peek: boolean;
  playing: boolean;
  overlays: { marks: boolean };
  brush: { effect: BrushEffect; size: number; strength: number; feather: number };
  setDoc: (d: EditDoc) => void;
  setParam: (m: string, k: string, v: Stored, side?: Side) => void;
  resetParam: (m: string, k: string, side?: Side) => void;
  resetModule: (m: string) => void;
  toggleModule: (m: string, on: boolean) => void;
  applyPreset: (modules: Record<string, Record<string, ParamValue>> | null) => void;
  setTracks: (ids: number[]) => void;
  addMask: (m: string, stroke: MaskStroke) => void;
  removeMask: (m: string, id: string) => void;
  clearMasks: (m: string, frame?: number) => void;
  setFeature: (id: string, edit: FeatureEdit | null) => void;
  undo: () => void;
  redo: () => void;
  setFrame: (f: number) => void;
  setView: (v: View) => void;
  setTool: (t: Tool) => void;
  setPeek: (p: boolean) => void;
  setPlaying: (p: boolean) => void;
  toggleOverlay: (k: "marks") => void;
  setBrush: (b: Partial<EditorState["brush"]>) => void;
  markSaved: () => void;
}

const HISTORY = 100;

export const useEditor = create<EditorState>((set, get) => {
  /** Apply a document change, recording undo history (rapid slider moves coalesce into one step). */
  const edit = (fn: (d: EditDoc) => EditDoc) =>
    set((s) => {
      const now = Date.now();
      const coalesce = now - s.lastRecord < 600;
      return {
        doc: fn(s.doc), dirty: true, future: [], lastRecord: now,
        past: coalesce ? s.past : [...s.past.slice(-HISTORY + 1), s.doc],
      };
    });
  const mod = (d: EditDoc, m: string) => d.modules[m] ?? { enabled: true, params: {} };
  return {
    doc: { modules: {} },
    dirty: false,
    past: [],
    future: [],
    lastRecord: 0,
    frame: 0,
    view: "compare",
    tool: "view",
    peek: false,
    playing: false,
    overlays: { marks: false },
    brush: { effect: "smooth", size: 0.08, strength: 70, feather: 0.5 },
    setDoc: (doc) => set({ doc: { ...doc, modules: doc.modules ?? {} }, dirty: false, past: [], future: [] }),
    setParam: (m, k, v, side = "both") => edit((d) => {
      const cur = mod(d, m);
      const next: ModuleState = side === "both"
        ? { ...cur, enabled: true, params: { ...cur.params, [k]: v } }
        : { ...cur, enabled: true, link_sides: false, [side]: { ...(cur[side] ?? {}), [k]: v } };
      return { ...d, modules: { ...d.modules, [m]: next } };
    }),
    resetParam: (m, k, side = "both") => edit((d) => {
      const cur = d.modules[m];
      if (!cur) return d;
      const key = side === "both" ? "params" : side;
      const dict = { ...(cur[key] ?? {}) };
      delete dict[k];
      return { ...d, modules: { ...d.modules, [m]: { ...cur, [key]: dict } } };
    }),
    resetModule: (m) => edit((d) => {
      const modules = { ...d.modules };
      delete modules[m];
      return { ...d, modules };
    }),
    toggleModule: (m, on) => edit((d) => ({ ...d, modules: { ...d.modules, [m]: { ...mod(d, m), enabled: on } } })),
    applyPreset: (modules) => edit((d) => {
      const keep = Object.fromEntries(Object.entries(d.modules).filter(([k]) => k === "brush"));  // presets never wipe brushwork
      return { ...d, modules: modules ? { ...keep, ...Object.fromEntries(Object.entries(modules).map(([k, p]) => [k, { enabled: true, params: p }])) } : keep };
    }),
    setTracks: (ids) => edit((d) => ({ ...d, targets: { track_ids: ids } })),
    addMask: (m, stroke) => edit((d) => {
      const cur = mod(d, m);
      return { ...d, modules: { ...d.modules, [m]: { ...cur, enabled: true, masks: [...(cur.masks ?? []), stroke] } } };
    }),
    removeMask: (m, id) => edit((d) => {
      const cur = d.modules[m];
      if (!cur) return d;
      return { ...d, modules: { ...d.modules, [m]: { ...cur, masks: (cur.masks ?? []).filter((x) => x.id !== id) } } };
    }),
    clearMasks: (m, frame) => edit((d) => {
      const cur = d.modules[m];
      if (!cur) return d;
      return { ...d, modules: { ...d.modules, [m]: { ...cur, masks: frame === undefined ? [] : (cur.masks ?? []).filter((x) => x.frame !== frame) } } };
    }),
    setFeature: (id, fe) => edit((d) => {
      const features = { ...(d.features ?? {}) };
      if (fe) features[id] = fe; else delete features[id];
      return { ...d, features };
    }),
    undo: () => set((s) => (s.past.length ? { doc: s.past[s.past.length - 1], past: s.past.slice(0, -1), future: [s.doc, ...s.future], dirty: true, lastRecord: 0 } : s)),
    redo: () => set((s) => (s.future.length ? { doc: s.future[0], future: s.future.slice(1), past: [...s.past, s.doc], dirty: true, lastRecord: 0 } : s)),
    setFrame: (frame) => set({ frame }),
    setView: (view) => set({ view }),
    setTool: (tool) => set({ tool }),
    setPeek: (peek) => set({ peek }),
    setPlaying: (playing) => set({ playing }),
    toggleOverlay: (k) => set((s) => ({ overlays: { ...s.overlays, [k]: !s.overlays[k] } })),
    setBrush: (b) => set((s) => ({ brush: { ...s.brush, ...b } })),
    markSaved: () => set({ dirty: false }),
  };
});

export const canUndo = () => useEditor.getState().past.length > 0;
