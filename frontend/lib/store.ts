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
export interface MaskStroke { id: string; frame: number; mode: "add" | "subtract" | "protect"; points: [number, number][]; radius: number; feather: number; anchors?: unknown[] }
export interface FeatureEdit { mode: "remove" | "reduce" | "preserve" | "enhance" | "reference_match"; amount: number; protect: boolean }
export type Side = "both" | "left" | "right";
export interface EditDoc {
  version?: number; targets?: { track_ids: number[] }; modules: Record<string, ModuleState>;
  features?: Record<string, FeatureEdit>; [k: string]: unknown;
}

interface EditorState {
  doc: EditDoc;
  dirty: boolean;
  frame: number;
  view: "after" | "before" | "split" | "masks" | "mesh" | "compare" | "side";
  setDoc: (d: EditDoc) => void;
  setParam: (m: string, k: string, v: Stored, side?: Side) => void;
  resetParam: (m: string, k: string, side?: Side) => void;
  resetModule: (m: string) => void;
  toggleModule: (m: string, on: boolean) => void;
  applyPreset: (modules: Record<string, Record<string, ParamValue>> | null) => void;
  setTracks: (ids: number[]) => void;
  addMask: (m: string, stroke: MaskStroke) => void;
  removeMask: (m: string, id: string) => void;
  setFeature: (id: string, edit: FeatureEdit | null) => void;
  setFrame: (f: number) => void;
  setView: (v: EditorState["view"]) => void;
  markSaved: () => void;
}

export const useEditor = create<EditorState>((set) => ({
  doc: { modules: {} },
  dirty: false,
  frame: 0,
  view: "compare",
  setDoc: (doc) => set({ doc: { ...doc, modules: doc.modules ?? {} }, dirty: false }),
  setParam: (m, k, v, side = "both") =>
    set((s) => {
      const cur = s.doc.modules[m] ?? { enabled: true, params: {} };
      const next: ModuleState = side === "both"
        ? { ...cur, enabled: true, params: { ...cur.params, [k]: v } }
        : { ...cur, enabled: true, link_sides: false, [side]: { ...(cur[side] ?? {}), [k]: v } };
      return { dirty: true, doc: { ...s.doc, modules: { ...s.doc.modules, [m]: next } } };
    }),
  resetParam: (m, k, side = "both") =>
    set((s) => {
      const cur = s.doc.modules[m];
      if (!cur) return s;
      const key = side === "both" ? "params" : side;
      const dict = { ...(cur[key] ?? {}) };
      delete dict[k];
      return { dirty: true, doc: { ...s.doc, modules: { ...s.doc.modules, [m]: { ...cur, [key]: dict } } } };
    }),
  resetModule: (m) =>
    set((s) => {
      const modules = { ...s.doc.modules };
      delete modules[m];
      return { dirty: true, doc: { ...s.doc, modules } };
    }),
  toggleModule: (m, on) =>
    set((s) => {
      const cur = s.doc.modules[m] ?? { enabled: on, params: {} };
      return { dirty: true, doc: { ...s.doc, modules: { ...s.doc.modules, [m]: { ...cur, enabled: on } } } };
    }),
  applyPreset: (modules) =>
    set((s) => ({
      dirty: true,
      doc: {
        ...s.doc,
        modules: modules ? Object.fromEntries(Object.entries(modules).map(([k, p]) => [k, { enabled: true, params: p }])) : {},
      },
    })),
  setTracks: (ids) => set((s) => ({ dirty: true, doc: { ...s.doc, targets: { track_ids: ids } } })),
  addMask: (m, stroke) =>
    set((s) => {
      const cur = s.doc.modules[m] ?? { enabled: true, params: {} };
      return { dirty: true, doc: { ...s.doc, modules: { ...s.doc.modules, [m]: { ...cur, masks: [...(cur.masks ?? []), stroke] } } } };
    }),
  removeMask: (m, id) =>
    set((s) => {
      const cur = s.doc.modules[m];
      if (!cur) return s;
      return { dirty: true, doc: { ...s.doc, modules: { ...s.doc.modules, [m]: { ...cur, masks: (cur.masks ?? []).filter((x) => x.id !== id) } } } };
    }),
  setFeature: (id, edit) =>
    set((s) => {
      const features = { ...(s.doc.features ?? {}) };
      if (edit) features[id] = edit; else delete features[id];
      return { dirty: true, doc: { ...s.doc, features } };
    }),
  setFrame: (frame) => set({ frame }),
  setView: (view) => set({ view }),
  markSaved: () => set({ dirty: false }),
}));
