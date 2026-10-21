"use client";

import { create } from "zustand";
import type { ParamValue } from "./api";

export interface ModuleState { enabled: boolean; params: Record<string, ParamValue> }
export interface EditDoc { version?: number; targets?: { track_ids: number[] }; modules: Record<string, ModuleState>; [k: string]: unknown }

interface EditorState {
  doc: EditDoc;
  dirty: boolean;
  frame: number;
  view: "after" | "before" | "split" | "masks";
  setDoc: (d: EditDoc) => void;
  setParam: (m: string, k: string, v: ParamValue) => void;
  resetParam: (m: string, k: string) => void;
  resetModule: (m: string) => void;
  toggleModule: (m: string, on: boolean) => void;
  applyPreset: (modules: Record<string, Record<string, ParamValue>> | null) => void;
  setTracks: (ids: number[]) => void;
  setFrame: (f: number) => void;
  setView: (v: EditorState["view"]) => void;
  markSaved: () => void;
}

export const useEditor = create<EditorState>((set) => ({
  doc: { modules: {} },
  dirty: false,
  frame: 0,
  view: "split",
  setDoc: (doc) => set({ doc: { ...doc, modules: doc.modules ?? {} }, dirty: false }),
  setParam: (m, k, v) =>
    set((s) => {
      const cur = s.doc.modules[m] ?? { enabled: true, params: {} };
      return { dirty: true, doc: { ...s.doc, modules: { ...s.doc.modules, [m]: { ...cur, enabled: true, params: { ...cur.params, [k]: v } } } } };
    }),
  resetParam: (m, k) =>
    set((s) => {
      const cur = s.doc.modules[m];
      if (!cur) return s;
      const params = { ...cur.params };
      delete params[k];
      return { dirty: true, doc: { ...s.doc, modules: { ...s.doc.modules, [m]: { ...cur, params } } } };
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
  setFrame: (frame) => set({ frame }),
  setView: (view) => set({ view }),
  markSaved: () => set({ dirty: false }),
}));
