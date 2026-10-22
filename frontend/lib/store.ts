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
/** A person in the clip: the face tracks that show them, whether they are edited, and their own edits (null: shared). */
export interface Person { id: string; name: string; tracks: number[]; edit: boolean; modules?: Record<string, ModuleState> | null }
export interface AccessoryMaterial { frame_color: string; metalness: number; roughness: number; lens_tint: string; lens_opacity: number }
/** A worn accessory (built-in or imported model); ``person`` limits it to one person. */
export interface AccessoryInstance {
  id: string; accessory_id: string; enabled: boolean; offset_cm: [number, number, number]; rotation_deg: [number, number, number];
  scale: number; material: AccessoryMaterial; shadows: boolean; reflections: boolean; occlusion: boolean; person: string | null;
}
export interface EditDoc {
  version?: number; targets?: { track_ids: number[] }; modules: Record<string, ModuleState>;
  features?: Record<string, FeatureEdit>; people?: Person[] | null; discarded?: number[]; accessories?: AccessoryInstance[];
  [k: string]: unknown;
}

/** Whole-clip settings: always edited in the shared set, whoever is selected. */
export const GLOBAL_MODULES = ["temporal", "voice"];
/** "all" edits everyone who uses the shared edits; a person id edits that person only. */
export type Scope = "all" | string;

export function personOf(doc: EditDoc, scope: Scope) {
  return scope === "all" ? undefined : doc.people?.find((p) => p.id === scope);
}
/** The edits the current scope sees: the person's own edits, or the shared ones. */
export function modulesOf(doc: EditDoc, scope: Scope): Record<string, ModuleState> {
  return personOf(doc, scope)?.modules ?? doc.modules;
}
const ownCopy = (shared: Record<string, ModuleState>) =>
  Object.fromEntries(Object.entries(shared).filter(([k]) => !GLOBAL_MODULES.includes(k)));
function withPeople(d: EditDoc, people: Person[], discarded: number[] = d.discarded ?? []): EditDoc {
  const gone = new Set(discarded);
  const kept = people.map((p) => ({ ...p, tracks: p.tracks.filter((t) => !gone.has(t)) })).filter((p) => p.tracks.length);
  const track_ids = kept.filter((p) => p.edit).flatMap((p) => p.tracks).sort((a, b) => a - b);
  return { ...d, people: kept, discarded: [...gone].sort((a, b) => a - b), targets: { track_ids } };
}
/** Change the module set the scope edits; a person's first edit starts from a copy of the shared edits. */
function changeModules(d: EditDoc, scope: Scope, fn: (mods: Record<string, ModuleState>) => Record<string, ModuleState>, m?: string): EditDoc {
  const person = personOf(d, scope);
  if (!person || (m && GLOBAL_MODULES.includes(m))) return { ...d, modules: fn(d.modules) };
  if (!m) {  // whole-set changes (presets) keep the shared whole-clip settings shared
    const next = fn(person.modules ?? ownCopy(d.modules));
    return { ...d, people: d.people!.map((p) => (p.id === scope ? { ...p, modules: ownCopy(next) } : p)) };
  }
  return { ...d, people: d.people!.map((p) => (p.id === scope ? { ...p, modules: fn(p.modules ?? ownCopy(d.modules)) } : p)) };
}

export type View = "compare" | "side" | "before" | "after" | "mesh" | "masks" | "split";
export type Tool = "view" | "brush";
export const BRUSH_EFFECTS = ["smooth", "wrinkles", "heal", "lighten", "darken", "warm", "cool", "saturate", "desaturate",
                              "sharpen", "lift", "protect", "erase"] as const;
export type BrushEffect = (typeof BRUSH_EFFECTS)[number];

interface EditorState {
  doc: EditDoc;
  /** The project ``doc`` was loaded for; nothing may be saved or migrated for any other (or none). */
  projectId: string | null;
  dirty: boolean;
  past: EditDoc[];
  future: EditDoc[];
  lastRecord: number;
  frame: number;
  view: View;
  tool: Tool;
  peek: boolean;
  playing: boolean;
  scope: Scope;
  overlays: { marks: boolean; faces: boolean };
  brush: { effect: BrushEffect; size: number; strength: number; feather: number };
  setDoc: (d: EditDoc, projectId: string) => void;
  setParam: (m: string, k: string, v: Stored, side?: Side) => void;
  resetParam: (m: string, k: string, side?: Side) => void;
  resetModule: (m: string) => void;
  toggleModule: (m: string, on: boolean) => void;
  applyPreset: (modules: Record<string, Record<string, ParamValue>> | null) => void;
  setTracks: (ids: number[]) => void;
  setScope: (s: Scope) => void;
  initPeople: (people: Person[]) => void;
  renamePerson: (id: string, name: string) => void;
  setPersonEdit: (id: string, on: boolean) => void;
  separateEdits: (id: string) => void;
  shareEdits: (id: string) => void;
  copyEditsToEveryone: (id: string) => void;
  addPerson: (tracks: number[]) => string;
  assignTracks: (tracks: number[], personId: string) => void;
  discardTracks: (tracks: number[]) => void;
  restoreTracks: (tracks: number[]) => void;
  addAccessory: (a: AccessoryInstance) => void;
  updateAccessory: (id: string, patch: Partial<AccessoryInstance>) => void;
  removeAccessory: (id: string) => void;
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
  toggleOverlay: (k: "marks" | "faces") => void;
  setBrush: (b: Partial<EditorState["brush"]>) => void;
  markSaved: () => void;
}

const HISTORY = 100;

// Development hot reloads re-run this module. A fresh store would start from an empty document that the open
// editor could autosave over the real one, so the editing state is carried over to the new store.
const hot = globalThis as { __aevexEditorState?: Partial<EditorState> };
const DATA_KEYS = ["doc", "projectId", "dirty", "past", "future", "lastRecord", "frame", "view", "tool", "scope", "overlays", "brush"] as const;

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
  const mod = (mods: Record<string, ModuleState>, m: string) => mods[m] ?? { enabled: true, params: {} };
  /** Edit one module in the current scope's set. */
  const editModule = (m: string, fn: (cur: ModuleState | undefined, mods: Record<string, ModuleState>) => Record<string, ModuleState>) =>
    edit((d) => changeModules(d, get().scope, (mods) => fn(mods[m], mods), m));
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
    scope: "all",
    overlays: { marks: false, faces: true },
    brush: { effect: "smooth", size: 0.08, strength: 70, feather: 0.5 },
    projectId: null,
    ...hot.__aevexEditorState,
    setDoc: (doc, projectId) => set((s) => ({
      doc: { ...doc, modules: doc.modules ?? {} }, projectId, dirty: false, past: [], future: [],
      scope: s.scope === "all" || s.projectId !== projectId || !doc.people?.some((p) => p.id === s.scope) ? "all" : s.scope,
    })),
    setParam: (m, k, v, side = "both") => editModule(m, (_, mods) => {
      const cur = mod(mods, m);
      const next: ModuleState = side === "both"
        ? { ...cur, enabled: true, params: { ...cur.params, [k]: v } }
        : { ...cur, enabled: true, link_sides: false, [side]: { ...(cur[side] ?? {}), [k]: v } };
      return { ...mods, [m]: next };
    }),
    resetParam: (m, k, side = "both") => editModule(m, (cur, mods) => {
      if (!cur) return mods;
      const key = side === "both" ? "params" : side;
      const dict = { ...(cur[key] ?? {}) };
      delete dict[k];
      return { ...mods, [m]: { ...cur, [key]: dict } };
    }),
    resetModule: (m) => editModule(m, (_, mods) => {
      const next = { ...mods };
      delete next[m];
      return next;
    }),
    toggleModule: (m, on) => editModule(m, (_, mods) => ({ ...mods, [m]: { ...mod(mods, m), enabled: on } })),
    applyPreset: (modules) => edit((d) => changeModules(d, get().scope, (mods) => {
      const keep = Object.fromEntries(Object.entries(mods).filter(([k]) => k === "brush" || GLOBAL_MODULES.includes(k)));  // presets never wipe brushwork
      return modules ? { ...keep, ...Object.fromEntries(Object.entries(modules).map(([k, p]) => [k, { enabled: true, params: p }])) } : keep;
    })),
    setTracks: (ids) => edit((d) => ({ ...d, targets: { track_ids: ids } })),
    setScope: (scope) => set({ scope }),
    initPeople: (people) => set((s) => ({ doc: withPeople(s.doc, people), dirty: true })),
    renamePerson: (id, name) => edit((d) => ({ ...d, people: (d.people ?? []).map((p) => (p.id === id ? { ...p, name } : p)) })),
    setPersonEdit: (id, on) => edit((d) => withPeople(d, (d.people ?? []).map((p) => (p.id === id ? { ...p, edit: on } : p)))),
    separateEdits: (id) => edit((d) => ({ ...d, people: (d.people ?? []).map((p) => (p.id === id ? { ...p, modules: p.modules ?? ownCopy(d.modules) } : p)) })),
    shareEdits: (id) => edit((d) => ({ ...d, people: (d.people ?? []).map((p) => (p.id === id ? { ...p, modules: null } : p)) })),
    copyEditsToEveryone: (id) => edit((d) => {
      const own = d.people?.find((p) => p.id === id)?.modules;
      if (!own) return d;
      const shared = Object.fromEntries(Object.entries(d.modules).filter(([k]) => GLOBAL_MODULES.includes(k)));
      return { ...d, modules: { ...ownCopy(own), ...shared }, people: (d.people ?? []).map((p) => ({ ...p, modules: null })) };
    }),
    addPerson: (tracks) => {
      const d = get().doc;
      const n = Math.max(0, ...(d.people ?? []).map((p) => Number(p.id.replace(/\D/g, "")) || 0)) + 1;
      const id = `p${n}`;
      const set_ = new Set(tracks);
      const others = (d.people ?? []).map((p) => ({ ...p, tracks: p.tracks.filter((t) => !set_.has(t)) }));
      edit((doc) => withPeople(doc, [...others, { id, name: `Person ${n}`, tracks, edit: true, modules: null }],
                               (doc.discarded ?? []).filter((t) => !set_.has(t))));
      return id;
    },
    assignTracks: (tracks, personId) => edit((d) => {
      const set_ = new Set(tracks);
      const people = (d.people ?? []).map((p) => (p.id === personId ? { ...p, tracks: [...new Set([...p.tracks, ...tracks])] }
                                                  : { ...p, tracks: p.tracks.filter((t) => !set_.has(t)) }));
      return withPeople(d, people, (d.discarded ?? []).filter((t) => !set_.has(t)));
    }),
    discardTracks: (tracks) => {
      edit((d) => withPeople(d, d.people ?? [], [...(d.discarded ?? []), ...tracks]));
      const s = get();
      if (s.scope !== "all" && !s.doc.people?.some((p) => p.id === s.scope)) set({ scope: "all" });
    },
    restoreTracks: (tracks) => edit((d) => withPeople(d, d.people ?? [], (d.discarded ?? []).filter((t) => !tracks.includes(t)))),
    addAccessory: (a) => edit((d) => ({ ...d, accessories: [...(d.accessories ?? []), a] })),
    updateAccessory: (id, patch) => edit((d) => ({ ...d, accessories: (d.accessories ?? []).map((a) => (a.id === id ? { ...a, ...patch } : a)) })),
    removeAccessory: (id) => edit((d) => ({ ...d, accessories: (d.accessories ?? []).filter((a) => a.id !== id) })),
    addMask: (m, stroke) => editModule(m, (_, mods) => {
      const cur = mod(mods, m);
      return { ...mods, [m]: { ...cur, enabled: true, masks: [...(cur.masks ?? []), stroke] } };
    }),
    removeMask: (m, id) => editModule(m, (cur, mods) => {
      if (!cur) return mods;
      return { ...mods, [m]: { ...cur, masks: (cur.masks ?? []).filter((x) => x.id !== id) } };
    }),
    clearMasks: (m, frame) => editModule(m, (cur, mods) => {
      if (!cur) return mods;
      return { ...mods, [m]: { ...cur, masks: frame === undefined ? [] : (cur.masks ?? []).filter((x) => x.frame !== frame) } };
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

if (process.env.NODE_ENV !== "production") {
  useEditor.subscribe((s) => {
    hot.__aevexEditorState = Object.fromEntries(DATA_KEYS.map((k) => [k, s[k]])) as Partial<EditorState>;
  });
}
