"use client";

import * as Slider from "@radix-ui/react-slider";
import { ChevronDown, ChevronRight, Diamond, RotateCcw, Search } from "lucide-react";
import React, { useMemo, useState } from "react";
import type { Control, FeatureStatus, Module, ParamValue, Registry, Track } from "@/lib/api";
import { evaluate, type Interp, isAnimated, removeKey, setKey, type Stored } from "@/lib/keyframes";
import { PRESETS } from "@/lib/presets";
import { modulesOf, type Side, useEditor } from "@/lib/store";
import { PeoplePanel, ScopeBar } from "./People";
import { EyeReferenceSummary, ProfilePicker } from "./ProfilePicker";

export const TABS: [string, string][] = [["look", "Look"], ["skin", "Skin"], ["shape", "Age & shape"], ["features", "Features"],
                                         ["ai", "AI"], ["audio", "Audio"], ["export", "Export"]];
const MODULE_TAB: Record<string, string> = {
  skin: "skin", skin_details: "skin", under_eye: "skin", marks: "skin", age: "shape", firmness: "shape", face_geometry: "shape",
  cheek_contour: "shape", eye_reconstruction: "features",
  neck: "shape", eyes: "features", eyebrows: "features", eyelashes: "features", hair: "features", reference: "ai", voice: "audio",
  temporal: "export", brush: "look",
};
/** Presets that only set one module's own controls (other edits are untouched). */
const MODULE_PRESETS: Record<string, [string, Record<string, number>][]> = {
  cheek_contour: [
    ["Subtle", { cheek_fat: -30, buccal: -20, puffiness: -25, naturalness: 70 }],
    ["Moderate", { cheek_fat: -55, buccal: -40, lower_cheek: -30, puffiness: -40, cheekbone_definition: 25, naturalness: 60 }],
    ["Defined", { cheek_fat: -70, buccal: -60, lower_cheek: -45, puffiness: -50, cheekbone_definition: 55, jawline_definition: 50, naturalness: 50 }],
    ["Defined jaw", { face_slim: 60, double_chin: 100, jowl_fat: -75, chin_fat: -35, neck_fat: 50, jawline_definition: 70, naturalness: 35 }],
  ],
};
const PRESET_TEXT: Record<string, string> = {
  clear: "Remove every edit (brush strokes stay).", subtle: "Softer lines and fresher under-eyes; reads as well rested.",
  strong: "Deep wrinkle fading, skin tightening and a firmer jawline.", tighten: "Lift and tighten the lower face without retouching skin.",
  younger_lower_face: "Fuller midface, filled hollows, less sagging.", defined_jaw: "A tapered, more defined jaw and chin.",
};

function Status({ st }: { st?: FeatureStatus }) {
  if (!st || st.status === "available") return null;
  const tone = st.status === "experimental" ? "text-warn" : "text-bad";
  return <span title={st.reason} className={`ml-1.5 text-[10px] ${tone}`}>{st.status}</span>;
}

function ControlRow({ m, c, st, side }: { m: Module; c: Control; st?: FeatureStatus; side: Side }) {
  const frame = useEditor((s) => s.frame);
  const stored = useEditor((s) => {
    const ms = modulesOf(s.doc, s.scope)[m.id];
    if (!ms) return undefined;
    const own = side === "both" ? undefined : ms[side]?.[c.id];
    return (own !== undefined ? own : ms.params[c.id]) as Stored | undefined;
  });
  const set = useEditor((s) => s.setParam);
  const reset = useEditor((s) => s.resetParam);
  const sd: Side = m.sided && c.keyframable && c.kind !== "select" ? side : "both";
  const animated = isAnimated(stored);
  const value = evaluate(stored, frame);
  const numeric = c.kind === "slider" || c.kind === "bipolar" || c.kind === "number";
  const keyHere = animated ? stored.keyframes.find((k) => k.frame === frame) : undefined;
  const disabled = st?.status === "unavailable" || st?.status === "planned";
  const v = (value ?? c.default) as ParamValue;
  const changed = stored !== undefined && stored !== c.default;
  const put = (x: ParamValue) => set(m.id, c.id, animated && numeric ? setKey(stored, frame, Number(x), Number(c.default)) : x, sd);
  const toggleKey = () => {
    if (animated && keyHere) {
      const next = removeKey(stored, frame);
      if (next === undefined) reset(m.id, c.id, sd); else set(m.id, c.id, next, sd);
    } else set(m.id, c.id, setKey(stored, frame, Number(value ?? c.default), Number(c.default)), sd);
  };
  const cycle = () => {
    if (!animated || !keyHere) return;
    const order: Interp[] = ["linear", "ease", "hold"];
    const ni = order[(order.indexOf(keyHere.interp) + 1) % 3];
    set(m.id, c.id, { keyframes: stored.keyframes.map((k) => (k.frame === frame ? { ...k, interp: ni } : k)) }, sd);
  };
  return (
    <div className={`group py-1.5 ${disabled ? "opacity-40" : ""}`} title={disabled ? st?.reason : c.help || undefined}>
      <div className="flex items-center gap-1 text-[12px]">
        <span className={changed ? "text-text" : "text-text/80"}>{c.label}</span>
        <Status st={st} />
        <span className="ml-auto num text-mute">{numeric ? `${Math.round(Number(v))}${c.unit ? ` ${c.unit}` : ""}` : ""}</span>
        {numeric && c.keyframable && !disabled && (
          <button onClick={toggleKey} title={keyHere ? "Remove keyframe here" : "Add a keyframe at this frame"} aria-label="Keyframe"
                  className={`p-0.5 ${keyHere ? "text-accent" : animated ? "text-accent/60" : "text-mute opacity-0 group-hover:opacity-100 focus:opacity-100"}`}>
            <Diamond size={11} fill={keyHere ? "currentColor" : "none"} />
          </button>
        )}
        {keyHere && <button onClick={cycle} className="text-[10px] text-mute hover:text-text" title="Interpolation to the next keyframe">{keyHere.interp}</button>}
        <button onClick={() => reset(m.id, c.id, sd)} title="Reset" aria-label="Reset"
                className={`p-0.5 text-mute hover:text-text ${changed ? "" : "invisible"}`}><RotateCcw size={11} /></button>
      </div>
      {numeric && (
        <Slider.Root className="relative flex items-center h-4 mt-1 select-none touch-none" disabled={disabled}
                     min={c.min} max={c.max} step={1} value={[Number(v)]} onValueChange={([x]) => put(x)}>
          <Slider.Track className="relative grow h-[3px] rounded bg-line">
            {c.kind === "bipolar"
              ? <span className="absolute h-full bg-accent-2 rounded" style={{ left: `${Math.min(50, ((Number(v) - c.min) / (c.max - c.min)) * 100)}%`, right: `${100 - Math.max(50, ((Number(v) - c.min) / (c.max - c.min)) * 100)}%` }} />
              : <Slider.Range className="absolute h-full rounded bg-accent-2" />}
          </Slider.Track>
          <Slider.Thumb className={`block w-3 h-3 rounded-full shadow ${animated ? "bg-accent" : "bg-text"}`} aria-label={c.label} />
        </Slider.Root>
      )}
      {c.kind === "color" && <input type="color" disabled={disabled} value={String(v)} onChange={(e) => put(e.target.value)} className="mt-1 h-6 w-full rounded bg-transparent" />}
      {c.kind === "select" && (
        <select disabled={disabled} value={String(v)} onChange={(e) => put(e.target.value)} className="mt-1 w-full rounded bg-panel-2 border border-line text-[12px] p-1">
          {c.options.map((o) => <option key={o} value={o}>{o.replaceAll("_", " ")}</option>)}
        </select>
      )}
      {c.kind === "toggle" && <input type="checkbox" disabled={disabled} checked={Boolean(v)} onChange={(e) => put(e.target.checked)} className="mt-1 accent-[var(--color-accent)]" />}
      {c.kind === "profile" && (c.id === "age_profile" || c.id === "secondary_profile") && (
        <ProfilePicker disabled={disabled} value={String(v ?? "")} onChange={put} needEyes={m.id === "eye_reconstruction"} />
      )}
      {c.kind === "profile" && c.id !== "age_profile" && c.id !== "secondary_profile" && (
        <input disabled={disabled} value={String(v ?? "")} placeholder="Profile or generated reference id" onChange={(e) => put(e.target.value)}
               className="mt-1 w-full rounded bg-panel-2 border border-line text-[12px] p-1" />
      )}
    </div>
  );
}

function edited(m: Module, state: ReturnType<typeof useEditor.getState>["doc"]["modules"][string] | undefined, c: Control) {
  if (!state) return false;
  return [state.params, state.left ?? {}, state.right ?? {}].some((d) => d[c.id] !== undefined && d[c.id] !== c.default);
}

function ModuleSection({ m, features, filter, forceOpen }: { m: Module; features: Registry["features"]; filter?: (c: Control) => boolean; forceOpen?: boolean }) {
  const state = useEditor((s) => modulesOf(s.doc, s.scope)[m.id]);
  const toggle = useEditor((s) => s.toggleModule);
  const reset = useEditor((s) => s.resetModule);
  const setParam = useEditor((s) => s.setParam);
  const [open, setOpen] = useState(false);
  const [side, setSide] = useState<Side>("both");
  const controls = filter ? m.controls.filter(filter) : m.controls;
  if (!controls.length) return null;
  const isOpen = forceOpen || open;
  const n = m.controls.filter((c) => edited(m, state, c)).length;
  const groups = Array.from(new Set(controls.map((c) => c.group || "")));
  return (
    <section className="border-b border-line">
      <div className="flex items-center gap-2 px-3 h-9">
        <button onClick={() => setOpen(!open)} className="flex-1 flex items-center gap-1.5 text-left text-[13px] font-medium" aria-expanded={isOpen}>
          {isOpen ? <ChevronDown size={14} className="text-mute" /> : <ChevronRight size={14} className="text-mute" />}
          {m.label}
          {n > 0 && <span className="text-[11px] text-accent font-normal num">{n} edited</span>}
        </button>
        {state && (
          <>
            <label className="text-[11px] text-mute flex items-center gap-1" title="Turn this module on or off without losing its settings">
              <input type="checkbox" checked={state.enabled} onChange={(e) => toggle(m.id, e.target.checked)} className="accent-[var(--color-accent)]" /> On
            </label>
            <button onClick={() => reset(m.id)} className="text-[11px] text-mute hover:text-text">Reset</button>
          </>
        )}
      </div>
      {isOpen && (
        <div className="px-3 pb-3">
          {m.description && <p className="text-[11px] text-mute mb-1.5">{m.description}</p>}
          {MODULE_PRESETS[m.id] && (
            <div className="grid grid-cols-2 gap-1.5 mb-2">
              {MODULE_PRESETS[m.id].map(([label, params]) => (
                <button key={label} onClick={() => { reset(m.id); Object.entries(params).forEach(([k, v]) => setParam(m.id, k, v)); }}
                        className="flex-1 rounded bg-panel-2 hover:bg-line text-[11px] py-1">{label}</button>
              ))}
            </div>
          )}
          {m.sided && (
            <div className="flex rounded-md bg-ink p-0.5 mb-1.5" role="radiogroup" aria-label="Which side to edit">
              {(["both", "left", "right"] as Side[]).map((x) => (
                <button key={x} role="radio" aria-checked={side === x} onClick={() => setSide(x)}
                        className={`flex-1 text-[11px] py-1 rounded ${side === x ? "bg-panel-2 text-text" : "text-mute"}`}>
                  {x === "both" ? "Both sides" : `Subject's ${x}`}
                </button>
              ))}
            </div>
          )}
          {groups.map((g) => (
            <div key={g} className="mt-1">
              {g && groups.length > 1 && <div className="text-[11px] text-mute mt-2 mb-0.5">{g}</div>}
              {controls.filter((c) => (c.group || "") === g).map((c) => <ControlRow key={c.id} m={m} c={c} st={features[c.feature]} side={side} />)}
              {m.id === "eye_reconstruction" && g === "Reference" && <EyeReferenceSummary profileId={String(state?.params.age_profile ?? "")} />}
            </div>
          ))}
        </div>
      )}
    </section>
  );
}

function LookTab({ registry, tracks, fps }: { registry: Registry; tracks: Track[]; fps: number }) {
  const { doc, scope, applyPreset } = useEditor();
  const mods = modulesOf(doc, scope);
  const editedModules = registry.modules.filter((m) => mods[m.id] && m.controls.some((c) => edited(m, mods[m.id], c)));
  const brush = registry.modules.find((m) => m.id === "brush");
  return (
    <div className="p-3 space-y-4">
      {tracks.length > 1 && <PeoplePanel tracks={tracks} fps={fps} />}
      <div>
        <div className="text-[12px] font-medium mb-1.5">Start from a look</div>
        <div className="grid grid-cols-2 gap-1.5">
          {PRESETS.map((p) => (
            <button key={p.id} onClick={() => applyPreset(p.modules)} className="text-left rounded-md bg-panel-2 hover:bg-line px-2.5 py-2">
              <div className="text-[12px] font-medium">{p.label}</div>
              <div className="text-[11px] text-mute leading-snug mt-0.5">{PRESET_TEXT[p.id] ?? ""}</div>
            </button>
          ))}
        </div>
      </div>
      <div>
        <div className="text-[12px] font-medium mb-1">Edited so far</div>
        {editedModules.length === 0 && <div className="text-[12px] text-mute">Nothing yet. Pick a look, open a tab, or press B to paint with the brush.</div>}
        <ul className="text-[12px] space-y-0.5">
          {editedModules.map((m) => (
            <li key={m.id} className="flex justify-between"><span>{m.label}</span>
              <span className="text-mute num">{m.controls.filter((c) => edited(m, mods[m.id], c)).length} settings</span></li>
          ))}
          {(mods.brush?.masks?.length ?? 0) > 0 && <li className="flex justify-between"><span>Brush</span><span className="text-mute num">{mods.brush!.masks!.length} strokes</span></li>}
        </ul>
      </div>
      {brush && <ModuleSection m={brush} features={registry.features} forceOpen />}
    </div>
  );
}

export default function Inspector({ registry, tracks, fps, tab, setTab, extras }: {
  registry: Registry; tracks: Track[]; fps: number; tab: string; setTab: (t: string) => void;
  extras: Record<string, { top?: React.ReactNode; bottom?: React.ReactNode }>;
}) {
  const [q, setQ] = useState("");
  const [onlyEdited, setOnlyEdited] = useState(false);
  const mods = useEditor((s) => modulesOf(s.doc, s.scope));
  const query = q.trim().toLowerCase();
  const filtering = query.length > 0 || onlyEdited;
  const filter = useMemo(() => (m: Module) => (c: Control) =>
    (!query || c.label.toLowerCase().includes(query) || m.label.toLowerCase().includes(query)) && (!onlyEdited || edited(m, mods[m.id], c)),
  [query, onlyEdited, mods]);
  const modules = (t: string) => registry.modules.filter((m) => MODULE_TAB[m.id] === t);
  return (
    <aside className="w-[360px] shrink-0 border-l border-line bg-panel flex flex-col min-h-0">
      <div className="p-2 border-b border-line flex items-center gap-2">
        <div className="flex-1 flex items-center gap-1.5 rounded-md bg-ink px-2 h-8">
          <Search size={13} className="text-mute" />
          <input value={q} onChange={(e) => setQ(e.target.value)} placeholder="Find a setting (e.g. chin, wrinkles, iris)"
                 className="flex-1 bg-transparent outline-none text-[12px]" aria-label="Find a setting" />
        </div>
        <label className="text-[11px] text-mute flex items-center gap-1 whitespace-nowrap">
          <input type="checkbox" checked={onlyEdited} onChange={(e) => setOnlyEdited(e.target.checked)} className="accent-[var(--color-accent)]" /> Edited only
        </label>
      </div>
      <ScopeBar tracks={tracks} />
      {filtering ? (
        <div className="flex-1 overflow-y-auto">
          {registry.modules.filter((m) => m.id !== "brush").map((m) => <ModuleSection key={m.id} m={m} features={registry.features} filter={filter(m)} forceOpen />)}
          {registry.modules.every((m) => !m.controls.some(filter(m))) && <div className="p-4 text-[12px] text-mute">No settings match.</div>}
        </div>
      ) : (
        <>
          <div className="flex px-1 border-b border-line [scrollbar-width:none] overflow-x-auto" role="tablist">
            {TABS.map(([id, label]) => (
              <button key={id} role="tab" aria-selected={tab === id} onClick={() => setTab(id)}
                      className={`px-[6px] py-2 text-[12px] whitespace-nowrap border-b-2 ${tab === id ? "border-accent text-text" : "border-transparent text-mute hover:text-text"}`}>{label}</button>
            ))}
          </div>
          <div className="flex-1 overflow-y-auto">
            {tab === "look" ? <LookTab registry={registry} tracks={tracks} fps={fps} /> : (
              <>
                {extras[tab]?.top}
                {modules(tab).map((m) => <ModuleSection key={m.id} m={m} features={registry.features} />)}
                {extras[tab]?.bottom}
              </>
            )}
          </div>
        </>
      )}
    </aside>
  );
}
