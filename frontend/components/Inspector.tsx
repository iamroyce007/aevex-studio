"use client";

import * as Slider from "@radix-ui/react-slider";
import * as Tabs from "@radix-ui/react-tabs";
import React, { useState } from "react";
import type { Control, FeatureStatus, Module, ParamValue, Registry } from "@/lib/api";
import { evaluate, type Interp, isAnimated, removeKey, setKey, type Stored } from "@/lib/keyframes";
import { type Side, useEditor } from "@/lib/store";

const PANELS: [string, string][] = [["core", "Core"], ["geometry", "Geometry"], ["advanced", "Micro-detail"], ["reference", "Reference"], ["voice", "Voice"], ["output", "Output"]];
const CHIP: Record<string, string> = { experimental: "bg-warn/15 text-warn", unavailable: "bg-bad/15 text-bad", planned: "bg-mute/15 text-mute" };

function StatusChip({ st }: { st?: FeatureStatus }) {
  if (!st || st.status === "available") return null;
  return <span title={st.reason} className={`ml-2 px-1.5 py-0.5 rounded text-[10px] uppercase tracking-wide ${CHIP[st.status]}`}>{st.status}</span>;
}

function ControlRow({ m, c, st, side }: { m: Module; c: Control; st?: FeatureStatus; side: Side }) {
  const frame = useEditor((s) => s.frame);
  const stored = useEditor((s) => {
    const ms = s.doc.modules[m.id];
    if (!ms) return undefined;
    const own = side === "both" ? undefined : ms[side]?.[c.id];
    return (own !== undefined ? own : ms.params[c.id]) as Stored | undefined;
  });
  const set = useEditor((s) => s.setParam);
  const reset = useEditor((s) => s.resetParam);
  const sideAware = m.sided && c.keyframable && c.kind !== "select";
  const sd = sideAware ? side : "both";
  const animated = isAnimated(stored);
  const value = evaluate(stored, frame);
  const numeric = c.kind === "slider" || c.kind === "bipolar" || c.kind === "number";
  const keyHere = animated ? stored.keyframes.find((k) => k.frame === frame) : undefined;
  const setParam = (mm: string, k: string, v: ParamValue) =>
    set(mm, k, animated && numeric ? setKey(stored, frame, Number(v), Number(c.default)) : v, sd);
  const resetParam = (mm: string, k: string) => reset(mm, k, sd);
  const toggleKey = () => {
    if (animated && keyHere) {
      const next = removeKey(stored, frame);
      if (next === undefined) reset(m.id, c.id, sd); else set(m.id, c.id, next, sd);
    } else {
      set(m.id, c.id, setKey(stored, frame, Number(value ?? c.default), Number(c.default)), sd);
    }
  };
  const cycleInterp = () => {
    if (!animated || !keyHere) return;
    const order: Interp[] = ["linear", "ease", "hold"];
    const nextInterp = order[(order.indexOf(keyHere.interp) + 1) % order.length];
    set(m.id, c.id, { keyframes: stored.keyframes.map((k) => (k.frame === frame ? { ...k, interp: nextInterp } : k)) }, sd);
  };
  const disabled = st?.status === "unavailable" || st?.status === "planned";
  const v = (value ?? c.default) as ParamValue;
  const changed = stored !== undefined && stored !== c.default;
  return (
    <div className={`py-2 ${disabled ? "opacity-45" : ""}`} title={disabled ? st?.reason : c.help || undefined}>
      <div className="flex items-center text-xs">
        <span className="text-text/90">{c.label}</span>
        <StatusChip st={st} />
        <span className="ml-auto font-mono text-mute">{c.kind === "slider" || c.kind === "bipolar" || c.kind === "number" ? `${Math.round(Number(v))}${c.unit ? " " + c.unit : ""}` : ""}</span>
        {numeric && c.keyframable && !disabled && (
          <button onClick={toggleKey} title={keyHere ? "Remove keyframe at this frame" : "Add keyframe at this frame"}
                  className={`ml-2 text-[11px] ${keyHere ? "text-warn" : animated ? "text-accent" : "text-mute hover:text-text"}`}>◆</button>
        )}
        {keyHere && <button onClick={cycleInterp} title="Interpolation to the next keyframe" className="ml-1 text-[10px] text-mute hover:text-text">{keyHere.interp}</button>}
        {animated && <span className="ml-1 text-[10px] text-mute">{stored.keyframes.length}k</span>}
        {changed && <button className="ml-2 text-mute hover:text-accent" onClick={() => resetParam(m.id, c.id)} title="Reset (removes keyframes)">↺</button>}
      </div>
      {(c.kind === "slider" || c.kind === "bipolar" || c.kind === "number") && (
        <Slider.Root className="relative flex items-center h-5 mt-1 select-none touch-none" disabled={disabled}
          min={c.min} max={c.max} step={1} value={[Number(v)]} onValueChange={([x]) => setParam(m.id, c.id, x)}>
          <Slider.Track className="relative grow h-1 rounded bg-line">
            <Slider.Range className={`absolute h-full rounded ${c.kind === "bipolar" ? "bg-accent-2" : "bg-accent"}`} />
          </Slider.Track>
          <Slider.Thumb className="block w-3.5 h-3.5 rounded-full bg-text shadow focus:outline-none focus:ring-2 focus:ring-accent" />
        </Slider.Root>
      )}
      {c.kind === "color" && (
        <input type="color" disabled={disabled} value={String(v)} onChange={(e) => setParam(m.id, c.id, e.target.value)}
               className="mt-1 h-7 w-full rounded bg-transparent border border-line" />
      )}
      {c.kind === "select" && (
        <select disabled={disabled} value={String(v)} onChange={(e) => setParam(m.id, c.id, e.target.value)}
                className="mt-1 w-full rounded bg-panel-2 border border-line text-xs p-1.5">
          {c.options.map((o) => <option key={o} value={o}>{o.replace("_", " ")}</option>)}
        </select>
      )}
      {c.kind === "toggle" && (
        <input type="checkbox" disabled={disabled} checked={Boolean(v)} onChange={(e) => setParam(m.id, c.id, e.target.checked)} className="mt-1 accent-[var(--color-accent)]" />
      )}
      {c.kind === "profile" && (
        <input disabled={disabled} value={String(v ?? "")} placeholder="id (from Characters)" onChange={(e) => setParam(m.id, c.id, e.target.value)}
               className="mt-1 w-full rounded bg-panel-2 border border-line text-xs p-1.5 font-mono" />
      )}
    </div>
  );
}

function ModuleCard({ m, features }: { m: Module; features: Registry["features"] }) {
  const state = useEditor((s) => s.doc.modules[m.id]);
  const toggle = useEditor((s) => s.toggleModule);
  const reset = useEditor((s) => s.resetModule);
  const [open, setOpen] = useState(m.panel === "core" || m.panel === "geometry");
  const [side, setSide] = useState<Side>("both");
  const groups = Array.from(new Set(m.controls.map((c) => c.group || "")));
  const active = !!state && state.enabled && Object.keys(state.params).length > 0;
  return (
    <div className="border-b border-line">
      <div className="flex items-center gap-2 px-3 py-2.5">
        <button onClick={() => setOpen(!open)} className="text-sm font-medium flex-1 text-left flex items-center gap-2">
          <span className="text-mute text-xs w-3">{open ? "▾" : "▸"}</span>
          {m.label}
          {active && <span className="w-1.5 h-1.5 rounded-full bg-accent" />}
        </button>
        {state && (
          <>
            <label className="text-[11px] text-mute flex items-center gap-1">
              <input type="checkbox" checked={state.enabled} onChange={(e) => toggle(m.id, e.target.checked)} /> on
            </label>
            <button onClick={() => reset(m.id)} className="text-[11px] text-mute hover:text-accent">reset</button>
          </>
        )}
      </div>
      {open && (
        <div className="px-3 pb-3">
          {m.description && <p className="text-[11px] text-mute mb-1">{m.description}</p>}
          {m.sided && (
            <div className="flex gap-1 my-1.5" title="Edit both sides together, or the subject's left/right independently">
              {(["both", "left", "right"] as Side[]).map((sd) => (
                <button key={sd} onClick={() => setSide(sd)}
                        className={`flex-1 text-[11px] py-1 rounded border ${side === sd ? "border-accent text-text" : "border-line text-mute"}`}>
                  {sd === "both" ? "Both sides" : `Subject's ${sd}`}
                </button>
              ))}
            </div>
          )}
          {groups.map((g) => (
            <div key={g}>
              {g && groups.length > 1 && <div className="text-[10px] uppercase tracking-wider text-mute mt-2">{g}</div>}
              {m.controls.filter((c) => (c.group || "") === g).map((c) => <ControlRow key={c.id} m={m} c={c} st={features[c.feature]} side={side} />)}
            </div>
          ))}
        </div>
      )}
    </div>
  );
}

export interface ExtraTab { id: string; label: string; node: React.ReactNode }

export default function Inspector({ registry, extraTabs = [], panelTop = {} }: {
  registry: Registry; extraTabs?: ExtraTab[]; panelTop?: Record<string, React.ReactNode>;
}) {
  return (
    <Tabs.Root defaultValue="core" className="flex flex-col h-full">
      <Tabs.List className="flex flex-wrap border-b border-line text-xs">
        {[...PANELS, ...extraTabs.map((t) => [t.id, t.label] as [string, string])].map(([id, label]) => (
          <Tabs.Trigger key={id} value={id} className="flex-1 py-2 text-mute data-[state=active]:text-text data-[state=active]:border-b-2 data-[state=active]:border-accent">
            {label}
          </Tabs.Trigger>
        ))}
      </Tabs.List>
      {PANELS.map(([id]) => (
        <Tabs.Content key={id} value={id} className="flex-1 overflow-y-auto">
          {panelTop[id]}
          {registry.modules.filter((m) => m.panel === id).map((m) => <ModuleCard key={m.id} m={m} features={registry.features} />)}
        </Tabs.Content>
      ))}
      {extraTabs.map((t) => (
        <Tabs.Content key={t.id} value={t.id} className="flex-1 overflow-y-auto">{t.node}</Tabs.Content>
      ))}
    </Tabs.Root>
  );
}
