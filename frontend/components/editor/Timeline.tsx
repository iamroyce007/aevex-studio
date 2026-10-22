"use client";

import { ChevronFirst, ChevronLast, Pause, Play, StepBack, StepForward } from "lucide-react";
import { useMemo } from "react";
import type { Analysis } from "@/lib/api";
import { keyFrames } from "@/lib/keyframes";
import { modulesOf, useEditor } from "@/lib/store";

function timecode(t: number) {
  const m = Math.floor(t / 60);
  const s = t - m * 60;
  return `${String(m).padStart(2, "0")}:${s.toFixed(2).padStart(5, "0")}`;
}

export default function Timeline({ analysis, rendering, renderedFrac }: { analysis: Analysis; rendering: boolean; renderedFrac: number }) {
  const { frame, setFrame: rawSetFrame, doc, playing, setPlaying, scope } = useEditor();
  const setFrame = (f: number) => { if (playing) setPlaying(false); rawSetFrame(f); };
  const n = Math.max(analysis.frame_count - 1, 1);
  const mods = useEditor((s) => modulesOf(s.doc, s.scope));
  const keys = useMemo(() => keyFrames({ ...doc, modules: mods } as never), [doc, mods]);
  const strokeFrames = useMemo(() => [...new Set((mods.brush?.masks ?? []).map((s) => s.frame))], [mods]);
  const cuts = analysis.scene_cuts ?? [];
  const person = scope === "all" ? undefined : doc.people?.find((p) => p.id === scope);
  const onScreen = useMemo(() => {  // where the selected person is visible
    if (!person) return [];
    const mine = new Set(person.tracks);
    return analysis.tracks.filter((t) => mine.has(t.track_index)).flatMap((t) => t.presence_ranges ?? [[t.first_frame, t.last_frame]]);
  }, [person, analysis.tracks]);
  const pct = (f: number) => `${(f / n) * 100}%`;
  const prevKey = [...keys].reverse().find((k) => k < frame);
  const nextKey = keys.find((k) => k > frame);
  const btn = "p-1 rounded text-mute hover:text-text disabled:opacity-30";
  return (
    <div className="shrink-0 border-t border-line bg-panel px-3 pt-2 pb-2.5">
      <div className="flex items-center gap-1 whitespace-nowrap">
        <button className={btn} onClick={() => setFrame(prevKey ?? 0)} title="Previous keyframe" aria-label="Previous keyframe"><ChevronFirst size={15} /></button>
        <button className={btn} onClick={() => setFrame(Math.max(frame - 1, 0))} title="Previous frame (←)" aria-label="Previous frame"><StepBack size={15} /></button>
        <button onClick={() => setPlaying(!playing)} title={playing ? "Pause (space)" : "Play (space)"} aria-label={playing ? "Pause" : "Play"}
                className="mx-0.5 w-8 h-8 rounded-full bg-accent text-ink flex items-center justify-center hover:brightness-110">
          {playing ? <Pause size={15} fill="currentColor" /> : <Play size={15} fill="currentColor" className="ml-0.5" />}
        </button>
        <button className={btn} onClick={() => setFrame(Math.min(frame + 1, n))} title="Next frame (→)" aria-label="Next frame"><StepForward size={15} /></button>
        <button className={btn} onClick={() => setFrame(nextKey ?? n)} title="Next keyframe" aria-label="Next keyframe"><ChevronLast size={15} /></button>
        <span className="num ml-2 text-[13px]">{timecode(analysis.frame_times[frame] ?? 0)}</span>
        <span className="num ml-2 text-[11px] text-mute hidden md:inline">frame {frame} of {analysis.frame_count}</span>
        <span className="ml-auto text-[11px] text-mute hidden xl:flex items-center gap-3">
          {person && <span className="flex items-center gap-1"><i className="inline-block w-3 h-1.5 bg-accent/40" /> {person.name} on screen</span>}
          {rendering && <span className="flex items-center gap-1"><i className="inline-block w-3 h-0.5 bg-ok" /> rendered</span>}
          <span className="flex items-center gap-1"><i className="inline-block w-1.5 h-3 bg-line" /> shot cut</span>
          <span className="flex items-center gap-1"><i className="text-accent not-italic">◆</i> keyframe</span>
          <span className="flex items-center gap-1"><i className="inline-block w-1.5 h-1.5 rounded-full bg-text" /> brush stroke</span>
        </span>
      </div>
      <div className="relative h-9 mt-1.5 rounded bg-ink cursor-pointer select-none"
           onPointerDown={(e) => {
             const el = e.currentTarget;
             el.setPointerCapture(e.pointerId);
             const seek = (x: number) => { const r = el.getBoundingClientRect(); setFrame(Math.round(Math.min(Math.max((x - r.left) / r.width, 0), 1) * n)); };
             seek(e.clientX);
             el.onpointermove = (ev) => seek(ev.clientX);
             el.onpointerup = () => { el.onpointermove = null; };
           }}>
        {onScreen.map(([a, b]) => (
          <span key={`p${a}`} className="absolute bottom-0 h-1.5 bg-accent/40 pointer-events-none" style={{ left: pct(a), width: `max(${((b - a + 1) / n) * 100}%, 1px)` }} />
        ))}
        {rendering && <span className="absolute top-0 left-0 h-0.5 bg-ok pointer-events-none transition-[width] duration-700" style={{ width: `${renderedFrac * 100}%` }} />}
        {cuts.map((c) => <span key={`c${c}`} className="absolute top-0 bottom-0 w-px bg-line" style={{ left: pct(c) }} />)}
        {strokeFrames.map((f) => <span key={`s${f}`} className="absolute bottom-1.5 w-1.5 h-1.5 -translate-x-1/2 rounded-full bg-text" style={{ left: pct(f) }} />)}
        {keys.map((k) => (
          <button key={`k${k}`} onPointerDown={(e) => { e.stopPropagation(); setFrame(k); }} title={`Keyframe at frame ${k}`}
                  className="absolute top-1 -translate-x-1/2 text-[10px] leading-none text-accent" style={{ left: pct(k) }}>◆</button>
        ))}
        <span className="absolute top-0 bottom-0 w-0.5 -translate-x-1/2 bg-accent pointer-events-none" style={{ left: pct(frame) }}>
          <span className="absolute -top-1 left-1/2 -translate-x-1/2 w-2.5 h-2.5 rotate-45 bg-accent" />
        </span>
      </div>
    </div>
  );
}
