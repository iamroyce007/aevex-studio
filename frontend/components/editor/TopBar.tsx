"use client";

import { ArrowLeft, Check, Clapperboard, Download, Eye, Redo2, Scale, Undo2, X } from "lucide-react";
import Link from "next/link";
import { useEditor, type View } from "@/lib/store";
import type { RenderState } from "./useRender";

const VIEWS: [View, string, string][] = [["compare", "Compare", "C"], ["side", "Side by side", "S"], ["before", "Before", "1"], ["after", "After", "2"]];

/** The one render control: start, watch progress, stop, download. A new render replaces a running one. */
function RenderButton({ r }: { r: RenderState }) {
  if (r.running) {
    const pct = `${Math.round(r.renderedFrac * 100)}%`;
    return (
      <div className="flex items-center gap-0.5">
        <div className="relative h-8 w-[168px] rounded-md bg-panel-2 overflow-hidden" title="Press play to watch what has been rendered so far" role="status">
          <div className="absolute inset-y-0 left-0 bg-accent/30 transition-[width] duration-700" style={{ width: pct }} />
          <span className="relative h-full flex items-center justify-center gap-1.5 text-[12px] num">
            <Clapperboard size={13} className="text-accent" /> {r.queued ? "Starting render…" : `Rendering ${pct}`}
          </span>
        </div>
        <button onClick={r.cancel} title="Stop rendering" aria-label="Stop rendering" className="p-1.5 rounded text-mute hover:text-text"><X size={14} /></button>
      </div>
    );
  }
  return (
    <div className="flex items-center gap-0.5">
      <button onClick={r.start} title={r.fresh ? "Up to date. Click to render again (R)" : "Render the video with your edits (R)"}
              className={`h-8 px-3.5 rounded-md flex items-center gap-1.5 text-[12px] font-medium ${r.fresh ? "bg-panel-2 text-text hover:bg-line" : "bg-accent text-ink hover:brightness-110"}`}>
        {r.fresh ? <><Check size={14} className="text-ok" /> Rendered</> : <><Clapperboard size={14} /> Render</>}
      </button>
      {r.downloadUrl && (
        <a href={r.downloadUrl} className="p-1.5 rounded text-mute hover:text-text" aria-label="Download the rendered video"
           title={r.fresh ? `Download ${r.outputName ?? "the render"}` : `Download the last render (made before your latest edits)`}>
          <Download size={15} />
        </a>
      )}
    </div>
  );
}

export default function TopBar({ name, meta, saveState, onRights, render }: {
  name: string; meta: string; saveState: string; onRights: () => void; render: RenderState;
}) {
  const { view, setView, undo, redo, past, future, setPeek } = useEditor();
  const mode = view === "split" ? "compare" : view;
  return (
    <div className="h-11 shrink-0 flex items-center gap-3 px-3 border-b border-line bg-panel">
      <Link href="/" className="text-mute hover:text-text" title="All projects" aria-label="All projects"><ArrowLeft size={16} /></Link>
      <div className="min-w-0">
        <div className="font-medium truncate leading-tight">{name}</div>
        <div className="text-[11px] text-mute leading-tight num">{meta}</div>
      </div>
      <div className="flex items-center gap-0.5 ml-3">
        <button onClick={undo} disabled={!past.length} title="Undo (⌘Z)" aria-label="Undo" className="p-1.5 rounded text-mute hover:text-text disabled:opacity-30"><Undo2 size={15} /></button>
        <button onClick={redo} disabled={!future.length} title="Redo (⇧⌘Z)" aria-label="Redo" className="p-1.5 rounded text-mute hover:text-text disabled:opacity-30"><Redo2 size={15} /></button>
      </div>
      <span className="text-[11px] text-mute whitespace-nowrap truncate max-w-[240px]" title={saveState}>{saveState}</span>
      <div className="mx-auto flex items-center rounded-md bg-ink p-0.5">
        {VIEWS.map(([v, label, k]) => (
          <button key={v} onClick={() => setView(v)} title={`${label} (${k})`}
                  className={`px-3 py-1 rounded text-[12px] whitespace-nowrap ${mode === v ? "bg-panel-2 text-text" : "text-mute hover:text-text"}`}>{label}</button>
        ))}
        <button onPointerDown={() => setPeek(true)} onPointerUp={() => setPeek(false)} onPointerLeave={() => setPeek(false)}
                title="Hold to see the original (hold \)" aria-label="Hold for original"
                className="ml-0.5 px-2.5 py-1 rounded text-mute hover:text-text flex items-center gap-1 text-[12px] whitespace-nowrap">
          <Eye size={13} /> <span className="hidden xl:inline">Hold for original</span>
        </button>
      </div>
      <button onClick={onRights} aria-label="Footage rights" title="What the footage's rights holder permits"
              className="flex items-center gap-1.5 px-2.5 py-1.5 rounded border border-line text-mute hover:text-text text-[12px] whitespace-nowrap">
        <Scale size={13} /> <span className="hidden lg:inline">Footage rights</span>
      </button>
      <RenderButton r={render} />
    </div>
  );
}
