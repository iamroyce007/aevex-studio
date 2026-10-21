"use client";

import { ArrowLeft, Eye, Redo2, Scale, Undo2 } from "lucide-react";
import Link from "next/link";
import { useEditor, type View } from "@/lib/store";

const VIEWS: [View, string, string][] = [["compare", "Compare", "C"], ["side", "Side by side", "S"], ["before", "Before", "1"], ["after", "After", "2"]];

export default function TopBar({ name, meta, saveState, onRights }: { name: string; meta: string; saveState: string; onRights: () => void }) {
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
      <span className="text-[11px] text-mute">{saveState}</span>
      <div className="mx-auto flex items-center rounded-md bg-ink p-0.5">
        {VIEWS.map(([v, label, k]) => (
          <button key={v} onClick={() => setView(v)} title={`${label} (${k})`}
                  className={`px-3 py-1 rounded text-[12px] ${mode === v ? "bg-panel-2 text-text" : "text-mute hover:text-text"}`}>{label}</button>
        ))}
        <button onPointerDown={() => setPeek(true)} onPointerUp={() => setPeek(false)} onPointerLeave={() => setPeek(false)}
                title="Hold to see the original (hold \)" className="ml-0.5 px-2.5 py-1 rounded text-mute hover:text-text flex items-center gap-1 text-[12px]">
          <Eye size={13} /> Hold for original
        </button>
      </div>
      <button onClick={onRights} className="flex items-center gap-1.5 px-2.5 py-1.5 rounded border border-line text-mute hover:text-text text-[12px]" title="What the footage's rights holder permits">
        <Scale size={13} /> Footage rights
      </button>
    </div>
  );
}
