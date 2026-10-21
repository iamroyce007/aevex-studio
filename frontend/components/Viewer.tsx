"use client";

import { useEffect, useRef, useState } from "react";
import { type Analysis, previewFrame } from "@/lib/api";
import { useEditor } from "@/lib/store";

const VIEWS = [["before", "Before"], ["after", "After"], ["split", "Split"], ["mesh", "Mesh"], ["masks", "Masks"]] as const;

export default function Viewer({ projectId, analysis }: { projectId: string; analysis: Analysis }) {
  const { doc, frame, view, setFrame, setView } = useEditor();
  const [img, setImg] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [notes, setNotes] = useState("");
  const [err, setErr] = useState<string | null>(null);
  const timer = useRef<ReturnType<typeof setTimeout> | null>(null);
  const ctrl = useRef<AbortController | null>(null);

  useEffect(() => {
    if (timer.current) clearTimeout(timer.current);
    timer.current = setTimeout(async () => {
      ctrl.current?.abort();
      const c = new AbortController();
      ctrl.current = c;
      setBusy(true);
      try {
        const r = await previewFrame(projectId, { frame, view, document: doc, max_side: 1280 }, c.signal);
        setImg((old) => { if (old) URL.revokeObjectURL(old); return r.url; });
        setNotes(r.notes);
        setErr(null);
      } catch (e) {
        if ((e as Error).name !== "AbortError") setErr(String((e as Error).message));
      } finally {
        if (ctrl.current === c) setBusy(false);
      }
    }, 220);
    return () => { if (timer.current) clearTimeout(timer.current); };
  }, [projectId, doc, frame, view]);

  const t = analysis.frame_times[frame] ?? 0;
  return (
    <div className="flex flex-col h-full">
      <div className="flex items-center gap-1 p-2 border-b border-line">
        {VIEWS.map(([v, label]) => (
          <button key={v} onClick={() => setView(v)}
                  className={`px-3 py-1 rounded text-xs ${view === v ? "bg-accent text-ink font-medium" : "text-mute hover:text-text"}`}>{label}</button>
        ))}
        <span className="ml-3 text-[11px] text-mute truncate">{busy ? "rendering preview…" : notes && `applied: ${notes}`}</span>
      </div>
      <div className="flex-1 min-h-0 flex items-center justify-center bg-ink checker relative">
        {img && <img src={img} alt="preview" className={`max-w-full max-h-full object-contain transition-opacity ${busy ? "opacity-80" : ""}`} />}
        {err && <div className="absolute bottom-3 left-3 right-3 text-xs text-bad bg-ink/90 p-2 rounded">{err}</div>}
      </div>
      <div className="p-3 border-t border-line flex items-center gap-3">
        <button className="text-xs text-mute hover:text-text" onClick={() => setFrame(Math.max(frame - 1, 0))}>◀</button>
        <input type="range" min={0} max={Math.max(analysis.frame_count - 1, 0)} value={frame}
               onChange={(e) => setFrame(Number(e.target.value))} className="flex-1 accent-[var(--color-accent)]" />
        <button className="text-xs text-mute hover:text-text" onClick={() => setFrame(Math.min(frame + 1, analysis.frame_count - 1))}>▶</button>
        <span className="font-mono text-xs text-mute w-36 text-right">f {frame} · {t.toFixed(2)}s</span>
      </div>
    </div>
  );
}
