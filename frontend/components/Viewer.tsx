"use client";

import { useQuery } from "@tanstack/react-query";
import { useEffect, useMemo, useRef, useState } from "react";
import { type Analysis, api, previewFrame } from "@/lib/api";
import { keyFrames } from "@/lib/keyframes";
import { type MaskStroke, useEditor } from "@/lib/store";

const VIEWS = [["compare", "Compare"], ["side", "Side by side"], ["before", "Before"], ["after", "After"], ["mesh", "Mesh"], ["masks", "Masks"]] as const;
const MODE_COLOR = { add: "#3fcf8e", subtract: "#ef6b6b", protect: "#f2b84b" } as const;

export interface Mark { id: string; kind: string; confidence: number; identity_defining: boolean; position: { x: number; y: number; radius: number; visible: boolean } | null; edit: unknown }

export default function Viewer({ projectId, analysis, paintModules = [] }: { projectId: string; analysis: Analysis; paintModules?: { id: string; label: string }[] }) {
  const { doc, frame, view, setFrame, setView, addMask, removeMask } = useEditor();
  const [img, setImg] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [notes, setNotes] = useState("");
  const [err, setErr] = useState<string | null>(null);
  const [paint, setPaint] = useState(false);
  const [paintModule, setPaintModule] = useState(paintModules[0]?.id ?? "skin");
  const [paintMode, setPaintMode] = useState<MaskStroke["mode"]>("subtract");
  const [radius, setRadius] = useState(0.08);
  const [showMarks, setShowMarks] = useState(false);
  const [drawing, setDrawing] = useState<[number, number][] | null>(null);
  const [before, setBefore] = useState<string | null>(null);
  const [splitX, setSplitX] = useState(0.5);
  const [dragging, setDragging] = useState(false);
  const [peek, setPeek] = useState(false);
  const beforeCache = useRef<Map<number, string>>(new Map());
  const mode = view === "split" ? "compare" : view;
  const paired = mode === "compare" || mode === "side" || peek;
  const timer = useRef<ReturnType<typeof setTimeout> | null>(null);
  const ctrl = useRef<AbortController | null>(null);
  const box = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (timer.current) clearTimeout(timer.current);
    timer.current = setTimeout(async () => {
      ctrl.current?.abort();
      const c = new AbortController();
      ctrl.current = c;
      setBusy(true);
      try {
        const serverView = mode === "compare" || mode === "side" ? "after" : mode;
        const r = await previewFrame(projectId, { frame, view: serverView, document: doc, max_side: 1280 }, c.signal);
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
  }, [projectId, doc, frame, mode]);

  useEffect(() => {  // the unedited frame for Compare / Side by side / hold-to-peek
    if (!paired) return;
    const hit = beforeCache.current.get(frame);
    if (hit) { setBefore(hit); return; }
    let live = true;
    previewFrame(projectId, { frame, view: "before", document: { modules: {} }, max_side: 1280 })
      .then((r) => { beforeCache.current.set(frame, r.url); if (live) setBefore(r.url); })
      .catch(() => {});
    return () => { live = false; };
  }, [projectId, frame, paired]);

  useEffect(() => {
    const cache = beforeCache.current;
    return () => { cache.forEach((u) => URL.revokeObjectURL(u)); cache.clear(); };
  }, [projectId]);

  function moveSplit(clientX: number) {
    const r = box.current?.getBoundingClientRect();
    if (r) setSplitX(Math.min(Math.max((clientX - r.left) / r.width, 0), 1));
  }

  const marks = useQuery({
    queryKey: ["marks", projectId, frame], enabled: showMarks,
    queryFn: () => api<Mark[]>(`/projects/${projectId}/marks?frame=${frame}`),
  });
  const keys = useMemo(() => keyFrames(doc as never), [doc]);
  const strokes = (doc.modules[paintModule]?.masks ?? []);
  const here = strokes.filter((s) => s.frame === frame);

  function norm(e: React.PointerEvent): [number, number] {
    const r = box.current!.getBoundingClientRect();
    return [Math.min(Math.max((e.clientX - r.left) / r.width, 0), 1), Math.min(Math.max((e.clientY - r.top) / r.height, 0), 1)];
  }
  function finish() {
    if (drawing && drawing.length) {
      addMask(paintModule, { id: `s${Date.now().toString(36)}`, frame, mode: paintMode, points: drawing, radius, feather: 0.5 });
    }
    setDrawing(null);
  }

  const t = analysis.frame_times[frame] ?? 0;
  const path = (pts: [number, number][]) => pts.map(([x, y], i) => `${i ? "L" : "M"}${x * 1000} ${y * 1000}`).join(" ");
  return (
    <div className="flex flex-col h-full">
      <div className="flex items-center gap-1 p-2 border-b border-line text-xs overflow-x-auto whitespace-nowrap">
        {VIEWS.map(([v, label]) => (
          <button key={v} onClick={() => setView(v)}
                  className={`px-2.5 py-1 rounded shrink-0 ${mode === v ? "bg-accent text-ink font-medium" : "text-mute hover:text-text"}`}>{label}</button>
        ))}
        <button onPointerDown={() => setPeek(true)} onPointerUp={() => setPeek(false)} onPointerLeave={() => setPeek(false)}
                className="ml-1 px-2.5 py-1 rounded border border-line text-mute hover:text-text shrink-0" title="Hold to see the original">Hold for original</button>
        <span className="w-px h-4 bg-line mx-2" />
        <button onClick={() => setPaint(!paint)} className={`px-2.5 py-1 rounded shrink-0 ${paint ? "bg-accent-2 text-ink font-medium" : "text-mute hover:text-text"}`}>Paint mask</button>
        <label className="flex items-center gap-1 text-mute ml-2"><input type="checkbox" checked={showMarks} onChange={(e) => setShowMarks(e.target.checked)} /> marks</label>
        <span className="ml-3 text-[11px] text-mute truncate">{busy ? "rendering preview…" : notes && `applied: ${notes}`}</span>
      </div>
      {paint && (
        <div className="flex flex-wrap items-center gap-2 px-2 py-1.5 border-b border-line text-[11px] bg-panel-2">
          <select value={paintModule} onChange={(e) => setPaintModule(e.target.value)} className="bg-panel border border-line rounded p-1">
            {paintModules.map((m) => <option key={m.id} value={m.id}>{m.label}</option>)}
          </select>
          {(["add", "subtract", "protect"] as const).map((md) => (
            <button key={md} onClick={() => setPaintMode(md)} style={{ borderColor: paintMode === md ? MODE_COLOR[md] : undefined }}
                    className={`px-2 py-0.5 rounded border ${paintMode === md ? "text-text" : "border-line text-mute"}`}>{md}</button>
          ))}
          <span className="text-mute ml-2">brush</span>
          <input type="range" min={0.02} max={0.4} step={0.01} value={radius} onChange={(e) => setRadius(Number(e.target.value))} className="w-24 accent-[var(--color-accent-2)]" />
          <span className="text-mute">{strokes.length} stroke(s) · drawn on this frame, they follow the face</span>
          {here.map((s) => (
            <button key={s.id} onClick={() => removeMask(paintModule, s.id)} className="px-1.5 rounded border border-line text-mute hover:text-bad">{s.mode} ✕</button>
          ))}
        </div>
      )}
      <div className="flex-1 min-h-0 flex items-center justify-center bg-ink checker relative overflow-hidden gap-2 p-1" style={{ containerType: "size" }}>
        {mode === "side" && !peek && (
          <>
            {[["Before", before], ["After", img]].map(([label, src]) => (
              <div key={label as string} className="relative h-full flex-1 min-w-0 flex items-center justify-center">
                {src && <img src={src as string} alt={label as string} className="max-w-full max-h-full object-contain" draggable={false} />}
                <span className="absolute top-2 left-2 text-[11px] px-1.5 py-0.5 rounded bg-ink/80">{label}</span>
              </div>
            ))}
          </>
        )}
        {(mode !== "side" || peek) && img && (
          <div ref={box} className="relative select-none outline-none"
               style={{ aspectRatio: `${analysis.width} / ${analysis.height}`, width: `min(100cqw, calc(100cqh * ${analysis.width / analysis.height}))` }}
               onPointerDown={(e) => { if (mode === "compare" && !paint) { setDragging(true); (e.currentTarget as Element).setPointerCapture(e.pointerId); moveSplit(e.clientX); } }}
               onPointerMove={(e) => { if (dragging) moveSplit(e.clientX); }}
               onPointerUp={() => setDragging(false)}
               tabIndex={0}
               onKeyDown={(e) => { if (mode === "compare" && e.key === "ArrowLeft") setSplitX((x) => Math.max(x - 0.05, 0)); if (mode === "compare" && e.key === "ArrowRight") setSplitX((x) => Math.min(x + 0.05, 1)); }}>
            <img src={img} alt="preview" className={`absolute inset-0 w-full h-full object-contain transition-opacity ${busy ? "opacity-80" : ""}`} draggable={false} />
            {before && (peek || mode === "compare") && (
              <img src={before} alt="before" draggable={false} className="absolute inset-0 w-full h-full object-contain"
                   style={peek ? undefined : { clipPath: `inset(0 ${(1 - splitX) * 100}% 0 0)` }} />
            )}
            {mode === "compare" && !peek && (
              <>
                <div className="absolute top-0 bottom-0 w-0.5 bg-white/90 shadow pointer-events-none" style={{ left: `${splitX * 100}%` }} />
                <div className={`absolute top-1/2 -translate-x-1/2 -translate-y-1/2 w-7 h-7 rounded-full bg-white text-ink text-[11px] font-bold flex items-center justify-center shadow ${paint ? "" : "cursor-ew-resize"}`}
                     style={{ left: `${splitX * 100}%` }}
                     onPointerDown={(e) => { e.stopPropagation(); setDragging(true); (e.currentTarget.parentElement as Element).setPointerCapture(e.pointerId); }}>⇆</div>
                <span className="absolute top-2 left-2 text-[11px] px-1.5 py-0.5 rounded bg-ink/80 pointer-events-none">Before</span>
                <span className="absolute top-2 right-2 text-[11px] px-1.5 py-0.5 rounded bg-ink/80 pointer-events-none">After</span>
              </>
            )}
            {peek && <span className="absolute top-2 left-2 text-[11px] px-1.5 py-0.5 rounded bg-warn text-ink">Original</span>}
            <svg viewBox="0 0 1000 1000" preserveAspectRatio="none" className={`absolute inset-0 w-full h-full ${paint ? "cursor-crosshair" : "pointer-events-none"}`}
                 onPointerDown={(e) => { if (paint) { e.stopPropagation(); (e.target as Element).setPointerCapture(e.pointerId); setDrawing([norm(e)]); } }}
                 onPointerMove={(e) => { if (paint && drawing) setDrawing([...drawing, norm(e)]); }}
                 onPointerUp={finish}>
              {paint && here.map((st) => (
                <path key={st.id} d={path(st.points)} fill="none" stroke={MODE_COLOR[st.mode]} strokeOpacity={0.5} strokeWidth={st.radius * 120}
                      strokeLinecap="round" strokeLinejoin="round" vectorEffect="non-scaling-stroke" />
              ))}
              {drawing && <path d={path(drawing)} fill="none" stroke={MODE_COLOR[paintMode]} strokeOpacity={0.6} strokeWidth={radius * 120}
                                strokeLinecap="round" strokeLinejoin="round" vectorEffect="non-scaling-stroke" />}
              {showMarks && marks.data?.map((m, i) => m.position && m.position.visible && (
                <g key={m.id}>
                  <ellipse cx={m.position.x * 1000} cy={m.position.y * 1000} rx={Math.max(m.position.radius * 1000, 6)}
                           ry={Math.max(m.position.radius * 1000 * analysis.width / analysis.height, 6)} fill="none"
                           stroke={m.identity_defining ? "#f2b84b" : "#6ea8ff"} strokeWidth={1.5} vectorEffect="non-scaling-stroke" />
                  <text x={m.position.x * 1000 + 10} y={m.position.y * 1000 - 8} fontSize={14} fill="#e6e9ee">{i + 1}</text>
                </g>
              ))}
            </svg>
          </div>
        )}
        {err && <div className="absolute bottom-3 left-3 right-3 text-xs text-bad bg-ink/90 p-2 rounded">{err}</div>}
      </div>
      <div className="p-3 border-t border-line flex items-center gap-3">
        <button className="text-xs text-mute hover:text-text" onClick={() => setFrame(Math.max(frame - 1, 0))}>◀</button>
        <div className="relative flex-1">
          <input type="range" min={0} max={Math.max(analysis.frame_count - 1, 0)} value={frame}
                 onChange={(e) => setFrame(Number(e.target.value))} className="w-full accent-[var(--color-accent)]" />
          {keys.map((k) => (
            <button key={k} onClick={() => setFrame(k)} title={`keyframe @ ${k}`}
                    className="absolute -top-2 text-[9px] text-warn -translate-x-1/2"
                    style={{ left: `${(k / Math.max(analysis.frame_count - 1, 1)) * 100}%` }}>◆</button>
          ))}
        </div>
        <button className="text-xs text-mute hover:text-text" onClick={() => setFrame(Math.min(frame + 1, analysis.frame_count - 1))}>▶</button>
        <span className="font-mono text-xs text-mute w-36 text-right">f {frame} · {t.toFixed(2)}s</span>
      </div>
    </div>
  );
}
