"use client";

import { useQuery } from "@tanstack/react-query";
import Hls from "hls.js";
import { useEffect, useRef, useState } from "react";
import { type Analysis, api, type Mark, previewFrame } from "@/lib/api";
import { modulesOf, useEditor } from "@/lib/store";
import { STROKE_COLOR } from "./BrushBar";
import type { RenderState } from "./useRender";

interface FaceBox { track_index: number; bbox: [number, number, number, number] }
const timecode = (t: number) => `${String(Math.floor(t / 60)).padStart(2, "0")}:${(t % 60).toFixed(1).padStart(4, "0")}`;

/** Centre viewer: server-rendered frame, client-side compare/side-by-side, brush painting and overlays;
 *  playback of the render (live while it runs, up to the frame rendered so far) against the original. */
export default function Viewport({ projectId, analysis, iodFrac, render, originalUrl }: {
  projectId: string; analysis: Analysis; iodFrac: number; render: RenderState; originalUrl: string | null;
}) {
  const { doc, frame, view, tool, peek, overlays, brush, addMask, playing, setPlaying, setFrame, scope, setScope, addPerson, setPersonEdit } = useEditor();
  const [edgeNote, setEdgeNote] = useState<string | null>(null);
  useEffect(() => { if (!render.running) setEdgeNote(null); }, [render.running]);
  const mode = view === "split" ? "compare" : view;
  const paired = mode === "compare" || mode === "side" || peek;
  const [img, setImg] = useState<string | null>(null);
  const [before, setBefore] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [notes, setNotes] = useState("");
  const [err, setErr] = useState<string | null>(null);
  const [splitX, setSplitX] = useState(0.5);
  const [dragging, setDragging] = useState(false);
  const [drawing, setDrawing] = useState<[number, number][] | null>(null);
  const [cursor, setCursor] = useState<[number, number] | null>(null);
  const [boxW, setBoxW] = useState(1);
  const box = useRef<HTMLDivElement>(null);
  const beforeCache = useRef<Map<number, string>>(new Map());
  const timer = useRef<ReturnType<typeof setTimeout> | null>(null);
  const ctrl = useRef<AbortController | null>(null);

  useEffect(() => {
    if (playing) return;
    if (timer.current) clearTimeout(timer.current);
    timer.current = setTimeout(async () => {
      ctrl.current?.abort();
      const c = new AbortController();
      ctrl.current = c;
      setBusy(true);
      try {
        const sv = mode === "compare" || mode === "side" ? "after" : mode;
        const r = await previewFrame(projectId, { frame, view: sv, document: doc, max_side: 1280 }, c.signal);
        setImg((old) => { if (old) URL.revokeObjectURL(old); return r.url; });
        setNotes(r.notes);
        setErr(null);
      } catch (e) {
        if ((e as Error).name !== "AbortError") setErr(String((e as Error).message));
      } finally {
        if (ctrl.current === c) setBusy(false);
      }
    }, 200);
    return () => { if (timer.current) clearTimeout(timer.current); };
  }, [projectId, doc, frame, mode, playing]);

  useEffect(() => {
    if (!paired || playing) return;
    const hit = beforeCache.current.get(frame);
    if (hit) { setBefore(hit); return; }
    let live = true;
    previewFrame(projectId, { frame, view: "before", document: { modules: {} }, max_side: 1280 })
      .then((r) => { beforeCache.current.set(frame, r.url); if (live) setBefore(r.url); }).catch(() => {});
    return () => { live = false; };
  }, [projectId, frame, paired, playing]);

  useEffect(() => {
    const el = box.current;
    if (!el) return;
    const ro = new ResizeObserver(() => setBoxW(el.getBoundingClientRect().width || 1));
    ro.observe(el);
    return () => ro.disconnect();
  }, [img, mode, playing]);

  // ---- playback: the render ("after") and the original proxy ("before"), kept in sync. While a render runs,
  // its live stream plays up to the frame rendered so far; otherwise the last finished render plays.
  const afterRef = useRef<HTMLVideoElement>(null);
  const beforeRef = useRef<HTMLVideoElement>(null);
  const liveUrl = render.running ? render.liveUrl : null;
  const editedUrl = liveUrl ?? render.playUrl;
  const afterSrc = mode === "before" ? originalUrl : editedUrl ?? originalUrl;
  const isHls = !!afterSrc && afterSrc.includes(".m3u8");
  const showBeforeVideo = !!editedUrl && (mode === "compare" || mode === "side");
  const duration = analysis.frame_times[analysis.frame_count - 1] ?? 0;
  const renderedTime = render.renderedFrac * duration;
  const hlsRef = useRef<Hls | null>(null);
  /** End of what the live stream holds so far (seconds), or null while its playlist is still loading. */
  const liveEdge = () => {
    const details = hlsRef.current?.levels?.[0]?.details;
    return details ? details.edge : null;
  };
  useEffect(() => {  // hls.js feeds the live stream; native HLS only where hls.js cannot run (iOS)
    const el = afterRef.current;
    if (!playing || !el || !isHls || !afterSrc) return;
    const t0 = analysis.frame_times[useEditor.getState().frame] ?? 0;
    if (!Hls.isSupported()) { el.src = afterSrc; return; }
    const hls = new Hls({ startPosition: t0, maxBufferLength: 20, liveDurationInfinity: false });
    hlsRef.current = hls;
    hls.loadSource(afterSrc);
    hls.attachMedia(el);
    return () => { hls.destroy(); hlsRef.current = null; el.removeAttribute("src"); el.load(); };
  }, [playing, isHls, afterSrc, analysis.frame_times]);
  useEffect(() => {
    const master = afterRef.current;
    const slave = showBeforeVideo ? beforeRef.current : null;
    if (!playing || !master) {
      master?.pause();
      slave?.pause();
      return;
    }
    const t0 = analysis.frame_times[useEditor.getState().frame] ?? 0;
    if (liveUrl && mode !== "before" && t0 > renderedTime - 2.5) {
      setEdgeNote(`Not rendered yet: the render has reached ${timecode(renderedTime)}. Move the playhead back or wait.`);
      setPlaying(false);
      return;
    }
    setEdgeNote(null);
    if (!isHls) master.currentTime = t0;
    if (slave) slave.currentTime = t0;
    const tryPlay = () => { if (master.paused) master.play().catch(() => {}); };  // the live stream attaches asynchronously
    tryPlay();
    master.addEventListener("canplay", tryPlay);
    slave?.play().catch(() => {});
    const waiting = () => {  // the live stream ran out: we are at the rendered point (not just loading)
      const edge = liveUrl ? liveEdge() : null;
      if (edge === null || master.currentTime < edge - 0.5) return;
      setEdgeNote(`Played up to the rendered point (${timecode(master.currentTime)}). Rendering continues; press play again later.`);
      setPlaying(false);
    };
    master.addEventListener("waiting", waiting);
    let raf = 0;
    let last = 0;
    const times = analysis.frame_times;
    const tick = (now: number) => {
      const t = master.currentTime;
      if (slave && Math.abs(slave.currentTime - t) > 0.05) slave.currentTime = t;
      if (now - last > 80) {  // move the playhead ~12 times a second
        last = now;
        let lo = 0, hi = times.length - 1;
        while (lo < hi) { const mid = (lo + hi + 1) >> 1; if (times[mid] <= t + 1e-3) lo = mid; else hi = mid - 1; }
        if (lo !== useEditor.getState().frame) setFrame(lo);
      }
      raf = requestAnimationFrame(tick);
    };
    raf = requestAnimationFrame(tick);
    const end = () => setPlaying(false);
    master.addEventListener("ended", end);
    return () => {
      cancelAnimationFrame(raf); master.removeEventListener("ended", end); master.removeEventListener("waiting", waiting);
      master.removeEventListener("canplay", tryPlay);
      master.pause(); slave?.pause();
    };
  }, [playing, afterSrc, isHls, liveUrl, mode, showBeforeVideo, analysis.frame_times, setFrame, setPlaying]);

  // ---- who is who: name tags on the faces of this frame; click one to edit that person
  const faces = useQuery({
    queryKey: ["faces", projectId, frame], enabled: overlays.faces && !playing && !!doc.people?.length,
    queryFn: () => api<{ faces: FaceBox[] }>(`/projects/${projectId}/analysis/frames/${frame}`), staleTime: Infinity,
  });
  const tags = (faces.data?.faces ?? []).flatMap((f) => {
    if (doc.discarded?.includes(f.track_index)) return [];
    const person = doc.people?.find((p) => p.tracks.includes(f.track_index));
    return [{ ...f, person }];
  });

  const marks = useQuery({ queryKey: ["marks", projectId, frame], enabled: overlays.marks,
                           queryFn: () => api<Mark[]>(`/projects/${projectId}/marks?frame=${frame}`) });
  const strokes = (modulesOf(doc, scope).brush?.masks ?? []).filter((s) => s.frame === frame);
  const pxPerIod = iodFrac * boxW;  // on-screen pixels per inter-ocular distance
  const brushPx = Math.max(brush.size * pxPerIod, 2);
  const painting = tool === "brush";

  const norm = (clientX: number, clientY: number): [number, number] => {
    const r = box.current!.getBoundingClientRect();
    return [Math.min(Math.max((clientX - r.left) / r.width, 0), 1), Math.min(Math.max((clientY - r.top) / r.height, 0), 1)];
  };
  const finish = () => {
    if (drawing?.length) {
      const e = brush.effect;
      addMask("brush", {
        id: `b${Date.now().toString(36)}`, frame, points: drawing, radius: brush.size, feather: brush.feather,
        mode: e === "erase" ? "subtract" : e === "protect" ? "protect" : "add", target: e === "erase" || e === "protect" ? "" : e,
        amount: brush.strength,
      });
    }
    setDrawing(null);
  };
  const d = (pts: [number, number][]) => pts.map(([x, y], i) => `${i ? "L" : "M"}${x * 1000} ${y * 1000}`).join(" ");
  const strokeColor = (target?: string, m?: string) => STROKE_COLOR[m === "subtract" ? "subtract" : m === "protect" ? "protect" : ""] ?? "#e8a33d";

  return (
    <div className="flex-1 min-h-0 relative bg-ink flex items-center justify-center overflow-hidden p-3 gap-3" style={{ containerType: "size" }}>
      {playing && afterSrc ? (
        mode === "side" && showBeforeVideo ? (
          <>
            <figure className="relative h-full flex-1 min-w-0 flex items-center justify-center">
              <video ref={beforeRef} src={originalUrl ?? undefined} muted playsInline className="max-w-full max-h-full" />
              <figcaption className="absolute top-2 left-2 text-[11px] px-1.5 py-0.5 rounded bg-ink/80">Before</figcaption>
            </figure>
            <figure className="relative h-full flex-1 min-w-0 flex items-center justify-center">
              <video ref={afterRef} src={isHls ? undefined : afterSrc ?? undefined} playsInline className="max-w-full max-h-full" />
              <figcaption className="absolute top-2 left-2 text-[11px] px-1.5 py-0.5 rounded bg-ink/80">After</figcaption>
            </figure>
          </>
        ) : (
          <div ref={box} className="relative select-none" style={{ aspectRatio: `${analysis.width} / ${analysis.height}`, width: `min(100cqw - 24px, calc((100cqh - 24px) * ${analysis.width / analysis.height}))` }}
               onPointerDown={(e) => { if (mode === "compare" && showBeforeVideo) { (e.currentTarget as Element).setPointerCapture(e.pointerId); setDragging(true); setSplitX(norm(e.clientX, e.clientY)[0]); } }}
               onPointerMove={(e) => { if (dragging) setSplitX(norm(e.clientX, e.clientY)[0]); }}
               onPointerUp={() => setDragging(false)} onPointerCancel={() => setDragging(false)} onLostPointerCapture={() => setDragging(false)}>
            <video ref={afterRef} src={isHls ? undefined : afterSrc ?? undefined} playsInline className="absolute inset-0 w-full h-full object-contain" />
            {showBeforeVideo && mode === "compare" && (
              <>
                <video ref={beforeRef} src={originalUrl ?? undefined} muted playsInline className="absolute inset-0 w-full h-full object-contain"
                       style={{ clipPath: `inset(0 ${(1 - splitX) * 100}% 0 0)` }} />
                <div className="absolute top-0 bottom-0 w-px bg-white pointer-events-none" style={{ left: `${splitX * 100}%` }} />
                <span className="absolute top-2 left-2 text-[11px] px-1.5 py-0.5 rounded bg-ink/80 pointer-events-none">Before</span>
                <span className="absolute top-2 right-2 text-[11px] px-1.5 py-0.5 rounded bg-ink/80 pointer-events-none">After</span>
              </>
            )}
          </div>
        )
      ) : mode === "side" && !peek ? (
        [["Before", before], ["After", img]].map(([label, src]) => (
          <figure key={label as string} className="relative h-full flex-1 min-w-0 flex items-center justify-center">
            {src && <img src={src as string} alt={label as string} className="max-w-full max-h-full object-contain" draggable={false} />}
            <figcaption className="absolute top-2 left-2 text-[11px] px-1.5 py-0.5 rounded bg-ink/80">{label}</figcaption>
          </figure>
        ))
      ) : img && (
        <div ref={box} tabIndex={0} aria-label="Preview"
             className={`relative select-none outline-none ${painting ? "cursor-none" : mode === "compare" ? "cursor-ew-resize" : ""}`}
             style={{ aspectRatio: `${analysis.width} / ${analysis.height}`, width: `min(100cqw - 24px, calc((100cqh - 24px) * ${analysis.width / analysis.height}))` }}
             onPointerDown={(e) => {
               (e.currentTarget as Element).setPointerCapture(e.pointerId);
               if (painting) setDrawing([norm(e.clientX, e.clientY)]);
               else if (mode === "compare") { setDragging(true); setSplitX(norm(e.clientX, e.clientY)[0]); }
             }}
             onPointerMove={(e) => {
               const p = norm(e.clientX, e.clientY);
               if (painting) { setCursor(p); if (drawing) setDrawing([...drawing, p]); }
               else if (dragging) setSplitX(p[0]);
             }}
             onPointerUp={() => { if (painting) finish(); setDragging(false); }}
             onPointerCancel={() => { setDrawing(null); setDragging(false); }}
             onLostPointerCapture={() => setDragging(false)}
             onPointerLeave={() => setCursor(null)}
             onKeyDown={(e) => { if (mode === "compare" && e.key === "ArrowUp") setSplitX((x) => Math.min(x + 0.05, 1)); if (mode === "compare" && e.key === "ArrowDown") setSplitX((x) => Math.max(x - 0.05, 0)); }}>
          <img src={img} alt="Edited frame" className={`absolute inset-0 w-full h-full object-contain ${busy ? "opacity-90" : ""}`} draggable={false} />
          {before && (peek || mode === "compare") && (
            <img src={before} alt="Original frame" draggable={false} className="absolute inset-0 w-full h-full object-contain"
                 style={peek ? undefined : { clipPath: `inset(0 ${(1 - splitX) * 100}% 0 0)` }} />
          )}
          {mode === "compare" && !peek && (
            <>
              <div className="absolute top-0 bottom-0 w-px bg-white pointer-events-none" style={{ left: `${splitX * 100}%` }} />
              <div className="absolute top-1/2 -translate-x-1/2 -translate-y-1/2 w-6 h-6 rounded-full bg-white shadow pointer-events-none flex items-center justify-center text-ink text-[10px]"
                   style={{ left: `${splitX * 100}%` }}>⇆</div>
              <span className="absolute top-2 left-2 text-[11px] px-1.5 py-0.5 rounded bg-ink/80 pointer-events-none">Before</span>
              <span className="absolute top-2 right-2 text-[11px] px-1.5 py-0.5 rounded bg-ink/80 pointer-events-none">After</span>
            </>
          )}
          {peek && <span className="absolute top-2 left-2 text-[11px] px-1.5 py-0.5 rounded bg-accent text-ink">Original</span>}
          <svg viewBox="0 0 1000 1000" preserveAspectRatio="none" className="absolute inset-0 w-full h-full pointer-events-none">
            {(painting ? strokes : []).map((s) => (
              <path key={s.id} d={d(s.points)} fill="none" stroke={strokeColor(s.target, s.mode)} strokeOpacity={0.35}
                    strokeWidth={2 * s.radius * pxPerIod} strokeLinecap="round" strokeLinejoin="round" vectorEffect="non-scaling-stroke" />
            ))}
            {drawing && <path d={d(drawing)} fill="none" stroke={strokeColor(brush.effect, brush.effect === "erase" ? "subtract" : brush.effect === "protect" ? "protect" : "add")}
                              strokeOpacity={0.45} strokeWidth={2 * brushPx} strokeLinecap="round" strokeLinejoin="round" vectorEffect="non-scaling-stroke" />}
            {overlays.marks && marks.data?.map((m, i) => m.position && m.position.visible && (
              <g key={m.id}>
                <ellipse cx={m.position.x * 1000} cy={m.position.y * 1000} rx={Math.max(m.position.radius * 1000, 6)}
                         ry={Math.max(m.position.radius * 1000 * analysis.width / analysis.height, 6)} fill="none"
                         stroke={m.identity_defining ? "#d6b04c" : "#ebebe8"} strokeWidth={1.25} vectorEffect="non-scaling-stroke" />
                <text x={m.position.x * 1000 + 10} y={m.position.y * 1000 - 8} fontSize={13} fill="#ebebe8">{i + 1}</text>
              </g>
            ))}
          </svg>
          {!painting && overlays.faces && tags.map((f) => {
            const [x0, y0, x1] = f.bbox;
            const on = !!f.person && scope === f.person.id;
            return (
              <div key={f.track_index}>
                {on && <div className="absolute border border-accent/70 rounded pointer-events-none"
                            style={{ left: `${x0 * 100}%`, top: `${y0 * 100}%`, width: `${(x1 - x0) * 100}%`, height: `${(f.bbox[3] - y0) * 100}%` }} />}
                <button onPointerDown={(e) => e.stopPropagation()}
                        onClick={() => {
                          if (f.person) { if (!f.person.edit) setPersonEdit(f.person.id, true); setScope(f.person.id); }
                          else setScope(addPerson([f.track_index]));
                        }}
                        title={f.person ? `Edit ${f.person.name} only` : "Edit this face as a new person"}
                        className={`absolute -translate-y-full mb-0.5 px-1.5 py-0.5 rounded text-[11px] whitespace-nowrap shadow ${on ? "bg-accent text-ink" : f.person?.edit ? "bg-ink/85 text-text ring-1 ring-accent/60" : "bg-ink/70 text-mute"}`}
                        style={{ left: `${x0 * 100}%`, top: `calc(${y0 * 100}% - 4px)` }}>
                  {f.person ? f.person.name : "+ Edit this face"}
                </button>
              </div>
            );
          })}
          {painting && cursor && (
            <div className="absolute rounded-full border border-white/90 pointer-events-none" style={{
              left: `${cursor[0] * 100}%`, top: `${cursor[1] * 100}%`, width: 2 * brushPx, height: 2 * brushPx, transform: "translate(-50%, -50%)",
              boxShadow: "0 0 0 1px rgba(0,0,0,.5)" }} />
          )}
        </div>
      )}
      <div className="absolute bottom-2 left-3 right-3 flex justify-between text-[11px] text-mute pointer-events-none">
        <span>{busy ? "Rendering preview…" : notes ? `Applied: ${notes.replaceAll(",", ", ")}` : ""}</span>
        {painting && <span>Paint on the face · [ ] size · E eraser · ⌘Z undo</span>}
      </div>
      {(() => {
        const msg = edgeNote ?? (!playing || mode === "before" ? null
          : liveUrl ? (render.liveFresh ? `Playing the render as it is made: ${Math.round(render.renderedFrac * 100)}% rendered so far.`
                                       : "Playing the running render, which started before your latest edits.")
          : !editedUrl ? "Playing the original. Press Render to see your edits in motion."
          : !render.fresh ? "Playing the last render. Your edits changed since; press Render to update it." : null);
        return msg && (
          <div className="absolute top-3 left-1/2 -translate-x-1/2 max-w-[90%] rounded-md bg-panel/95 border border-line px-3 py-1.5 text-[12px] shadow num" role="status">{msg}</div>
        );
      })()}
      {render.error && <div className="absolute top-14 left-3 right-3 text-xs text-bad bg-ink/90 p-2 rounded">{render.error}</div>}
      {err && <div className="absolute top-3 left-3 right-3 text-xs text-bad bg-ink/90 p-2 rounded">{err}</div>}
    </div>
  );
}
