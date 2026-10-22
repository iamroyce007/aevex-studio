"use client";

import { useQuery } from "@tanstack/react-query";
import { X } from "lucide-react";
import { use, useCallback, useEffect, useRef, useState } from "react";
import BrushBar from "@/components/editor/BrushBar";
import Inspector from "@/components/editor/Inspector";
import Timeline from "@/components/editor/Timeline";
import ToolRail from "@/components/editor/ToolRail";
import TopBar from "@/components/editor/TopBar";
import AccessoriesPanel from "@/components/editor/Accessories";
import { initialPeople } from "@/components/editor/People";
import { useRender } from "@/components/editor/useRender";
import { useShortcuts } from "@/components/editor/useShortcuts";
import Viewport from "@/components/editor/Viewport";
import EvaluationPanel from "@/components/EvaluationPanel";
import GenerativePanel from "@/components/GenerativePanel";
import MarksPanel from "@/components/MarksPanel";
import RenderPanel from "@/components/RenderPanel";
import RightsPanel from "@/components/RightsPanel";
import VoicePanel from "@/components/VoicePanel";
import { abs, type Analysis, api, type Project, type Registry } from "@/lib/api";
import { useEditor } from "@/lib/store";

export default function EditorPage({ params }: { params: Promise<{ id: string }> }) {
  const { id } = use(params);
  const project = useQuery({
    queryKey: ["project", id], queryFn: () => api<Project>(`/projects/${id}`), staleTime: 0, refetchOnMount: "always",
    refetchInterval: (q) => (q.state.data?.status === "ready" || q.state.data?.status === "failed" ? false : 1500),
  });
  const ready = project.data?.status === "ready";
  const analysis = useQuery({ queryKey: ["analysis", id], queryFn: () => api<Analysis>(`/projects/${id}/analysis`), enabled: ready });
  const registry = useQuery({ queryKey: ["controls"], queryFn: () => api<Registry>("/system/controls") });
  const { doc, dirty, setDoc, setFrame, markSaved, tool, initPeople } = useEditor();
  const version = useRef(0);
  const loaded = useRef(false);
  const [saveErr, setSaveErr] = useState<string | null>(null);
  const [tab, setTab] = useState("look");
  const [rightsOpen, setRightsOpen] = useState(false);
  const render = useRender(id);
  useShortcuts(analysis.data?.frame_count ?? 1, render.running ? undefined : render.start);

  useEffect(() => {
    // only ever start from a document fetched now: a cached copy could be older than the saved one
    if (project.data && project.isFetchedAfterMount && !loaded.current) {
      loaded.current = true;
      setDoc(project.data.edit_document && Object.keys(project.data.edit_document).length ? project.data.edit_document : { modules: {} }, id);
      version.current = project.data.document_version ?? 0;
    }
  }, [project.data, project.isFetchedAfterMount, setDoc]);

  const docFor = useEditor((s) => s.projectId);
  useEffect(() => {
    // documents from before people existed: group the clip's faces into people once, keeping who was edited
    const a = analysis.data;
    if (!a || !a.tracks.length || docFor !== id) return;
    const d = useEditor.getState().doc;
    if (!d.people && a.suggested_people?.length) initPeople(initialPeople(a.suggested_people, d.targets?.track_ids));
  }, [analysis.data, docFor, id, initPeople]);
  useEffect(() => {
    const a = analysis.data;
    if (!a || !a.tracks.length) return;
    const main = [...a.tracks].sort((x, y) => y.num_frames - x.num_frames)[0];
    setFrame(main.best_frame ?? 0);
  }, [analysis.data, setFrame]);

  const save = useCallback(async () => {
    const st = useEditor.getState();
    if (!st.dirty || st.projectId !== id) return;  // never save a document that was not loaded for this project
    try {
      const p = await api<Project>(`/projects/${id}`, { method: "PATCH", body: JSON.stringify({ edit_document: useEditor.getState().doc, base_version: version.current }) });
      version.current = p.document_version ?? version.current + 1;
      markSaved();
      setSaveErr(null);
    } catch (e) {
      const msg = String((e as Error).message);
      setSaveErr(msg.startsWith("409") ? "conflict" : msg);
    }
  }, [id, markSaved]);
  useEffect(() => { if (saveErr === "conflict") return; const t = setTimeout(save, 1200); return () => clearTimeout(t); }, [doc, save, saveErr]);

  if (project.isError) return <div className="p-6 text-bad">This project could not be loaded: {String(project.error)}</div>;
  if (!project.data) return <div className="p-6 text-mute">Loading project…</div>;
  const p = project.data;
  if (!ready) {
    const job = p.active_jobs?.[0];
    return (
      <main className="max-w-md mx-auto p-10 text-center space-y-3">
        <div className="text-lg font-medium">{p.name}</div>
        <div className="text-mute">{p.status === "failed" ? "Processing failed. Check the file and upload it again." : `${job?.stage || "Preparing"}…`}</div>
        {job && <div className="h-1.5 bg-line rounded"><div className="h-full bg-accent rounded" style={{ width: `${Math.round(job.progress * 100)}%` }} /></div>}
        <div className="text-[12px] text-mute">Building a frame-exact proxy, then finding and tracking faces.</div>
      </main>
    );
  }
  const a = analysis.data;
  const tracks = a?.tracks ?? [];
  const main = [...tracks].sort((x, y) => y.num_frames - x.num_frames)[0];
  const srcW = p.source?.media_info?.video?.display_width ?? a?.width ?? 1;
  const iodFrac = main?.mean_face_px ? main.mean_face_px / srcW : 0.06;
  const v = p.source?.media_info?.video;
  const fps = a && a.frame_count > 1 ? (a.frame_count - 1) / Math.max(a.frame_times[a.frame_count - 1] - a.frame_times[0], 1e-3) : 25;
  const meta = v ? `${v.display_width}×${v.display_height} · ${v.fps ? Number(v.fps).toFixed(2) : "?"} fps · ${a?.frame_count ?? "…"} frames` : "";
  return (
    <main className="h-[calc(100vh-2.5rem)] flex flex-col">
      <TopBar name={p.name} meta={meta} onRights={() => setRightsOpen(true)} render={render}
              saveState={saveErr === "conflict" ? "Changed in another window. Reload to continue." : saveErr ? "Couldn't save. Retrying…" : dirty ? "Saving…" : "All changes saved"} />
      <div className="flex-1 min-h-0 flex">
        <ToolRail />
        <div className="flex-1 min-w-0 flex flex-col">
          {tool === "brush" && <BrushBar />}
          {a && tracks.length > 0 && (
            <Viewport projectId={id} analysis={a} iodFrac={iodFrac} render={render} originalUrl={p.proxy?.url ? abs(p.proxy.url) : null} />
          )}
          {a && tracks.length === 0 && <div className="flex-1 flex items-center justify-center text-mute">No faces were found in this clip, so there is nothing to edit.</div>}
          {a && <Timeline analysis={a} rendering={render.running} renderedFrac={render.renderedFrac} />}
        </div>
        {registry.data && (
          <Inspector registry={registry.data} tracks={tracks} fps={fps} tab={tab} setTab={setTab} extras={{
            skin: { bottom: <div className="border-t border-line"><div className="px-3 pt-3 text-[13px] font-medium">Skin marks</div><MarksPanel projectId={id} /></div> },
            features: { top: <AccessoriesPanel /> },
            ai: { top: <GenerativePanel projectId={id} /> },
            audio: { top: <VoicePanel projectId={id} hasAudio={!!p.audio || !!p.source?.media_info?.audio?.length} frameTimes={a?.frame_times ?? []} /> },
            export: { top: <><RenderPanel projectId={id} render={render} /><EvaluationPanel projectId={id} hasRender={!!render.playUrl} /></> },
          }} />
        )}
      </div>
      {rightsOpen && p.source && (
        <div className="fixed inset-0 z-40 bg-black/50 flex justify-end" onClick={() => setRightsOpen(false)}>
          <div className="w-[420px] h-full bg-panel border-l border-line overflow-y-auto" onClick={(e) => e.stopPropagation()} role="dialog" aria-label="Footage rights">
            <div className="flex items-center px-3 h-11 border-b border-line">
              <span className="font-medium">Footage rights</span>
              <button onClick={() => setRightsOpen(false)} className="ml-auto text-mute hover:text-text" aria-label="Close"><X size={16} /></button>
            </div>
            <RightsPanel assetId={p.source.id} title="What the rights holder permits" />
          </div>
        </div>
      )}
    </main>
  );
}
