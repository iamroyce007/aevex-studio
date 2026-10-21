"use client";

import { useQuery } from "@tanstack/react-query";
import { use, useCallback, useEffect, useRef, useState } from "react";
import GenerativePanel from "@/components/GenerativePanel";
import Inspector from "@/components/Inspector";
import MarksPanel from "@/components/MarksPanel";
import RightsPanel from "@/components/RightsPanel";
import VoicePanel from "@/components/VoicePanel";
import RenderPanel from "@/components/RenderPanel";
import Viewer from "@/components/Viewer";
import { abs, type Analysis, api, type Project, type Registry } from "@/lib/api";
import { PRESETS } from "@/lib/presets";
import { useEditor } from "@/lib/store";

export default function EditorPage({ params }: { params: Promise<{ id: string }> }) {
  const { id } = use(params);
  const project = useQuery({
    queryKey: ["project", id], queryFn: () => api<Project>(`/projects/${id}`),
    refetchInterval: (q) => (q.state.data?.status === "ready" || q.state.data?.status === "failed" ? false : 1500),
  });
  const ready = project.data?.status === "ready";
  const analysis = useQuery({ queryKey: ["analysis", id], queryFn: () => api<Analysis>(`/projects/${id}/analysis`), enabled: ready });
  const registry = useQuery({ queryKey: ["controls"], queryFn: () => api<Registry>("/system/controls") });
  const { doc, dirty, setDoc, applyPreset, setTracks, setFrame, markSaved } = useEditor();
  const version = useRef<number>(0);
  const [saveErr, setSaveErr] = useState<string | null>(null);
  const loaded = useRef(false);

  useEffect(() => {
    if (project.data && !loaded.current) {
      loaded.current = true;
      setDoc(project.data.edit_document && Object.keys(project.data.edit_document).length ? project.data.edit_document : { modules: {} });
      version.current = project.data.document_version ?? 0;
    }
  }, [project.data, setDoc]);

  useEffect(() => {
    const a = analysis.data;
    if (!a || !a.tracks.length) return;
    const main = [...a.tracks].sort((x, y) => y.num_frames - x.num_frames)[0];
    if (!doc.targets) setTracks([main.track_index]);
    setFrame(main.best_frame ?? 0);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [analysis.data]);

  const save = useCallback(async () => {
    if (!dirty) return;
    try {
      const p = await api<Project>(`/projects/${id}`, { method: "PATCH", body: JSON.stringify({ edit_document: useEditor.getState().doc, base_version: version.current }) });
      version.current = p.document_version ?? version.current + 1;
      markSaved();
      setSaveErr(null);
    } catch (e) {
      setSaveErr(String((e as Error).message));
    }
  }, [dirty, id, markSaved]);

  useEffect(() => { const t = setTimeout(save, 1500); return () => clearTimeout(t); }, [doc, save]);

  if (project.isError) return <div className="p-6 text-bad">Cannot load project: {String(project.error)}</div>;
  if (!project.data) return <div className="p-6 text-mute">Loading…</div>;
  const p = project.data;

  if (!ready) {
    const job = p.active_jobs?.[0];
    return (
      <main className="max-w-xl mx-auto p-10 text-center space-y-3">
        <div className="text-lg">{p.name}</div>
        <div className="text-sm text-mute">{p.status === "failed" ? "Processing failed" : job?.stage || p.status}…</div>
        {job && <div className="h-2 bg-line rounded"><div className="h-full bg-accent rounded" style={{ width: `${Math.round(job.progress * 100)}%` }} /></div>}
        <div className="text-xs text-mute">Ingesting, building a frame-exact proxy, then detecting and tracking faces.</div>
      </main>
    );
  }

  const tracks = analysis.data?.tracks ?? [];
  const selected = doc.targets?.track_ids ?? [];
  return (
    <main className="h-[calc(100vh-3rem)] grid grid-cols-[1fr_360px]">
      <section className="flex flex-col min-w-0 border-r border-line">
        <div className="flex items-center gap-3 px-3 py-2 border-b border-line text-sm">
          <span className="font-medium truncate">{p.name}</span>
          <span className="text-xs text-mute">{p.source?.media_info?.video?.display_width}×{p.source?.media_info?.video?.display_height} · {analysis.data?.frame_count ?? "…"} frames</span>
          <span className={`ml-auto text-xs ${saveErr ? "text-bad" : "text-mute"}`}>{saveErr ? `save failed: ${saveErr}` : dirty ? "unsaved…" : "saved"}</span>
        </div>
        <div className="flex items-center gap-2 px-3 py-2 border-b border-line overflow-x-auto">
          <span className="text-[11px] uppercase tracking-wider text-mute mr-1">Presets</span>
          {PRESETS.map((pr) => (
            <button key={pr.id} onClick={() => applyPreset(pr.modules)} className="px-2.5 py-1 rounded border border-line text-xs hover:border-accent whitespace-nowrap">{pr.label}</button>
          ))}
          {tracks.length > 0 && <span className="text-[11px] uppercase tracking-wider text-mute ml-4 mr-1">Faces</span>}
          {tracks.map((t) => {
            const on = selected.includes(t.track_index);
            return (
              <button key={t.track_index} title={`track ${t.track_index}: frames ${t.first_frame}–${t.last_frame}`}
                      onClick={() => setTracks(on ? selected.filter((x) => x !== t.track_index) : [...selected, t.track_index])}
                      className={`w-9 h-9 rounded-full overflow-hidden border-2 shrink-0 ${on ? "border-accent" : "border-line opacity-60"}`}>
                {t.thumbnail_url ? <img src={abs(t.thumbnail_url)} alt="" className="w-full h-full object-cover" /> : <span className="text-xs">{t.track_index}</span>}
              </button>
            );
          })}
        </div>
        <div className="flex-1 min-h-0">
          {analysis.data && analysis.data.tracks.length > 0 && registry.data && (
            <Viewer projectId={id} analysis={analysis.data}
                    paintModules={registry.data.modules.filter((m) => !["voice", "temporal", "reference"].includes(m.id)).map((m) => ({ id: m.id, label: m.label }))} />
          )}
          {analysis.data && analysis.data.tracks.length === 0 && <div className="p-6 text-mute text-sm">No faces were found in this clip.</div>}
        </div>
      </section>
      <aside className="flex flex-col min-h-0 bg-panel">
        <div className="flex-1 min-h-0">
          {registry.data && (
            <Inspector registry={registry.data}
              panelTop={{ reference: <GenerativePanel projectId={id} />, voice: <VoicePanel projectId={id} hasAudio={!!p.audio || !!p.source?.media_info?.audio?.length} frameTimes={analysis.data?.frame_times ?? []} /> }}
              extraTabs={[
                { id: "marks", label: "Marks", node: <MarksPanel projectId={id} /> },
                ...(p.source ? [{ id: "rights", label: "Rights", node: <RightsPanel assetId={p.source.id} /> }] : []),
              ]} />
          )}
        </div>
        <div className="border-t border-line max-h-[45%] overflow-y-auto"><RenderPanel projectId={id} onSave={save} /></div>
      </aside>
    </main>
  );
}
