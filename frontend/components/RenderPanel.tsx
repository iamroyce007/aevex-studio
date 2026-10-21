"use client";

import { useQuery, useQueryClient } from "@tanstack/react-query";
import { useState } from "react";
import { abs, api, type Asset, type Job } from "@/lib/api";
import { useEditor } from "@/lib/store";

const PRESETS = [["mp4_h264", "MP4 · H.264"], ["mp4_h265", "MP4 · H.265"], ["webm_vp9", "WebM · VP9"], ["mov_prores", "MOV · ProRes"]];

function JobRow({ id }: { id: string }) {
  const job = useQuery({
    queryKey: ["job", id], queryFn: () => api<Job>(`/jobs/${id}`),
    refetchInterval: (q) => (q.state.data && ["succeeded", "failed", "cancelled"].includes(q.state.data.status) ? false : 1000),
  });
  const j = job.data;
  if (!j) return null;
  const done = j.status === "succeeded";
  return (
    <div className="text-xs py-1.5">
      <div className="flex justify-between">
        <span>{j.kind === "render" && j.result?.frames === undefined ? "render" : j.kind}</span>
        <span className={done ? "text-ok" : j.status === "failed" ? "text-bad" : "text-mute"}>{j.status} {j.status === "running" && `${Math.round(j.progress * 100)}%`}</span>
      </div>
      {j.status === "running" && <div className="h-1 bg-line rounded mt-1"><div className="h-full bg-accent rounded" style={{ width: `${j.progress * 100}%` }} /></div>}
      {j.error && <div className="text-bad mt-1 break-words">{j.error.slice(0, 300)}</div>}
      {done && j.result?.notes?.length > 0 && <div className="text-mute mt-1">{j.result.notes.join(" · ").slice(0, 300)}</div>}
    </div>
  );
}

export default function RenderPanel({ projectId, onSave }: { projectId: string; onSave: () => Promise<void> }) {
  const qc = useQueryClient();
  const doc = useEditor((s) => s.doc);
  const [preset, setPreset] = useState("mp4_h264");
  const [jobs, setJobs] = useState<string[]>([]);
  const [err, setErr] = useState<string | null>(null);
  const outputs = useQuery({
    queryKey: ["outputs", projectId],
    queryFn: async () => [...await api<Asset[]>(`/projects/${projectId}/assets?kind=output`), ...await api<Asset[]>(`/projects/${projectId}/assets?kind=preview`)]
      .sort((a, b) => b.created_at.localeCompare(a.created_at)),
    refetchInterval: 4000,
  });

  async function render(preview: boolean) {
    setErr(null);
    try {
      await onSave();
      const j = await api<Job>(`/projects/${projectId}/renders`, {
        method: "POST", body: JSON.stringify({ preview, document: doc, options: { preset, quality: preview ? "draft" : "high", ai_disclosure: true } }),
      });
      setJobs((x) => [j.id, ...x]);
      qc.invalidateQueries({ queryKey: ["outputs", projectId] });
    } catch (e) {
      setErr(String((e as Error).message));
    }
  }

  return (
    <div className="p-3 space-y-3">
      <div className="text-[11px] uppercase tracking-wider text-mute">Render & export</div>
      <select value={preset} onChange={(e) => setPreset(e.target.value)} className="w-full rounded bg-panel-2 border border-line text-xs p-1.5">
        {PRESETS.map(([v, l]) => <option key={v} value={v}>{l}</option>)}
      </select>
      <div className="flex gap-2">
        <button onClick={() => render(true)} className="flex-1 rounded bg-panel-2 border border-line hover:border-accent text-xs py-2">Quick preview render</button>
        <button onClick={() => render(false)} className="flex-1 rounded bg-accent text-ink font-medium text-xs py-2">Render full quality</button>
      </div>
      <div className="text-[11px] text-mute">Original audio is kept (voice edits replace only detected speech).</div>
      {err && <div className="text-xs text-bad break-words">{err}</div>}
      <div>{jobs.map((id) => <JobRow key={id} id={id} />)}</div>
      {outputs.data && outputs.data.length > 0 && (
        <div className="space-y-2">
          <div className="text-[11px] uppercase tracking-wider text-mute">Results</div>
          {outputs.data.slice(0, 4).map((a) => (
            <div key={a.id} className="rounded border border-line overflow-hidden">
              <video src={abs(a.url)} controls className="w-full bg-black" preload="metadata" />
              <div className="flex justify-between items-center px-2 py-1 text-[11px] text-mute">
                <span>{a.kind} · {(a.size_bytes / 1e6).toFixed(1)} MB</span>
                {a.download_url && <a className="text-accent" href={abs(a.download_url)}>download</a>}
              </div>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}
