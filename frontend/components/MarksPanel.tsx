"use client";

import { useQuery, useQueryClient } from "@tanstack/react-query";
import { useEffect, useState } from "react";
import { API, api, type Job } from "@/lib/api";
import { type FeatureEdit, useEditor } from "@/lib/store";
import type { Mark } from "@/lib/api";

const MODES: FeatureEdit["mode"][] = ["preserve", "reduce", "remove", "enhance", "reference_match"];

export default function MarksPanel({ projectId }: { projectId: string }) {
  const qc = useQueryClient();
  const frame = useEditor((s) => s.frame);
  const features = useEditor((s) => s.doc.features ?? {});
  const setFeature = useEditor((s) => s.setFeature);
  const [job, setJob] = useState<string | null>(null);
  const marks = useQuery({ queryKey: ["marks", projectId, frame], queryFn: () => api<Mark[]>(`/projects/${projectId}/marks?frame=${frame}`) });
  const j = useQuery({
    queryKey: ["job", job], enabled: !!job, queryFn: () => api<Job>(`/jobs/${job}`),
    refetchInterval: (q) => (q.state.data && ["succeeded", "failed"].includes(q.state.data.status) ? false : 1000),
  });
  useEffect(() => {
    if (job && j.data && ["succeeded", "failed"].includes(j.data.status)) {
      setJob(null);
      qc.invalidateQueries({ queryKey: ["marks", projectId] });
    }
  }, [job, j.data, qc, projectId]);

  async function detect() {
    const r = await api<Job>(`/projects/${projectId}/marks/detect`, { method: "POST" });
    setJob(r.id);
  }
  async function remove(id: string) {
    await fetch(`${API}/api/projects/${projectId}/marks/${id}`, { method: "DELETE" });
    setFeature(id, null);
    qc.invalidateQueries({ queryKey: ["marks", projectId] });
  }

  return (
    <div className="p-3 space-y-3 text-xs">
      <p className="text-mute text-[11px]">Moles, warts, freckles and spots are tracked as individual features with persistent IDs. Identity-defining marks are protected by default.</p>
      <button onClick={detect} disabled={!!job} className="w-full rounded border border-line hover:border-accent py-1.5">
        {job ? `Detecting… ${Math.round((j.data?.progress ?? 0) * 100)}%` : "Detect marks"}
      </button>
      {marks.data?.length === 0 && <div className="text-mute">No marks detected yet.</div>}
      {marks.data?.map((m, i) => {
        const e = features[m.id];
        return (
          <div key={m.id} className="rounded border border-line p-2 space-y-1.5">
            <div className="flex items-center gap-2">
              <span className="font-mono text-mute">#{i + 1}</span>
              <span>{m.kind}</span>
              {m.identity_defining && <span className="px-1 rounded bg-warn/15 text-warn text-[10px]">identity</span>}
              <span className="ml-auto text-mute">{Math.round(m.confidence * 100)}%{m.position?.visible ? "" : " · off-frame"}</span>
              <button onClick={() => remove(m.id)} className="text-mute hover:text-bad">✕</button>
            </div>
            <div className="flex gap-1">
              {MODES.map((md) => (
                <button key={md} onClick={() => setFeature(m.id, { mode: md, amount: e?.amount ?? 80, protect: md === "preserve" })}
                        className={`flex-1 py-0.5 rounded border text-[10px] ${(e?.mode ?? "default") === md ? "border-accent text-text" : "border-line text-mute"}`}>
                  {md === "reference_match" ? "ref" : md}
                </button>
              ))}
            </div>
            {e && e.mode !== "preserve" && (
              <input type="range" min={0} max={100} value={e.amount} onChange={(ev) => setFeature(m.id, { ...e, amount: Number(ev.target.value) })}
                     className="w-full accent-[var(--color-accent)]" />
            )}
          </div>
        );
      })}
    </div>
  );
}
