"use client";

import { useQuery, useQueryClient } from "@tanstack/react-query";
import { Check, TriangleAlert } from "lucide-react";
import { useEffect, useState } from "react";
import { api, type Job } from "@/lib/api";

interface Report {
  id: string; kind: "visual" | "audio"; created_at: string; ratings: Record<string, number>; rating_count: number;
  metrics: Record<string, number | string | null | Record<string, { ok: boolean; label: string; threshold: number; op: string }>>;
}
const CRITERIA: [string, string][] = [["realism", "Realism"], ["identity", "Same person"], ["temporal", "Steady over time"],
                                      ["naturalness", "Natural look"], ["lip_sync", "Lip sync"]];
const fmt = (k: string, v: number) => (k === "av_offset_ms" ? `${v.toFixed(0)} ms` : k === "pitch_change_st" ? `${v.toFixed(1)} st`
  : k.endsWith("_frames") ? `${v.toFixed(0)} frames late` : v.toFixed(2));

/** Objective measurements of the last render against the original, with 1–5 human ratings beside them. */
export default function EvaluationPanel({ projectId, hasRender }: { projectId: string; hasRender: boolean }) {
  const qc = useQueryClient();
  const [job, setJob] = useState<string | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const reports = useQuery({ queryKey: ["evaluations", projectId], queryFn: () => api<Report[]>(`/projects/${projectId}/evaluations`) });
  const running = useQuery({
    queryKey: ["job", job], enabled: !!job, queryFn: () => api<Job>(`/jobs/${job}`),
    refetchInterval: (q) => (q.state.data && ["succeeded", "failed", "cancelled"].includes(q.state.data.status) ? false : 1000),
  });
  const status = running.data?.status;
  useEffect(() => {
    if (!job || !status || ["queued", "running"].includes(status)) return;
    if (status === "failed") setErr(running.data?.error ?? "The check failed.");
    setJob(null);
    qc.invalidateQueries({ queryKey: ["evaluations", projectId] });
  }, [job, status, running.data?.error, projectId, qc]);
  const start = async () => {
    setErr(null);
    try { setJob((await api<Job>(`/projects/${projectId}/evaluations`, { method: "POST", body: "{}" })).id); }
    catch (e) { setErr(String((e as Error).message)); }
  };
  const rate = async (id: string, criterion: string, score: number) => {
    await api(`/evaluations/${id}/ratings`, { method: "POST", body: JSON.stringify({ criterion, score }) });
    qc.invalidateQueries({ queryKey: ["evaluations", projectId] });
  };
  const latest = reports.data?.slice(0, 2) ?? [];
  return (
    <div className="p-3 space-y-3 border-b border-line">
      <div className="flex items-center justify-between">
        <div className="text-[13px] font-medium">Quality check</div>
        <button onClick={start} disabled={!hasRender || !!job} className="px-2.5 py-1 rounded bg-panel-2 hover:bg-line text-[12px] disabled:opacity-40"
                title={hasRender ? "Measure the last render against the original" : "Render first"}>
          {job ? `Measuring… ${Math.round((running.data?.progress ?? 0) * 100)}%` : "Check the last render"}
        </button>
      </div>
      {!latest.length && !job && <div className="text-[11px] text-mute">Measures identity, sharpness, edges, flicker, shake and expressions (and sound when the voice changed) on frames of the people you edited.</div>}
      {err && <div className="text-[11px] text-bad">{err}</div>}
      {latest.map((r) => {
        const checks = (r.metrics.checks ?? {}) as Record<string, { ok: boolean; label: string }>;
        return (
          <div key={r.id} className="space-y-1">
            <div className="text-[11px] text-mute">{r.kind === "visual" ? "Picture" : "Sound"}</div>
            <ul className="space-y-0.5">
              {Object.entries(checks).map(([k, c]) => (
                <li key={k} className="flex items-center gap-1.5 text-[12px]">
                  {c.ok ? <Check size={13} className="text-ok" /> : <TriangleAlert size={13} className="text-warn" />}
                  <span className="flex-1">{c.label}</span>
                  <span className="text-mute num">{fmt(k, r.metrics[k] as number)}</span>
                </li>
              ))}
            </ul>
            {r.kind === "visual" && (
              <div className="pt-1 space-y-1">
                <div className="text-[11px] text-mute">Your rating{r.rating_count ? ` (${r.rating_count} so far)` : ""}</div>
                {CRITERIA.map(([c, label]) => (
                  <div key={c} className="flex items-center gap-2 text-[12px]">
                    <span className="w-28 text-mute">{label}</span>
                    {[1, 2, 3, 4, 5].map((n) => (
                      <button key={n} onClick={() => rate(r.id, c, n)} aria-label={`${label}: ${n} of 5`}
                              className={`w-6 h-6 rounded text-[11px] ${Math.round(r.ratings[c] ?? 0) >= n ? "bg-accent text-ink" : "bg-panel-2 text-mute hover:bg-line"}`}>{n}</button>
                    ))}
                    {r.ratings[c] && <span className="text-[11px] text-mute num">{r.ratings[c].toFixed(1)}</span>}
                  </div>
                ))}
              </div>
            )}
          </div>
        );
      })}
    </div>
  );
}
