"use client";

import { useQuery, useQueryClient } from "@tanstack/react-query";
import { useEffect, useState } from "react";
import { Badge, btn, btnPrimary, ErrorText, input } from "@/components/ui";
import { abs, api, type Job } from "@/lib/api";
import { useEditor } from "@/lib/store";

interface Status { configured: boolean; model: string; fast_model: string; setup: string; billing_note: string }
interface Kf { frame: number; accepted: boolean; reason: string; identity_similarity: number | null; original_url?: string; generated_url?: string }
interface Gen { id: string; status: string; model: string; params: Record<string, unknown>; keyframes: Kf[]; error: string | null; created_at: string }

export default function GenerativePanel({ projectId }: { projectId: string }) {
  const qc = useQueryClient();
  const setParam = useEditor((s) => s.setParam);
  const status = useQuery({ queryKey: ["gen-status"], queryFn: () => api<Status>("/system/generative") });
  const gens = useQuery({ queryKey: ["gens", projectId], queryFn: () => api<Gen[]>(`/projects/${projectId}/generative-references`) });
  const [f, setF] = useState({ years_younger: 20, target_age: "", quality: "best", max_keyframes: 6, extra_prompt: "", ack: false });
  const [job, setJob] = useState<string | null>(null);
  const [err, setErr] = useState<unknown>(null);
  const j = useQuery({
    queryKey: ["job", job], enabled: !!job, queryFn: () => api<Job>(`/jobs/${job}`),
    refetchInterval: (q) => (q.state.data && ["succeeded", "failed"].includes(q.state.data.status) ? false : 1000),
  });
  useEffect(() => {
    if (job && j.data && ["succeeded", "failed"].includes(j.data.status)) {
      if (j.data.status === "failed") setErr(new Error(j.data.error ?? "generation failed"));
      setJob(null);
      qc.invalidateQueries({ queryKey: ["gens", projectId] });
    }
  }, [job, j.data, qc, projectId]);

  async function generate() {
    setErr(null);
    try {
      const r = await api<{ job: Job }>(`/projects/${projectId}/generative-references`, { method: "POST", body: JSON.stringify({
        acknowledge_external_processing: f.ack, years_younger: f.years_younger, target_age: f.target_age ? Number(f.target_age) : null,
        quality: f.quality, max_keyframes: f.max_keyframes, extra_prompt: f.extra_prompt }) });
      setJob(r.job.id);
    } catch (e) { setErr(e); }
  }
  function apply(id: string) {
    setParam("reference", "age_profile", id);
    setParam("reference", "reference_strength", 90);
    setParam("reference", "wrinkle_reduction", 95);
    setParam("reference", "texture_preservation", 40);
    setParam("reference", "geometry_preservation", 70);
  }
  if (!status.data) return null;
  const st = status.data;
  return (
    <div className="p-3 border-b border-line space-y-2 text-xs">
      <div className="flex items-center gap-2">
        <span className="text-[11px] uppercase tracking-wider text-mute">Generative reference · Google Nano Banana</span>
        <Badge tone={st.configured ? "ok" : "bad"}>{st.configured ? "key set" : "no key"}</Badge>
      </div>
      {!st.configured && <div className="text-mute">{st.setup}</div>}
      <p className="text-[11px] text-mute">AI de-ages the best frame of each shot; AEVEX then carries that look onto every frame from your real
        footage (expressions, lip sync and lighting stay real, no flicker). {st.billing_note}</p>
      <label className="flex items-center gap-2">Years younger
        <input type="range" min={5} max={50} value={f.years_younger} onChange={(e) => setF({ ...f, years_younger: Number(e.target.value) })} className="flex-1 accent-[var(--color-accent)]" />
        <span className="font-mono w-6 text-right">{f.years_younger}</span>
      </label>
      <div className="flex gap-2">
        <input className={input} placeholder="or target age" value={f.target_age} onChange={(e) => setF({ ...f, target_age: e.target.value })} />
        <select className={input} value={f.quality} onChange={(e) => setF({ ...f, quality: e.target.value })}>
          <option value="best">Best ({st.model})</option><option value="fast">Fast ({st.fast_model})</option>
        </select>
        <input className={`${input} w-20`} type="number" min={1} max={16} value={f.max_keyframes} title="max keyframes"
               onChange={(e) => setF({ ...f, max_keyframes: Number(e.target.value) })} />
      </div>
      <input className={input} placeholder="Extra direction (optional), e.g. 'as in the late 1980s'" value={f.extra_prompt}
             onChange={(e) => setF({ ...f, extra_prompt: e.target.value })} />
      <label className="flex items-start gap-1.5 text-[11px]">
        <input type="checkbox" checked={f.ack} onChange={(e) => setF({ ...f, ack: e.target.checked })} className="mt-0.5" />
        <span>Send up to {f.max_keyframes} face crops from this clip to Google&apos;s Gemini API. Google&apos;s terms apply; generated images carry a SynthID watermark.</span>
      </label>
      <button className={btnPrimary} disabled={!st.configured || !f.ack || !!job} onClick={generate}>
        {job ? `Generating… ${Math.round((j.data?.progress ?? 0) * 100)}%` : "Generate de-aged reference"}
      </button>
      <ErrorText error={err} />
      {gens.data?.map((g) => (
        <div key={g.id} className="rounded border border-line p-2 space-y-1.5">
          <div className="flex items-center gap-2">
            <Badge tone={g.status === "ready" ? "ok" : g.status === "failed" ? "bad" : "warn"}>{g.status}</Badge>
            <span className="text-mute">{g.model} · {String(g.params.years_younger ?? "")}y younger</span>
            {g.status === "ready" && <button className={`${btn} ml-auto`} onClick={() => apply(g.id)}>Apply to clip</button>}
          </div>
          {g.error && <div className="text-bad">{g.error}</div>}
          <div className="grid grid-cols-2 gap-1">
            {g.keyframes.map((k, i) => (
              <div key={i} className={`rounded overflow-hidden border ${k.accepted ? "border-ok/50" : "border-bad/50"}`}>
                <div className="grid grid-cols-2">
                  {k.original_url && <img src={abs(k.original_url)} alt="original" className="w-full aspect-square object-cover" />}
                  {k.generated_url && <img src={abs(k.generated_url)} alt="generated" className="w-full aspect-square object-cover" />}
                </div>
                <div className="px-1 py-0.5 text-[10px] text-mute">f{k.frame} · {k.accepted ? `id ${k.identity_similarity?.toFixed(2) ?? "–"}` : k.reason}</div>
              </div>
            ))}
          </div>
        </div>
      ))}
    </div>
  );
}
