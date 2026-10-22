"use client";

import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useState } from "react";
import { Badge, btn, btnPrimary, ErrorText, input, Section } from "@/components/ui";
import { API, api, type Job } from "@/lib/api";
import EyeComparison from "./EyeComparison";
import EyeEvidence from "./EyeEvidence";

interface Profile { id: string; label: string; age_group: string | null; approx_age: number | null; age_source: string; status: string; references: number; frames: number; selected_frames: number; actor_age_range: [number, number] | null; features: Record<string, any> }

export default function ProfilesTab({ cid }: { cid: string }) {
  const qc = useQueryClient();
  const profiles = useQuery({ queryKey: ["profiles", cid], queryFn: () => api<Profile[]>(`/characters/${cid}/age-profiles`), refetchInterval: 3000 });
  const [f, setF] = useState({ label: "", age_group: "", approx_age: "" });
  const [err, setErr] = useState<unknown>(null);
  const create = useMutation({
    mutationFn: () => api(`/characters/${cid}/age-profiles`, { method: "POST", body: JSON.stringify({
      label: f.label, age_group: f.age_group || null, approx_age: f.approx_age ? Number(f.approx_age) : null }) }),
    onSuccess: () => qc.invalidateQueries({ queryKey: ["profiles", cid] }),
  });
  async function build(id: string) {
    setErr(null);
    try { await api<Job>(`/age-profiles/${id}/build`, { method: "POST" }); } catch (e) { setErr(e); }
    qc.invalidateQueries({ queryKey: ["profiles", cid] });
  }
  return (
    <div className="grid lg:grid-cols-[1fr_320px] gap-4 items-start">
      <div className="space-y-2">
        <p className="text-[11px] text-mute">Profiles group references by the actor&apos;s age at recording (from recording date + verified birth date).
          Building one creates the appearance model used by Reference De-Aging; profile IDs are selected in the editor&apos;s Reference tab.</p>
        <ErrorText error={err} />
        <EyeComparison cid={cid} />
        {profiles.data?.map((p) => (
          <div key={p.id} className="rounded border border-line bg-panel p-3 text-xs space-y-1">
            <div className="flex items-center gap-2">
              <Badge tone={p.status === "ready" ? "ok" : p.status === "failed" ? "bad" : p.status === "building" ? "warn" : "mute"}>{p.status}</Badge>
              <span className="font-medium">{p.label}</span>
              <span className="text-mute">{p.age_group ?? ""} {p.approx_age ? `· ~${p.approx_age}` : ""} ({p.age_source})</span>
              <div className="ml-auto flex gap-2">
                <button className={btn} onClick={() => build(p.id)} disabled={p.status === "building"}>Build model</button>
                <button className="text-mute hover:text-bad" onClick={async () => { await fetch(`${API}/api/age-profiles/${p.id}`, { method: "DELETE" }); qc.invalidateQueries({ queryKey: ["profiles", cid] }); }}>✕</button>
              </div>
            </div>
            <div className="text-mute">{p.references} references · {p.selected_frames}/{p.frames} frames selected
              {p.actor_age_range ? ` · ages ${p.actor_age_range[0].toFixed(0)}–${p.actor_age_range[1].toFixed(0)}` : ""}</div>
            {p.features?.n_frames !== undefined && (
              <div className="text-mute">model: {p.features.n_frames} frames used · UV coverage {(p.features.coverage * 100).toFixed(0)}%
                {p.features.skipped && Object.entries(p.features.skipped as Record<string, number>).filter(([, v]) => v).map(([k, v]) => ` · ${v} skipped (${k})`).join("")}</div>
            )}
            {p.features?.error && <div className="text-bad">{p.features.error}</div>}
            {p.status === "ready" && p.features?.eyes?.error && <div className="text-bad">Eyes: {p.features.eyes.error}</div>}
            {p.status === "ready" && p.features?.eyes?.built_at && <EyeEvidence profileId={p.id} builtAt={p.features.eyes.built_at} />}
            <div className="font-mono text-[10px] text-mute select-all">profile id: {p.id}</div>
          </div>
        ))}
      </div>
      <Section title="New age profile">
        <div className="space-y-2">
          <input className={input} placeholder="Label (e.g. 1990s)" value={f.label} onChange={(e) => setF({ ...f, label: e.target.value })} />
          <select className={input} value={f.age_group} onChange={(e) => setF({ ...f, age_group: e.target.value })}>
            <option value="">age group…</option>{["20-29", "30-39", "40-49", "50-59", "60-69", "70+"].map((g) => <option key={g}>{g}</option>)}
          </select>
          <input className={input} type="number" placeholder="Approximate age (from records)" value={f.approx_age} onChange={(e) => setF({ ...f, approx_age: e.target.value })} />
          <button className={btnPrimary} disabled={!f.label} onClick={() => create.mutate()}>Create</button>
          <ErrorText error={create.error} />
        </div>
      </Section>
    </div>
  );
}
