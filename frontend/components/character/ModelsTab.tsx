"use client";

import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useState } from "react";
import { Badge, btnPrimary, ErrorText, input, Section } from "@/components/ui";
import { api } from "@/lib/api";

interface Adapter { id: string; base_model_id: string; training_run_id: string | null; sha256: string; size_bytes: number; deployment_status: string; is_test_fixture: boolean; created_at: string; notice: string | null }
interface Run { id: string; status: string; base_model_id: string; dataset_id: string; metrics: Record<string, any>; error: string | null; is_test_fixture: boolean; notice: string | null; created_at: string; best_epoch: number | null }
interface BaseModel { id: string; family: string; version: string; is_test_fixture: boolean }
interface Dataset { id: string; name: string; status: string }

export default function ModelsTab({ cid }: { cid: string }) {
  const qc = useQueryClient();
  const adapters = useQuery({ queryKey: ["adapters", cid], queryFn: () => api<Adapter[]>(`/adapters?character_id=${cid}`), refetchInterval: 4000 });
  const runs = useQuery({ queryKey: ["runs", cid], queryFn: () => api<Run[]>(`/characters/${cid}/training-runs`), refetchInterval: 3000 });
  const bases = useQuery({ queryKey: ["models"], queryFn: () => api<BaseModel[]>("/models") });
  const datasets = useQuery({ queryKey: ["datasets", cid], queryFn: () => api<Dataset[]>(`/characters/${cid}/datasets`) });
  const [f, setF] = useState({ dataset_id: "", base_model_id: "", training_rights: false, likeness_rights: false, attestation: "", epochs: 20 });
  const train = useMutation({
    mutationFn: () => api(`/characters/${cid}/training-runs`, { method: "POST", body: JSON.stringify({ ...f, train: { epochs: f.epochs } }) }),
    onSuccess: () => qc.invalidateQueries({ queryKey: ["runs", cid] }),
  });
  const del = useMutation({
    mutationFn: (id: string) => api(`/adapters/${id}`, { method: "DELETE" }),
    onSuccess: () => qc.invalidateQueries({ queryKey: ["adapters", cid] }),
  });
  return (
    <div className="grid lg:grid-cols-[1fr_340px] gap-4 items-start">
      <div className="space-y-4">
        <Section title="Adapters (disposable, never merged into a base model)">
          <div className="space-y-2 text-xs">
            {adapters.data?.map((a) => (
              <div key={a.id} className="rounded border border-line p-2">
                <div className="flex items-center gap-2">
                  <Badge tone={a.deployment_status === "available" ? "ok" : "mute"}>{a.deployment_status}</Badge>
                  {a.is_test_fixture && <Badge tone="warn">test fixture</Badge>}
                  <span className="font-mono">{a.id}</span>
                  <button onClick={() => del.mutate(a.id)} className="ml-auto text-mute hover:text-bad">Delete adapter</button>
                </div>
                <div className="text-mute mt-1">base {a.base_model_id} · sha256 {a.sha256.slice(0, 12)}… · {(a.size_bytes / 1024).toFixed(0)} KB</div>
                {a.notice && <div className="text-warn mt-1">{a.notice}</div>}
              </div>
            ))}
            {adapters.data?.length === 0 && <div className="text-mute">No adapters. The editor works fully without them.</div>}
          </div>
        </Section>
        <Section title="Training runs">
          <div className="space-y-2 text-xs">
            {runs.data?.map((r) => (
              <div key={r.id} className="rounded border border-line p-2">
                <div className="flex items-center gap-2">
                  <Badge tone={r.status === "succeeded" ? "ok" : r.status === "failed" ? "bad" : "warn"}>{r.status}</Badge>
                  {r.is_test_fixture && <Badge tone="warn">test fixture</Badge>}
                  <span className="text-mute">{new Date(r.created_at).toLocaleString()}</span>
                </div>
                {r.metrics?.best_val_loss !== undefined && (
                  <div className="text-mute mt-1">val loss {r.metrics.base_val_loss} → {r.metrics.best_val_loss} (epoch {r.best_epoch})
                    {r.metrics.test_loss !== null && r.metrics.test_loss !== undefined ? ` · test ${r.metrics.base_test_loss} → ${r.metrics.test_loss}` : ""}</div>
                )}
                {r.error && <div className="text-bad mt-1">{r.error}</div>}
                {r.notice && <div className="text-warn mt-1">{r.notice}</div>}
              </div>
            ))}
            {runs.data?.length === 0 && <div className="text-mute">No training runs.</div>}
          </div>
        </Section>
      </div>
      <Section title="Train an adapter (Mode B)">
        <div className="space-y-2 text-xs">
          <p className="text-[11px] text-mute">Requires active training consent, a dataset whose manifest and item rights permit training, and explicit rights.
            Runs succeed only if the adapter beats the base model on held-out data.</p>
          <select className={input} value={f.dataset_id} onChange={(e) => setF({ ...f, dataset_id: e.target.value })}>
            <option value="">dataset…</option>{datasets.data?.map((d) => <option key={d.id} value={d.id}>{d.name} ({d.status})</option>)}
          </select>
          <select className={input} value={f.base_model_id} onChange={(e) => setF({ ...f, base_model_id: e.target.value })}>
            <option value="">base model…</option>
            {bases.data?.map((b) => <option key={b.id} value={b.id}>{b.id}{b.is_test_fixture ? " (test fixture)" : ""}</option>)}
          </select>
          <label className="flex items-center gap-1.5"><input type="checkbox" checked={f.training_rights} onChange={(e) => setF({ ...f, training_rights: e.target.checked })} /> rights holder authorized training</label>
          <label className="flex items-center gap-1.5"><input type="checkbox" checked={f.likeness_rights} onChange={(e) => setF({ ...f, likeness_rights: e.target.checked })} /> subject authorized a model of their likeness</label>
          <textarea className={`${input} h-16`} placeholder="Attestation" value={f.attestation} onChange={(e) => setF({ ...f, attestation: e.target.value })} />
          <label className="flex items-center gap-2 text-mute">max epochs <input type="number" min={1} max={200} className={input} value={f.epochs} onChange={(e) => setF({ ...f, epochs: Number(e.target.value) })} /></label>
          <button className={btnPrimary} disabled={!f.dataset_id || !f.base_model_id || !f.training_rights || !f.likeness_rights || f.attestation.length < 10 || train.isPending}
                  onClick={() => train.mutate()}>Start training</button>
          <ErrorText error={train.error} />
        </div>
      </Section>
    </div>
  );
}
