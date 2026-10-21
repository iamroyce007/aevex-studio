"use client";

import { useMutation, useQuery } from "@tanstack/react-query";
import { useState } from "react";
import { Badge, btn, Section } from "@/components/ui";
import { api } from "@/lib/api";

interface BaseModel { id: string; family: string; version: string; sha256: string; license: string; is_test_fixture: boolean; registered_at: string; notice: string | null }
interface Verify { model_id: string; file_sha256_ok: boolean; memory_unchanged: boolean | null; error?: string }
interface Features { features: Record<string, { status: string; reason: string }> }

export default function Models() {
  const models = useQuery({ queryKey: ["models"], queryFn: () => api<BaseModel[]>("/models") });
  const loaded = useQuery({ queryKey: ["loaded"], queryFn: () => api<{ adapters: { adapter_id: string; character_id: string; base_model_id: string; is_test_fixture: boolean }[] }>("/models/loaded"), refetchInterval: 4000 });
  const feats = useQuery({ queryKey: ["controls"], queryFn: () => api<Features>("/system/controls") });
  const [results, setResults] = useState<Record<string, Verify>>({});
  const verify = useMutation({
    mutationFn: (id: string) => api<Verify>(`/models/${id}/verify`, { method: "POST" }),
    onSuccess: (v) => setResults((r) => ({ ...r, [v.model_id]: v })),
  });
  const modelFeatures = ["reference.adapter", "training.face", "reference.deaging", "geometry.face_shape", "voice.dsp", "voice.neural_conversion",
                         "generative.refinement", "hair.hairstyle_replacement"];
  return (
    <main className="max-w-6xl mx-auto p-6 space-y-6">
      <div>
        <h1 className="text-lg font-semibold">Model management</h1>
        <p className="text-xs text-mute mt-1">Base models are immutable and SHA-256 verified. Character adapters are separate, loaded per request,
          never merged into base weights, and deleted with their character.</p>
      </div>
      <Section title="Base models">
        <div className="space-y-2 text-xs">
          {models.data?.map((m) => {
            const v = results[m.id];
            return (
              <div key={m.id} className="rounded border border-line p-2">
                <div className="flex items-center gap-2">
                  <span className="font-medium">{m.id}</span>
                  {m.is_test_fixture && <Badge tone="warn">test fixture</Badge>}
                  <span className="text-mute">{m.license}</span>
                  <button className={`${btn} ml-auto`} onClick={() => verify.mutate(m.id)}>Verify integrity</button>
                </div>
                <div className="font-mono text-[10px] text-mute mt-1 break-all">sha256 {m.sha256}</div>
                {v && <div className="mt-1 flex gap-2"><Badge tone={v.file_sha256_ok ? "ok" : "bad"}>file {v.file_sha256_ok ? "matches" : "MODIFIED"}</Badge>
                  {v.memory_unchanged !== null && <Badge tone={v.memory_unchanged ? "ok" : "bad"}>memory {v.memory_unchanged ? "unchanged" : "CHANGED"}</Badge>}
                  {v.error && <span className="text-bad">{v.error}</span>}</div>}
                {m.notice && <div className="text-warn mt-1">{m.notice}</div>}
              </div>
            );
          })}
          {models.data?.length === 0 && <div className="text-mute">No base models registered. Adapter training and Mode B are unavailable until one is.</div>}
        </div>
      </Section>
      <Section title="Adapters loaded in this API process">
        <div className="text-xs space-y-1">
          {loaded.data?.adapters.map((a) => <div key={a.adapter_id} className="font-mono">{a.adapter_id} · character {a.character_id} · base {a.base_model_id}{a.is_test_fixture ? " · fixture" : ""}</div>)}
          {loaded.data?.adapters.length === 0 && <div className="text-mute">None.</div>}
        </div>
      </Section>
      <Section title="Model-dependent features in this deployment">
        <div className="grid sm:grid-cols-2 gap-2 text-xs">
          {modelFeatures.map((f) => {
            const st = feats.data?.features[f];
            return st ? (
              <div key={f} className="rounded border border-line p-2">
                <div className="flex items-center gap-2"><span className="font-mono">{f}</span>
                  <Badge tone={st.status === "available" ? "ok" : st.status === "experimental" ? "warn" : "bad"}>{st.status}</Badge></div>
                <div className="text-mute mt-1">{st.reason}</div>
              </div>
            ) : null;
          })}
        </div>
      </Section>
    </main>
  );
}
