"use client";

import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useState } from "react";
import { Badge, btn, btnPrimary, ErrorText, input, Section } from "@/components/ui";
import { API, api } from "@/lib/api";

const SCOPES = [["face_reference", "Face references"], ["face_training", "Face model training"], ["voice_reference", "Voice references"],
                ["voice_training", "Voice model training"]] as const;
interface Consent { id: string; scopes: string[]; subject_name: string; rights_holder: string; attestation: string; status: string; valid_until: string | null; revoked_at: string | null; document_url: string | null }

export default function ConsentTab({ cid }: { cid: string }) {
  const qc = useQueryClient();
  const list = useQuery({ queryKey: ["consents", cid], queryFn: () => api<Consent[]>(`/characters/${cid}/consents`) });
  const [f, setF] = useState({ scopes: ["face_reference"] as string[], subject_name: "", rights_holder: "", attestation: "", valid_until: "", notes: "" });
  const [doc, setDoc] = useState<File | null>(null);
  const record = useMutation({
    mutationFn: async () => {
      const fd = new FormData();
      fd.append("payload", JSON.stringify({ ...f, valid_until: f.valid_until ? new Date(f.valid_until).toISOString() : null }));
      if (doc) fd.append("document", doc);
      const r = await fetch(`${API}/api/characters/${cid}/consents`, { method: "POST", body: fd });
      if (!r.ok) throw new Error(await r.text());
    },
    onSuccess: () => { qc.invalidateQueries({ queryKey: ["consents", cid] }); qc.invalidateQueries({ queryKey: ["character", cid] }); },
  });
  const revoke = useMutation({
    mutationFn: (id: string) => api(`/consents/${id}/revoke`, { method: "POST" }),
    onSuccess: () => { qc.invalidateQueries({ queryKey: ["consents", cid] }); qc.invalidateQueries({ queryKey: ["character", cid] }); },
  });
  return (
    <div className="grid lg:grid-cols-[1fr_360px] gap-4 items-start">
      <div className="space-y-2">
        {list.data?.map((c) => (
          <div key={c.id} className="rounded border border-line bg-panel p-3 text-xs space-y-1">
            <div className="flex items-center gap-2">
              <Badge tone={c.status === "active" ? "ok" : "bad"}>{c.status}</Badge>
              <span className="font-medium">{c.subject_name}</span><span className="text-mute">· rights holder: {c.rights_holder}</span>
              {c.status === "active" && <button className={`${btn} ml-auto`} onClick={() => revoke.mutate(c.id)}>Revoke</button>}
            </div>
            <div className="flex flex-wrap gap-1">{c.scopes.map((s) => <Badge key={s} tone="accent">{s.replace("_", " ")}</Badge>)}</div>
            <div className="text-mute">{c.attestation}</div>
            {c.document_url && <a className="text-accent" href={`${API}${c.document_url}`} target="_blank" rel="noreferrer">authorization document</a>}
          </div>
        ))}
        {list.data?.length === 0 && <div className="text-sm text-mute">No authorization recorded. Uploads, profile builds and training are blocked until one is.</div>}
      </div>
      <Section title="Record an authorization">
        <div className="space-y-2 text-xs">
          {SCOPES.map(([id, label]) => (
            <label key={id} className="flex items-center gap-2">
              <input type="checkbox" checked={f.scopes.includes(id)}
                     onChange={(e) => setF({ ...f, scopes: e.target.checked ? [...f.scopes, id] : f.scopes.filter((x) => x !== id) })} />{label}
            </label>
          ))}
          <input className={input} placeholder="Subject name (the person)" value={f.subject_name} onChange={(e) => setF({ ...f, subject_name: e.target.value })} />
          <input className={input} placeholder="Rights holder" value={f.rights_holder} onChange={(e) => setF({ ...f, rights_holder: e.target.value })} />
          <textarea className={`${input} h-20`} placeholder="Attestation: who authorized what, and how (min. 20 characters)"
                    value={f.attestation} onChange={(e) => setF({ ...f, attestation: e.target.value })} />
          <label className="flex items-center gap-2 text-mute">Valid until <input type="date" className={input} value={f.valid_until} onChange={(e) => setF({ ...f, valid_until: e.target.value })} /></label>
          <label className="text-mute block">Signed document (optional)<input type="file" className="block mt-1" onChange={(e) => setDoc(e.target.files?.[0] ?? null)} /></label>
          <button className={btnPrimary} disabled={record.isPending || !f.subject_name || !f.rights_holder || f.attestation.length < 20 || !f.scopes.length}
                  onClick={() => record.mutate()}>Record authorization</button>
          <ErrorText error={record.error} />
        </div>
      </Section>
    </div>
  );
}
