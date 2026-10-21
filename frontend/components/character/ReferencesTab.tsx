"use client";

import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useState } from "react";
import { ACTIVITIES } from "@/components/RightsPanel";
import { Badge, btnPrimary, ErrorText, input, Section } from "@/components/ui";
import { API, api } from "@/lib/api";

interface Ref { id: string; kind: string; filename: string | null; recording_date: string | null; actor_age_at_recording: number | null; styling: string; license: string; status: string; age_profile_id: string | null; analysis: Record<string, any>; source_title: string }

export default function ReferencesTab({ cid }: { cid: string }) {
  const qc = useQueryClient();
  const refs = useQuery({ queryKey: ["references", cid], queryFn: () => api<Ref[]>(`/characters/${cid}/references`), refetchInterval: 3000 });
  const [file, setFile] = useState<File | null>(null);
  const [m, setM] = useState({ recording_date: "", license: "", styling: "natural", source_title: "", copyright_owner: "", license_type: "licensed",
                               uses: ["view_analyze", "reference_storage"] as string[], research_only: false });
  const upload = useMutation({
    mutationFn: async () => {
      const fd = new FormData();
      fd.append("file", file!);
      fd.append("meta", JSON.stringify({
        recording_date: m.recording_date || null, license: m.license, styling: m.styling, source_title: m.source_title,
        rights: { source: m.source_title, copyright_owner: m.copyright_owner, license_type: m.license_type, permitted_uses: m.uses, research_only: m.research_only },
      }));
      const r = await fetch(`${API}/api/characters/${cid}/references`, { method: "POST", body: fd });
      if (!r.ok) throw new Error(await r.text());
    },
    onSuccess: () => { setFile(null); qc.invalidateQueries({ queryKey: ["references", cid] }); },
  });
  return (
    <div className="grid lg:grid-cols-[1fr_360px] gap-4 items-start">
      <div className="space-y-2">
        {refs.data?.map((r) => (
          <div key={r.id} className="rounded border border-line bg-panel p-3 text-xs flex items-center gap-3">
            <Badge tone={r.status === "ready" ? "ok" : r.status === "failed" ? "bad" : "warn"}>{r.status}</Badge>
            <div className="min-w-0">
              <div className="truncate">{r.filename} <span className="text-mute">· {r.kind}</span></div>
              <div className="text-mute">{r.recording_date ?? "date unknown"} · age at recording {r.actor_age_at_recording ?? "unknown"} · {r.styling} · {r.license}</div>
              {r.analysis?.faces_kept !== undefined && <div className="text-mute">{r.analysis.faces_kept} usable face frames{r.analysis.warnings?.length ? ` · ${r.analysis.warnings.join("; ")}` : ""}</div>}
              {r.analysis?.voice && <div className="text-mute">voice: {Math.round(r.analysis.voice.f0_median_hz)} Hz median · {r.analysis.voice.speech_seconds}s speech</div>}
            </div>
            <button className="ml-auto text-mute hover:text-bad" title="Delete reference"
                    onClick={async () => { await fetch(`${API}/api/references/${r.id}`, { method: "DELETE" }); qc.invalidateQueries({ queryKey: ["references", cid] }); }}>✕</button>
          </div>
        ))}
        {refs.data?.length === 0 && <div className="text-sm text-mute">No references yet. Upload authorized photos, video or voice recordings of this person.</div>}
      </div>
      <Section title="Upload a reference">
        <div className="space-y-2 text-xs">
          <input type="file" accept="image/*,video/*,audio/*" onChange={(e) => setFile(e.target.files?.[0] ?? null)} />
          <input className={input} placeholder="Recording date (YYYY, YYYY-MM or YYYY-MM-DD)" value={m.recording_date} onChange={(e) => setM({ ...m, recording_date: e.target.value })} />
          <input className={input} placeholder="Licence / permission (required)" value={m.license} onChange={(e) => setM({ ...m, license: e.target.value })} />
          <input className={input} placeholder="Source title / origin" value={m.source_title} onChange={(e) => setM({ ...m, source_title: e.target.value })} />
          <input className={input} placeholder="Copyright owner (if known)" value={m.copyright_owner} onChange={(e) => setM({ ...m, copyright_owner: e.target.value })} />
          <select className={input} value={m.styling} onChange={(e) => setM({ ...m, styling: e.target.value })}>
            {["natural", "makeup", "prosthetic", "digital", "unknown"].map((s) => <option key={s}>{s}</option>)}
          </select>
          <div className="text-[11px] text-mute">Permitted activities for this file</div>
          <div className="grid grid-cols-2 gap-1">
            {ACTIVITIES.map(([id, label]) => (
              <label key={id} className="flex items-center gap-1.5"><input type="checkbox" checked={m.uses.includes(id)}
                onChange={(e) => setM({ ...m, uses: e.target.checked ? [...m.uses, id] : m.uses.filter((x) => x !== id) })} />{label}</label>
            ))}
          </div>
          <label className="flex items-center gap-1.5"><input type="checkbox" checked={m.research_only} onChange={(e) => setM({ ...m, research_only: e.target.checked })} /> research only</label>
          <button className={btnPrimary} disabled={!file || !m.license || upload.isPending} onClick={() => upload.mutate()}>{upload.isPending ? "Uploading…" : "Upload & analyse"}</button>
          <ErrorText error={upload.error} />
        </div>
      </Section>
    </div>
  );
}
