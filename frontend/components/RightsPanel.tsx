"use client";

import { useQuery, useQueryClient } from "@tanstack/react-query";
import { useState } from "react";
import { api } from "@/lib/api";

export const ACTIVITIES: [string, string][] = [
  ["view_analyze", "View & analyze"], ["edit_transform", "Edit / transform"], ["reference_storage", "Reference storage"],
  ["dataset_preparation", "Dataset preparation"], ["training", "Model training"], ["model_distribution", "Model distribution"],
  ["commercial_deployment", "Commercial deployment"],
];
const LICENSES = ["owned", "licensed", "consented-recording", "cc0", "cc-by", "cc-by-sa", "cc-by-nc", "cc-by-nd", "public-domain",
                  "research-exception", "other", "unknown"];
const STATUS: Record<string, string> = { permitted: "text-ok", not_permitted: "text-bad", undetermined: "text-mute" };

interface Rights {
  recorded: boolean; activities: Record<string, string>; source?: string; copyright_owner?: string; license_type?: string;
  permitted_uses?: string[]; research_only?: boolean; commercial_use?: boolean; attribution?: string;
  geographic_restrictions?: string[]; expires_on?: string | null; notes?: string;
}

export default function RightsPanel({ assetId, title = "Footage rights" }: { assetId: string; title?: string }) {
  const qc = useQueryClient();
  const q = useQuery({ queryKey: ["rights", assetId], queryFn: () => api<Rights>(`/assets/${assetId}/rights`) });
  const [form, setForm] = useState<Rights | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const r = form ?? q.data;
  if (!r) return <div className="p-3 text-xs text-mute">Loading…</div>;
  const edit = (patch: Partial<Rights>) => setForm({ ...r, ...patch });

  async function save() {
    setErr(null);
    try {
      await api(`/assets/${assetId}/rights`, { method: "PUT", body: JSON.stringify({
        source: r!.source ?? "", copyright_owner: r!.copyright_owner ?? "", license_type: r!.license_type ?? "unknown",
        permitted_uses: r!.permitted_uses ?? [], research_only: !!r!.research_only, commercial_use: !!r!.commercial_use,
        attribution: r!.attribution ?? "", geographic_restrictions: r!.geographic_restrictions ?? [],
        expires_on: r!.expires_on || null, notes: r!.notes ?? "",
      }) });
      setForm(null);
      qc.invalidateQueries({ queryKey: ["rights", assetId] });
    } catch (e) {
      setErr(String((e as Error).message));
    }
  }
  const input = "w-full rounded bg-panel-2 border border-line p-1.5 text-xs";
  return (
    <div className="p-3 space-y-3 text-xs">
      <div className="text-[11px] uppercase tracking-wider text-mute">{title}</div>
      <p className="text-[11px] text-mute">Record what the rights holder permitted, activity by activity. Public visibility is not permission;
        permission for one activity is not permission for all. Unrecorded rights stay <i>undetermined</i>.</p>
      <div className="grid grid-cols-2 gap-x-3 gap-y-1">
        {ACTIVITIES.map(([id, label]) => (
          <label key={id} className="flex items-center gap-1.5">
            <input type="checkbox" checked={(r.permitted_uses ?? []).includes(id)}
                   onChange={(e) => edit({ permitted_uses: e.target.checked ? [...(r.permitted_uses ?? []), id] : (r.permitted_uses ?? []).filter((x) => x !== id) })} />
            <span>{label}</span>
            <span className={`ml-auto text-[10px] ${STATUS[q.data?.activities[id] ?? "undetermined"]}`}>{(q.data?.activities[id] ?? "").replace("_", " ")}</span>
          </label>
        ))}
      </div>
      <select value={r.license_type ?? "unknown"} onChange={(e) => edit({ license_type: e.target.value })} className={input}>
        {LICENSES.map((l) => <option key={l} value={l}>{l}</option>)}
      </select>
      <input placeholder="Source (where it came from)" value={r.source ?? ""} onChange={(e) => edit({ source: e.target.value })} className={input} />
      <input placeholder="Copyright owner (if known)" value={r.copyright_owner ?? ""} onChange={(e) => edit({ copyright_owner: e.target.value })} className={input} />
      <input placeholder="Attribution requirements" value={r.attribution ?? ""} onChange={(e) => edit({ attribution: e.target.value })} className={input} />
      <input placeholder="Allowed regions (ISO codes, comma separated; blank = anywhere)" value={(r.geographic_restrictions ?? []).join(",")}
             onChange={(e) => edit({ geographic_restrictions: e.target.value.split(",").map((x) => x.trim().toUpperCase()).filter(Boolean) })} className={input} />
      <div className="flex gap-3 items-center">
        <label className="flex items-center gap-1"><input type="checkbox" checked={!!r.research_only} onChange={(e) => edit({ research_only: e.target.checked })} /> research only</label>
        <label className="flex items-center gap-1"><input type="checkbox" checked={!!r.commercial_use} onChange={(e) => edit({ commercial_use: e.target.checked })} /> commercial use</label>
        <input type="date" value={r.expires_on ?? ""} onChange={(e) => edit({ expires_on: e.target.value || null })} className="ml-auto rounded bg-panel-2 border border-line p-1" title="Expires on" />
      </div>
      <button onClick={save} disabled={!form} className="w-full rounded bg-accent text-ink font-medium py-1.5 disabled:opacity-40">Record rights</button>
      {err && <div className="text-bad break-words">{err}</div>}
    </div>
  );
}
