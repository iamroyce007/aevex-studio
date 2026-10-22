"use client";

import { useQuery, useQueryClient } from "@tanstack/react-query";
import { useState } from "react";
import { ErrorText } from "@/components/ui";
import { abs, api } from "@/lib/api";

interface Prop {
  value: number | null; std: number | null; generic: number | null; unit: string; kind: string; confidence: number;
  estimated: boolean; evidence: { id: string; share: number }[]; dominated_by?: string; excluded?: string[];
}
interface RefEntry {
  id: string; thumb_url: string | null; view: string; expression: string; yaw: number; pitch: number;
  fit_weight: number; weight: number; tasks: Record<string, number>; quality: Record<string, number | string | null>;
}
interface EyeReport {
  status: "ready" | "missing"; properties: Record<string, Prop>; references: Record<string, RefEntry>;
  coverage: { views: Record<string, number>; expressions: Record<string, number>; requests: string[]; sufficient: boolean };
  notes: string[]; exclusions: Record<string, string[]>;
}

const ROWS: [string, string, boolean][] = [  // property, label, per eye
  ["eye_spacing", "Eye spacing", false], ["eye_width", "Eye width", true], ["inclination", "Inclination", true],
  ["brow_height", "Brow height", true], ["eyelid_opening", "Eyelid opening", true], ["upper_lid_fullness", "Upper-lid fullness", true],
  ["eye_prominence", "Prominence", true], ["eye_depth", "Depth under the brow", true], ["lower_lid_fullness", "Lower-lid fullness", true],
  ["tear_trough", "Tear trough", true], ["iris_size", "Iris size", false],
];
const VIEWS: Record<string, string> = { front: "Front", three_quarter_left: "¾ left", three_quarter_right: "¾ right",
  profile_left: "Profile left", profile_right: "Profile right", looking_up: "Looking up", looking_down: "Looking down" };

function Value({ p }: { p?: Prop }) {
  if (!p || p.value === null) return <span className="text-mute">—</span>;
  if (!p.estimated) return <span className="text-mute" title={`Generic shape kept: references do not constrain this (confidence ${(p.confidence * 100).toFixed(0)}%)`}>not estimated</span>;
  return (
    <span title={`Generic mesh: ${p.generic ?? "—"}${p.unit} · confidence ${(p.confidence * 100).toFixed(0)}%`}>
      <span className="num">{p.value.toFixed(1)}</span><span className="text-mute num"> ±{p.std?.toFixed(1)}{p.unit}</span>
    </span>
  );
}

/** A profile's multi-reference eye reconstruction: which properties the references support, how sure each one is,
 *  and which photographs it rests on (any of which can be left out of that property). */
export default function EyeEvidence({ profileId, builtAt }: { profileId: string; builtAt: string }) {
  const qc = useQueryClient();
  const rep = useQuery({ queryKey: ["eyes", profileId, builtAt], queryFn: () => api<EyeReport>(`/age-profiles/${profileId}/eyes`) });
  const [open, setOpen] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState<unknown>(null);
  const r = rep.data;
  if (!r) return null;
  if (r.status !== "ready") return <div className="text-mute">Eyes: not built yet. Build the model to estimate them.</div>;

  const toggle = async (prop: string, id: string) => {
    const cur = new Set(r.exclusions[prop] ?? []);
    if (cur.has(id)) cur.delete(id); else cur.add(id);
    setBusy(true); setErr(null);
    try {
      const next = await api<EyeReport>(`/age-profiles/${profileId}/eyes/exclusions`, {
        method: "PUT", body: JSON.stringify({ exclusions: { ...r.exclusions, [prop]: [...cur] } }) });
      qc.setQueryData(["eyes", profileId, builtAt], next);
    } catch (e) { setErr(e); }
    setBusy(false);
  };
  const conf = (p?: Prop) => (p ? p.confidence : 0);
  const evidenceFor = (prop: string) => {
    const shares = new Map<string, number>();
    for (const k of [prop, `${prop}.R`, `${prop}.L`]) for (const e of r.properties[k]?.evidence ?? []) shares.set(e.id, Math.max(shares.get(e.id) ?? 0, e.share));
    const excluded = r.exclusions[prop] ?? [];
    for (const id of excluded) if (!shares.has(id)) shares.set(id, 0);
    return [...shares.entries()].sort((a, b) => b[1] - a[1]).slice(0, 12);
  };

  return (
    <div className="pt-2 mt-1 border-t border-line space-y-2">
      <div className="flex items-center gap-2">
        <span className="font-medium">Eyes</span>
        <span className="text-mute">from {Object.keys(r.references).length} reference frames · values are relative to this person&apos;s eye width, not clinical measurements</span>
      </div>
      <div className="flex flex-wrap gap-1">
        {Object.entries(r.coverage.views).map(([k, n]) => (
          <span key={k} className={`px-1.5 py-0.5 rounded text-[10px] ${n ? "bg-panel-2" : "bg-panel-2 text-mute line-through"}`}>{VIEWS[k] ?? k} {n || ""}</span>
        ))}
        {Object.entries(r.coverage.expressions).filter(([, n]) => n).map(([k, n]) => (
          <span key={k} className="px-1.5 py-0.5 rounded text-[10px] bg-panel-2 text-mute">{k} {n}</span>
        ))}
      </div>
      {r.coverage.requests.length > 0 && (
        <ul className="text-warn space-y-0.5">{r.coverage.requests.map((q) => <li key={q}>• {q}</li>)}</ul>
      )}
      <table className="w-full">
        <thead><tr className="text-mute text-left"><th className="font-normal py-0.5"></th><th className="font-normal">Right eye</th><th className="font-normal">Left eye</th><th className="font-normal">Confidence</th></tr></thead>
        <tbody>
          {ROWS.map(([key, label, sided]) => {
            const R = r.properties[sided ? `${key}.R` : key], L = sided ? r.properties[`${key}.L`] : undefined;
            const c = sided ? Math.min(conf(R), conf(L)) : conf(R);
            const asym = r.properties[`${key}.asymmetry`];
            return (
              <tr key={key} className={`cursor-pointer hover:bg-panel-2 ${open === key ? "bg-panel-2" : ""}`} onClick={() => setOpen(open === key ? null : key)}>
                <td className="py-0.5 pr-2">{label}{(r.exclusions[key]?.length ?? 0) > 0 && <span className="text-mute"> ({r.exclusions[key].length} left out)</span>}</td>
                {sided ? <><td><Value p={R} /></td><td><Value p={L} /></td></> : <td colSpan={2}><Value p={R} /></td>}
                <td>
                  <div className="flex items-center gap-1.5" title={asym?.estimated ? `Left − right: ${asym.value}${asym.unit} (kept as filmed)` : undefined}>
                    <div className="w-14 h-1.5 rounded bg-line overflow-hidden"><div className="h-full bg-accent" style={{ width: `${c * 100}%` }} /></div>
                    <span className="text-mute num">{(c * 100).toFixed(0)}%</span>
                    {(R?.dominated_by || L?.dominated_by) && <span className="text-warn" title="Rests mostly on one reference">!</span>}
                  </div>
                </td>
              </tr>
            );
          })}
        </tbody>
      </table>
      {open && (
        <div className="space-y-1">
          <div className="text-mute">References behind “{ROWS.find((x) => x[0] === open)?.[1]}”. Click one to leave it out of this estimate only.</div>
          <div className="flex flex-wrap gap-2">
            {evidenceFor(open).map(([id, share]) => {
              const e = r.references[id], out = (r.exclusions[open] ?? []).includes(id);
              return (
                <button key={id} disabled={busy} onClick={() => toggle(open, id)}
                        className={`w-20 text-left rounded border ${out ? "border-bad opacity-50" : "border-line hover:border-accent"}`}
                        title={`${VIEWS[e?.view] ?? e?.view} · ${e?.expression} · yaw ${e?.yaw}° · trusted ${((e?.fit_weight ?? 0) * 100).toFixed(0)}%`}>
                  {e?.thumb_url && <img src={abs(e.thumb_url)} alt="" className="w-full aspect-square object-cover rounded-t" />}
                  <div className="px-1 py-0.5 text-[10px]">{out ? "left out" : `${(share * 100).toFixed(0)}%`} · {VIEWS[e?.view] ?? e?.view}</div>
                </button>
              );
            })}
          </div>
        </div>
      )}
      {r.notes.length > 0 && <ul className="text-mute space-y-0.5">{r.notes.slice(0, 4).map((n) => <li key={n}>{n}</li>)}</ul>}
      <ErrorText error={err} />
    </div>
  );
}
