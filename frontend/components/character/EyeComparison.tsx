"use client";

import { useQuery } from "@tanstack/react-query";
import { api } from "@/lib/api";

interface Row { profile: string; label: string; value: number | null; std: number | null; estimated: boolean }
interface Entry { kind: "stable" | "age_related" | "other"; profiles: Row[]; change: number | null; z: number | null; note: string | null }
interface Comparison { profiles: { id: string; label: string; approx_age: number | null }[]; properties: Record<string, Entry> }

const LABEL: Record<string, string> = {
  eye_spacing: "Eye spacing", eye_width: "Eye width", inclination: "Inclination", iris_size: "Iris size", eyelid_opening: "Eyelid opening",
  upper_lid_fullness: "Upper-lid fullness", lower_lid_fullness: "Lower-lid fullness", tear_trough: "Tear trough",
  brow_height: "Brow height", eye_depth: "Depth under the brow", eye_prominence: "Prominence",
};
const name = (k: string) => {
  const [base, side] = k.split(".");
  return `${LABEL[base] ?? base}${side ? (side === "R" ? " (right)" : " (left)") : ""}`;
};

/** Eye properties across a character's age profiles: what changed with age, and stable anatomy kept apart. */
export default function EyeComparison({ cid }: { cid: string }) {
  const q = useQuery({ queryKey: ["eye-comparison", cid], queryFn: () => api<Comparison>(`/characters/${cid}/eyes/comparison`) });
  const c = q.data;
  if (!c || c.profiles.length < 2) return null;
  const rows = Object.entries(c.properties).filter(([, e]) => e.kind !== "other");
  const section = (kind: Entry["kind"], title: string, help: string) => (
    <>
      <tr><td colSpan={c.profiles.length + 2} className="pt-2 font-medium">{title} <span className="font-normal text-mute">{help}</span></td></tr>
      {rows.filter(([, e]) => e.kind === kind).map(([k, e]) => (
        <tr key={k}>
          <td className="pr-2 py-0.5">{name(k)}</td>
          {c.profiles.map((p) => {
            const r = e.profiles.find((x) => x.profile === p.id);
            return <td key={p.id} className="num">{r?.estimated && r.value !== null ? `${r.value.toFixed(1)} ±${r.std?.toFixed(1)}` : <span className="text-mute">—</span>}</td>;
          })}
          <td className={e.z !== null && Math.abs(e.z) >= 2 ? (kind === "stable" ? "text-warn" : "text-accent") : "text-mute"}>{e.note}</td>
        </tr>
      ))}
    </>
  );
  return (
    <div className="rounded border border-line bg-panel p-3 text-xs">
      <div className="font-medium">Eyes across age profiles</div>
      <p className="text-mute">A change counts only beyond twice the combined uncertainty. Eye Reconstruction follows age-related changes only.</p>
      <table className="w-full">
        <thead><tr className="text-mute text-left"><th className="font-normal" />{c.profiles.map((p) => <th key={p.id} className="font-normal">{p.label}{p.approx_age ? ` (~${p.approx_age})` : ""}</th>)}<th className="font-normal" /></tr></thead>
        <tbody>
          {section("age_related", "Age-related soft tissue", "references guide these")}
          {section("stable", "Stable anatomy", "never changed by de-aging; a difference means a lens, coverage or identity problem")}
        </tbody>
      </table>
    </div>
  );
}
