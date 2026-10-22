"use client";

import { useQueries, useQuery } from "@tanstack/react-query";
import { api, type Character } from "@/lib/api";

interface ProfileRow { id: string; label: string; status: string; features: { eyes?: { n_references?: number; estimated?: string[]; error?: string } } }

/** Every age profile the user can see, grouped by character. */
function useProfiles() {
  const chars = useQuery({ queryKey: ["characters"], queryFn: () => api<Character[]>("/characters") });
  const lists = useQueries({
    queries: (chars.data ?? []).map((c) => ({ queryKey: ["profiles", c.id], queryFn: () => api<ProfileRow[]>(`/characters/${c.id}/age-profiles`) })),
  });
  return (chars.data ?? []).map((c, i) => ({ character: c, profiles: lists[i]?.data ?? [] }));
}

export function ProfilePicker({ value, onChange, disabled, needEyes }: { value: string; onChange: (v: string) => void; disabled?: boolean; needEyes?: boolean }) {
  const groups = useProfiles();
  const known = groups.some((g) => g.profiles.some((p) => p.id === value));
  return (
    <select disabled={disabled} value={value} onChange={(e) => onChange(e.target.value)}
            className="mt-1 w-full rounded bg-panel-2 border border-line text-[12px] p-1">
      <option value="">None</option>
      {value && !known && <option value={value}>{value} (not found)</option>}
      {groups.filter((g) => g.profiles.length).map((g) => (
        <optgroup key={g.character.id} label={g.character.display_name}>
          {g.profiles.map((p) => {
            const eyes = p.features?.eyes;
            const note = p.status !== "ready" ? ` (${p.status})` : needEyes && !eyes?.n_references ? " (no eye model: rebuild)" : "";
            return <option key={p.id} value={p.id}>{p.label}{note}</option>;
          })}
        </optgroup>
      ))}
    </select>
  );
}

interface EyeReport { status: string; properties: Record<string, { estimated: boolean; confidence: number }>; coverage: { requests: string[] } }

/** What the chosen profile's eye model can support, under the Eye Reconstruction controls. */
export function EyeReferenceSummary({ profileId }: { profileId: string }) {
  const rep = useQuery({ queryKey: ["eyes", profileId, "summary"], enabled: !!profileId,
                         queryFn: () => api<EyeReport>(`/age-profiles/${profileId}/eyes`) });
  if (!profileId || !rep.data) return null;
  if (rep.data.status !== "ready") return <div className="text-[11px] text-warn px-1">This profile has no eye model yet. Rebuild it on the character&apos;s Age profiles tab.</div>;
  const props = Object.entries(rep.data.properties).filter(([k]) => !k.endsWith(".asymmetry"));
  const est = props.filter(([, p]) => p.estimated).map(([k]) => k.split(".")[0]);
  const names = [...new Set(est)].map((k) => k.replaceAll("_", " "));
  return (
    <div className="text-[11px] text-mute px-1 space-y-0.5">
      <div>Reference supports: {names.length ? names.join(", ") : "nothing yet (too few or too similar views)"}. Other parts stay as filmed.</div>
      {rep.data.coverage.requests.slice(0, 2).map((r) => <div key={r} className="text-warn">{r}</div>)}
    </div>
  );
}
