"use client";

import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import Link from "next/link";
import { useState } from "react";
import { Badge, btnPrimary, ErrorText, input, Section } from "@/components/ui";
import { api, type Character } from "@/lib/api";


export default function Characters() {
  const qc = useQueryClient();
  const list = useQuery({ queryKey: ["characters"], queryFn: () => api<Character[]>("/characters") });
  const [f, setF] = useState({ display_name: "", description: "", birth_date: "", birth_date_source: "", retention_days: 365 });
  const create = useMutation({
    mutationFn: () => api<Character>("/characters", { method: "POST", body: JSON.stringify({
      ...f, birth_date: f.birth_date || null, birth_date_source: f.birth_date_source || null }) }),
    onSuccess: () => { qc.invalidateQueries({ queryKey: ["characters"] }); setF({ ...f, display_name: "", description: "" }); },
  });
  return (
    <main className="max-w-6xl mx-auto p-6 space-y-6">
      <div>
        <h1 className="text-lg font-semibold">Characters</h1>
        <p className="text-xs text-mute mt-1">A character holds one consenting person&apos;s references, age profiles and optional trained adapters.
          The editor works with zero characters; identity features need a recorded authorization.</p>
      </div>
      <div className="grid md:grid-cols-[1fr_340px] gap-6 items-start">
        <div className="grid sm:grid-cols-2 gap-3">
          {list.data?.map((c) => (
            <Link key={c.id} href={`/characters/${c.id}`} className="rounded-lg border border-line bg-panel p-4 hover:border-accent/60">
              <div className="font-medium">{c.display_name}</div>
              <div className="text-[11px] text-mute mt-0.5">{c.counts.references ?? 0} references · {c.counts.age_profiles ?? 0} age profiles</div>
              <div className="flex flex-wrap gap-1 mt-2">
                {Object.entries(c.consent).map(([k, v]) => <Badge key={k} tone={v ? "ok" : "mute"}>{k.replace("_", " ")}</Badge>)}
              </div>
            </Link>
          ))}
          {list.data?.length === 0 && (
            <div className="text-sm text-mute space-y-1 sm:col-span-2">
              <div>No characters yet. To use someone&apos;s reference photos (for eye or age reconstruction):</div>
              <ol className="list-decimal ml-5 text-[12px] space-y-0.5">
                <li>Create a character for that person here.</li>
                <li>Record their consent (Consent tab).</li>
                <li>Upload photos or videos with their licence (References tab).</li>
                <li>Build the age profile (Age profiles tab); this also builds the eye model.</li>
              </ol>
            </div>
          )}
        </div>
        <Section title="New character">
          <div className="space-y-2">
            <input className={input} placeholder="Display name" value={f.display_name} onChange={(e) => setF({ ...f, display_name: e.target.value })} />
            <input className={input} placeholder="Description (optional)" value={f.description} onChange={(e) => setF({ ...f, description: e.target.value })} />
            <div className="text-[11px] text-mute">Birth date is only used with recording dates to compute ages; appearance is never used to infer age.</div>
            <input type="date" className={input} value={f.birth_date} onChange={(e) => setF({ ...f, birth_date: e.target.value })} />
            {f.birth_date && <input className={input} placeholder="Source of the birth date (required)" value={f.birth_date_source}
                                    onChange={(e) => setF({ ...f, birth_date_source: e.target.value })} />}
            <label className="text-[11px] text-mute flex items-center gap-2">Retention (days)
              <input type="number" min={1} className={input} value={f.retention_days} onChange={(e) => setF({ ...f, retention_days: Number(e.target.value) })} />
            </label>
            <button className={btnPrimary} disabled={!f.display_name || (!!f.birth_date && !f.birth_date_source.trim()) || create.isPending}
                    onClick={() => create.mutate()}>Create</button>
            {!f.display_name && <div className="text-[11px] text-mute">Give the character a name to create it.</div>}
            {!!f.birth_date && !f.birth_date_source.trim() && (
              <div className="text-[11px] text-warn">Say where the birth date comes from (e.g. &quot;passport&quot;, &quot;official biography&quot;), or clear the date.</div>
            )}
            <ErrorText error={create.error} />
          </div>
        </Section>
      </div>
    </main>
  );
}
