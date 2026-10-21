"use client";

import * as Tabs from "@radix-ui/react-tabs";
import { useQuery } from "@tanstack/react-query";
import { useRouter } from "next/navigation";
import { use, useState } from "react";
import AuditTab from "@/components/character/AuditTab";
import ConsentTab from "@/components/character/ConsentTab";
import FramesTab from "@/components/character/FramesTab";
import ModelsTab from "@/components/character/ModelsTab";
import ProfilesTab from "@/components/character/ProfilesTab";
import ReferencesTab from "@/components/character/ReferencesTab";
import { Badge, btn, ErrorText, input } from "@/components/ui";
import { api, type Character } from "@/lib/api";

interface Plan { will_delete: Record<string, number>; dependent_projects: { id: string; name: string; uses_adapter: boolean }[] }

function DeleteCharacter({ c }: { c: Character }) {
  const router = useRouter();
  const [open, setOpen] = useState(false);
  const [confirm, setConfirm] = useState("");
  const [err, setErr] = useState<unknown>(null);
  const plan = useQuery({ queryKey: ["deletion-plan", c.id], enabled: open, queryFn: () => api<Plan>(`/characters/${c.id}/deletion-plan`) });
  async function go() {
    try {
      await api(`/characters/${c.id}?confirm=${encodeURIComponent(confirm)}`, { method: "DELETE" });
      router.push("/characters");
    } catch (e) { setErr(e); }
  }
  if (!open) return <button className={`${btn} hover:border-bad`} onClick={() => setOpen(true)}>Delete character model & associated data…</button>;
  return (
    <div className="rounded border border-bad/50 bg-bad/5 p-3 text-xs space-y-2 w-full">
      <div className="font-medium text-bad">Delete “{c.display_name}” and everything derived from this person</div>
      {plan.data && (
        <>
          <div className="flex flex-wrap gap-2">{Object.entries(plan.data.will_delete).map(([k, v]) => <Badge key={k} tone={v ? "bad" : "mute"}>{v} {k.replace("_", " ")}</Badge>)}</div>
          {plan.data.dependent_projects.length > 0 && (
            <div className="text-mute">Projects that will be unbound (their edits keep working without this character):{" "}
              {plan.data.dependent_projects.map((p) => p.name).join(", ")}</div>
          )}
          <div className="text-mute">Base models, other characters and the general editor are not affected. This cannot be undone.</div>
        </>
      )}
      <input className={input} placeholder={`Type “${c.display_name}” to confirm`} value={confirm} onChange={(e) => setConfirm(e.target.value)} />
      <div className="flex gap-2">
        <button className={`${btn} border-bad text-bad`} disabled={confirm !== c.display_name} onClick={go}>Delete permanently</button>
        <button className={btn} onClick={() => setOpen(false)}>Cancel</button>
      </div>
      <ErrorText error={err} />
    </div>
  );
}

export default function CharacterPage({ params }: { params: Promise<{ id: string }> }) {
  const { id } = use(params);
  const c = useQuery({ queryKey: ["character", id], queryFn: () => api<Character>(`/characters/${id}`) });
  if (c.isError) return <div className="p-6 text-bad text-sm">{String(c.error)}</div>;
  if (!c.data) return <div className="p-6 text-mute text-sm">Loading…</div>;
  const ch = c.data;
  const tabs: [string, string, React.ReactNode][] = [
    ["consent", "Consent", <ConsentTab key="c" cid={id} />], ["references", "References", <ReferencesTab key="r" cid={id} />],
    ["frames", "Frame review", <FramesTab key="f" cid={id} />], ["profiles", "Age profiles", <ProfilesTab key="p" cid={id} />],
    ["models", "Models & training", <ModelsTab key="m" cid={id} />], ["audit", "Audit log", <AuditTab key="a" cid={id} />],
  ];
  return (
    <main className="max-w-6xl mx-auto p-6 space-y-4">
      <div className="flex flex-wrap items-start gap-4">
        <div>
          <h1 className="text-lg font-semibold">{ch.display_name}</h1>
          <div className="text-xs text-mute mt-0.5">{ch.description} {ch.birth_date ? `· born ${ch.birth_date} (${ch.birth_date_source})` : "· birth date not recorded (ages unknown)"} · retention {ch.retention_days} days</div>
          <div className="flex flex-wrap gap-1 mt-2">{Object.entries(ch.consent).map(([k, v]) => <Badge key={k} tone={v ? "ok" : "mute"}>{k.replace("_", " ")}</Badge>)}</div>
        </div>
        <div className="ml-auto max-w-md"><DeleteCharacter c={ch} /></div>
      </div>
      <Tabs.Root defaultValue="consent">
        <Tabs.List className="flex gap-1 border-b border-line text-sm mb-4">
          {tabs.map(([v, label]) => (
            <Tabs.Trigger key={v} value={v} className="px-3 py-2 text-mute data-[state=active]:text-text data-[state=active]:border-b-2 data-[state=active]:border-accent">{label}</Tabs.Trigger>
          ))}
        </Tabs.List>
        {tabs.map(([v, , node]) => <Tabs.Content key={v} value={v}>{node}</Tabs.Content>)}
      </Tabs.Root>
    </main>
  );
}
