"use client";

import { ChevronDown, ChevronRight, MoreHorizontal } from "lucide-react";
import { useMemo, useState } from "react";
import { abs, type SuggestedPerson, type Track } from "@/lib/api";
import { type Person, useEditor } from "@/lib/store";

/** The document's starting people from the server's grouping (mirrors aevex.pipeline.people.initial_people). */
export function initialPeople(suggested: SuggestedPerson[], targets?: number[] | null): Person[] {
  const out: Person[] = [];
  for (const s of suggested) {
    const hit = !!targets?.length && s.tracks.some((t) => targets.includes(t));
    if (!s.main && !hit) continue;
    const n = out.length + 1;
    out.push({ id: `p${n}`, name: `Person ${n}`, tracks: s.tracks, edit: targets?.length ? hit : out.length === 0, modules: null });
  }
  return out;
}

function useTrackIndex(tracks: Track[]) {
  return useMemo(() => new Map(tracks.map((t) => [t.track_index, t])), [tracks]);
}

function cover(person: Person, byId: Map<number, Track>) {
  return [...person.tracks].map((t) => byId.get(t)).filter(Boolean)
    .sort((a, b) => b!.num_frames * (b!.mean_face_px ?? 1) - a!.num_frames * (a!.mean_face_px ?? 1))[0];
}

function Face({ track, size = 32, dim = false }: { track?: Track; size?: number; dim?: boolean }) {
  return (
    <span className={`inline-block shrink-0 rounded overflow-hidden bg-panel-2 ${dim ? "opacity-50" : ""}`} style={{ width: size, height: size }}>
      {track?.thumbnail_url && <img src={abs(track.thumbnail_url)} alt="" className="w-full h-full object-cover" draggable={false} />}
    </span>
  );
}

const fmt = (s: number) => (s >= 60 ? `${Math.floor(s / 60)}:${String(Math.round(s % 60)).padStart(2, "0")}` : `${s.toFixed(s < 10 ? 1 : 0)} s`);

/** Who the inspector is editing: everyone on the shared edits, or one person. */
export function ScopeBar({ tracks }: { tracks: Track[] }) {
  const { doc, scope, setScope, shareEdits, copyEditsToEveryone } = useEditor();
  const byId = useTrackIndex(tracks);
  const people = doc.people ?? [];
  const edited = people.filter((p) => p.edit);
  const current = people.find((p) => p.id === scope);
  if (!people.length || (edited.length <= 1 && !current && !people.some((p) => p.modules))) return null;
  const sharedUsers = edited.filter((p) => !p.modules);
  const chip = (on: boolean) => `h-7 pl-1 pr-2.5 rounded-full flex items-center gap-1.5 text-[12px] whitespace-nowrap border ${on ? "border-accent bg-accent/15 text-text" : "border-line text-mute hover:text-text"}`;
  return (
    <div className="px-2 py-2 border-b border-line space-y-1.5">
      <div className="flex items-center gap-1.5 overflow-x-auto [scrollbar-width:none]" role="radiogroup" aria-label="Who your edits apply to">
        <button role="radio" aria-checked={scope === "all"} onClick={() => setScope("all")} className={`${chip(scope === "all")} pl-2.5`}>Everyone</button>
        {edited.map((p) => (
          <button key={p.id} role="radio" aria-checked={scope === p.id} onClick={() => setScope(p.id)} className={chip(scope === p.id)}>
            <Face track={cover(p, byId)} size={20} /> {p.name}{p.modules ? " ·" : ""}
          </button>
        ))}
      </div>
      <div className="text-[11px] text-mute leading-snug">
        {scope === "all" ? (
          <>Changes apply to {sharedUsers.length === edited.length ? "everyone being edited" : sharedUsers.map((p) => p.name).join(", ") || "nobody yet"}.
            {edited.length > sharedUsers.length && <> {edited.filter((p) => p.modules).map((p) => p.name).join(", ")} {edited.length - sharedUsers.length > 1 ? "have" : "has"} their own edits.</>}</>
        ) : current?.modules ? (
          <>Changes apply to {current.name} only.{" "}
            <button className="text-accent hover:underline" onClick={() => { shareEdits(current.id); setScope("all"); }}>Use the shared edits</button>{" · "}
            <button className="text-accent hover:underline" onClick={() => copyEditsToEveryone(current.id)}>Copy to everyone</button></>
        ) : current ? (
          <>{current.name} uses the shared edits. Your next change gives {current.name} their own edits, starting from the shared ones.</>
        ) : null}
      </div>
    </div>
  );
}

function Menu({ items, onClose }: { items: [string, () => void, boolean?][]; onClose: () => void }) {
  return (
    <>
      <div className="fixed inset-0 z-30" onClick={onClose} />
      <div className="absolute right-0 top-7 z-40 min-w-[180px] rounded-md border border-line bg-panel-2 py-1 shadow-lg" role="menu">
        {items.map(([label, fn, danger]) => (
          <button key={label} role="menuitem" onClick={() => { fn(); onClose(); }}
                  className={`block w-full text-left px-3 py-1.5 text-[12px] hover:bg-line ${danger ? "text-bad" : ""}`}>{label}</button>
        ))}
      </div>
    </>
  );
}

/** Everyone the tracker found, grouped into people: rename, merge, edit or not, and discard. */
export function PeoplePanel({ tracks, fps }: { tracks: Track[]; fps: number }) {
  const s = useEditor();
  const { doc, scope } = s;
  const byId = useTrackIndex(tracks);
  const [menu, setMenu] = useState<string | null>(null);
  const [renaming, setRenaming] = useState<string | null>(null);
  const [showOthers, setShowOthers] = useState(false);
  const [picked, setPicked] = useState<number[]>([]);
  const people = doc.people ?? [];
  const discarded = new Set(doc.discarded ?? []);
  const inPeople = new Set(people.flatMap((p) => p.tracks));
  const others = tracks.filter((t) => !inPeople.has(t.track_index) && !discarded.has(t.track_index))
    .sort((a, b) => b.num_frames * (b.mean_face_px ?? 1) - a.num_frames * (a.mean_face_px ?? 1));
  const seconds = (ids: number[]) => ids.reduce((acc, t) => acc + (byId.get(t)?.num_frames ?? 0), 0) / fps;
  if (!tracks.length) return null;

  return (
    <div>
      <div className="flex items-baseline justify-between mb-1.5">
        <div className="text-[12px] font-medium">People in this clip</div>
        <div className="text-[11px] text-mute">Click a face in the viewer to select it</div>
      </div>
      <ul className="space-y-0.5">
        {people.map((p) => {
          const selected = scope === p.id;
          return (
            <li key={p.id} className={`relative flex items-center gap-2 rounded-md px-1.5 py-1 ${selected ? "bg-accent/12 ring-1 ring-accent/60" : "hover:bg-panel-2"}`}>
              <button onClick={() => { if (!p.edit) s.setPersonEdit(p.id, true); s.setScope(p.id); }} className="shrink-0" title={`Edit ${p.name}`}>
                <Face track={cover(p, byId)} size={34} dim={!p.edit} />
              </button>
              <div className="flex-1 min-w-0">
                {renaming === p.id ? (
                  <input autoFocus defaultValue={p.name} maxLength={60} aria-label="Name"
                         className="w-full bg-ink border border-line rounded px-1.5 py-0.5 text-[12px]"
                         onBlur={(e) => { s.renamePerson(p.id, e.target.value.trim() || p.name); setRenaming(null); }}
                         onKeyDown={(e) => { if (e.key === "Enter") (e.target as HTMLInputElement).blur(); if (e.key === "Escape") setRenaming(null); }} />
                ) : (
                  <button onClick={() => { if (!p.edit) s.setPersonEdit(p.id, true); s.setScope(p.id); }} onDoubleClick={() => setRenaming(p.id)}
                          className={`block text-left text-[12px] truncate w-full ${p.edit ? "" : "text-mute"}`}>
                    {p.name}{p.modules && <span className="ml-1.5 text-[10px] text-accent">own edits</span>}
                  </button>
                )}
                <div className="text-[11px] text-mute num">{fmt(seconds(p.tracks))} on screen{p.tracks.length > 1 ? ` · ${p.tracks.length} shots` : ""}</div>
              </div>
              <label className="flex items-center gap-1 text-[11px] text-mute" title={p.edit ? "Edits apply to this person" : "This person is left as filmed"}>
                <input type="checkbox" checked={p.edit} onChange={(e) => { s.setPersonEdit(p.id, e.target.checked); if (!e.target.checked && scope === p.id) s.setScope("all"); }}
                       className="accent-[var(--color-accent)]" /> Edit
              </label>
              <div className="relative">
                <button onClick={() => setMenu(menu === p.id ? null : p.id)} className="p-1 rounded text-mute hover:text-text" aria-label={`More for ${p.name}`}><MoreHorizontal size={15} /></button>
                {menu === p.id && (
                  <Menu onClose={() => setMenu(null)} items={[
                    ["Rename", () => setRenaming(p.id)],
                    ...(p.modules ? [["Use the shared edits", () => s.shareEdits(p.id)] as [string, () => void]]
                                  : [["Give own edits", () => { s.separateEdits(p.id); s.setScope(p.id); }] as [string, () => void]]),
                    ...people.filter((o) => o.id !== p.id).map((o) => [`Same person as ${o.name}`, () => { s.assignTracks(p.tracks, o.id); if (scope === p.id) s.setScope(o.id); }] as [string, () => void]),
                    ["Discard (not someone to edit)", () => { s.discardTracks(p.tracks); if (scope === p.id) s.setScope("all"); }, true],
                  ]} />
                )}
              </div>
            </li>
          );
        })}
      </ul>

      {others.length > 0 && (
        <div className="mt-2">
          <div className="flex items-center">
            <button onClick={() => setShowOthers(!showOthers)} className="flex items-center gap-1 text-[12px] text-mute hover:text-text" aria-expanded={showOthers}>
              {showOthers ? <ChevronDown size={13} /> : <ChevronRight size={13} />} Other faces ({others.length})
            </button>
            <span className="text-[11px] text-mute ml-1.5">small or brief</span>
            <button onClick={() => { s.discardTracks(others.map((t) => t.track_index)); setPicked([]); }}
                    className="ml-auto text-[11px] text-mute hover:text-bad">Discard all</button>
          </div>
          {showOthers && (
            <div className="mt-1.5">
              <div className="flex flex-wrap gap-1">
                {others.map((t) => {
                  const on = picked.includes(t.track_index);
                  return (
                    <button key={t.track_index} onClick={() => setPicked(on ? picked.filter((x) => x !== t.track_index) : [...picked, t.track_index])}
                            title={`${fmt(t.num_frames / fps)} on screen`} aria-pressed={on}
                            className={`rounded ring-2 ${on ? "ring-accent" : "ring-transparent hover:ring-line"}`}>
                      <Face track={t} size={30} />
                    </button>
                  );
                })}
              </div>
              {picked.length > 0 ? (
                <div className="flex flex-wrap items-center gap-1.5 mt-2 text-[11px]">
                  <span className="text-mute">{picked.length} selected:</span>
                  <button className="px-2 py-1 rounded bg-panel-2 hover:bg-line" onClick={() => { const id = s.addPerson(picked); s.setScope(id); setPicked([]); }}>Edit as a new person</button>
                  {people.length > 0 && (
                    <select className="px-1.5 py-1 rounded bg-panel-2 border border-line" value="" aria-label="Add to a person"
                            onChange={(e) => { if (e.target.value) { s.assignTracks(picked, e.target.value); setPicked([]); } }}>
                      <option value="">Same person as…</option>
                      {people.map((p) => <option key={p.id} value={p.id}>{p.name}</option>)}
                    </select>
                  )}
                  <button className="px-2 py-1 rounded bg-panel-2 hover:bg-line text-bad" onClick={() => { s.discardTracks(picked); setPicked([]); }}>Discard</button>
                </div>
              ) : <div className="text-[11px] text-mute mt-1.5">Select faces to make them a person, add them to someone, or discard them.</div>}
            </div>
          )}
        </div>
      )}
      {discarded.size > 0 && (
        <div className="mt-2 text-[11px] text-mute flex items-center gap-2">
          {discarded.size} discarded face{discarded.size > 1 ? "s" : ""}
          <button className="text-accent hover:underline" onClick={() => s.restoreTracks([...discarded])}>Restore</button>
        </div>
      )}
    </div>
  );
}
