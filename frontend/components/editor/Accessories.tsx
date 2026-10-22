"use client";

import { useQuery, useQueryClient } from "@tanstack/react-query";
import { ChevronDown, ChevronRight, Trash2, Upload } from "lucide-react";
import { useState } from "react";
import { API, api } from "@/lib/api";
import { type AccessoryInstance, type AccessoryMaterial, useEditor } from "@/lib/store";

interface CatalogItem { id: string; name: string; category: "glasses" | "sunglasses" | "hat"; builtin: boolean; defaults: Partial<AccessoryMaterial>; thumbnail: string }

const BASE: AccessoryMaterial = { frame_color: "#151515", metalness: 0.3, roughness: 0.35, lens_tint: "#2a2f36", lens_opacity: 0.15 };

function Range({ label, value, min, max, step = 1, unit = "", onChange }: {
  label: string; value: number; min: number; max: number; step?: number; unit?: string; onChange: (v: number) => void;
}) {
  return (
    <label className="grid grid-cols-[92px_1fr_44px] items-center gap-2 text-[12px]">
      <span className="text-mute">{label}</span>
      <input type="range" min={min} max={max} step={step} value={value} onChange={(e) => onChange(Number(e.target.value))}
             className="accent-[var(--color-accent)]" />
      <span className="text-right num text-mute">{value}{unit}</span>
    </label>
  );
}

function Item({ inst, item }: { inst: AccessoryInstance; item?: CatalogItem }) {
  const { doc, updateAccessory, removeAccessory } = useEditor();
  const [open, setOpen] = useState(false);
  const set = (patch: Partial<AccessoryInstance>) => updateAccessory(inst.id, patch);
  const mat = (patch: Partial<AccessoryMaterial>) => set({ material: { ...inst.material, ...patch } });
  const vec = (k: "offset_cm" | "rotation_deg", i: number, v: number) => {
    const next = [...inst[k]] as [number, number, number];
    next[i] = v;
    set({ [k]: next });
  };
  const eyewear = item?.category !== "hat";
  const people = doc.people ?? [];
  return (
    <li className="rounded-md bg-panel-2/60">
      <div className="flex items-center gap-2 px-2 py-1.5">
        <button onClick={() => setOpen(!open)} className="text-mute" aria-expanded={open} aria-label={open ? "Collapse" : "Expand"}>
          {open ? <ChevronDown size={14} /> : <ChevronRight size={14} />}
        </button>
        {item?.thumbnail && <img src={item.thumbnail} alt="" className="w-9 h-9 rounded bg-ink object-cover" />}
        <div className="flex-1 min-w-0">
          <div className="text-[12px] truncate">{item?.name ?? "Unavailable model"}</div>
          {people.length > 1 && (
            <select value={inst.person ?? ""} onChange={(e) => set({ person: e.target.value || null })} aria-label="Who wears it"
                    className="mt-0.5 bg-transparent text-[11px] text-mute border-0 p-0">
              <option value="">Everyone being edited</option>
              {people.map((p) => <option key={p.id} value={p.id}>{p.name} only</option>)}
            </select>
          )}
        </div>
        <label className="text-[11px] text-mute flex items-center gap-1">
          <input type="checkbox" checked={inst.enabled} onChange={(e) => set({ enabled: e.target.checked })} className="accent-[var(--color-accent)]" /> On
        </label>
        <button onClick={() => removeAccessory(inst.id)} className="p-1 text-mute hover:text-bad" aria-label="Remove accessory"><Trash2 size={14} /></button>
      </div>
      {open && (
        <div className="px-3 pb-3 space-y-1.5">
          <div className="flex items-center gap-3 text-[12px]">
            <label className="flex items-center gap-1.5"><span className="text-mute">{eyewear ? "Frame" : "Colour"}</span>
              <input type="color" value={inst.material.frame_color} onChange={(e) => mat({ frame_color: e.target.value })} className="w-7 h-6 bg-transparent" /></label>
            {eyewear && <label className="flex items-center gap-1.5"><span className="text-mute">Lenses</span>
              <input type="color" value={inst.material.lens_tint} onChange={(e) => mat({ lens_tint: e.target.value })} className="w-7 h-6 bg-transparent" /></label>}
          </div>
          {eyewear && <Range label="Lens darkness" value={Math.round(inst.material.lens_opacity * 100)} min={0} max={95} unit="%" onChange={(v) => mat({ lens_opacity: v / 100 })} />}
          <Range label="Shine" value={Math.round((1 - inst.material.roughness) * 100)} min={0} max={98} unit="%" onChange={(v) => mat({ roughness: 1 - v / 100 })} />
          {eyewear && <Range label="Metal" value={Math.round(inst.material.metalness * 100)} min={0} max={100} unit="%" onChange={(v) => mat({ metalness: v / 100 })} />}
          <div className="text-[11px] text-mute pt-1">Fit</div>
          <Range label="Size" value={Math.round(inst.scale * 100)} min={80} max={125} unit="%" onChange={(v) => set({ scale: v / 100 })} />
          <Range label="Up / down" value={inst.offset_cm[1]} min={-3} max={3} step={0.1} unit=" cm" onChange={(v) => vec("offset_cm", 1, v)} />
          <Range label="Forward / back" value={inst.offset_cm[2]} min={-3} max={3} step={0.1} unit=" cm" onChange={(v) => vec("offset_cm", 2, v)} />
          <Range label="Left / right" value={inst.offset_cm[0]} min={-2} max={2} step={0.1} unit=" cm" onChange={(v) => vec("offset_cm", 0, v)} />
          <Range label="Tilt" value={inst.rotation_deg[0]} min={-20} max={20} unit="°" onChange={(v) => vec("rotation_deg", 0, v)} />
          <Range label="Roll" value={inst.rotation_deg[2]} min={-15} max={15} unit="°" onChange={(v) => vec("rotation_deg", 2, v)} />
          <div className="flex flex-wrap gap-3 pt-1 text-[11px] text-mute">
            {([["shadows", "Shadow"], ["reflections", "Reflections"], ["occlusion", "Hide behind head"]] as const).map(([k, l]) => (
              <label key={k} className="flex items-center gap-1">
                <input type="checkbox" checked={inst[k]} onChange={(e) => set({ [k]: e.target.checked })} className="accent-[var(--color-accent)]" /> {l}
              </label>
            ))}
          </div>
        </div>
      )}
    </li>
  );
}

/** Glasses, sunglasses and hats rendered onto the tracked faces, plus imported 3D models. */
export default function AccessoriesPanel() {
  const qc = useQueryClient();
  const { doc, scope, addAccessory } = useEditor();
  const catalog = useQuery({ queryKey: ["accessories"], queryFn: () => api<CatalogItem[]>("/accessories"), staleTime: Infinity });
  const [category, setCategory] = useState<CatalogItem["category"]>("glasses");
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState<string | null>(null);
  const byId = new Map((catalog.data ?? []).map((c) => [c.id, c]));
  const add = (c: CatalogItem) => addAccessory({
    id: `acc${Date.now().toString(36)}`, accessory_id: c.id, enabled: true, offset_cm: [0, 0, 0], rotation_deg: [0, 0, 0], scale: 1,
    material: { ...BASE, ...c.defaults }, shadows: true, reflections: true, occlusion: true, person: scope === "all" ? null : scope,
  });
  const upload = async (file: File) => {
    setBusy(true);
    setErr(null);
    try {
      const fd = new FormData();
      fd.append("file", file);
      fd.append("name", file.name.replace(/\.[^.]+$/, ""));
      fd.append("category", category);
      const r = await fetch(`${API}/api/accessories`, { method: "POST", body: fd });
      const j = await r.json();
      if (!r.ok) throw new Error(typeof j.detail === "string" ? j.detail : r.statusText);
      await qc.invalidateQueries({ queryKey: ["accessories"] });
      add(j as CatalogItem);
    } catch (e) { setErr(String((e as Error).message)); } finally { setBusy(false); }
  };
  const worn = doc.accessories ?? [];
  return (
    <div className="p-3 space-y-3 border-b border-line">
      <div className="flex items-baseline justify-between">
        <div className="text-[13px] font-medium">Accessories</div>
        <div className="text-[11px] text-mute">Follow the head; hide behind it as it turns</div>
      </div>
      {worn.length > 0 && <ul className="space-y-1">{worn.map((a) => <Item key={a.id} inst={a} item={byId.get(a.accessory_id)} />)}</ul>}
      <div className="grid grid-cols-4 gap-1.5">
        {(catalog.data ?? []).map((c) => (
          <button key={c.id} onClick={() => add(c)} title={`Add ${c.name}${scope === "all" ? "" : " to the selected person"}`}
                  className="rounded-md bg-ink hover:ring-1 hover:ring-accent overflow-hidden text-left">
            {c.thumbnail ? <img src={c.thumbnail} alt="" className="w-full aspect-square object-cover" /> : <div className="aspect-square" />}
            <div className="px-1 pb-1 text-[10px] text-mute leading-tight truncate">{c.name}</div>
          </button>
        ))}
      </div>
      <div className="flex items-center gap-2 text-[11px]">
        <label className={`flex items-center gap-1.5 px-2 py-1 rounded bg-panel-2 hover:bg-line cursor-pointer ${busy ? "opacity-50 pointer-events-none" : ""}`}>
          <Upload size={12} /> {busy ? "Importing…" : "Import 3D model"}
          <input type="file" accept=".glb,.gltf,.obj,.stl" className="hidden" onChange={(e) => { const f = e.target.files?.[0]; if (f) upload(f); e.target.value = ""; }} />
        </label>
        <select value={category} onChange={(e) => setCategory(e.target.value as CatalogItem["category"])} aria-label="Imported model type"
                className="px-1.5 py-1 rounded bg-panel-2 border border-line">
          <option value="glasses">as glasses</option><option value="sunglasses">as sunglasses</option><option value="hat">as a hat</option>
        </select>
        <span className="text-mute">GLB, OBJ or STL; +Y up, facing +Z</span>
      </div>
      {err && <div className="text-[11px] text-bad">{err}</div>}
    </div>
  );
}
