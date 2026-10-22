"use client";

import { Eraser, ShieldCheck, Trash2 } from "lucide-react";
import { BRUSH_EFFECTS, type BrushEffect, modulesOf, useEditor } from "@/lib/store";

const LABEL: Record<BrushEffect, string> = {
  smooth: "Smooth", wrinkles: "Erase wrinkles", heal: "Heal / remove", lighten: "Lighten", darken: "Darken", warm: "Warm", cool: "Cool",
  saturate: "Saturate", desaturate: "Desaturate", sharpen: "Sharpen", lift: "Lift", protect: "Protect", erase: "Eraser",
};

export const STROKE_COLOR: Record<string, string> = { protect: "#d6b04c", erase: "#e0574f", subtract: "#e0574f" };

export default function BrushBar() {
  const { brush, setBrush, frame, removeMask, clearMasks } = useEditor();
  const mods = useEditor((s) => modulesOf(s.doc, s.scope));
  const strokes = mods.brush?.masks ?? [];
  const here = strokes.filter((s) => s.frame === frame);
  return (
    <div className="shrink-0 border-b border-line bg-panel px-3 py-2 flex flex-wrap items-center gap-x-4 gap-y-2">
      <div className="flex flex-wrap gap-1" role="radiogroup" aria-label="Brush effect">
        {BRUSH_EFFECTS.map((e) => (
          <button key={e} role="radio" aria-checked={brush.effect === e} onClick={() => setBrush({ effect: e })}
                  className={`px-2 py-1 rounded text-[12px] flex items-center gap-1 ${brush.effect === e ? "bg-accent text-ink" : "bg-panel-2 text-mute hover:text-text"}`}>
            {e === "erase" && <Eraser size={12} />}{e === "protect" && <ShieldCheck size={12} />}{LABEL[e]}
          </button>
        ))}
      </div>
      <label className="flex items-center gap-2 text-[12px] text-mute">Size
        <input type="range" min={0.02} max={0.4} step={0.01} value={brush.size} onChange={(e) => setBrush({ size: Number(e.target.value) })} className="w-24 accent-[var(--color-accent)]" />
      </label>
      {brush.effect !== "erase" && brush.effect !== "protect" && (
        <label className="flex items-center gap-2 text-[12px] text-mute">Strength
          <input type="range" min={5} max={100} value={brush.strength} onChange={(e) => setBrush({ strength: Number(e.target.value) })} className="w-24 accent-[var(--color-accent)]" />
          <span className="num w-7 text-text">{brush.strength}</span>
        </label>
      )}
      <label className="flex items-center gap-2 text-[12px] text-mute">Softness
        <input type="range" min={0} max={1} step={0.05} value={brush.feather} onChange={(e) => setBrush({ feather: Number(e.target.value) })} className="w-20 accent-[var(--color-accent)]" />
      </label>
      <div className="ml-auto flex items-center gap-2 text-[12px] text-mute">
        <span className="num">{strokes.length} stroke{strokes.length === 1 ? "" : "s"} · they follow the face on every frame</span>
        {here.length > 0 && (
          <button onClick={() => removeMask("brush", here[here.length - 1].id)} className="px-2 py-1 rounded bg-panel-2 hover:text-text">Remove last</button>
        )}
        {strokes.length > 0 && (
          <button onClick={() => clearMasks("brush")} className="px-2 py-1 rounded bg-panel-2 hover:text-bad flex items-center gap-1"><Trash2 size={12} /> Clear all</button>
        )}
      </div>
    </div>
  );
}
