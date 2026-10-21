"use client";

import { Brush, CircleDot, Hand, ScanFace, Shapes } from "lucide-react";
import { useEditor } from "@/lib/store";

function RailButton({ on, label, keys, onClick, children }: { on: boolean; label: string; keys: string; onClick: () => void; children: React.ReactNode }) {
  return (
    <button onClick={onClick} title={`${label} (${keys})`} aria-label={label} aria-pressed={on}
            className={`w-9 h-9 rounded-md flex items-center justify-center transition-colors ${on ? "bg-accent text-ink" : "text-mute hover:text-text hover:bg-panel-2"}`}>
      {children}
    </button>
  );
}

export default function ToolRail() {
  const { tool, setTool, view, setView, overlays, toggleOverlay } = useEditor();
  return (
    <div className="w-12 shrink-0 border-r border-line bg-panel flex flex-col items-center gap-1 py-2">
      <RailButton on={tool === "view"} label="View and compare" keys="V" onClick={() => setTool("view")}><Hand size={17} /></RailButton>
      <RailButton on={tool === "brush"} label="Brush: paint an edit exactly where you want it" keys="B" onClick={() => setTool("brush")}><Brush size={17} /></RailButton>
      <div className="w-6 h-px bg-line my-1.5" />
      <RailButton on={view === "mesh"} label="Face mesh overlay" keys="G" onClick={() => setView(view === "mesh" ? "compare" : "mesh")}><ScanFace size={17} /></RailButton>
      <RailButton on={view === "masks"} label="Region masks" keys="M" onClick={() => setView(view === "masks" ? "compare" : "masks")}><Shapes size={17} /></RailButton>
      <RailButton on={overlays.marks} label="Show skin marks" keys="K" onClick={() => toggleOverlay("marks")}><CircleDot size={17} /></RailButton>
    </div>
  );
}
