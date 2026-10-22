"use client";

import { useQuery } from "@tanstack/react-query";
import { Download } from "lucide-react";
import type { RenderState } from "@/components/editor/useRender";
import { abs, api, type Asset } from "@/lib/api";

const PRESETS = [["mp4_h264", "MP4 · H.264"], ["mp4_h265", "MP4 · H.265"], ["webm_vp9", "WebM · VP9"], ["mov_prores", "MOV · ProRes"]];
const QUALITY = [["standard", "Standard"], ["high", "High"], ["master", "Master (largest files)"]];

/** Settings the Render button uses, and the finished renders to download. */
export default function RenderPanel({ projectId, render }: { projectId: string; render: RenderState }) {
  const outputs = useQuery({
    queryKey: ["outputs", projectId, "list"],
    queryFn: async () => (await api<Asset[]>(`/projects/${projectId}/assets?kind=output`)).sort((a, b) => b.created_at.localeCompare(a.created_at)),
    refetchInterval: render.running ? 5000 : false,
  });
  const field = "w-full rounded bg-panel-2 border border-line text-[12px] p-1.5";
  return (
    <div className="p-3 space-y-3 border-b border-line">
      <div className="text-[13px] font-medium">Render settings</div>
      <div className="grid grid-cols-2 gap-2">
        <label className="text-[11px] text-mute space-y-1">Format
          <select value={render.settings.preset} onChange={(e) => render.setSettings({ preset: e.target.value })} className={field}>
            {PRESETS.map(([v, l]) => <option key={v} value={v}>{l}</option>)}
          </select>
        </label>
        <label className="text-[11px] text-mute space-y-1">Quality
          <select value={render.settings.quality} onChange={(e) => render.setSettings({ quality: e.target.value })} className={field}>
            {QUALITY.map(([v, l]) => <option key={v} value={v}>{l}</option>)}
          </select>
        </label>
      </div>
      <div className="text-[11px] text-mute leading-snug">
        Render (top right, or R) makes the full-resolution video with these settings. While it runs you can play what is
        rendered so far. Original audio is kept; voice edits replace only detected speech. Files are labelled as AI-modified.
      </div>
      {outputs.data && outputs.data.length > 0 && (
        <div>
          <div className="text-[12px] font-medium mb-1">Finished renders</div>
          <ul className="space-y-1">
            {outputs.data.slice(0, 6).map((a) => (
              <li key={a.id} className="flex items-center gap-2 text-[12px]">
                <span className="flex-1 truncate">{a.filename}</span>
                <span className="text-mute num">{new Date(/[zZ]|[+-]\d\d:\d\d$/.test(a.created_at) ? a.created_at : `${a.created_at}Z`).toLocaleString([], { month: "short", day: "numeric", hour: "2-digit", minute: "2-digit" })}</span>
                <span className="text-mute num">{(a.size_bytes / 1e6).toFixed(1)} MB</span>
                {a.download_url && <a href={abs(a.download_url)} className="p-1 text-mute hover:text-text" aria-label={`Download ${a.filename}`}><Download size={14} /></a>}
              </li>
            ))}
          </ul>
        </div>
      )}
    </div>
  );
}
