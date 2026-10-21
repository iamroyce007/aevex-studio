"use client";

import { useQuery, useQueryClient } from "@tanstack/react-query";
import { useState } from "react";
import { Badge } from "@/components/ui";
import { abs, api } from "@/lib/api";

interface Frame { id: string; reference_id: string; quality: number; identity_score: number | null; pose: { yaw?: number }; selected: boolean | null; auto_selected: boolean; review_status: string; effective_selected: boolean; thumb_url: string }

export default function FramesTab({ cid }: { cid: string }) {
  const qc = useQueryClient();
  const frames = useQuery({ queryKey: ["frames", cid], queryFn: () => api<Frame[]>(`/characters/${cid}/frames`) });
  const [filter, setFilter] = useState<"all" | "selected" | "flagged">("all");
  async function review(id: string, body: object) {
    await api(`/reference-frames/${id}`, { method: "PATCH", body: JSON.stringify(body) });
    qc.invalidateQueries({ queryKey: ["frames", cid] });
  }
  const list = (frames.data ?? []).filter((f) => filter === "all" || (filter === "selected" ? f.effective_selected : (f.identity_score ?? 1) < 0.5));
  return (
    <div className="space-y-3">
      <div className="flex gap-2 text-xs">
        {(["all", "selected", "flagged"] as const).map((x) => (
          <button key={x} onClick={() => setFilter(x)} className={`px-2 py-1 rounded border ${filter === x ? "border-accent" : "border-line text-mute"}`}>{x}</button>
        ))}
        <span className="text-mute ml-2 self-center">Identity consistency is checked within this character only. Flagged = low similarity to the rest.</span>
      </div>
      <div className="grid grid-cols-3 sm:grid-cols-5 lg:grid-cols-8 gap-2">
        {list.map((f) => (
          <div key={f.id} className={`rounded border ${f.effective_selected ? "border-accent" : "border-line opacity-60"} bg-panel overflow-hidden text-[10px]`}>
            <img src={abs(f.thumb_url)} alt="" className="w-full aspect-square object-cover" />
            <div className="p-1 space-y-1">
              <div className="flex justify-between text-mute"><span>q {f.quality.toFixed(2)}</span><span>id {f.identity_score?.toFixed(2) ?? "–"}</span></div>
              {f.review_status !== "unreviewed" && <Badge tone={f.review_status === "confirmed" ? "ok" : "bad"}>{f.review_status.replace("_", " ")}</Badge>}
              <div className="flex gap-1">
                <button title="Include" onClick={() => review(f.id, { selected: true })} className="flex-1 border border-line rounded hover:border-ok">✓</button>
                <button title="Exclude" onClick={() => review(f.id, { selected: false })} className="flex-1 border border-line rounded hover:border-bad">✕</button>
                <button title="Same person (confirm)" onClick={() => review(f.id, { review_status: "confirmed" })} className="flex-1 border border-line rounded hover:border-ok">=</button>
                <button title="Different person" onClick={() => review(f.id, { review_status: "wrong_identity" })} className="flex-1 border border-line rounded hover:border-bad">≠</button>
              </div>
            </div>
          </div>
        ))}
      </div>
      {frames.data?.length === 0 && <div className="text-sm text-mute">No analysed frames yet.</div>}
    </div>
  );
}
