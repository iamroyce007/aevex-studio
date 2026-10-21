"use client";

import { useState } from "react";
import { API } from "@/lib/api";
import { useEditor } from "@/lib/store";

export default function VoicePanel({ projectId, hasAudio, frameTimes }: { projectId: string; hasAudio: boolean; frameTimes: number[] }) {
  const doc = useEditor((s) => s.doc);
  const frame = useEditor((s) => s.frame);
  const [src, setSrc] = useState<{ variant: string; url: string } | null>(null);
  const [info, setInfo] = useState<string>("");
  const [busy, setBusy] = useState(false);
  if (!hasAudio) return <div className="p-3 text-[11px] text-mute">This clip has no audio track.</div>;

  async function play(variant: "original" | "processed") {
    setBusy(true);
    try {
      const r = await fetch(`${API}/api/projects/${projectId}/voice/preview`, {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ start: frameTimes[frame] ?? 0, duration: 8, variant, document: doc }),
      });
      if (!r.ok) throw new Error(await r.text());
      const rep = JSON.parse(r.headers.get("X-Aevex-Voice") || "{}");
      setInfo([rep.notice, ...(rep.notes ?? []), rep.segments !== undefined ? `${rep.segments} speech segment(s)` : ""].filter(Boolean).join(" · "));
      const url = URL.createObjectURL(await r.blob());
      setSrc((old) => { if (old) URL.revokeObjectURL(old.url); return { variant, url }; });
    } catch (e) {
      setInfo(String((e as Error).message).slice(0, 300));
    } finally {
      setBusy(false);
    }
  }
  return (
    <div className="p-3 border-b border-line space-y-2 text-xs">
      <div className="text-[11px] uppercase tracking-wider text-mute">A/B audition · 8 s from the current frame</div>
      <div className="flex gap-2">
        <button disabled={busy} onClick={() => play("original")} className="flex-1 rounded border border-line hover:border-accent py-1.5">A · original</button>
        <button disabled={busy} onClick={() => play("processed")} className="flex-1 rounded bg-accent text-ink font-medium py-1.5">B · processed</button>
      </div>
      {src && <audio key={src.url} src={src.url} controls autoPlay className="w-full h-8" />}
      {info && <div className="text-[11px] text-mute">{info}</div>}
    </div>
  );
}
