"use client";

import type React from "react";

export const input = "w-full rounded bg-panel-2 border border-line p-1.5 text-xs";
export const btn = "rounded border border-line hover:border-accent px-3 py-1.5 text-xs disabled:opacity-40";
export const btnPrimary = "rounded bg-accent text-ink font-medium px-3 py-1.5 text-xs disabled:opacity-40";

export function Section({ title, children, right }: { title: string; children: React.ReactNode; right?: React.ReactNode }) {
  return (
    <section className="rounded-lg border border-line bg-panel">
      <div className="flex items-center px-4 py-2.5 border-b border-line">
        <h3 className="text-sm font-medium">{title}</h3>
        <div className="ml-auto">{right}</div>
      </div>
      <div className="p-4">{children}</div>
    </section>
  );
}

export function Badge({ tone = "mute", children }: { tone?: "ok" | "bad" | "warn" | "mute" | "accent"; children: React.ReactNode }) {
  const c = { ok: "bg-ok/15 text-ok", bad: "bg-bad/15 text-bad", warn: "bg-warn/15 text-warn", mute: "bg-mute/15 text-mute", accent: "bg-accent/15 text-accent" }[tone];
  return <span className={`px-1.5 py-0.5 rounded text-[10px] uppercase tracking-wide ${c}`}>{children}</span>;
}

export function ErrorText({ error }: { error: unknown }) {
  if (!error) return null;
  return <div className="text-xs text-bad break-words mt-2">{String((error as Error).message ?? error)}</div>;
}
