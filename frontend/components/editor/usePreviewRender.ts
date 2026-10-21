"use client";

import { useQuery, useQueryClient } from "@tanstack/react-query";
import { useCallback, useEffect, useState } from "react";
import { abs, api, type Asset, type Job } from "@/lib/api";
import { useEditor } from "@/lib/store";

/** The latest playable render of the edits, and whether it still matches the current document. */
export function docKey(doc: ReturnType<typeof useEditor.getState>["doc"]) {
  // only what changes the picture; the server adds defaults and stroke anchors when it saves
  const sorted = (o: Record<string, unknown> | null | undefined) =>
    Object.fromEntries(Object.entries(o ?? {}).sort(([a], [b]) => a.localeCompare(b)));
  const modules = Object.fromEntries(Object.entries(doc.modules).sort(([a], [b]) => a.localeCompare(b)).map(([k, m]) => [k, {
    on: m.enabled, p: sorted(m.params), l: sorted(m.left), r: sorted(m.right),
    s: (m.masks ?? []).map((x) => [x.id, x.mode, x.target ?? "", x.amount ?? 100, x.radius, x.feather, x.frame]),
  }]));
  const features = Object.fromEntries(Object.entries(doc.features ?? {}).sort(([a], [b]) => a.localeCompare(b))
    .map(([k, f]) => [k, [f.mode, f.amount, f.protect]]));
  return JSON.stringify({ modules, features, t: doc.targets?.track_ids ?? null });
}

export function usePreviewRender(projectId: string) {
  const qc = useQueryClient();
  const doc = useEditor((s) => s.doc);
  const storeKey = `aevex:preview:${projectId}`;
  const [link, setLink] = useState<{ assetId: string; key: string } | null>(() => {
    try { return JSON.parse(localStorage.getItem(storeKey) || "null"); } catch { return null; }
  });
  const [pending, setPending] = useState<{ jobId: string; key: string } | null>(null);
  const [error, setError] = useState<string | null>(null);
  const assets = useQuery({ queryKey: ["previews", projectId], queryFn: () => api<Asset[]>(`/projects/${projectId}/assets?kind=preview`) });
  const job = useQuery({
    queryKey: ["job", pending?.jobId], enabled: !!pending, queryFn: () => api<Job>(`/jobs/${pending!.jobId}`),
    refetchInterval: (q) => (q.state.data && ["succeeded", "failed", "cancelled"].includes(q.state.data.status) ? false : 1000),
  });
  useEffect(() => {
    const j = job.data;
    if (!pending || !j) return;
    if (j.status === "succeeded") {
      const l = { assetId: j.result?.asset_id as string, key: pending.key };
      setLink(l);
      try { localStorage.setItem(storeKey, JSON.stringify(l)); } catch {}
      setPending(null);
      qc.invalidateQueries({ queryKey: ["previews", projectId] });
      qc.invalidateQueries({ queryKey: ["outputs", projectId] });
    } else if (j.status === "failed" || j.status === "cancelled") {
      setError(j.error ?? "the preview render failed");
      setPending(null);
    }
  }, [job.data, pending, projectId, qc, storeKey]);

  const render = useCallback(async () => {
    setError(null);
    const d = useEditor.getState().doc;
    try {
      const j = await api<Job>(`/projects/${projectId}/renders`, {
        method: "POST", body: JSON.stringify({ preview: true, document: d, options: { preset: "mp4_h264", quality: "draft", ai_disclosure: true } }),
      });
      setPending({ jobId: j.id, key: docKey(d) });
    } catch (e) { setError(String((e as Error).message)); }
  }, [projectId]);

  const linked = assets.data?.find((a) => a.id === link?.assetId);
  const latest = linked ?? assets.data?.sort((a, b) => b.created_at.localeCompare(a.created_at))[0];
  return {
    url: latest ? abs(latest.url) : null,
    fresh: !!linked && link?.key === docKey(doc),
    rendering: !!pending, progress: job.data?.progress ?? 0, error, render,
  };
}
