"use client";

import { useQuery, useQueryClient } from "@tanstack/react-query";
import { useCallback, useEffect, useRef, useState } from "react";
import { abs, api, type Asset, type Job } from "@/lib/api";
import { type EditDoc, useEditor } from "@/lib/store";

/** What changes the picture; the server adds defaults and stroke anchors when it saves, so compare this. */
export function docKey(doc: EditDoc) {
  const sorted = (o: Record<string, unknown> | null | undefined) =>
    Object.fromEntries(Object.entries(o ?? {}).sort(([a], [b]) => a.localeCompare(b)));
  const mods = (ms: EditDoc["modules"] | null | undefined) => ms && Object.fromEntries(Object.entries(ms).sort(([a], [b]) => a.localeCompare(b)).map(([k, m]) => [k, {
    on: m.enabled, p: sorted(m.params), l: sorted(m.left), r: sorted(m.right),
    s: (m.masks ?? []).map((x) => [x.id, x.mode, x.target ?? "", x.amount ?? 100, x.radius, x.feather, x.frame]),
  }]));
  const features = Object.fromEntries(Object.entries(doc.features ?? {}).sort(([a], [b]) => a.localeCompare(b))
    .map(([k, f]) => [k, [f.mode, f.amount, f.protect]]));
  const people = (doc.people ?? []).map((p) => [p.id, p.edit, [...p.tracks].sort((a, b) => a - b), mods(p.modules ?? null)]);
  const acc = (doc.accessories ?? []).map((a) => [a.id, a.accessory_id, a.enabled, a.offset_cm, a.rotation_deg, a.scale, [a.material.frame_color, a.material.metalness, a.material.roughness, a.material.lens_tint, a.material.lens_opacity],
                                                   a.shadows, a.reflections, a.occlusion, a.person ?? null]);
  return JSON.stringify({ modules: mods(doc.modules), features, people, acc, t: doc.targets?.track_ids ?? null });
}

export interface RenderSettings { preset: string; quality: string }
const ACTIVE = ["queued", "running"];

/** The project's render: one at a time (a new one replaces a running one), streamed while it runs. */
export function useRender(projectId: string) {
  const qc = useQueryClient();
  const doc = useEditor((s) => s.doc);
  const [error, setError] = useState<string | null>(null);
  const [settings, setSettingsState] = useState<RenderSettings>(() => {
    try { return { preset: "mp4_h264", quality: "high", ...JSON.parse(localStorage.getItem("aevex:render") || "{}") }; }
    catch { return { preset: "mp4_h264", quality: "high" }; }
  });
  const setSettings = (s: Partial<RenderSettings>) => {
    const next = { ...settings, ...s };
    setSettingsState(next);
    try { localStorage.setItem("aevex:render", JSON.stringify(next)); } catch {}
  };
  const jobs = useQuery({
    queryKey: ["renders", projectId],
    queryFn: async () => (await api<Job[]>(`/jobs?project_id=${projectId}&limit=20`)).filter((j) => j.kind === "render"),
    refetchInterval: (q) => (q.state.data?.some((j) => ACTIVE.includes(j.status)) ? 2000 : 20000),
  });
  const active = jobs.data?.find((j) => ACTIVE.includes(j.status)) ?? null;
  const done = jobs.data?.find((j) => j.status === "succeeded") ?? null;
  const live = useQuery({  // progress and the live stream link of the running render
    queryKey: ["job", active?.id], enabled: !!active, queryFn: () => api<Job>(`/jobs/${active!.id}`), refetchInterval: 1000,
  });
  const liveJob = live.data && live.data.id === active?.id ? live.data : active;
  // each poll returns a freshly signed link; keep the first one per render so the player is not reloaded
  const liveLink = useRef<{ job: string; url: string } | null>(null);
  if (active && liveJob?.live_url && liveLink.current?.job !== active.id) liveLink.current = { job: active.id, url: abs(liveJob.live_url) };
  useEffect(() => {  // a render ended: refresh the list (and the finished assets)
    if (live.data && !ACTIVE.includes(live.data.status)) {
      if (live.data.status === "failed") setError(live.data.error ?? "The render failed.");
      qc.invalidateQueries({ queryKey: ["renders", projectId] });
      qc.invalidateQueries({ queryKey: ["outputs", projectId] });
    }
  }, [live.data, projectId, qc]);
  const assets = useQuery({
    queryKey: ["outputs", projectId], enabled: !!done,
    queryFn: async () => [...await api<Asset[]>(`/projects/${projectId}/assets?kind=preview`), ...await api<Asset[]>(`/projects/${projectId}/assets?kind=output`)],
  });
  const asset = (id?: string) => assets.data?.find((a) => a.id === id);
  const play = asset(done?.result?.preview_asset_id ?? done?.result?.asset_id);
  const output = asset(done?.result?.asset_id);
  const key = docKey(doc);

  const start = useCallback(async () => {
    setError(null);
    try {
      await api<Job>(`/projects/${projectId}/renders`, {
        method: "POST",
        body: JSON.stringify({ preview: false, document: useEditor.getState().doc, options: { ...settings, ai_disclosure: true } }),
      });
      qc.invalidateQueries({ queryKey: ["renders", projectId] });
    } catch (e) { setError(String((e as Error).message)); }
  }, [projectId, qc, settings]);
  const cancel = useCallback(async () => {
    if (!active) return;
    try { await api<Job>(`/jobs/${active.id}/cancel`, { method: "POST" }); } catch {}
    qc.invalidateQueries({ queryKey: ["renders", projectId] });
  }, [active, projectId, qc]);

  const progress = liveJob?.progress ?? 0;
  return {
    running: !!active,
    queued: active?.status === "queued",
    progress,
    renderedFrac: Math.min(progress / 0.95, 1),  // the render stage is 0–95 % of the job
    liveUrl: active && liveLink.current?.job === active.id ? liveLink.current.url : null,
    liveFresh: !!active?.params?.document && docKey(active.params.document) === key,
    playUrl: play?.url ? abs(play.url) : null,
    downloadUrl: output?.download_url ? abs(output.download_url) : null,
    outputName: output?.filename ?? null,
    finishedAt: done?.finished_at ?? null,
    fresh: !!done?.params?.document && docKey(done.params.document) === key,
    error, start, cancel, settings, setSettings,
  };
}
export type RenderState = ReturnType<typeof useRender>;
