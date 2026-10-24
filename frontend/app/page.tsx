"use client";

import { useQuery, useQueryClient } from "@tanstack/react-query";
import { Trash2 } from "lucide-react";
import Link from "next/link";
import { useRef, useState } from "react";
import { abs, api, type Project, uploadProject } from "@/lib/api";

const STATUS: Record<string, string> = { ready: "text-ok", failed: "text-bad", ingesting: "text-warn", analyzing: "text-warn" };

export default function Home() {
  const qc = useQueryClient();
  const projects = useQuery({ queryKey: ["projects"], queryFn: () => api<Project[]>("/projects"), refetchInterval: 3000 });
  const [progress, setProgress] = useState<number | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [over, setOver] = useState(false);
  const [confirming, setConfirming] = useState<string | null>(null);
  const [deleting, setDeleting] = useState<string | null>(null);
  const input = useRef<HTMLInputElement>(null);

  async function remove(id: string) {
    setDeleting(id);
    setError(null);
    try {
      await api(`/projects/${id}`, { method: "DELETE" });
      qc.invalidateQueries({ queryKey: ["projects"] });
    } catch (e) {
      setError(`Could not delete the project: ${String((e as Error).message)}`);
    } finally {
      setDeleting(null);
      setConfirming(null);
    }
  }

  async function upload(file: File) {
    setError(null);
    setProgress(0);
    try {
      await uploadProject(file, file.name.replace(/\.[^.]+$/, ""), setProgress);
      qc.invalidateQueries({ queryKey: ["projects"] });
    } catch (e) {
      setError(String((e as Error).message));
    } finally {
      setProgress(null);
    }
  }

  return (
    <main className="max-w-6xl mx-auto p-6 space-y-6">
      <div
        onDragOver={(e) => { e.preventDefault(); setOver(true); }}
        onDragLeave={() => setOver(false)}
        onDrop={(e) => { e.preventDefault(); setOver(false); const f = e.dataTransfer.files[0]; if (f) upload(f); }}
        onClick={() => input.current?.click()}
        className={`cursor-pointer rounded-xl border-2 border-dashed p-10 text-center transition ${over ? "border-accent bg-accent/5" : "border-line bg-panel hover:border-accent/60"}`}
      >
        <input ref={input} type="file" hidden accept="video/*,image/*,.mxf,.mts,.m2ts,.mkv,.ts,.zip"
               onChange={(e) => { const f = e.target.files?.[0]; if (f) upload(f); e.target.value = ""; }} />
        <div className="text-lg font-medium">Drop a video here or click to upload</div>
        <div className="text-sm text-mute mt-1">MP4 · MOV · MKV · AVI · WebM · MXF · ProRes · HEVC · AV1 · image sequences (ZIP)</div>
        {progress !== null && (
          <div className="mt-5 max-w-md mx-auto">
            <div className="h-2 rounded bg-line overflow-hidden"><div className="h-full bg-accent" style={{ width: `${Math.round(progress * 100)}%` }} /></div>
            <div className="text-xs text-mute mt-1">Uploading {Math.round(progress * 100)}%</div>
          </div>
        )}
        {error && <div className="mt-4 text-sm text-bad break-all">{error}</div>}
      </div>

      <section>
        <h2 className="text-sm text-mute mb-3">Projects</h2>
        {projects.isError && <div className="text-bad text-sm">Cannot reach the AEVEX API: {String(projects.error)}</div>}
        <div className="grid grid-cols-2 md:grid-cols-3 lg:grid-cols-4 gap-4">
          {projects.data?.map((p) => (
            <div key={p.id} className="group relative">
              <Link href={`/projects/${p.id}`} className="block rounded-lg bg-panel border border-line overflow-hidden hover:border-accent/60 transition">
                <div className="aspect-video bg-ink checker">
                  {p.thumbnail_url && <img src={abs(p.thumbnail_url)} alt="" className="w-full h-full object-cover" />}
                </div>
                <div className="p-3 pr-9">
                  <div className="truncate text-sm font-medium">{p.name}</div>
                  <div className={`text-xs mt-0.5 ${STATUS[p.status] ?? "text-mute"}`}>{p.status}</div>
                </div>
              </Link>
              <button onClick={() => setConfirming(p.id)} aria-label={`Delete ${p.name}`} title="Delete project"
                      className="absolute right-2 bottom-3 p-1.5 rounded text-mute hover:text-bad hover:bg-ink opacity-60 group-hover:opacity-100 focus:opacity-100">
                <Trash2 size={15} />
              </button>
              {confirming === p.id && (
                <div role="alertdialog" aria-label={`Delete ${p.name}?`}
                     className="absolute inset-0 rounded-lg bg-panel/95 border border-bad/60 p-3 flex flex-col justify-center gap-2 text-sm">
                  <div className="font-medium">Delete “{p.name}”?</div>
                  <div className="text-xs text-mute">Removes its video, analysis, edits and renders for good, and stops anything it is analysing or rendering. Downloaded files are not affected.</div>
                  <div className="flex gap-2 mt-1">
                    <button onClick={() => remove(p.id)} disabled={deleting === p.id} autoFocus
                            className="px-3 py-1.5 rounded bg-bad text-white text-xs font-medium disabled:opacity-60">
                      {deleting === p.id ? "Deleting…" : "Delete project"}
                    </button>
                    <button onClick={() => setConfirming(null)} disabled={deleting === p.id}
                            className="px-3 py-1.5 rounded bg-panel-2 hover:bg-line text-xs">Keep it</button>
                  </div>
                </div>
              )}
            </div>
          ))}
          {projects.data?.length === 0 && <div className="text-sm text-mute">No projects yet. Upload a clip to start.</div>}
        </div>
      </section>
    </main>
  );
}
