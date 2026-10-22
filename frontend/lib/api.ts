export const API = process.env.NEXT_PUBLIC_AEVEX_API ?? "http://localhost:8000";
export const abs = (p: string | null | undefined) => (!p ? "" : p.startsWith("http") ? p : `${API}${p}`);

export type ParamValue = number | string | boolean;
export interface Control {
  id: string; label: string; kind: "slider" | "bipolar" | "color" | "select" | "toggle" | "number" | "profile";
  min: number; max: number; default: ParamValue; feature: string; group: string; keyframable: boolean;
  options: string[]; unit: string; help: string;
}
export interface Module { id: string; label: string; panel: string; controls: Control[]; description: string; sided: boolean }
export interface FeatureStatus { status: "available" | "experimental" | "unavailable" | "planned"; reason: string }
export interface Registry { modules: Module[]; features: Record<string, FeatureStatus> }
export interface Asset { id: string; kind: string; filename: string; size_bytes: number; media_info: any; created_at: string; url?: string | null; download_url?: string | null }
export interface Job { id: string; kind: string; status: string; progress: number; stage: string; message: string; error: string | null; result: any; created_at: string; params?: any; live_url?: string | null; finished_at?: string | null }
export interface Project {
  id: string; name: string; status: string; created_at: string; updated_at: string; thumbnail_url?: string | null;
  source?: Asset | null; proxy?: Asset | null; audio?: Asset | null; analysis_summary?: any; edit_document?: any;
  document_version?: number; active_jobs?: Job[];
}
export interface Track { track_index: number; label: string | null; first_frame: number; last_frame: number; num_frames: number; best_frame: number; thumbnail_url: string | null; mean_face_px?: number; presence_ranges?: [number, number][] }
/** Face tracks grouped into people by the server (identity embeddings), most prominent first. */
export interface SuggestedPerson { tracks: number[]; cover: number; frames: number; prominence: number; main: boolean }
export interface Analysis { frame_count: number; frame_times: number[]; width: number; height: number; scene_cuts: number[]; tracks: Track[]; warnings: string[]; suggested_people?: SuggestedPerson[] }

export async function api<T>(path: string, init?: RequestInit): Promise<T> {
  const r = await fetch(`${API}/api${path}`, { ...init, headers: { "Content-Type": "application/json", ...(init?.headers || {}) } });
  if (!r.ok) {
    let detail = r.statusText;
    try { const j = await r.json(); detail = typeof j.detail === "string" ? j.detail : JSON.stringify(j.detail); } catch {}
    throw new Error(`${r.status}: ${detail}`);
  }
  return r.json() as Promise<T>;
}

export function uploadProject(file: File, name: string, onProgress: (f: number) => void): Promise<Project> {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    const fd = new FormData();
    fd.append("file", file);
    fd.append("name", name);
    xhr.open("POST", `${API}/api/projects`);
    xhr.upload.onprogress = (e) => e.lengthComputable && onProgress(e.loaded / e.total);
    xhr.onload = () => (xhr.status < 300 ? resolve(JSON.parse(xhr.responseText)) : reject(new Error(xhr.responseText || xhr.statusText)));
    xhr.onerror = () => reject(new Error("upload failed: is the AEVEX API running on " + API + "?"));
    xhr.send(fd);
  });
}

export async function previewFrame(projectId: string, body: object, signal?: AbortSignal): Promise<{ url: string; notes: string }> {
  const r = await fetch(`${API}/api/projects/${projectId}/preview`, {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body), signal,
  });
  if (!r.ok) throw new Error(`${r.status}: ${(await r.text()).slice(0, 300)}`);
  return { url: URL.createObjectURL(await r.blob()), notes: r.headers.get("X-Aevex-Notes") ?? "" };
}

export interface Character {
  id: string; display_name: string; description: string; birth_date: string | null; birth_date_source: string | null;
  retention_days: number; status: string; created_at: string; role: string; consent: Record<string, boolean>; counts: Record<string, number>;
}

export interface Mark { id: string; kind: string; confidence: number; identity_defining: boolean; position: { x: number; y: number; radius: number; visible: boolean } | null; edit: unknown }
