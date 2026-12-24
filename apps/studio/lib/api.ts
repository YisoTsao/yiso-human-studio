"use client";
import { useEffect, useState } from "react";
import useSWR, { mutate } from "swr";

export type Check = { id: string; status: "ok" | "warn" | "error"; title: string; detail: string; box: number[] | null };
export type Analysis = {
  width: number; height: number; faceCount: number; faces: { box: number[]; confidence: number }[];
  selected: number | null; checks: Check[]; landmarks: number[][];
};
export type Angle = "front" | "left45" | "right45" | "left90" | "right90";
export type Source = {
  id: string; width: number; height: number; bytes: number; rotate: number; crop: number[] | null; face: number | null; excluded: boolean;
  isMain: boolean; angle: Angle | null; analysis: Analysis | null; transformVersion: number; orientation: number; focal35: number | null; rights: string;
};
export type Revision = {
  id: string; number: number; parentId: string | null; status: "committed" | "candidate"; origin: "fit" | "restore" | "hair"; note: string; createdAt: number;
  sourceIds: string[]; artifacts: Record<string, string>;
  summary: { status: string; vertices: number; quads: number; triangles: number; mode: string;
    reprojection: { medianPct: number; p95Pct: number; metric: string; yawDeg: number }; timings: Record<string, number>;
    views?: { photo: number; yawDeg: number; medianPct: number }[];
    appearance?: { coverage: number; photos?: number; hair: { cards: number; triangles: number; photoCoverage: number; style?: string; colorFromPhoto?: boolean } | null } | null };
};
export type JobState = "queued" | "running" | "validating" | "succeeded" | "cancel_requested" | "cancelled" | "failed" | "interrupted";
export type Job = {
  id: string; type: "analyze" | "fit_head" | "style_hair" | "export" | "import_body" | "swap_head" | "export_character"; state: JobState; stage: string; progress: number | null; elapsed: number | null; mode: string | null;
  error: ApiProblem | null; outputRefs: { revisionId?: string; candidate?: boolean; artifactId?: string; exportId?: string; reportId?: string; bodyId?: string; characterId?: string } | null;
  sourceIds: string[]; revisionId: string | null; createdAt: number;
};
export type ExportRow = { id: string; revisionId: string; artifactIds: string[]; reportId: string; createdAt: number };
export type ProjectCard = {
  id: string; name: string; purpose: string; retention: string; activeRevision: string | null; pinned: boolean; archived: boolean; createdAt: number;
  updatedAt: number; diskBytes: number; thumbId: string | null; revisionNumber: number | null; missingSources: number; sourceCount: number;
};
export type Role = "head" | "face" | "hair" | "deco" | "keep" | "drop";
export type BodyModel = {
  id: string; name: string; roles: Record<string, Role>; createdAt: number;
  info: { parts: { id: string; name: string; role: Role; triangles: number }[]; triangles: number; rigged: boolean; animations: number };
};
export type HairMode = "natural" | "original" | "head" | "none";
export type SwapOptions = { hair: HairMode; scale: number; up: number; forward: number };
export type Tone = { brightness: number; contrast: number; saturation: number; warmth: number };
export type ToneSet = Partial<Record<"all" | "face" | "hair" | "body", Partial<Tone>>>;
export type Character = {
  id: string; bodyId: string; revisionId: string; options: SwapOptions; tone: ToneSet; packageAt: number | null; packageTone: ToneSet | null; createdAt: number;
  info: { align: { method: string; residualMm: number | null }; hair: HairMode; warnings: { code: string; message: string }[]; suggestedTone: ToneSet; triangles: number; rigged: boolean; animations: number; focus: { center: [number, number, number]; span: number; yaw: number } };
};
export type Project = ProjectCard & { sources: Source[]; revisions: Revision[]; jobs: Job[]; exports: ExportRow[]; bodies: BodyModel[]; characters: Character[] };
export type ApiProblem = { code: string; message: string; action: string; retryable: boolean; traceId?: string; warnings?: string[] };
export type RevisionCheck = { id: string; level: "ok" | "warn" | "error"; title: string; detail: string; target: string | null };

export class ApiError extends Error {
  constructor(public status: number, public problem: ApiProblem) { super(problem.message); }
}

let session: Promise<void> | null = null;
/** 啟動器把權杖放在網址片段；換成 HttpOnly cookie 後立即從網址移除。 */
function ensureSession(): Promise<void> {
  return (session ??= (async () => {
    const m = location.hash.match(/token=([\w-]+)/);
    if (!m) return;
    history.replaceState(null, "", location.pathname + location.search);
    await fetch("/v1/session", { method: "POST", body: JSON.stringify({ token: m[1] }), headers: { "Content-Type": "application/json" } });
  })());
}

export async function api<T = unknown>(path: string, init: { method?: string; body?: unknown; headers?: Record<string, string> } = {}): Promise<T> {
  await ensureSession();
  const form = init.body instanceof FormData;
  let r: Response;
  try {
    r = await fetch("/v1" + path, {
      method: init.method ?? "GET",
      headers: { ...(init.body && !form ? { "Content-Type": "application/json" } : {}), ...init.headers },
      body: form ? (init.body as FormData) : init.body ? JSON.stringify(init.body) : undefined,
    });
  } catch {
    throw new ApiError(0, { code: "offline", message: "連不上本機服務，請確認工作室程式仍在執行。", action: "重試", retryable: true });
  }
  if (r.ok) return (r.status === 204 ? undefined : await r.json()) as T;
  const p = await r.json().catch(() => null);
  throw new ApiError(r.status, p ?? { code: "unknown", message: "服務回應異常。", action: "重試", retryable: true });
}
export const problem = (e: unknown): ApiProblem =>
  e instanceof ApiError ? e.problem : { code: "unknown", message: "發生未預期的錯誤。", action: "重試", retryable: true };

/** 須與 services/api/app.py 的 API_VERSION 相同。 */
export const API_VERSION = 2;
export const MAX_PHOTOS = 5;
/** 可以拿來重建的照片：檢查完成、只選定一張臉、沒有被排除。 */
export const usable = (s: Source) => !s.excluded && !!s.analysis && s.analysis.selected != null && !s.analysis.checks.some((c) => c.status === "error");
export const isActive = (j?: Job | null) => !!j && ["queued", "running", "validating", "cancel_requested"].includes(j.state);
export const useProjects = () => useSWR<ProjectCard[], ApiError>("/projects", api);
export const useProject = (id: string | null) =>
  useSWR<Project, ApiError>(id ? `/projects/${id}` : null, api, { refreshInterval: (p) => (p?.jobs.some(isActive) ? 1500 : 0) });
export const refresh = (id: string) => mutate(`/projects/${id}`);
export const useSystem = () => useSWR<{ samples: string[]; missingWeights: string[]; lowDisk: boolean; platform: string; apiVersion?: number }, ApiError>("/system", api);

export type Live = { state: JobState; stage: string; progress: number | null; seen: string[] };
/** SSE 即時進度；斷線由瀏覽器帶 Last-Event-ID 續接，專案輪詢作為後備。 */
export function useJobEvents(job: Job | null | undefined, projectId: string): Live | null {
  const [live, setLive] = useState<(Live & { id: string }) | null>(null);
  const id = job && isActive(job) ? job.id : null;
  useEffect(() => {
    if (!id) return;
    const es = new EventSource(`/v1/jobs/${id}/events`);
    es.onmessage = (m) => {
      const e = JSON.parse(m.data);
      setLive((p) => ({ id, state: e.state, stage: e.stage, progress: e.progress, seen: [...new Set([...(p?.id === id ? p.seen : []), e.stage])] }));
      if (["succeeded", "failed", "cancelled", "interrupted"].includes(e.state)) {
        es.close();
        refresh(projectId);
      }
    };
    return () => es.close();
  }, [id, projectId]);
  return live && job && live.id === job.id ? live : null;
}

export const bytes = (n: number) => (n >= 1e9 ? `${(n / 1e9).toFixed(1)} GB` : n >= 1e6 ? `${(n / 1e6).toFixed(1)} MB` : `${Math.max(1, Math.round(n / 1e3))} KB`);
export const when = (t: number) => new Date(t * 1000).toLocaleString("zh-TW", { month: "numeric", day: "numeric", hour: "2-digit", minute: "2-digit", hour12: false });
export const vname = (n: number) => `v${String(n).padStart(2, "0")}`;
export const ANGLES: Record<Angle, string> = { front: "正面", left45: "左側 45°", right45: "右側 45°", left90: "左側面", right90: "右側面" };
