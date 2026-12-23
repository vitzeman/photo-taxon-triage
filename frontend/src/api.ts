import type {
  ClassifyMode,
  FolderBrowserResponse,
  FolderSelectResponse,
  HealthResponse,
  ImageDetail,
  ImageListResponse,
  JobRecord,
  JobsResponse,
  TaxonomyResponse,
  XmpExportOptionsPayload,
  XmpWriteResponse,
} from "./types";

async function requestJson<T>(url: string, init?: RequestInit): Promise<T> {
  const response = await fetch(url, {
    headers: {
      "Content-Type": "application/json",
      ...(init?.headers ?? {}),
    },
    ...init,
  });
  if (!response.ok) {
    let detail = `Request failed (${response.status})`;
    try {
      const data = (await response.json()) as { detail?: string };
      if (data.detail) detail = data.detail;
    } catch {
      // keep fallback message
    }
    throw new Error(detail);
  }
  return (await response.json()) as T;
}

export const api = {
  getHealth: () => requestJson<HealthResponse>("/api/health"),
  pullModel: () => requestJson<{ status: string; model: string }>("/api/ollama/pull", { method: "POST" }),
  getTaxonomy: () => requestJson<TaxonomyResponse>("/api/taxonomy"),
  reloadTaxonomy: () => requestJson<TaxonomyResponse>("/api/taxonomy/reload", { method: "POST" }),
  getTaxonomyMermaid: async (params: {
    direction: "LR" | "TD";
    relationsOnly: boolean;
    format?: "mmd" | "md";
  }): Promise<string> => {
    const query = new URLSearchParams({
      direction: params.direction,
      relations_only: String(params.relationsOnly),
      format: params.format ?? "mmd",
    });
    const response = await fetch(`/api/taxonomy/mermaid?${query.toString()}`);
    if (!response.ok) {
      let detail = `Request failed (${response.status})`;
      try {
        const data = (await response.json()) as { detail?: string };
        if (data.detail) detail = data.detail;
      } catch {
        // keep fallback message
      }
      throw new Error(detail);
    }
    return response.text();
  },

  listImages: (params: {
    search?: string;
    status?: string;
    reviewed?: string;
    questionId?: string;
    answerId?: string;
    minConfidence?: string;
    page?: number;
    pageSize?: number;
  }) => {
    const query = new URLSearchParams();
    if (params.search?.trim()) query.set("search", params.search.trim());
    if (params.status && params.status !== "all") query.set("status", params.status);
    if (params.reviewed === "true" || params.reviewed === "false") {
      query.set("reviewed", params.reviewed);
    }
    if (params.questionId) query.set("question_id", params.questionId);
    if (params.answerId) query.set("answer_id", params.answerId);
    if (params.minConfidence) query.set("min_confidence", params.minConfidence);
    query.set("page", String(params.page ?? 1));
    query.set("page_size", String(params.pageSize ?? 20));
    return requestJson<ImageListResponse>(`/api/images?${query.toString()}`);
  },

  getImage: (id: number) => requestJson<ImageDetail>(`/api/images/${id}`),

  updateOverride: (imageId: number, questionId: string, selectedAnswers: string[]) =>
    requestJson<ImageDetail>(`/api/images/${imageId}/overrides`, {
      method: "PUT",
      body: JSON.stringify({
        question_id: questionId,
        selected_answers: selectedAnswers,
      }),
    }),

  resetOverrides: (imageId: number, questionId?: string) => {
    const query = questionId ? `?question_id=${encodeURIComponent(questionId)}` : "";
    return requestJson<ImageDetail>(`/api/images/${imageId}/overrides${query}`, {
      method: "DELETE",
    });
  },

  setReviewed: (imageId: number, reviewed: boolean) =>
    requestJson<ImageDetail>(`/api/images/${imageId}/review`, {
      method: "POST",
      body: JSON.stringify({ reviewed }),
    }),

  reclassifyImage: (imageId: number, questionIds?: string[]) =>
    requestJson<ImageDetail>(`/api/images/${imageId}/reclassify`, {
      method: "POST",
      ...(questionIds && questionIds.length > 0
        ? { body: JSON.stringify({ question_ids: questionIds }) }
        : {}),
    }),

  startScan: () => requestJson<JobRecord>("/api/jobs/scan", { method: "POST" }),

  startClassify: (mode: ClassifyMode, questionIds?: string[]) =>
    requestJson<JobRecord>("/api/jobs/classify", {
      method: "POST",
      body: JSON.stringify({
        mode,
        question_ids: questionIds && questionIds.length > 0 ? questionIds : null,
      }),
    }),

  listJobs: () => requestJson<JobsResponse>("/api/jobs"),
  pauseJob: (id: number) => requestJson<JobRecord>(`/api/jobs/${id}/pause`, { method: "POST" }),
  resumeJob: (id: number) => requestJson<JobRecord>(`/api/jobs/${id}/resume`, { method: "POST" }),
  cancelJob: (id: number) => requestJson<JobRecord>(`/api/jobs/${id}/cancel`, { method: "POST" }),

  browseFolders: (parent = "") => {
    const query = parent ? `?parent=${encodeURIComponent(parent)}` : "";
    return requestJson<FolderBrowserResponse>(`/api/folders${query}`);
  },
  selectFolder: (subpath: string, autoScan: boolean) =>
    requestJson<FolderSelectResponse>("/api/folders/select", {
      method: "POST",
      body: JSON.stringify({ subpath, auto_scan: autoScan }),
    }),

  buildXmpExportZipUrl: (opts: XmpExportOptionsPayload) => {
    const query = new URLSearchParams({
      format: "xmp",
      tag_prefix: opts.tag_prefix,
      only_reviewed: String(opts.only_reviewed),
      include_rating: String(opts.include_rating),
      overwrite: String(opts.overwrite),
    });
    return `/api/export?${query.toString()}`;
  },

  writeXmpSidecars: (opts: XmpExportOptionsPayload) =>
    requestJson<XmpWriteResponse>("/api/export/xmp", {
      method: "POST",
      body: JSON.stringify(opts),
    }),
};
