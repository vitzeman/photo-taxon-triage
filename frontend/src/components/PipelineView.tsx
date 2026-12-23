import { useCallback, useEffect, useState } from "react";
import {
  Download,
  FolderOpen,
  FolderSearch,
  Loader2,
  Pause,
  Play,
  Square,
  Sparkles,
} from "lucide-react";
import { api } from "../api";
import type {
  ClassifyMode,
  HealthResponse,
  JobRecord,
  JobsResponse,
  TaxonomyResponse,
} from "../types";

interface PipelineViewProps {
  health: HealthResponse | null;
  taxonomy: TaxonomyResponse | null;
  anonymize?: boolean;
  onRefresh: () => void;
  onOpenFolderSwitcher?: () => void;
}

const MODE_LABELS: Record<ClassifyMode, string> = {
  new_only: "New / pending images only",
  unreviewed: "All unreviewed images",
  taxonomy_changed: "New or taxonomy-changed images",
  failed_only: "Failed images only",
  all: "Re-classify all images",
};

function formatDuration(seconds: number | null): string {
  if (seconds === null) return "—";
  if (seconds < 60) return `${Math.round(seconds)}s`;
  const mins = Math.floor(seconds / 60);
  const secs = Math.round(seconds % 60);
  return `${mins}m ${secs}s`;
}

export function PipelineView({
  health,
  taxonomy,
  anonymize = false,
  onRefresh,
  onOpenFolderSwitcher,
}: PipelineViewProps) {
  const [jobsData, setJobsData] = useState<JobsResponse | null>(null);
  const [mode, setMode] = useState<ClassifyMode>("new_only");
  const [selectedQuestions, setSelectedQuestions] = useState<string[]>([]);
  const [busy, setBusy] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);

  const loadJobs = useCallback(async () => {
    try {
      const resp = await api.listJobs();
      setJobsData(resp);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    }
  }, []);

  useEffect(() => {
    void loadJobs();
  }, [loadJobs]);

  useEffect(() => {
    if (!taxonomy) return;
    const validIds = new Set(taxonomy.questions.map((q) => q.id));
    setSelectedQuestions((prev) => {
      const next = prev.filter((id) => validIds.has(id));
      return next.length === prev.length ? prev : next;
    });
  }, [taxonomy]);

  const toggleQuestion = (qId: string) => {
    setSelectedQuestions((prev) =>
      prev.includes(qId) ? prev.filter((id) => id !== qId) : [...prev, qId]
    );
  };

  useEffect(() => {
    if (!jobsData?.active_job) return;
    const timer = window.setInterval(() => {
      void loadJobs();
      onRefresh();
    }, 1500);
    return () => window.clearInterval(timer);
  }, [jobsData?.active_job, loadJobs, onRefresh]);

  const active = jobsData?.active_job ?? null;

  const runAction = async (key: string, fn: () => Promise<unknown>, successMsg?: string) => {
    setBusy(key);
    setError(null);
    setNotice(null);
    try {
      await fn();
      if (successMsg) setNotice(successMsg);
      await loadJobs();
      onRefresh();
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setBusy(null);
    }
  };

  const progressPct = (job: JobRecord) => {
    if (job.total_items <= 0) return 0;
    const done = job.processed_items + job.skipped_items + job.failed_items;
    return Math.min(100, Math.round((done / job.total_items) * 100));
  };

  return (
    <div className="space-y-4">
      {/* Stats Row */}
      <div className="grid grid-cols-2 gap-3 md:grid-cols-5">
        {[
          { label: "Total Indexed", value: health?.stats.total ?? 0, tone: "text-white" },
          { label: "Classified", value: health?.stats.classified ?? 0, tone: "text-emerald-300" },
          { label: "Pending", value: health?.stats.pending ?? 0, tone: "text-amber-300" },
          { label: "Failed", value: health?.stats.failed ?? 0, tone: "text-rose-300" },
          { label: "Reviewed", value: health?.stats.reviewed ?? 0, tone: "text-indigo-300" },
        ].map((card) => (
          <div
            key={card.label}
            className="rounded-xl border border-slate-800 bg-surface-800 px-4 py-3"
          >
            <div className="text-[11px] text-slate-400">{card.label}</div>
            <div className={`mt-1 text-2xl font-semibold ${card.tone}`}>{card.value}</div>
          </div>
        ))}
      </div>

      {error && (
        <div className="rounded-lg border border-rose-500/40 bg-rose-500/10 px-4 py-2 text-xs text-rose-200">
          {error}
        </div>
      )}
      {notice && (
        <div className="rounded-lg border border-emerald-500/40 bg-emerald-500/10 px-4 py-2 text-xs text-emerald-200">
          {notice}
        </div>
      )}

      {/* Action Cards */}
      <div className="grid gap-4 lg:grid-cols-3">
        <div className="rounded-xl border border-slate-800 bg-surface-800 p-4">
          <div className="mb-2 flex items-center gap-2 text-sm font-semibold text-white">
            <FolderSearch className="h-4 w-4 text-cyan-400" />
            Scan Image Directory
          </div>
          <p className="mb-4 text-xs text-slate-400">
            Recursively indexes JPG, PNG, WebP, and HEIC files from{" "}
            <code className="rounded bg-surface-900 px-1 py-0.5 text-[11px] text-slate-300">
              {anonymize ? "/photos/sample_photos" : health?.images_dir ?? "/images"}
            </code>
            , computes SHA-256/SHA-1 hashes, tracks moved files, and caches thumbnails.
          </p>
          <button
            disabled={Boolean(active) || busy !== null}
            onClick={() =>
              void runAction("scan", () => api.startScan(), "Scan job started.")
            }
            className="inline-flex w-full items-center justify-center gap-2 rounded-md bg-cyan-600 px-3 py-2 text-xs font-medium text-white transition hover:bg-cyan-500 disabled:opacity-40"
          >
            {busy === "scan" ? (
              <Loader2 className="h-3.5 w-3.5 animate-spin" />
            ) : (
              <FolderSearch className="h-3.5 w-3.5" />
            )}
            Start Scan
          </button>
        </div>

        <div className="rounded-xl border border-slate-800 bg-surface-800 p-4">
          <div className="mb-2 flex items-center gap-2 text-sm font-semibold text-white">
            <Sparkles className="h-4 w-4 text-indigo-400" />
            Run Clef-Flash Classification
          </div>
          <p className="mb-3 text-xs text-slate-400">
            Evaluates all or selected YAML questions via Ollama{" "}
            <code className="rounded bg-surface-900 px-1 py-0.5 text-[11px] text-slate-300">
              /v1/systemone
            </code>
            . Existing predictions on other questions and manual overrides are preserved.
          </p>
          <select
            value={mode}
            onChange={(e) => setMode(e.target.value as ClassifyMode)}
            className="mb-3 w-full rounded-md border border-slate-700 bg-surface-900 px-2.5 py-1.5 text-xs text-slate-100 focus:border-indigo-500 focus:outline-none"
          >
            {Object.entries(MODE_LABELS).map(([k, label]) => (
              <option key={k} value={k}>
                {label}
              </option>
            ))}
          </select>
          {taxonomy && taxonomy.questions.length > 0 && (
            <div className="mb-3">
              <div className="mb-1.5 flex items-center justify-between text-[11px] text-slate-400">
                <span>Target questions</span>
                {selectedQuestions.length > 0 && (
                  <button
                    type="button"
                    onClick={() => setSelectedQuestions([])}
                    className="text-indigo-300 hover:text-indigo-200"
                  >
                    Use all
                  </button>
                )}
              </div>
              <div className="flex flex-wrap gap-1.5">
                <button
                  type="button"
                  onClick={() => setSelectedQuestions([])}
                  className={`rounded-md border px-2 py-1 text-[10px] font-medium transition ${
                    selectedQuestions.length === 0
                      ? "border-indigo-400 bg-indigo-500/25 text-indigo-100"
                      : "border-slate-700 bg-surface-900 text-slate-400 hover:border-slate-500 hover:text-slate-200"
                  }`}
                >
                  All questions
                </button>
                {taxonomy.questions.map((q) => {
                  const isSelected = selectedQuestions.includes(q.id);
                  const missing = health?.stats.question_missing_counts?.[q.id] ?? 0;
                  const titleText = q.when_description
                    ? `id: ${q.id} (${q.type}) · runs when ${q.when_description}`
                    : `id: ${q.id} (${q.type})`;
                  return (
                    <button
                      key={q.id}
                      type="button"
                      onClick={() => toggleQuestion(q.id)}
                      title={titleText}
                      className={`inline-flex items-center gap-1 rounded-md border px-2 py-1 text-[10px] font-medium transition ${
                        isSelected
                          ? "border-indigo-400 bg-indigo-500/25 text-indigo-100"
                          : missing > 0
                          ? "border-amber-500/40 bg-amber-500/10 text-amber-200 hover:border-amber-400/70"
                          : "border-slate-700 bg-surface-900 text-slate-300 hover:border-slate-500"
                      }`}
                    >
                      <span>{q.when_description ? `↳ ${q.title}` : q.title}</span>
                      {missing > 0 && (
                        <span className="rounded bg-amber-500/25 px-1 py-0.2 text-[9px] font-semibold text-amber-100">
                          {missing} missing
                        </span>
                      )}
                    </button>
                  );
                })}
              </div>
            </div>
          )}
          <button
            disabled={Boolean(active) || busy !== null}
            onClick={() => {
              const scope =
                selectedQuestions.length > 0
                  ? `${selectedQuestions.length} selected question(s)`
                  : "all questions";
              void runAction(
                "classify",
                () => api.startClassify(mode, selectedQuestions),
                `Classification job started (${mode}, ${scope}).`
              );
            }}
            className="inline-flex w-full items-center justify-center gap-2 rounded-md bg-indigo-500 px-3 py-2 text-xs font-medium text-white transition hover:bg-indigo-400 disabled:opacity-40"
          >
            {busy === "classify" ? (
              <Loader2 className="h-3.5 w-3.5 animate-spin" />
            ) : (
              <Sparkles className="h-3.5 w-3.5" />
            )}
            {selectedQuestions.length === 1
              ? `Classify "${selectedQuestions[0]}"`
              : selectedQuestions.length > 1
              ? `Classify ${selectedQuestions.length} Questions`
              : "Start Classification"}
          </button>
        </div>

        <div className="rounded-xl border border-slate-800 bg-surface-800 p-4">
          <div className="mb-2 flex items-center justify-between">
            <span className="text-sm font-semibold text-white">Ollama Backend</span>
            <span
              className={`rounded-full px-2 py-0.5 text-[10px] font-medium ${
                health?.backend.ok && health.backend.model_ready
                  ? "bg-emerald-500/15 text-emerald-300"
                  : health?.backend.ok
                  ? "bg-amber-500/15 text-amber-300"
                  : "bg-rose-500/15 text-rose-300"
              }`}
            >
              {health?.backend.ok && health.backend.model_ready
                ? "Ready"
                : health?.backend.ok
                ? "Model Missing"
                : "Offline"}
            </span>
          </div>
          <p className="mb-2 text-xs text-slate-400">{health?.backend.detail ?? "Checking..."}</p>
          <div className="mb-4 space-y-1 text-[11px] text-slate-400">
            <div>
              Endpoint:{" "}
              <code className="text-slate-300">{health?.backend.base_url ?? "—"}</code>
            </div>
            <div>
              Model: <code className="text-slate-300">{health?.backend.model ?? "—"}</code>
            </div>
          </div>
          <button
            disabled={!health?.backend.ok || busy !== null}
            onClick={() =>
              void runAction(
                "pull",
                () => api.pullModel(),
                `Pulled model '${health?.backend.model ?? "clef-flash"}'.`
              )
            }
            className="inline-flex w-full items-center justify-center gap-2 rounded-md border border-slate-700 bg-surface-700 px-3 py-2 text-xs font-medium text-slate-100 transition hover:bg-surface-600 disabled:opacity-40"
          >
            {busy === "pull" ? (
              <Loader2 className="h-3.5 w-3.5 animate-spin" />
            ) : (
              <Download className="h-3.5 w-3.5" />
            )}
            Pull {health?.backend.model ?? "clef-flash"}
          </button>
        </div>
      </div>

      {/* Active Job Panel */}
      {active && (
        <div className="rounded-xl border border-indigo-500/40 bg-indigo-500/10 p-4">
          <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-2">
              <Loader2
                className={`h-4 w-4 text-indigo-300 ${
                  active.status === "paused" ? "" : "animate-spin"
                }`}
              />
              <span className="text-sm font-semibold text-white">
                Active {active.job_type} job #{active.id}
                {active.mode ? ` (${active.mode})` : ""}
                {active.question_ids && active.question_ids.length > 0
                  ? ` · ${active.question_ids.join(", ")}`
                  : ""}
              </span>
              <span className="rounded bg-indigo-500/30 px-2 py-0.5 text-[10px] uppercase text-indigo-100">
                {active.status}
              </span>
            </div>

            <div className="flex items-center gap-1.5">
              {active.status === "paused" ? (
                <button
                  onClick={() => void runAction("resume", () => api.resumeJob(active.id))}
                  className="inline-flex items-center gap-1 rounded border border-emerald-500/50 bg-emerald-500/20 px-2.5 py-1 text-xs text-emerald-200 hover:bg-emerald-500/30"
                >
                  <Play className="h-3 w-3" /> Resume
                </button>
              ) : (
                <button
                  onClick={() => void runAction("pause", () => api.pauseJob(active.id))}
                  className="inline-flex items-center gap-1 rounded border border-amber-500/50 bg-amber-500/20 px-2.5 py-1 text-xs text-amber-200 hover:bg-amber-500/30"
                >
                  <Pause className="h-3 w-3" /> Pause
                </button>
              )}
              <button
                onClick={() => void runAction("cancel", () => api.cancelJob(active.id))}
                className="inline-flex items-center gap-1 rounded border border-rose-500/50 bg-rose-500/20 px-2.5 py-1 text-xs text-rose-200 hover:bg-rose-500/30"
              >
                <Square className="h-3 w-3" /> Cancel
              </button>
            </div>
          </div>

          <div className="mb-2 h-2 w-full overflow-hidden rounded-full bg-surface-900">
            <div
              className="h-full rounded-full bg-indigo-400 transition-all"
              style={{ width: `${progressPct(active)}%` }}
            />
          </div>

          <div className="flex flex-wrap items-center justify-between gap-2 text-xs text-slate-300">
            <span>
              Processed: {active.processed_items} · Skipped: {active.skipped_items} · Failed:{" "}
              {active.failed_items} / {active.total_items} ({progressPct(active)}%)
            </span>
            <span>
              Speed: {active.items_per_second ?? "—"} img/s · ETA:{" "}
              {formatDuration(active.eta_seconds)}
            </span>
          </div>
          {active.current_item && (
            <div className="mt-1 truncate text-[11px] text-slate-400">
              Current: {anonymize ? "IMG_0042.jpg" : active.current_item}
            </div>
          )}
        </div>
      )}

      {/* Active Dataset Isolation Info */}
      {health?.dataset && (
        <div className="rounded-xl border border-slate-800 bg-surface-800 px-4 py-3 text-xs">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex flex-wrap items-center gap-2">
              <span className="font-semibold text-white">Active Dataset:</span>
              <code className="rounded bg-surface-900 px-2 py-0.5 text-indigo-300">
                {anonymize ? "sample_photos-demo" : health.dataset.id}
              </code>
              <span className="text-slate-400">
                ({anonymize ? "/photos/sample_photos" : health.dataset.source_dir})
              </span>
            </div>
            <div className="flex items-center gap-2">
              <span className="hidden font-mono text-[11px] text-slate-500 xl:inline">
                {anonymize
                  ? "sqlite:////data/datasets/sample_photos-demo.db"
                  : health.dataset.database_url}
              </span>
              {onOpenFolderSwitcher && health.dataset.can_switch_folders !== false && (
                <button
                  onClick={onOpenFolderSwitcher}
                  className="inline-flex items-center gap-1.5 rounded-md border border-slate-700 bg-surface-700 px-2.5 py-1 text-[11px] font-medium text-slate-100 transition hover:bg-surface-600"
                >
                  <FolderOpen className="h-3.5 w-3.5 text-amber-300/90" />
                  Switch Folder...
                </button>
              )}
            </div>
          </div>
          {health.dataset.saved_datasets.length > 1 && (
            <div className="mt-2.5 flex flex-wrap items-center gap-1.5 border-t border-slate-800 pt-2">
              <span className="text-[11px] text-slate-400">Isolated databases on disk:</span>
              {health.dataset.saved_datasets.map((ds, idx) => (
                <span
                  key={ds.dataset_id}
                  title={
                    anonymize
                      ? `Dataset ${idx + 1} (${Math.round(ds.size_bytes / 1024)} KB)`
                      : `${ds.db_path} (${Math.round(ds.size_bytes / 1024)} KB)`
                  }
                  className={`rounded border px-2 py-0.5 font-mono text-[10px] ${
                    ds.is_active
                      ? "border-indigo-500/50 bg-indigo-500/15 text-indigo-200"
                      : "border-slate-700 bg-surface-900 text-slate-400"
                  }`}
                >
                  {anonymize ? `dataset_${idx + 1}` : ds.dataset_id}
                  {ds.is_active ? " (active)" : ""}
                </span>
              ))}
            </div>
          )}
        </div>
      )}

      {/* Job History Table */}
      <div className="overflow-hidden rounded-xl border border-slate-800 bg-surface-800">
        <div className="border-b border-slate-800 px-4 py-3 text-xs font-semibold uppercase tracking-wider text-slate-300">
          Recent Jobs
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead className="border-b border-slate-800 bg-surface-900/60 text-[11px] text-slate-400">
              <tr>
                <th className="px-4 py-2">ID</th>
                <th className="px-4 py-2">Type</th>
                <th className="px-4 py-2">Mode</th>
                <th className="px-4 py-2">Status</th>
                <th className="px-4 py-2">Progress</th>
                <th className="px-4 py-2">Elapsed</th>
                <th className="px-4 py-2">Errors</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/80 text-slate-300">
              {jobsData?.jobs.length ? (
                jobsData.jobs.map((job) => (
                  <tr key={job.id} className="hover:bg-surface-700/40">
                    <td className="px-4 py-2 font-mono text-[11px]">#{job.id}</td>
                    <td className="px-4 py-2 capitalize">{job.job_type}</td>
                    <td className="px-4 py-2 text-slate-400">{job.mode ?? "—"}</td>
                    <td className="px-4 py-2">
                      <div className="flex items-center gap-2">
                        <span
                          className={`rounded px-1.5 py-0.5 text-[10px] uppercase ${
                            job.status === "completed"
                              ? "bg-emerald-500/15 text-emerald-300"
                              : job.status === "failed"
                              ? "bg-rose-500/15 text-rose-300"
                              : job.status === "cancelled"
                              ? "bg-slate-600/30 text-slate-300"
                              : "bg-indigo-500/20 text-indigo-200"
                          }`}
                        >
                          {job.status}
                        </span>
                        {(job.status === "running" || job.status === "paused") && (
                          <button
                            type="button"
                            disabled={busy !== null}
                            onClick={() =>
                              void runAction(
                                `cancel-${job.id}`,
                                () => api.cancelJob(job.id),
                                `Stopped job #${job.id}.`
                              )
                            }
                            className="inline-flex items-center gap-1 rounded border border-rose-500/40 bg-rose-500/15 px-1.5 py-0.5 text-[10px] font-medium text-rose-200 hover:bg-rose-500/25 disabled:opacity-40"
                            title="Stop or dismiss this job"
                          >
                            <Square className="h-2.5 w-2.5" />
                            Stop
                          </button>
                        )}
                      </div>
                    </td>
                    <td className="px-4 py-2 font-mono text-[11px]">
                      {job.processed_items}/{job.total_items}
                      {job.failed_items > 0 && (
                        <span className="ml-1.5 text-rose-300">({job.failed_items} err)</span>
                      )}
                    </td>
                    <td className="px-4 py-2 text-slate-400">
                      {formatDuration(job.elapsed_seconds)}
                    </td>
                    <td className="max-w-xs px-4 py-2 text-[11px]">
                      {job.errors.length === 0 ? (
                        <span className="text-slate-500">None</span>
                      ) : (
                        <details>
                          <summary className="cursor-pointer text-rose-300">
                            {job.errors.length} error(s)
                          </summary>
                          <ul className="mt-1 space-y-1 text-[10px] text-rose-200">
                            {job.errors.slice(0, 10).map((e, i) => (
                              <li key={i} className="break-words">
                                <strong>{e.path || "job"}:</strong> {e.error}
                              </li>
                            ))}
                          </ul>
                        </details>
                      )}
                    </td>
                  </tr>
                ))
              ) : (
                <tr>
                  <td colSpan={7} className="px-4 py-8 text-center text-slate-500">
                    No jobs have run yet.
                  </td>
                </tr>
              )}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}
