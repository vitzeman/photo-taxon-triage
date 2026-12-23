import { useCallback, useEffect, useState } from "react";
import {
  CheckCircle2,
  ChevronLeft,
  ChevronRight,
  Edit3,
  Eye,
  EyeOff,
  Loader2,
  RefreshCw,
  RotateCcw,
  X,
} from "lucide-react";
import { anonymizeFilename, anonymizeRelativePath } from "../anonymize";
import { api } from "../api";
import type { EffectiveQuestionResult, ImageDetail, QuestionSpec, TaxonomyResponse } from "../types";

interface ImageDetailModalProps {
  imageId: number;
  matchingIds: number[];
  taxonomy: TaxonomyResponse;
  anonymize?: boolean;
  onToggleAnonymize?: () => void;
  onClose: () => void;
  onSelectImage: (nextId: number) => void;
  onUpdated: (detail: ImageDetail) => void;
}

function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

export function ImageDetailModal({
  imageId,
  matchingIds,
  taxonomy,
  anonymize = false,
  onToggleAnonymize,
  onClose,
  onSelectImage,
  onUpdated,
}: ImageDetailModalProps) {
  const [detail, setDetail] = useState<ImageDetail | null>(null);
  const [loading, setLoading] = useState(true);
  const [savingKey, setSavingKey] = useState<string | null>(null);
  const [reclassifyingKey, setReclassifyingKey] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  const loadDetail = useCallback(async () => {
    setLoading(true);
    try {
      const resp = await api.getImage(imageId);
      setDetail(resp);
      setError(null);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setLoading(false);
    }
  }, [imageId]);

  useEffect(() => {
    void loadDetail();
  }, [loadDetail]);

  const idx = matchingIds.indexOf(imageId);
  const prevId = idx > 0 ? matchingIds[idx - 1] : null;
  const nextId = idx >= 0 && idx < matchingIds.length - 1 ? matchingIds[idx + 1] : null;

  const toggleReview = useCallback(async () => {
    if (!detail) return;
    setSavingKey("review");
    try {
      const updated = await api.setReviewed(detail.id, !detail.reviewed);
      setDetail(updated);
      onUpdated(updated);
      setError(null);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setSavingKey(null);
    }
  }, [detail, onUpdated]);

  // Keyboard navigation: Left/Right arrows, Escape, and R to toggle reviewed.
  useEffect(() => {
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.target instanceof HTMLInputElement || event.target instanceof HTMLTextAreaElement) {
        return;
      }
      if (event.key === "Escape") {
        onClose();
      } else if (event.key === "ArrowLeft" && prevId !== null) {
        onSelectImage(prevId);
      } else if (event.key === "ArrowRight" && nextId !== null) {
        onSelectImage(nextId);
      } else if (event.key.toLowerCase() === "r") {
        void toggleReview();
      } else if (event.key.toLowerCase() === "a" && onToggleAnonymize) {
        onToggleAnonymize();
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [onClose, prevId, nextId, onSelectImage, toggleReview, onToggleAnonymize]);

  const saveQuestion = async (questionId: string, selectedAnswers: string[]) => {
    if (!detail) return;
    setSavingKey(questionId);
    try {
      const updated = await api.updateOverride(detail.id, questionId, selectedAnswers);
      setDetail(updated);
      onUpdated(updated);
      setError(null);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setSavingKey(null);
    }
  };

  const resetQuestion = async (questionId?: string) => {
    if (!detail) return;
    setSavingKey(questionId ?? "reset-all");
    try {
      const updated = await api.resetOverrides(detail.id, questionId);
      setDetail(updated);
      onUpdated(updated);
      setError(null);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setSavingKey(null);
    }
  };

  const handleReclassify = async (questionId?: string) => {
    if (!detail) return;
    setReclassifyingKey(questionId ?? "__all__");
    try {
      const updated = await api.reclassifyImage(
        detail.id,
        questionId ? [questionId] : undefined
      );
      setDetail(updated);
      onUpdated(updated);
      setError(null);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setReclassifyingKey(null);
    }
  };

  const hasAnyOverride = detail
    ? Object.values(detail.classifications).some((cls) => cls.has_override)
    : false;

  const renderQuestionEditor = (q: QuestionSpec, cls: EffectiveQuestionResult | undefined) => {
    const busy = savingKey === q.id;
    const answerMap = new Map(cls?.answers.map((a) => [a.answer_id, a]) ?? []);

    if (cls?.skipped) {
      const reason = cls.skip_reason ?? q.when_description ?? "parent condition";
      return (
        <div
          key={q.id}
          className="rounded-lg border border-slate-800/70 bg-surface-900/40 px-3 py-2.5 opacity-75"
        >
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-2">
              <h3 className="text-xs font-semibold text-slate-300">{q.title}</h3>
              <span className="rounded bg-surface-700/70 px-1.5 py-0.5 text-[10px] uppercase tracking-wide text-slate-400">
                {q.type}
              </span>
            </div>
            <span className="rounded border border-slate-700 bg-surface-800 px-1.5 py-0.5 text-[10px] text-slate-400">
              Skipped (requires {reason})
            </span>
          </div>
          {cls.effective_answers.length > 0 && (
            <div className="mt-1.5 flex items-center gap-1.5 text-[10px] text-slate-400">
              <span className="rounded border border-slate-700/80 bg-surface-800 px-1.5 py-0.5 font-mono text-slate-300">
                Default: {cls.effective_answers.join(", ")}
              </span>
            </div>
          )}
        </div>
      );
    }

    const isPendingFollowUp =
      Boolean(q.when_description) &&
      (cls?.ai_answers.length ?? 0) === 0 &&
      !(cls?.answers.some((a) => a.probability !== null) ?? false);

    return (
      <div
        key={q.id}
        className="rounded-lg border border-slate-800 bg-surface-900/70 p-3"
      >
        <div className="mb-2 flex items-start justify-between gap-2">
          <div>
            <div className="flex flex-wrap items-center gap-2">
              <h3 className="text-xs font-semibold text-white">{q.title}</h3>
              <span className="rounded bg-surface-700 px-1.5 py-0.5 text-[10px] uppercase tracking-wide text-slate-400">
                {q.type}
              </span>
              {cls?.has_override && (
                <span className="inline-flex items-center gap-1 rounded bg-amber-500/20 px-1.5 py-0.5 text-[10px] text-amber-300">
                  <Edit3 className="h-2.5 w-2.5" /> Edited
                </span>
              )}
            </div>
            {q.when_description && (
              <div className="mt-0.5 text-[10px] text-indigo-300/80">
                ↳ Follow-up · {q.when_description}
              </div>
            )}
            <p className="mt-0.5 text-[11px] text-slate-400">{q.instructions}</p>
          </div>

          <div className="flex shrink-0 items-center gap-1">
            {isPendingFollowUp && (
              <span className="rounded bg-amber-500/15 px-1.5 py-0.5 text-[9px] text-amber-300">
                Pending — click refresh to classify
              </span>
            )}
            <button
              disabled={!detail || reclassifyingKey !== null}
              onClick={() => void handleReclassify(q.id)}
              className="inline-flex shrink-0 items-center rounded border border-slate-700 p-1 text-slate-300 hover:bg-surface-700 hover:text-white disabled:opacity-40"
              title="Re-classify only this question (preserves manual edits)"
            >
              {reclassifyingKey === q.id ? (
                <Loader2 className="h-3 w-3 animate-spin" />
              ) : (
                <RefreshCw className="h-3 w-3" />
              )}
            </button>
            {cls?.has_override && (
              <button
                disabled={busy}
                onClick={() => void resetQuestion(q.id)}
                className="inline-flex shrink-0 items-center gap-1 rounded border border-slate-700 px-1.5 py-0.5 text-[10px] text-slate-300 hover:bg-surface-700"
                title="Reset this question to AI prediction"
              >
                <RotateCcw className="h-2.5 w-2.5" /> Reset
              </button>
            )}
          </div>
        </div>

        {q.type === "boolean" ? (
          (() => {
            const ans = answerMap.get("true");
            const effTrue = cls?.effective_answers[0] === "true";
            const prob = ans?.probability ?? null;
            const threshold = ans?.threshold ?? taxonomy.default_threshold;
            return (
              <div className="space-y-2">
                <div className="flex items-center gap-2">
                  <button
                    disabled={busy}
                    onClick={() => void saveQuestion(q.id, ["true"])}
                    className={`flex-1 rounded-md border px-2.5 py-1.5 text-xs font-medium transition ${
                      effTrue
                        ? "border-rose-500 bg-rose-500/20 text-rose-200"
                        : "border-slate-700 bg-surface-800 text-slate-400 hover:border-slate-500"
                    }`}
                  >
                    Yes (true)
                  </button>
                  <button
                    disabled={busy}
                    onClick={() => void saveQuestion(q.id, ["false"])}
                    className={`flex-1 rounded-md border px-2.5 py-1.5 text-xs font-medium transition ${
                      !effTrue && cls?.effective_answers.length
                        ? "border-emerald-500 bg-emerald-500/20 text-emerald-200"
                        : "border-slate-700 bg-surface-800 text-slate-400 hover:border-slate-500"
                    }`}
                  >
                    No (false)
                  </button>
                </div>
                {prob !== null && (
                  <ProbabilityBar probability={prob} threshold={threshold} label="AI P(yes)" />
                )}
              </div>
            );
          })()
        ) : (
          <div className="space-y-1.5">
            {q.options.map((opt) => {
              const ans = answerMap.get(opt.id);
              const isSelected = cls?.effective_answers.includes(opt.id) ?? false;
              const prob = ans?.probability ?? null;
              const threshold = q.type === "multilabel" ? ans?.threshold ?? null : null;

              const onClick = () => {
                if (q.type === "multilabel") {
                  const current = new Set(cls?.effective_answers ?? []);
                  if (current.has(opt.id)) {
                    current.delete(opt.id);
                  } else {
                    current.add(opt.id);
                  }
                  void saveQuestion(q.id, Array.from(current));
                } else {
                  void saveQuestion(q.id, [opt.id]);
                }
              };

              return (
                <button
                  key={opt.id}
                  disabled={busy}
                  onClick={onClick}
                  className={`w-full rounded-md border px-2.5 py-1.5 text-left transition ${
                    isSelected
                      ? "border-indigo-500 bg-indigo-500/20 text-indigo-100"
                      : "border-slate-800 bg-surface-800/80 text-slate-300 hover:border-slate-600"
                  }`}
                >
                  <div className="flex items-center justify-between gap-2 text-[11px]">
                    <span className="font-medium">
                      {opt.id}
                      {ans?.ai_predicted && (
                        <span className="ml-1.5 rounded bg-slate-700/80 px-1 py-0.5 text-[9px] font-normal uppercase text-slate-300">
                          AI
                        </span>
                      )}
                    </span>
                    <span className="font-mono text-[10px] text-slate-400">
                      {prob !== null ? `${Math.round(prob * 100)}%` : "—"}
                    </span>
                  </div>
                  {prob !== null && (
                    <div className="mt-1">
                      <ProbabilityBar probability={prob} threshold={threshold} />
                    </div>
                  )}
                  <div className="mt-0.5 truncate text-[10px] text-slate-500">
                    {opt.description}
                  </div>
                </button>
              );
            })}
          </div>
        )}
      </div>
    );
  };

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/80 p-3 backdrop-blur-sm"
      onClick={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
    >
      <div className="flex h-[92vh] w-full max-w-[1440px] flex-col overflow-hidden rounded-2xl border border-slate-700 bg-surface-800 shadow-2xl lg:flex-row">
        {/* Left: Full Image Viewer */}
        <div className="relative flex flex-1 flex-col bg-surface-900">
          <div className="flex items-center justify-between border-b border-slate-800 px-4 py-2.5 text-xs">
            <div className="min-w-0">
              <div className="truncate font-semibold text-white">
                {detail
                  ? anonymize
                    ? anonymizeFilename(detail.id, detail.filename)
                    : detail.filename
                  : `Image #${imageId}`}
              </div>
              <div className="truncate text-[11px] text-slate-400">
                {detail
                  ? anonymize
                    ? anonymizeRelativePath(detail.id, detail.filename)
                    : detail.relative_path
                  : ""}
              </div>
            </div>
            <div className="ml-3 flex items-center gap-1.5">
              {onToggleAnonymize && (
                <button
                  onClick={onToggleAnonymize}
                  aria-pressed={anonymize}
                  title={anonymize ? "Show unblurred image (A)" : "Anonymize preview (A)"}
                  className={`mr-1 rounded border p-1.5 transition ${
                    anonymize
                      ? "border-amber-500/50 bg-amber-500/15 text-amber-200 hover:bg-amber-500/25"
                      : "border-slate-700 bg-surface-800 text-slate-300 hover:bg-surface-700 hover:text-white"
                  }`}
                >
                  {anonymize ? <EyeOff className="h-4 w-4" /> : <Eye className="h-4 w-4" />}
                </button>
              )}
              <button
                disabled={prevId === null}
                onClick={() => prevId !== null && onSelectImage(prevId)}
                className="rounded border border-slate-700 bg-surface-800 p-1.5 text-slate-200 disabled:opacity-30"
                title="Previous image (←)"
              >
                <ChevronLeft className="h-4 w-4" />
              </button>
              {idx >= 0 && (
                <span className="min-w-[60px] text-center text-[11px] text-slate-400">
                  {idx + 1} / {matchingIds.length}
                </span>
              )}
              <button
                disabled={nextId === null}
                onClick={() => nextId !== null && onSelectImage(nextId)}
                className="rounded border border-slate-700 bg-surface-800 p-1.5 text-slate-200 disabled:opacity-30"
                title="Next image (→)"
              >
                <ChevronRight className="h-4 w-4" />
              </button>
              <button
                onClick={onClose}
                className="ml-2 rounded border border-slate-700 bg-surface-800 p-1.5 text-slate-300 hover:bg-surface-700 hover:text-white"
                title="Close (Esc)"
              >
                <X className="h-4 w-4" />
              </button>
            </div>
          </div>

          <div className="flex flex-1 items-center justify-center overflow-hidden p-4">
            {loading && detail?.id !== imageId ? (
              <Loader2 className="h-8 w-8 animate-spin text-indigo-400" />
            ) : (
              detail &&
              (anonymize ? (
                <div className="max-h-full max-w-full overflow-hidden rounded-lg shadow-lg">
                  <img
                    key={detail.file_url}
                    src={detail.file_url}
                    alt={anonymizeFilename(detail.id, detail.filename)}
                    className="max-h-[calc(92vh-7rem)] max-w-full scale-105 select-none object-contain blur-2xl"
                  />
                </div>
              ) : (
                <img
                  key={detail.file_url}
                  src={detail.file_url}
                  alt={detail.filename}
                  className="max-h-full max-w-full rounded-lg object-contain shadow-lg"
                />
              ))
            )}
          </div>

          {detail && (
            <div className="flex flex-wrap items-center gap-x-4 gap-y-1 border-t border-slate-800 px-4 py-2 text-[11px] text-slate-400">
              <span>
                {detail.width} × {detail.height}
              </span>
              <span>{formatBytes(detail.file_size)}</span>
              <span>{detail.mime_type}</span>
              <span>Status: {detail.status}</span>
              {detail.model_name && <span>Model: {detail.model_name}</span>}
              <span className="font-mono text-[10px] text-slate-500" title={detail.sha256}>
                sha256:{detail.sha256.slice(0, 12)}
              </span>
            </div>
          )}
        </div>

        {/* Right: Multi-question Classification Inspector */}
        <div className="flex w-full flex-col border-t border-slate-800 bg-surface-800 lg:w-[430px] lg:border-l lg:border-t-0">
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-800 px-4 py-3">
            <div className="flex items-center gap-2">
              <button
                disabled={!detail || savingKey === "review"}
                onClick={() => void toggleReview()}
                className={`inline-flex items-center gap-1.5 rounded-md border px-2.5 py-1.5 text-xs font-medium transition ${
                  detail?.reviewed
                    ? "border-emerald-500 bg-emerald-500/20 text-emerald-200"
                    : "border-slate-700 bg-surface-900 text-slate-300 hover:border-slate-500"
                }`}
                title="Shortcut: R"
              >
                <CheckCircle2 className="h-3.5 w-3.5" />
                {detail?.reviewed ? "Reviewed" : "Mark Reviewed"}
              </button>

              <button
                disabled={!detail || reclassifyingKey !== null}
                onClick={() => void handleReclassify()}
                className="inline-flex items-center gap-1.5 rounded-md border border-slate-700 bg-surface-900 px-2.5 py-1.5 text-xs text-slate-200 hover:bg-surface-700 disabled:opacity-50"
              >
                {reclassifyingKey === "__all__" ? (
                  <Loader2 className="h-3.5 w-3.5 animate-spin" />
                ) : (
                  <RefreshCw className="h-3.5 w-3.5" />
                )}
                Re-classify
              </button>
            </div>

            {hasAnyOverride && (
              <button
                disabled={savingKey === "reset-all"}
                onClick={() => void resetQuestion(undefined)}
                className="inline-flex items-center gap-1 text-[11px] text-amber-300 hover:text-amber-200"
              >
                <RotateCcw className="h-3 w-3" /> Reset all to AI
              </button>
            )}
          </div>

          {error && (
            <div className="mx-4 mt-3 rounded-lg border border-rose-500/40 bg-rose-500/10 px-3 py-2 text-xs text-rose-200">
              {error}
            </div>
          )}

          {detail?.error_message && (
            <div className="mx-4 mt-3 rounded-lg border border-rose-500/40 bg-rose-500/10 px-3 py-2 text-[11px] text-rose-200">
              Last error: {detail.error_message}
            </div>
          )}

          <div className="flex-1 space-y-3 overflow-y-auto p-4">
            {taxonomy.questions.map((q) =>
              renderQuestionEditor(q, detail?.classifications[q.id])
            )}
          </div>

          <div className="border-t border-slate-800 px-4 py-2 text-[10px] text-slate-500">
            Keys: ← / → navigate · R toggle reviewed · A toggle anonymize · Esc close. Manual edits are stored separately from AI predictions.
          </div>
        </div>
      </div>
    </div>
  );
}

function ProbabilityBar({
  probability,
  threshold,
  label,
}: {
  probability: number;
  threshold: number | null;
  label?: string;
}) {
  const pct = Math.max(0, Math.min(100, Math.round(probability * 100)));
  const threshPct = threshold !== null ? Math.max(0, Math.min(100, threshold * 100)) : null;

  return (
    <div>
      {label && (
        <div className="mb-1 flex justify-between text-[10px] text-slate-400">
          <span>{label}</span>
          <span className="font-mono">{pct}%</span>
        </div>
      )}
      <div className="relative h-1.5 w-full overflow-hidden rounded-full bg-surface-900">
        <div
          className={`h-full rounded-full transition-all ${
            threshold !== null && probability >= threshold
              ? "bg-indigo-400"
              : "bg-slate-500"
          }`}
          style={{ width: `${pct}%` }}
        />
        {threshPct !== null && (
          <div
            title={`Threshold: ${Math.round(threshPct)}%`}
            className="absolute top-0 h-full w-0.5 bg-amber-300/80"
            style={{ left: `${threshPct}%` }}
          />
        )}
      </div>
    </div>
  );
}
