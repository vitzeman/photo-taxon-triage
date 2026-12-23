import { useCallback, useEffect, useRef, useState } from "react";
import {
  AlertCircle,
  CheckCircle2,
  ChevronLeft,
  ChevronRight,
  Edit3,
  Filter,
  ImageOff,
  Loader2,
  Search,
  X,
} from "lucide-react";
import { anonymizeFilename } from "../anonymize";
import { api } from "../api";
import type {
  HealthResponse,
  ImageDetail,
  ImageListResponse,
  ImageSummary,
  QuestionSpec,
  TaxonomyResponse,
} from "../types";
import { ImageDetailModal } from "./ImageDetailModal";

interface GalleryViewProps {
  taxonomy: TaxonomyResponse | null;
  health: HealthResponse | null;
  refreshTick: number;
  anonymize?: boolean;
  onToggleAnonymize?: () => void;
  onGoToPipeline: () => void;
  onDataChanged: () => void;
}

const PAGE_SIZE_OPTIONS = [20, 40, 60] as const;

const QUESTION_COLORS = [
  "bg-indigo-500/20 text-indigo-200 border-indigo-500/30",
  "bg-cyan-500/20 text-cyan-200 border-cyan-500/30",
  "bg-emerald-500/20 text-emerald-200 border-emerald-500/30",
  "bg-amber-500/20 text-amber-200 border-amber-500/30",
  "bg-fuchsia-500/20 text-fuchsia-200 border-fuchsia-500/30",
  "bg-rose-500/20 text-rose-200 border-rose-500/30",
];

function summarizeChips(
  image: ImageSummary,
  questions: QuestionSpec[]
): Array<{ key: string; label: string; colorClass: string; overridden: boolean }> {
  const chips: Array<{ key: string; label: string; colorClass: string; overridden: boolean }> = [];
  questions.forEach((q, idx) => {
    const cls = image.classifications[q.id];
    if (!cls || cls.effective_answers.length === 0) return;
    const colorClass = QUESTION_COLORS[idx % QUESTION_COLORS.length];
    if (q.type === "boolean") {
      if (cls.effective_answers[0] === "true") {
        chips.push({
          key: `${q.id}:true`,
          label: q.title,
          colorClass: "bg-rose-500/20 text-rose-200 border-rose-500/30",
          overridden: cls.has_override,
        });
      }
      return;
    }
    if (q.type === "score") {
      chips.push({
        key: `${q.id}:${cls.effective_answers[0]}`,
        label: `${q.id}: ${cls.effective_answers[0]}`,
        colorClass,
        overridden: cls.has_override,
      });
      return;
    }
    for (const ans of cls.effective_answers) {
      chips.push({
        key: `${q.id}:${ans}`,
        label: ans,
        colorClass,
        overridden: cls.has_override,
      });
    }
  });
  return chips;
}

export function GalleryView({
  taxonomy,
  health,
  refreshTick,
  anonymize = false,
  onToggleAnonymize,
  onGoToPipeline,
  onDataChanged,
}: GalleryViewProps) {
  const [search, setSearch] = useState("");
  const [status, setStatus] = useState("all");
  const [reviewed, setReviewed] = useState("all");
  const [questionId, setQuestionId] = useState("");
  const [answerId, setAnswerId] = useState("");
  const [minConfidence, setMinConfidence] = useState("");
  const [page, setPage] = useState(1);
  const [pageSize, setPageSize] = useState<number>(20);
  const galleryTopRef = useRef<HTMLElement | null>(null);

  const [data, setData] = useState<ImageListResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [selectedId, setSelectedId] = useState<number | null>(null);

  const loadImages = useCallback(async () => {
    setLoading(true);
    try {
      const resp = await api.listImages({
        search,
        status,
        reviewed,
        questionId: questionId || undefined,
        answerId: answerId || undefined,
        minConfidence: minConfidence || undefined,
        page,
        pageSize,
      });
      setData(resp);
      setError(null);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setLoading(false);
    }
  }, [search, status, reviewed, questionId, answerId, minConfidence, page, pageSize]);

  useEffect(() => {
    const timer = window.setTimeout(() => {
      void loadImages();
    }, 150);
    return () => window.clearTimeout(timer);
  }, [loadImages, refreshTick]);

  const clearFilters = () => {
    setSearch("");
    setStatus("all");
    setReviewed("all");
    setQuestionId("");
    setAnswerId("");
    setMinConfidence("");
    setPage(1);
  };

  const hasActiveFilters =
    Boolean(search) ||
    status !== "all" ||
    reviewed !== "all" ||
    Boolean(questionId) ||
    Boolean(answerId) ||
    Boolean(minConfidence);

  const handleUpdatedDetail = (_updated: ImageDetail) => {
    void loadImages();
    onDataChanged();
  };

  const handlePageSizeChange = (nextSize: number) => {
    const firstItemIndex = (page - 1) * pageSize;
    const nextPage = Math.floor(firstItemIndex / nextSize) + 1;
    setPageSize(nextSize);
    setPage(nextPage);
  };

  const totalPages = data ? Math.max(1, Math.ceil(data.total / data.page_size)) : 1;
  const matchingIds = data?.matching_ids ?? [];
  const selectedQuestion = taxonomy?.questions.find((q) => q.id === questionId) ?? null;
  const rangeStart = data && data.total > 0 ? (data.page - 1) * data.page_size + 1 : 0;
  const rangeEnd = data ? rangeStart + data.items.length - (data.items.length > 0 ? 1 : 0) : 0;

  const handleSelectModalImage = (nextId: number) => {
    setSelectedId(nextId);
    const nextIdx = matchingIds.indexOf(nextId);
    if (nextIdx >= 0) {
      const targetPage = Math.floor(nextIdx / pageSize) + 1;
      if (targetPage !== page) setPage(targetPage);
    }
  };

  const renderPaginationButtons = (scrollToTop: boolean) => {
    const goToPage = (nextPage: number) => {
      setPage(nextPage);
      if (scrollToTop) {
        galleryTopRef.current?.scrollIntoView({ behavior: "smooth", block: "start" });
      }
    };
    return (
      <div className="flex items-center gap-1.5 text-xs">
        <button
          disabled={page <= 1}
          onClick={() => goToPage(Math.max(1, page - 1))}
          className="rounded border border-slate-700 bg-surface-800 p-1 text-slate-300 disabled:opacity-40"
          title="Previous page"
        >
          <ChevronLeft className="h-3.5 w-3.5" />
        </button>
        <span className="px-2 text-slate-300">
          Page {page} / {totalPages}
        </span>
        <button
          disabled={page >= totalPages}
          onClick={() => goToPage(Math.min(totalPages, page + 1))}
          className="rounded border border-slate-700 bg-surface-800 p-1 text-slate-300 disabled:opacity-40"
          title="Next page"
        >
          <ChevronRight className="h-3.5 w-3.5" />
        </button>
      </div>
    );
  };

  return (
    <div className="flex flex-col gap-4 lg:flex-row">
      {/* Filter Sidebar */}
      <aside className="flex w-full shrink-0 flex-col rounded-xl border border-slate-800 bg-surface-800 p-4 lg:w-72">
        <div className="mb-3 flex items-center justify-between">
          <h2 className="inline-flex items-center gap-1.5 text-xs font-semibold uppercase tracking-wider text-slate-300">
            <Filter className="h-3.5 w-3.5" /> Filters
          </h2>
          {hasActiveFilters && (
            <button
              onClick={clearFilters}
              className="inline-flex items-center gap-1 text-[11px] text-indigo-300 hover:text-indigo-200"
            >
              <X className="h-3 w-3" /> Reset
            </button>
          )}
        </div>

        <div className="space-y-3.5 text-xs">
          <div>
            <label className="mb-1 block text-slate-400">Search filename / path</label>
            <div className="relative">
              <Search className="pointer-events-none absolute left-2.5 top-2 h-3.5 w-3.5 text-slate-500" />
              <input
                type="text"
                value={search}
                onChange={(e) => {
                  setSearch(e.target.value);
                  setPage(1);
                }}
                placeholder="IMG_2026..."
                className="w-full rounded-md border border-slate-700 bg-surface-900 py-1.5 pl-8 pr-2.5 text-xs text-slate-100 placeholder-slate-500 focus:border-indigo-500 focus:outline-none"
              />
            </div>
          </div>

          <div className="grid grid-cols-2 gap-2">
            <div>
              <label className="mb-1 block text-slate-400">Status</label>
              <select
                value={status}
                onChange={(e) => {
                  setStatus(e.target.value);
                  setPage(1);
                }}
                className="w-full rounded-md border border-slate-700 bg-surface-900 px-2 py-1.5 text-xs text-slate-100 focus:border-indigo-500 focus:outline-none"
              >
                <option value="all">All</option>
                <option value="classified">Classified</option>
                <option value="pending">Pending</option>
                <option value="failed">Failed</option>
                <option value="missing">Missing</option>
              </select>
            </div>
            <div>
              <label className="mb-1 block text-slate-400">Reviewed</label>
              <select
                value={reviewed}
                onChange={(e) => {
                  setReviewed(e.target.value);
                  setPage(1);
                }}
                className="w-full rounded-md border border-slate-700 bg-surface-900 px-2 py-1.5 text-xs text-slate-100 focus:border-indigo-500 focus:outline-none"
              >
                <option value="all">All</option>
                <option value="true">Reviewed</option>
                <option value="false">Unreviewed</option>
              </select>
            </div>
          </div>

          <div>
            <label className="mb-1 block text-slate-400">Question</label>
            <select
              value={questionId}
              onChange={(e) => {
                setQuestionId(e.target.value);
                setAnswerId("");
                setPage(1);
              }}
              className="w-full rounded-md border border-slate-700 bg-surface-900 px-2 py-1.5 text-xs text-slate-100 focus:border-indigo-500 focus:outline-none"
            >
              <option value="">Any question</option>
              {taxonomy?.questions.map((q) => (
                <option key={q.id} value={q.id}>
                  {q.title} ({q.type})
                </option>
              ))}
            </select>
          </div>

          {selectedQuestion && (
            <div>
              <label className="mb-1 block text-slate-400">Answer</label>
              <select
                value={answerId}
                onChange={(e) => {
                  setAnswerId(e.target.value);
                  setPage(1);
                }}
                className="w-full rounded-md border border-slate-700 bg-surface-900 px-2 py-1.5 text-xs text-slate-100 focus:border-indigo-500 focus:outline-none"
              >
                <option value="">Any answer</option>
                {selectedQuestion.when && (
                  <option value="__skipped__">
                    Skipped / N/A ({health?.stats.question_skipped_counts?.[selectedQuestion.id] ?? 0})
                  </option>
                )}
                {selectedQuestion.type === "boolean" ? (
                  <>
                    <option value="true">Yes (true)</option>
                    <option value="false">No (false)</option>
                  </>
                ) : (
                  selectedQuestion.options.map((opt) => {
                    const count = health?.stats.question_counts[selectedQuestion.id]?.[opt.id] ?? 0;
                    return (
                      <option key={opt.id} value={opt.id}>
                        {opt.id} ({count})
                      </option>
                    );
                  })
                )}
              </select>
            </div>
          )}

          <div>
            <label className="mb-1 flex justify-between text-slate-400">
              <span>Min confidence</span>
              <span>{minConfidence ? `${Math.round(Number(minConfidence) * 100)}%` : "Off"}</span>
            </label>
            <input
              type="range"
              min="0"
              max="0.95"
              step="0.05"
              value={minConfidence || "0"}
              onChange={(e) => {
                setMinConfidence(e.target.value === "0" ? "" : e.target.value);
                setPage(1);
              }}
              className="w-full accent-indigo-500"
            />
          </div>

          {/* Quick Facets from YAML */}
          {taxonomy && health && (
            <div className="border-t border-slate-800 pt-3">
              <div className="mb-2 text-[11px] font-medium uppercase tracking-wider text-slate-500">
                Top answers
              </div>
              <div className="space-y-3">
                {taxonomy.questions.map((q) => {
                  const counts = health.stats.question_counts[q.id] ?? {};
                  const entries = Object.entries(counts)
                    .filter(([, cnt]) => cnt > 0)
                    .sort((a, b) => b[1] - a[1]);
                  const skippedCount = q.when
                    ? health.stats.question_skipped_counts?.[q.id] ?? 0
                    : 0;
                  if (entries.length === 0 && skippedCount === 0) return null;
                  const skippedActive = questionId === q.id && answerId === "__skipped__";
                  return (
                    <div key={q.id}>
                      <div className="mb-1 text-[11px] text-slate-400">{q.title}</div>
                      <div className="flex flex-wrap gap-1">
                        {entries.map(([ans, cnt]) => {
                          const active = questionId === q.id && answerId === ans;
                          return (
                            <button
                              key={`${q.id}-${ans}`}
                              onClick={() => {
                                if (active) {
                                  setQuestionId("");
                                  setAnswerId("");
                                } else {
                                  setQuestionId(q.id);
                                  setAnswerId(ans);
                                }
                                setPage(1);
                              }}
                              className={`rounded border px-1.5 py-0.5 text-[10px] transition ${
                                active
                                  ? "border-indigo-400 bg-indigo-500 text-white"
                                  : "border-slate-700 bg-surface-900 text-slate-300 hover:border-slate-500"
                              }`}
                            >
                              {ans} <span className="opacity-60">{cnt}</span>
                            </button>
                          );
                        })}
                        {q.when && skippedCount > 0 && (
                          <button
                            key={`${q.id}-__skipped__`}
                            onClick={() => {
                              if (skippedActive) {
                                setQuestionId("");
                                setAnswerId("");
                              } else {
                                setQuestionId(q.id);
                                setAnswerId("__skipped__");
                              }
                              setPage(1);
                            }}
                            className={`rounded border px-1.5 py-0.5 text-[10px] transition ${
                              skippedActive
                                ? "border-indigo-400 bg-indigo-500 text-white"
                                : "border-slate-700/80 bg-surface-900/60 text-slate-400 hover:border-slate-500 hover:text-slate-200"
                            }`}
                          >
                            skipped <span className="opacity-60">{skippedCount}</span>
                          </button>
                        )}
                      </div>
                    </div>
                  );
                })}
              </div>
            </div>
          )}
        </div>
      </aside>

      {/* Main Gallery Grid */}
      <section ref={galleryTopRef} className="flex-1 scroll-mt-20">
        <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
          <div className="text-xs text-slate-400">
            {loading ? (
              <span className="inline-flex items-center gap-1.5">
                <Loader2 className="h-3.5 w-3.5 animate-spin" /> Loading images...
              </span>
            ) : (
              <span>
                Showing <strong className="text-slate-200">{data?.items.length ?? 0}</strong> of{" "}
                <strong className="text-slate-200">{data?.total ?? 0}</strong> images
              </span>
            )}
          </div>

          <div className="flex flex-wrap items-center gap-3">
            <label className="inline-flex items-center gap-1.5 text-xs text-slate-400">
              <span>Per page</span>
              <select
                value={pageSize}
                onChange={(e) => handlePageSizeChange(Number(e.target.value))}
                className="rounded border border-slate-700 bg-surface-800 px-2 py-1 text-xs text-slate-200 focus:border-indigo-500 focus:outline-none"
              >
                {PAGE_SIZE_OPTIONS.map((opt) => (
                  <option key={opt} value={opt}>
                    {opt}
                  </option>
                ))}
              </select>
            </label>
            {totalPages > 1 && renderPaginationButtons(false)}
          </div>
        </div>

        {error && (
          <div className="mb-3 rounded-lg border border-rose-500/40 bg-rose-500/10 px-4 py-2 text-xs text-rose-200">
            {error}
          </div>
        )}

        {data && data.items.length === 0 ? (
          <div className="flex flex-col items-center justify-center rounded-xl border border-dashed border-slate-700 bg-surface-800/50 py-16 text-center">
            <ImageOff className="mb-3 h-10 w-10 text-slate-600" />
            <h3 className="text-sm font-medium text-slate-200">No images found</h3>
            <p className="mt-1 max-w-sm text-xs text-slate-400">
              {hasActiveFilters
                ? "Try clearing your active filters to see all indexed images."
                : "Scan your mounted image directory and run Clef-Flash from the Pipeline tab."}
            </p>
            <div className="mt-4 flex gap-2">
              {hasActiveFilters ? (
                <button
                  onClick={clearFilters}
                  className="rounded-md border border-slate-700 bg-surface-700 px-3 py-1.5 text-xs text-slate-100 hover:bg-surface-600"
                >
                  Clear filters
                </button>
              ) : (
                <button
                  onClick={onGoToPipeline}
                  className="rounded-md bg-indigo-500 px-3 py-1.5 text-xs font-medium text-white hover:bg-indigo-400"
                >
                  Open Pipeline
                </button>
              )}
            </div>
          </div>
        ) : (
          <div className="grid grid-cols-2 gap-3 sm:grid-cols-3 md:grid-cols-4 xl:grid-cols-5">
            {data?.items.map((img) => {
              const chips = summarizeChips(img, taxonomy?.questions ?? []);
              const displayName = anonymize ? anonymizeFilename(img.id, img.filename) : img.filename;
              return (
                <button
                  key={img.id}
                  onClick={() => setSelectedId(img.id)}
                  className="group flex flex-col overflow-hidden rounded-xl border border-slate-800 bg-surface-800 text-left transition hover:border-indigo-500/60 hover:bg-surface-700/80"
                >
                  <div className="relative aspect-square w-full overflow-hidden bg-surface-900">
                    <img
                      src={img.thumbnail_url}
                      alt={displayName}
                      loading="lazy"
                      className={`h-full w-full object-cover transition duration-300 ${
                        anonymize
                          ? "scale-110 blur-xl select-none"
                          : "group-hover:scale-105"
                      }`}
                    />
                    <div className="absolute right-2 top-2 flex items-center gap-1">
                      {img.has_override && (
                        <span
                          title="Manually overridden"
                          className="inline-flex items-center rounded-full bg-amber-500/90 p-1 text-surface-900 shadow"
                        >
                          <Edit3 className="h-3 w-3" />
                        </span>
                      )}
                      {img.reviewed && (
                        <span
                          title="Reviewed"
                          className="inline-flex items-center rounded-full bg-emerald-500/90 p-1 text-surface-900 shadow"
                        >
                          <CheckCircle2 className="h-3 w-3" />
                        </span>
                      )}
                      {img.status === "failed" && (
                        <span
                          title={img.error_message ?? "Classification failed"}
                          className="inline-flex items-center rounded-full bg-rose-500/90 p-1 text-white shadow"
                        >
                          <AlertCircle className="h-3 w-3" />
                        </span>
                      )}
                    </div>
                    {img.status === "pending" && (
                      <span className="absolute bottom-2 left-2 rounded bg-surface-900/85 px-1.5 py-0.5 text-[10px] font-medium text-slate-300">
                        Pending
                      </span>
                    )}
                  </div>
                  <div className="flex flex-1 flex-col gap-1.5 p-2.5">
                    <div className="truncate text-[11px] font-medium text-slate-200">
                      {displayName}
                    </div>
                    <div className="flex flex-wrap gap-1">
                      {chips.slice(0, 4).map((chip) => (
                        <span
                          key={chip.key}
                          className={`rounded border px-1.5 py-0.5 text-[10px] leading-none ${chip.colorClass}`}
                        >
                          {chip.label}
                        </span>
                      ))}
                      {chips.length > 4 && (
                        <span className="rounded bg-surface-700 px-1.5 py-0.5 text-[10px] leading-none text-slate-400">
                          +{chips.length - 4}
                        </span>
                      )}
                    </div>
                  </div>
                </button>
              );
            })}
          </div>
        )}

        {data && data.items.length > 0 && totalPages > 1 && (
          <div className="mt-4 flex flex-wrap items-center justify-between gap-2 border-t border-slate-800/80 pt-3">
            <span className="text-xs text-slate-400">
              Showing{" "}
              <strong className="text-slate-200">
                {rangeStart}–{rangeEnd}
              </strong>{" "}
              of <strong className="text-slate-200">{data.total}</strong> images
            </span>
            {renderPaginationButtons(true)}
          </div>
        )}
      </section>

      {selectedId !== null && taxonomy && (
        <ImageDetailModal
          imageId={selectedId}
          matchingIds={matchingIds}
          taxonomy={taxonomy}
          anonymize={anonymize}
          onToggleAnonymize={onToggleAnonymize}
          onClose={() => setSelectedId(null)}
          onSelectImage={handleSelectModalImage}
          onUpdated={handleUpdatedDetail}
        />
      )}
    </div>
  );
}
