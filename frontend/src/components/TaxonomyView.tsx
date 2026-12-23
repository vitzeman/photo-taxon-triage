import { useEffect, useRef, useState } from "react";
import { Download, FolderOutput, Loader2, RefreshCw } from "lucide-react";
import { api } from "../api";
import type { HealthResponse, TaxonomyResponse, XmpWriteResponse } from "../types";
import { TaxonomyGraph } from "./TaxonomyGraph";
interface TaxonomyViewProps {
  taxonomy: TaxonomyResponse | null;
  health?: HealthResponse | null;
  anonymize?: boolean;
  onReloaded: () => void;
}

export function TaxonomyView({
  taxonomy,
  health = null,
  anonymize = false,
  onReloaded,
}: TaxonomyViewProps) {
  const [reloading, setReloading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const [highlightedQuestionId, setHighlightedQuestionId] = useState<string | null>(null);
  const highlightTimerRef = useRef<number | null>(null);

  useEffect(() => {
    return () => {
      if (highlightTimerRef.current !== null) {
        window.clearTimeout(highlightTimerRef.current);
      }
    };
  }, []);

  const handleSelectQuestion = (questionId: string) => {
    setHighlightedQuestionId(questionId);
    if (highlightTimerRef.current !== null) {
      window.clearTimeout(highlightTimerRef.current);
    }
    highlightTimerRef.current = window.setTimeout(() => {
      setHighlightedQuestionId((prev) => (prev === questionId ? null : prev));
    }, 2200);
    const el = document.getElementById(`taxonomy-card-${questionId}`);
    el?.scrollIntoView({ behavior: "smooth", block: "center" });
  };

  const [tagPrefix, setTagPrefix] = useState("ai");
  const [onlyReviewed, setOnlyReviewed] = useState(false);
  const [includeRating, setIncludeRating] = useState(true);
  const [overwriteXmp, setOverwriteXmp] = useState(false);
  const [writingXmp, setWritingXmp] = useState(false);
  const [xmpError, setXmpError] = useState<string | null>(null);
  const [xmpResult, setXmpResult] = useState<XmpWriteResponse | null>(null);

  const imagesDirWritable =
    health?.images_dir_writable ?? health?.dataset?.images_dir_writable ?? true;

  const trimmedPrefix = tagPrefix
    .split("/")
    .map((p) => p.trim())
    .filter(Boolean)
    .join("/");

  const xmpOptions = {
    tag_prefix: trimmedPrefix,
    only_reviewed: onlyReviewed,
    include_rating: includeRating,
    overwrite: overwriteXmp,
  };

  const handleWriteXmp = async () => {
    setWritingXmp(true);
    setXmpError(null);
    setXmpResult(null);
    try {
      const res = await api.writeXmpSidecars(xmpOptions);
      setXmpResult(res);
    } catch (err) {
      setXmpError(err instanceof Error ? err.message : String(err));
    } finally {
      setWritingXmp(false);
    }
  };

  const handleReload = async () => {
    setReloading(true);
    setError(null);
    setNotice(null);
    try {
      const updated = await api.reloadTaxonomy();
      setNotice(
        `Reloaded '${updated.name}' (${updated.questions.length} questions, hash ${updated.content_hash.slice(0, 10)}).`
      );
      onReloaded();
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setReloading(false);
    }
  };

  if (!taxonomy) {
    return (
      <div className="flex items-center justify-center py-20 text-slate-400">
        <Loader2 className="mr-2 h-4 w-4 animate-spin" /> Loading taxonomy...
      </div>
    );
  }

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-start justify-between gap-4 rounded-xl border border-slate-800 bg-surface-800 p-4">
        <div>
          <h2 className="text-base font-semibold text-white">{taxonomy.name}</h2>
          <p className="mt-0.5 text-xs text-slate-400">{taxonomy.description}</p>
          <div className="mt-2 flex flex-wrap gap-2 text-[11px] text-slate-300">
            <span className="rounded bg-surface-900 px-2 py-0.5">
              Version: {taxonomy.version}
            </span>
            <span className="rounded bg-surface-900 px-2 py-0.5 font-mono">
              Hash: {taxonomy.content_hash.slice(0, 12)}
            </span>
            <span className="rounded bg-surface-900 px-2 py-0.5">
              Default threshold: {Math.round(taxonomy.default_threshold * 100)}%
            </span>
            <span className="rounded bg-surface-900 px-2 py-0.5">
              Questions: {taxonomy.questions.length}
            </span>
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <button
            disabled={reloading}
            onClick={() => void handleReload()}
            className="inline-flex items-center gap-1.5 rounded-md border border-slate-700 bg-surface-700 px-3 py-1.5 text-xs font-medium text-white hover:bg-surface-600 disabled:opacity-50"
          >
            {reloading ? (
              <Loader2 className="h-3.5 w-3.5 animate-spin" />
            ) : (
              <RefreshCw className="h-3.5 w-3.5" />
            )}
            Reload YAML from Disk
          </button>
          <a
            href="/api/export?format=json"
            download="classifications.json"
            className="inline-flex items-center gap-1.5 rounded-md bg-indigo-500 px-3 py-1.5 text-xs font-medium text-white hover:bg-indigo-400"
          >
            <Download className="h-3.5 w-3.5" /> Export JSON
          </a>
          <a
            href="/api/export?format=csv"
            download="classifications.csv"
            className="inline-flex items-center gap-1.5 rounded-md border border-indigo-500/40 bg-indigo-500/15 px-3 py-1.5 text-xs font-medium text-indigo-200 hover:bg-indigo-500/25"
          >
            <Download className="h-3.5 w-3.5" /> Export CSV
          </a>
        </div>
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

      <div className="rounded-xl border border-slate-800 bg-surface-800 p-4">
        <div className="flex flex-wrap items-start justify-between gap-4">
          <div className="min-w-0 flex-1">
            <h3 className="text-sm font-semibold text-white">
              Immich .xmp Sidecar Export
            </h3>
            <p className="mt-0.5 text-xs text-slate-400">
              Generates <span className="font-mono text-slate-300">&lt;filename&gt;.&lt;ext&gt;.xmp</span> sidecars
              with <span className="font-mono text-slate-300">digiKam:TagsList</span>,{" "}
              <span className="font-mono text-slate-300">lr:hierarchicalSubject</span>, and{" "}
              <span className="font-mono text-slate-300">dc:subject</span> for automatic Immich ingestion.
              Existing sidecars are merged non-destructively unless overwrite is enabled.
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <a
              href={api.buildXmpExportZipUrl(xmpOptions)}
              download="classifications-xmp.zip"
              className="inline-flex items-center gap-1.5 rounded-md border border-indigo-500/40 bg-indigo-500/15 px-3 py-1.5 text-xs font-medium text-indigo-200 hover:bg-indigo-500/25"
            >
              <Download className="h-3.5 w-3.5" /> Download XMP (.zip)
            </a>
            <button
              disabled={writingXmp || !imagesDirWritable}
              onClick={() => void handleWriteXmp()}
              title={
                !imagesDirWritable
                  ? "Images directory is read-only. Set IMAGES_MOUNT_MODE=rw to enable in-place writes."
                  : "Write .xmp sidecars directly next to images in the active folder"
              }
              className="inline-flex items-center gap-1.5 rounded-md bg-emerald-600 px-3 py-1.5 text-xs font-medium text-white hover:bg-emerald-500 disabled:cursor-not-allowed disabled:opacity-50"
            >
              {writingXmp ? (
                <Loader2 className="h-3.5 w-3.5 animate-spin" />
              ) : (
                <FolderOutput className="h-3.5 w-3.5" />
              )}
              Write .xmp to Image Folder
            </button>
          </div>
        </div>

        <div className="mt-3 flex flex-wrap items-center gap-4 text-xs text-slate-300">
          <label className="flex items-center gap-2">
            <span className="text-slate-400">Tag prefix:</span>
            <input
              type="text"
              value={tagPrefix}
              onChange={(e) => setTagPrefix(e.target.value)}
              placeholder="ai (empty for none)"
              className="w-36 rounded-md border border-slate-700 bg-surface-900 px-2 py-1 font-mono text-xs text-slate-100 placeholder:text-slate-500 focus:border-indigo-500 focus:outline-none"
            />
            <span className="hidden font-mono text-[11px] text-slate-500 sm:inline">
              {trimmedPrefix ? `${trimmedPrefix}/<question>/<answer>` : "<question>/<answer>"}
            </span>
          </label>

          <label className="inline-flex cursor-pointer items-center gap-1.5">
            <input
              type="checkbox"
              checked={onlyReviewed}
              onChange={(e) => setOnlyReviewed(e.target.checked)}
              className="rounded border-slate-600 bg-surface-900 text-indigo-500 focus:ring-indigo-500"
            />
            Reviewed only
          </label>

          <label className="inline-flex cursor-pointer items-center gap-1.5">
            <input
              type="checkbox"
              checked={includeRating}
              onChange={(e) => setIncludeRating(e.target.checked)}
              className="rounded border-slate-600 bg-surface-900 text-indigo-500 focus:ring-indigo-500"
            />
            Include star rating (xmp:Rating)
          </label>

          <label className="inline-flex cursor-pointer items-center gap-1.5">
            <input
              type="checkbox"
              checked={overwriteXmp}
              onChange={(e) => setOverwriteXmp(e.target.checked)}
              className="rounded border-slate-600 bg-surface-900 text-amber-500 focus:ring-amber-500"
            />
            Overwrite existing .xmp
          </label>
        </div>

        {!imagesDirWritable && (
          <div className="mt-3 rounded-lg border border-amber-500/40 bg-amber-500/10 px-3 py-2 text-xs text-amber-200">
            Active images directory is mounted read-only. You can still download the XMP (.zip) archive, or set{" "}
            <span className="font-mono">IMAGES_MOUNT_MODE=rw</span> in your environment to write sidecars in place.
          </div>
        )}

        {xmpError && (
          <div className="mt-3 rounded-lg border border-rose-500/40 bg-rose-500/10 px-3 py-2 text-xs text-rose-200">
            {xmpError}
          </div>
        )}

        {xmpResult && (
          <div className="mt-3 rounded-lg border border-emerald-500/40 bg-emerald-500/10 px-3 py-2 text-xs text-emerald-200">
            <div>
              Exported XMP sidecars to{" "}
              <span className="font-mono">
                {anonymize ? "/sample_photos" : xmpResult.target_dir}
              </span>
              : {xmpResult.written} created · {xmpResult.merged} merged ·{" "}
              {xmpResult.overwritten} overwritten · {xmpResult.skipped} skipped
              {xmpResult.errors.length > 0 ? ` · ${xmpResult.errors.length} failed` : ""}
            </div>
            {xmpResult.errors.length > 0 && (
              <ul className="mt-1 list-disc space-y-0.5 pl-4 text-[11px] text-rose-200">
                {xmpResult.errors.slice(0, 5).map((err, idx) => (
                  <li key={`${err.path}-${idx}`}>
                    <span className="font-mono">
                      {anonymize ? `image_${idx + 1}.jpg.xmp` : err.path}
                    </span>
                    : {err.error}
                  </li>
                ))}
              </ul>
            )}
          </div>
        )}
      </div>
      <TaxonomyGraph taxonomy={taxonomy} onSelectQuestion={handleSelectQuestion} />

      <div className="grid gap-3 md:grid-cols-2">
        {taxonomy.questions.map((q) => (
          <div
            key={q.id}
            id={`taxonomy-card-${q.id}`}
            className={`rounded-xl border bg-surface-800 p-4 transition ${
              highlightedQuestionId === q.id
                ? "border-indigo-400 ring-2 ring-indigo-500/40"
                : "border-slate-800"
            }`}
          >
            <div className="mb-1 flex items-center justify-between gap-2">
              <h3 className="text-sm font-semibold text-white">{q.title}</h3>
              <div className="flex flex-wrap items-center gap-1">
                {q.xmp_export === false && (
                  <span className="rounded bg-slate-800 px-1.5 py-0.5 text-[10px] text-slate-400">
                    No XMP
                  </span>
                )}
                {q.xmp_rating === true && (
                  <span className="rounded bg-amber-500/15 px-1.5 py-0.5 text-[10px] text-amber-300">
                    xmp:Rating
                  </span>
                )}
                <span className="rounded bg-surface-900 px-2 py-0.5 text-[10px] uppercase tracking-wide text-indigo-300">
                  {q.type}
                </span>
              </div>
            </div>
            <div className="mb-2 text-[11px] font-mono text-slate-500">id: {q.id}</div>
            {q.when_description && (
              <div className="mb-2 flex flex-wrap items-center gap-1.5 text-[11px]">
                <span className="rounded border border-indigo-500/30 bg-indigo-500/10 px-2 py-0.5 text-indigo-200">
                  Runs when: <span className="font-mono">{q.when_description}</span>
                </span>
                {q.default_answer && q.default_answer.length > 0 && (
                  <span className="rounded border border-slate-700 bg-surface-900 px-2 py-0.5 text-slate-300">
                    Default when skipped:{" "}
                    <span className="font-mono">{q.default_answer.join(", ")}</span>
                  </span>
                )}
              </div>
            )}
            <p className="mb-3 text-xs text-slate-400">{q.instructions}</p>

            {q.type === "boolean" ? (
              <div className="space-y-1.5 text-xs">
                <div className="rounded bg-surface-900 px-2.5 py-1.5 text-slate-300">
                  <strong className="text-rose-300">true:</strong>{" "}
                  {q.true_criteria ?? "Condition applies"}
                </div>
                <div className="rounded bg-surface-900 px-2.5 py-1.5 text-slate-300">
                  <strong className="text-emerald-300">false:</strong>{" "}
                  {q.false_criteria ?? "Condition does not apply"}
                </div>
                <div className="text-[11px] text-slate-400">
                  Threshold: {Math.round((q.threshold ?? taxonomy.default_threshold) * 100)}%
                </div>
              </div>
            ) : (
              <div className="space-y-1.5 text-xs">
                {q.options.map((opt) => (
                  <div
                    key={opt.id}
                    className="flex items-start justify-between gap-2 rounded bg-surface-900 px-2.5 py-1.5"
                  >
                    <div>
                      <span className="font-mono text-[11px] font-medium text-indigo-200">
                        {opt.id}
                      </span>
                      <div className="text-[11px] text-slate-400">{opt.description}</div>
                    </div>
                    {q.type === "multilabel" && (
                      <span className="shrink-0 text-[10px] text-slate-500">
                        ≥{Math.round((opt.threshold ?? q.threshold ?? taxonomy.default_threshold) * 100)}%
                      </span>
                    )}
                  </div>
                ))}
              </div>
            )}
          </div>
        ))}
      </div>

      <div className="rounded-xl border border-slate-800 bg-surface-800 p-4">
        <h3 className="mb-2 text-xs font-semibold uppercase tracking-wider text-slate-300">
          Raw YAML Preview
        </h3>
        <pre className="max-h-96 overflow-auto rounded-lg bg-surface-900 p-3 text-[11px] leading-relaxed text-slate-300">
          {taxonomy.raw_yaml}
        </pre>
      </div>
    </div>
  );
}
