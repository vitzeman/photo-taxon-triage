import { useCallback, useEffect, useState } from "react";
import {
  Activity,
  ChevronDown,
  ChevronLeft,
  ChevronRight,
  Cpu,
  Eye,
  EyeOff,
  FileCode2,
  FolderOpen,
  Images,
  Loader2,
  RefreshCw,
} from "lucide-react";
import { api } from "./api";
import type {
  FolderSelectResponse,
  HealthResponse,
  ImageDetail,
  TaxonomyResponse,
} from "./types";
import { FolderSwitcherModal } from "./components/FolderSwitcherModal";
import { GalleryView } from "./components/GalleryView";
import { PipelineView } from "./components/PipelineView";
import { TaxonomyView } from "./components/TaxonomyView";

type Tab = "gallery" | "pipeline" | "taxonomy";

export function formatError(err: unknown): string {
  return err instanceof Error ? err.message : String(err);
}

export default function App() {
  const [tab, setTab] = useState<Tab>("gallery");
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [taxonomy, setTaxonomy] = useState<TaxonomyResponse | null>(null);
  const [globalError, setGlobalError] = useState<string | null>(null);
  const [refreshTick, setRefreshTick] = useState(0);
  const [folderModalOpen, setFolderModalOpen] = useState(false);
  const [anonymize, setAnonymize] = useState(() => {
    try {
      return window.localStorage.getItem("image_classifier_anonymize") === "true";
    } catch {
      return false;
    }
  });

  const toggleAnonymize = useCallback(() => {
    setAnonymize((prev) => {
      const next = !prev;
      try {
        window.localStorage.setItem("image_classifier_anonymize", String(next));
      } catch {
        // ignore storage errors
      }
      return next;
    });
  }, []);

  const loadMeta = useCallback(async () => {
    try {
      const [h, t] = await Promise.all([api.getHealth(), api.getTaxonomy()]);
      setHealth(h);
      setTaxonomy(t);
      setGlobalError(null);
    } catch (err) {
      setGlobalError(formatError(err));
    }
  }, []);

  useEffect(() => {
    void loadMeta();
  }, [loadMeta, refreshTick]);

  // Poll health periodically when a background job is running.
  useEffect(() => {
    if (!health?.active_job) return;
    const timer = window.setInterval(() => {
      void loadMeta();
    }, 2000);
    return () => window.clearInterval(timer);
  }, [health?.active_job, loadMeta]);

  const handleDataChanged = useCallback(() => {
    setRefreshTick((t) => t + 1);
  }, []);

  const backendBadge = (() => {
    if (!health) {
      return (
        <span className="inline-flex items-center gap-1.5 rounded-full bg-surface-700 px-3 py-1 text-xs text-slate-300">
          <Loader2 className="h-3.5 w-3.5 animate-spin" /> Connecting...
        </span>
      );
    }
    if (health.backend.ok && health.backend.model_ready) {
      return (
        <span
          title={health.backend.detail}
          className="inline-flex items-center gap-1.5 rounded-full border border-emerald-500/30 bg-emerald-500/10 px-3 py-1 text-xs text-emerald-300"
        >
          <span className="h-2 w-2 rounded-full bg-emerald-400" />
          {health.backend.model} ready
        </span>
      );
    }
    if (health.backend.ok) {
      return (
        <span
          title={health.backend.detail}
          className="inline-flex items-center gap-1.5 rounded-full border border-amber-500/30 bg-amber-500/10 px-3 py-1 text-xs text-amber-300"
        >
          <span className="h-2 w-2 rounded-full bg-amber-400" />
          Pull {health.backend.model}
        </span>
      );
    }
    return (
      <span
        title={health.backend.detail}
        className="inline-flex items-center gap-1.5 rounded-full border border-rose-500/30 bg-rose-500/10 px-3 py-1 text-xs text-rose-300"
      >
        <span className="h-2 w-2 rounded-full bg-rose-400" />
        Ollama offline
      </span>
    );
  })();

  return (
    <div className="flex min-h-screen flex-col bg-surface-900 text-slate-100">
      <header className="sticky top-0 z-30 border-b border-slate-800/80 bg-surface-900/95 backdrop-blur">
        <div className="mx-auto flex max-w-[1600px] flex-wrap items-center justify-between gap-3 px-4 py-3">
          <div className="flex items-center gap-6">
            <div className="flex items-center gap-2.5">
              <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-indigo-500/20 text-indigo-400">
                <Cpu className="h-4 w-4" />
              </div>
              <div>
                <h1 className="text-sm font-semibold leading-none tracking-tight text-white">
                  Photo Taxon Triage
                </h1>
                <p className="mt-0.5 text-[11px] text-slate-400">
                  {taxonomy ? taxonomy.name : "Loading taxonomy..."}
                </p>
              </div>
            </div>

            <nav className="flex items-center gap-1 rounded-lg bg-surface-800 p-1">
              {(
                [
                  { id: "gallery", label: "Gallery", icon: Images },
                  { id: "pipeline", label: "Pipeline", icon: Activity },
                  { id: "taxonomy", label: "Taxonomy & Export", icon: FileCode2 },
                ] as const
              ).map(({ id, label, icon: Icon }) => (
                <button
                  key={id}
                  onClick={() => setTab(id)}
                  className={`inline-flex items-center gap-1.5 rounded-md px-3 py-1.5 text-xs font-medium transition ${
                    tab === id
                      ? "bg-indigo-500 text-white shadow"
                      : "text-slate-300 hover:bg-surface-700 hover:text-white"
                  }`}
                >
                  <Icon className="h-3.5 w-3.5" />
                  {label}
                  {id === "pipeline" && health?.active_job && (
                    <span className="ml-1 inline-flex h-2 w-2 rounded-full bg-amber-400" />
                  )}
                </button>
              ))}
            </nav>
          </div>

          <div className="flex items-center gap-2.5">
            {health?.dataset && (
              <button
                onClick={() => setFolderModalOpen(true)}
                disabled={health.dataset.can_switch_folders === false}
                title={
                  anonymize
                    ? "Switch folder"
                    : `Switch folder\nSource: ${health.dataset.source_dir}\nDB: ${health.dataset.database_url}`
                }
                className="inline-flex items-center gap-1.5 rounded-full border border-slate-700 bg-surface-800 px-3 py-1 text-[11px] text-slate-200 transition hover:border-indigo-500/60 hover:bg-surface-700 disabled:opacity-60"
              >
                <FolderOpen className="h-3.5 w-3.5 text-amber-300/90" />
                <span className="max-w-[160px] truncate font-medium">
                  {anonymize
                    ? "sample_photos"
                    : health.dataset.subpath ||
                      health.dataset.source_dir.split("/").filter(Boolean).pop() ||
                      health.dataset.id}
                </span>
                <ChevronDown className="h-3 w-3 text-slate-400" />
              </button>
            )}
            <button
              onClick={toggleAnonymize}
              aria-pressed={anonymize}
              title={
                anonymize
                  ? "Show unblurred thumbnails and real filenames"
                  : "Blur thumbnails and mask filenames/paths for screenshots"
              }
              className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-1 text-[11px] font-medium transition ${
                anonymize
                  ? "border-amber-500/50 bg-amber-500/15 text-amber-200 hover:bg-amber-500/25"
                  : "border-slate-700 bg-surface-800 text-slate-300 hover:bg-surface-700 hover:text-white"
              }`}
            >
              {anonymize ? (
                <EyeOff className="h-3.5 w-3.5" />
              ) : (
                <Eye className="h-3.5 w-3.5" />
              )}
              <span>{anonymize ? "Anonymized" : "Anonymize"}</span>
            </button>
            {health && (
              <span className="hidden text-xs text-slate-400 sm:inline">
                {health.stats.classified}/{health.stats.total} classified · {health.stats.reviewed} reviewed
              </span>
            )}
            {backendBadge}
            <button
              onClick={handleDataChanged}
              title="Refresh status"
              className="rounded-md border border-slate-700 bg-surface-800 p-1.5 text-slate-300 transition hover:bg-surface-700 hover:text-white"
            >
              <RefreshCw className="h-3.5 w-3.5" />
            </button>
          </div>
        </div>
      </header>

      {globalError && (
        <div className="mx-auto mt-3 w-full max-w-[1600px] px-4">
          <div className="rounded-lg border border-rose-500/40 bg-rose-500/10 px-4 py-2 text-xs text-rose-200">
            {globalError}
          </div>
        </div>
      )}

      <main className="mx-auto w-full max-w-[1600px] flex-1 px-4 py-4">
        {tab === "gallery" && (
          <GalleryView
            key={health?.dataset?.id ?? "default"}
            taxonomy={taxonomy}
            health={health}
            refreshTick={refreshTick}
            anonymize={anonymize}
            onToggleAnonymize={toggleAnonymize}
            onGoToPipeline={() => setTab("pipeline")}
            onDataChanged={handleDataChanged}
          />
        )}
        {tab === "pipeline" && (
          <PipelineView
            health={health}
            taxonomy={taxonomy}
            anonymize={anonymize}
            onRefresh={handleDataChanged}
            onOpenFolderSwitcher={() => setFolderModalOpen(true)}
          />
        )}
        {tab === "taxonomy" && (
          <TaxonomyView
            taxonomy={taxonomy}
            health={health}
            anonymize={anonymize}
            onReloaded={handleDataChanged}
          />
        )}
      </main>

      <FolderSwitcherModal
        isOpen={folderModalOpen}
        initialParent={health?.dataset?.subpath ?? ""}
        onClose={() => setFolderModalOpen(false)}
        onSwitched={(_resp: FolderSelectResponse) => {
          setTab("gallery");
          handleDataChanged();
        }}
      />
    </div>
  );
}

export type { ImageDetail };
export { ChevronLeft, ChevronRight };
