import { useCallback, useEffect, useState } from "react";
import {
  Check,
  ChevronRight,
  Database,
  Folder,
  FolderOpen,
  Loader2,
  Search,
  X,
} from "lucide-react";
import { api } from "../api";
import type { FolderBrowserResponse, FolderSelectResponse } from "../types";

interface FolderSwitcherModalProps {
  isOpen: boolean;
  initialParent?: string;
  onClose: () => void;
  onSwitched: (resp: FolderSelectResponse) => void;
}

export function FolderSwitcherModal({
  isOpen,
  initialParent = "",
  onClose,
  onSwitched,
}: FolderSwitcherModalProps) {
  const [data, setData] = useState<FolderBrowserResponse | null>(null);
  const [currentParent, setCurrentParent] = useState(initialParent);
  const [filter, setFilter] = useState("");
  const [autoScan, setAutoScan] = useState(true);
  const [loading, setLoading] = useState(false);
  const [switching, setSwitching] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  const loadFolders = useCallback(async (parent: string) => {
    setLoading(true);
    setError(null);
    try {
      const resp = await api.browseFolders(parent);
      setData(resp);
      setCurrentParent(resp.current_parent);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    if (!isOpen) return;
    setFilter("");
    void loadFolders(initialParent);
  }, [isOpen, initialParent, loadFolders]);

  useEffect(() => {
    if (!isOpen) return;
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === "Escape") onClose();
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [isOpen, onClose]);

  if (!isOpen) return null;

  const handleSelect = async (subpath: string) => {
    setSwitching(subpath || "__root__");
    setError(null);
    try {
      const resp = await api.selectFolder(subpath, autoScan);
      onSwitched(resp);
      onClose();
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setSwitching(null);
    }
  };

  const breadcrumbs = currentParent ? currentParent.split("/") : [];
  const query = filter.trim().toLowerCase();
  const visibleFolders = (data?.folders ?? []).filter((f) =>
    query ? f.name.toLowerCase().includes(query) : true
  );
  const rootLabel = data?.root_dir.split("/").filter(Boolean).pop() || data?.root_dir || "Root";

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/75 p-4 backdrop-blur-sm"
      onClick={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
    >
      <div className="flex max-h-[85vh] w-full max-w-2xl flex-col overflow-hidden rounded-2xl border border-slate-700 bg-surface-800 shadow-2xl">
        {/* Header */}
        <div className="flex items-start justify-between border-b border-slate-800 px-5 py-4">
          <div className="min-w-0">
            <h2 className="flex items-center gap-2 text-sm font-semibold text-white">
              <FolderOpen className="h-4 w-4 text-indigo-400" />
              Switch Image Folder
            </h2>
            <p className="mt-0.5 truncate text-[11px] text-slate-400">
              Mounted root: <code className="text-slate-300">{data?.root_dir ?? "..."}</code> — each
              folder uses its own isolated SQLite database.
            </p>
          </div>
          <button
            onClick={onClose}
            className="rounded-md border border-slate-700 bg-surface-900 p-1.5 text-slate-300 hover:bg-surface-700 hover:text-white"
            title="Close (Esc)"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        {/* Quick-switch saved folders */}
        {data && data.known_saved_folders.length > 0 && (
          <div className="border-b border-slate-800 bg-surface-900/50 px-5 py-3">
            <div className="mb-1.5 flex items-center gap-1.5 text-[10px] font-semibold uppercase tracking-wider text-slate-400">
              <Database className="h-3 w-3" /> Saved Folder Databases
            </div>
            <div className="flex flex-wrap gap-1.5">
              {data.known_saved_folders.map((item) => (
                <button
                  key={item.dataset_id}
                  disabled={switching !== null}
                  onClick={() => void handleSelect(item.subpath)}
                  title={`${item.source_dir}\nDataset ID: ${item.dataset_id}`}
                  className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-1 text-[11px] font-medium transition disabled:opacity-50 ${
                    item.is_active
                      ? "border-indigo-400/70 bg-indigo-500/20 text-indigo-100"
                      : "border-slate-700 bg-surface-800 text-slate-300 hover:border-indigo-500/50 hover:text-white"
                  }`}
                >
                  {item.is_active && <Check className="h-3 w-3 text-indigo-300" />}
                  <span>{item.label}</span>
                  <span className="text-[10px] text-slate-400">
                    {item.direct_image_count} img
                  </span>
                </button>
              ))}
            </div>
          </div>
        )}

        {/* Breadcrumbs + Select Current */}
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-800 px-5 py-2.5 text-xs">
          <div className="flex min-w-0 flex-wrap items-center gap-1 text-slate-300">
            <button
              onClick={() => void loadFolders("")}
              className={`rounded px-1.5 py-0.5 hover:bg-surface-700 ${
                currentParent === "" ? "font-semibold text-white" : "text-slate-400"
              }`}
            >
              {rootLabel}
            </button>
            {breadcrumbs.map((segment, idx) => {
              const targetPath = breadcrumbs.slice(0, idx + 1).join("/");
              const isLast = idx === breadcrumbs.length - 1;
              return (
                <span key={targetPath} className="inline-flex items-center gap-1">
                  <ChevronRight className="h-3 w-3 text-slate-600" />
                  <button
                    onClick={() => void loadFolders(targetPath)}
                    className={`rounded px-1.5 py-0.5 hover:bg-surface-700 ${
                      isLast ? "font-semibold text-white" : "text-slate-400"
                    }`}
                  >
                    {segment}
                  </button>
                </span>
              );
            })}
          </div>

          {data && (
            <button
              disabled={switching !== null || data.active_subpath === data.current_parent}
              onClick={() => void handleSelect(data.current_parent)}
              className="inline-flex shrink-0 items-center gap-1.5 rounded-md bg-indigo-500 px-2.5 py-1 text-[11px] font-medium text-white transition hover:bg-indigo-400 disabled:opacity-40"
            >
              {switching === (data.current_parent || "__root__") ? (
                <Loader2 className="h-3 w-3 animate-spin" />
              ) : (
                <Check className="h-3 w-3" />
              )}
              {data.active_subpath === data.current_parent
                ? "Current Folder"
                : `Use "${currentParent ? breadcrumbs[breadcrumbs.length - 1] : rootLabel}"`}
            </button>
          )}
        </div>

        {/* Search input */}
        <div className="border-b border-slate-800 px-5 py-2">
          <div className="relative">
            <Search className="pointer-events-none absolute left-2.5 top-2 h-3.5 w-3.5 text-slate-500" />
            <input
              type="text"
              value={filter}
              onChange={(e) => setFilter(e.target.value)}
              placeholder="Filter subfolders..."
              className="w-full rounded-md border border-slate-700 bg-surface-900 py-1.5 pl-8 pr-3 text-xs text-slate-100 placeholder-slate-500 focus:border-indigo-500 focus:outline-none"
            />
          </div>
        </div>

        {error && (
          <div className="mx-5 mt-3 rounded-lg border border-rose-500/40 bg-rose-500/10 px-3 py-2 text-xs text-rose-200">
            {error}
          </div>
        )}

        {/* Subfolder List */}
        <div className="flex-1 overflow-y-auto px-5 py-3">
          {loading ? (
            <div className="flex items-center justify-center py-10 text-xs text-slate-400">
              <Loader2 className="mr-2 h-4 w-4 animate-spin" /> Loading folders...
            </div>
          ) : visibleFolders.length === 0 ? (
            <div className="py-10 text-center text-xs text-slate-500">
              {query
                ? "No subfolders match your filter."
                : "No subfolders inside this directory. Click the Use button above to select this folder."}
            </div>
          ) : (
            <ul className="space-y-1.5">
              {visibleFolders.map((folder) => {
                const isBusy = switching === folder.subpath;
                return (
                  <li
                    key={folder.subpath}
                    className={`flex items-center justify-between gap-2 rounded-lg border px-3 py-2 transition ${
                      folder.is_active
                        ? "border-indigo-500/50 bg-indigo-500/10"
                        : "border-slate-800 bg-surface-900/60 hover:border-slate-600"
                    }`}
                  >
                    <button
                      onClick={() =>
                        folder.has_subfolders
                          ? void loadFolders(folder.subpath)
                          : void handleSelect(folder.subpath)
                      }
                      className="flex min-w-0 flex-1 items-center gap-2.5 text-left"
                    >
                      <Folder
                        className={`h-4 w-4 shrink-0 ${
                          folder.is_active ? "text-indigo-300" : "text-amber-300/80"
                        }`}
                      />
                      <span className="truncate text-xs font-medium text-slate-100">
                        {folder.name}
                      </span>
                      <span className="shrink-0 rounded bg-surface-800 px-1.5 py-0.5 text-[10px] text-slate-400">
                        {folder.direct_image_count} img
                      </span>
                      {folder.has_saved_db && (
                        <span className="shrink-0 rounded bg-emerald-500/15 px-1.5 py-0.5 text-[10px] text-emerald-300">
                          Saved DB
                        </span>
                      )}
                      {folder.is_active && (
                        <span className="shrink-0 rounded bg-indigo-500/25 px-1.5 py-0.5 text-[10px] text-indigo-200">
                          Active
                        </span>
                      )}
                    </button>

                    <div className="flex shrink-0 items-center gap-1.5">
                      {folder.has_subfolders && (
                        <button
                          onClick={() => void loadFolders(folder.subpath)}
                          className="inline-flex items-center gap-0.5 rounded border border-slate-700 bg-surface-800 px-2 py-1 text-[11px] text-slate-300 hover:bg-surface-700 hover:text-white"
                          title="Browse subfolders"
                        >
                          Open <ChevronRight className="h-3 w-3" />
                        </button>
                      )}
                      <button
                        disabled={switching !== null || folder.is_active}
                        onClick={() => void handleSelect(folder.subpath)}
                        className="inline-flex items-center gap-1 rounded bg-indigo-500/90 px-2.5 py-1 text-[11px] font-medium text-white transition hover:bg-indigo-400 disabled:opacity-40"
                      >
                        {isBusy && <Loader2 className="h-3 w-3 animate-spin" />}
                        {folder.is_active ? "Active" : "Select"}
                      </button>
                    </div>
                  </li>
                );
              })}
            </ul>
          )}
        </div>

        {/* Footer */}
        <div className="flex flex-wrap items-center justify-between gap-3 border-t border-slate-800 bg-surface-900/50 px-5 py-3 text-xs">
          <label className="inline-flex cursor-pointer items-center gap-2 text-slate-300">
            <input
              type="checkbox"
              checked={autoScan}
              onChange={(e) => setAutoScan(e.target.checked)}
              className="rounded border-slate-600 bg-surface-800 text-indigo-500 focus:ring-indigo-500"
            />
            Auto-scan folder if its database is empty
          </label>
          <button
            onClick={onClose}
            className="rounded-md border border-slate-700 bg-surface-800 px-3 py-1.5 text-xs text-slate-200 hover:bg-surface-700"
          >
            Close
          </button>
        </div>
      </div>
    </div>
  );
}
