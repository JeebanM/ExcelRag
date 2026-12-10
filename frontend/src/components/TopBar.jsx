import { Menu, RefreshCw, HardDrive, Database } from "lucide-react";
import StatusBadge from "./StatusBadge.jsx";

const TAB_TITLES = {
  workspace: {
    title: "Financial Query Workspace",
    subtitle: "Natural-language parsing via Gemini, indexed SQL retrieval, deterministic Python calculation.",
  },
  sync: {
    title: "Google Drive & Ingestion",
    subtitle: "Configure cloud storage, run incremental Excel sync, and audit validation outcomes.",
  },
  records: {
    title: "Indexed Records",
    subtitle: "Inspect normalized daily profit entries and verify 365-day 2026 dataset coverage.",
  },
  analytics: {
    title: "Token Analytics & History",
    subtitle: "Track Gemini API token consumption, query latency, and retrieval efficiency.",
  },
  pipeline: {
    title: "Pipeline Settings",
    subtitle: "Configure Gemini models, retries, fallback, embeddings, chunking, retrieval, reranking, and monitoring.",
  },
};

export default function TopBar({
  activeTab,
  health,
  driveStatus,
  completeness,
  refreshing,
  onRefresh,
  onOpenMobileMenu,
}) {
  const meta = TAB_TITLES[activeTab] || TAB_TITLES.workspace;

  const dbConnected = Boolean(health?.database?.connected);
  const driveConnected = Boolean(driveStatus?.connected);
  const driveAuthorized = Boolean(driveStatus?.oauth_authorized);
  const driveConfigured = Boolean(driveStatus?.configured);
  const driveMode = driveStatus?.auth_mode || "oauth";

  const indexed = completeness?.indexed_unique_dates ?? 0;
  const expected = completeness?.expected_dates ?? 365;
  const isComplete = Boolean(completeness?.is_complete_2026);

  return (
    <header className="sticky top-0 z-20 border-b border-slate-200 bg-white/95 backdrop-blur">
      <div className="flex min-h-[3.5rem] flex-wrap items-center justify-between gap-3 px-4 py-2 sm:px-6">
        <div className="flex items-center gap-3">
          <button
            type="button"
            onClick={onOpenMobileMenu}
            className="rounded-md border border-slate-200 p-1.5 text-slate-600 hover:bg-slate-50 lg:hidden"
            aria-label="Open navigation menu"
          >
            <Menu className="h-4 w-4" />
          </button>
          <div>
            <h1 className="text-sm font-semibold text-slate-900 sm:text-base">
              {meta.title}
            </h1>
            <p className="hidden text-xs text-slate-500 sm:block">
              {meta.subtitle}
            </p>
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <StatusBadge tone={dbConnected ? "success" : "error"}>
            <span className="inline-flex items-center gap-1">
              <Database className="h-3 w-3" />
              {dbConnected ? "DB Connected" : "DB Offline"}
            </span>
          </StatusBadge>

          <StatusBadge
            tone={
              driveConnected
                ? "success"
                : driveStatus?.connection_state === "authorization_revoked" ||
                  driveStatus?.connection_state === "connection_failed"
                ? "error"
                : driveAuthorized
                ? "warning"
                : driveMode === "local"
                ? "neutral"
                : driveConfigured
                ? "warning"
                : "neutral"
            }
          >
            <span className="inline-flex items-center gap-1">
              <HardDrive className="h-3 w-3" />
              {driveConnected
                ? "Drive Connected"
                : driveStatus?.connection_state === "authorization_revoked"
                ? "Drive: Revoked"
                : driveStatus?.connection_state === "token_expired"
                ? "Drive: Expired"
                : driveStatus?.connection_state === "connection_failed"
                ? "Drive: Error"
                : driveAuthorized
                ? "Drive: Folder Needed"
                : driveMode === "local"
                ? "Local Mode"
                : driveConfigured
                ? "Drive: Sign In"
                : "Drive Unconfigured"}
            </span>
          </StatusBadge>

          <StatusBadge
            tone={isComplete ? "success" : indexed > 0 ? "warning" : "neutral"}
          >
            <span className="tabular-nums">
              {indexed}/{expected} Days
            </span>
          </StatusBadge>

          <button
            type="button"
            onClick={onRefresh}
            disabled={refreshing}
            className="inline-flex items-center gap-1.5 rounded-md border border-slate-200 bg-white px-2.5 py-1 text-xs font-medium text-slate-700 hover:bg-slate-50 disabled:cursor-not-allowed disabled:opacity-60"
            title="Refresh system status"
          >
            <RefreshCw
              className={`h-3.5 w-3.5 ${refreshing ? "animate-spin" : ""}`}
            />
            <span className="hidden sm:inline">Refresh</span>
          </button>
        </div>
      </div>
    </header>
  );
}
