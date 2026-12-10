import { useCallback, useEffect, useState } from "react";
import {
  Cloud,
  FolderSync,
  FolderPlus,
  FilePlus2,
  AlertCircle,
  CheckCircle2,
  ShieldAlert,
  Save,
  HardDrive,
  LogIn,
  LogOut,
  UserCheck,
  UploadCloud,
  Trash2,
  RotateCw,
} from "lucide-react";
import StatusBadge from "./StatusBadge.jsx";
import { CardSkeleton } from "./SkeletonLoader.jsx";
import {
  cleanupLocalVerifiedFiles,
  createDriveFolder,
  disconnectDriveOAuth,
  fetchDriveFiles,
  fetchIngestionLogs,
  fetchOAuthLoginUrl,
  generateSampleFiles,
  migrateLocalToDrive,
  retryFailedDriveFiles,
  saveDriveFolderConfig,
  syncGoogleDrive,
  syncLocalDirectory,
} from "../services/api.js";
import { formatDateTime } from "../utils/formatters.js";

export default function DriveSyncPanel({
  driveStatus,
  ingestionStatus,
  loading,
  onSyncCompleted,
  addToast,
}) {
  const [folderId, setFolderId] = useState(driveStatus?.folder_id || "");
  const [newFolderName, setNewFolderName] = useState("ExcelRAG Source Files");
  const [folderError, setFolderError] = useState("");
  const [savingFolder, setSavingFolder] = useState(false);
  const [creatingFolder, setCreatingFolder] = useState(false);
  const [connectingOAuth, setConnectingOAuth] = useState(false);
  const [disconnectingOAuth, setDisconnectingOAuth] = useState(false);
  const [syncingDrive, setSyncingDrive] = useState(false);
  const [retryingFailed, setRetryingFailed] = useState(false);
  const [migratingLocal, setMigratingLocal] = useState(false);
  const [cleaningLocal, setCleaningLocal] = useState(false);
  const [confirmCleanupOpen, setConfirmCleanupOpen] = useState(false);
  const [lastMigrationResult, setLastMigrationResult] = useState(null);
  const [generatingSample, setGeneratingSample] = useState(false);
  const [syncingLocal, setSyncingLocal] = useState(false);
  const [lastSyncResult, setLastSyncResult] = useState(null);
  const [driveFilesData, setDriveFilesData] = useState(null);
  const [ingestionLogs, setIngestionLogs] = useState([]);
  const [fileFilter, setFileFilter] = useState("all");

  const loadDriveRegistry = useCallback(async () => {
    try {
      const [filesRes, logsRes] = await Promise.all([
        fetchDriveFiles({ includeDeleted: true, limit: 500 }),
        fetchIngestionLogs({ limit: 30 }),
      ]);
      setDriveFilesData(filesRes);
      setIngestionLogs(logsRes || []);
    } catch {
      // Non-fatal if registry is empty before init
    }
  }, []);

  useEffect(() => {
    loadDriveRegistry();
  }, [loadDriveRegistry, driveStatus?.connected, driveStatus?.oauth_authorized, driveStatus?.connection_state]);

  useEffect(() => {
    if (driveStatus?.folder_id) {
      setFolderId(driveStatus.folder_id);
    }
  }, [driveStatus?.folder_id]);

  async function handleConnectGoogleDrive() {
    setConnectingOAuth(true);
    try {
      const res = await fetchOAuthLoginUrl();
      window.location.assign(res.authorization_url);
    } catch (err) {
      setConnectingOAuth(false);
      addToast({
        type: "error",
        title: "Unable to start Google Drive OAuth",
        message:
          err instanceof Error
            ? err.message
            : "Verify OAuth client configuration on the backend.",
      });
    }
  }

  async function handleDisconnectOAuth() {
    setDisconnectingOAuth(true);
    try {
      const res = await disconnectDriveOAuth();
      addToast({
        type: "info",
        title: "Google Drive disconnected",
        message: res.detail,
      });
      await onSyncCompleted();
    } catch (err) {
      addToast({
        type: "error",
        title: "Disconnect failed",
        message: err instanceof Error ? err.message : "Failed to disconnect OAuth token.",
      });
    } finally {
      setDisconnectingOAuth(false);
    }
  }

  async function handleSaveFolder(e) {
    e.preventDefault();
    const cleaned = folderId.trim();
    if (!cleaned) {
      setFolderError("Enter a valid Google Drive Folder ID.");
      return;
    }
    setFolderError("");
    setSavingFolder(true);
    try {
      const updated = await saveDriveFolderConfig(cleaned);
      addToast({
        type: updated.connected ? "success" : "warning",
        title: "Drive folder saved",
        message: updated.detail,
      });
      await onSyncCompleted();
    } catch (err) {
      const msg = err instanceof Error ? err.message : "Failed to save folder ID.";
      setFolderError(msg);
      addToast({ type: "error", title: "Configuration error", message: msg });
    } finally {
      setSavingFolder(false);
    }
  }

  async function handleDriveSync() {
    setSyncingDrive(true);
    try {
      const res = await syncGoogleDrive();
      setLastSyncResult(res);
      addToast({
        type: res.files_failed > 0 ? "warning" : "success",
        title: `Google Drive sync ${res.status}`,
        message: `Discovered ${res.files_listed} file(s): added ${res.files_added}, updated ${res.files_updated}, unchanged ${res.files_unchanged}, deleted ${res.files_deleted}.`,
      });
      await onSyncCompleted();
      await loadDriveRegistry();
    } catch (err) {
      const msg = err instanceof Error ? err.message : "Google Drive sync failed.";
      addToast({ type: "error", title: "Drive sync failed", message: msg });
    } finally {
      setSyncingDrive(false);
    }
  }

  async function handleCreateFolder() {
    const cleaned = newFolderName.trim() || "ExcelRAG Source Files";
    setCreatingFolder(true);
    try {
      const updated = await createDriveFolder(cleaned, true);
      setFolderId(updated.folder_id || "");
      addToast({
        type: "success",
        title: "Dedicated Drive folder ready",
        message: updated.detail,
      });
      await onSyncCompleted();
      await loadDriveRegistry();
    } catch (err) {
      addToast({
        type: "error",
        title: "Folder creation failed",
        message: err instanceof Error ? err.message : "Unable to create Google Drive folder.",
      });
    } finally {
      setCreatingFolder(false);
    }
  }

  async function handleMigrateLocalToDrive() {
    setMigratingLocal(true);
    try {
      const res = await migrateLocalToDrive({
        folderId: folderId.trim() || null,
        createFolderIfMissing: !folderId.trim(),
        folderName: newFolderName.trim() || "ExcelRAG Source Files",
        deleteLocalAfterVerify: false,
      });
      setLastMigrationResult(res);
      addToast({
        type: res.files_failed > 0 ? "warning" : "success",
        title: "Local-to-Drive migration finished",
        message: res.detail,
      });
      await onSyncCompleted();
      await loadDriveRegistry();
    } catch (err) {
      addToast({
        type: "error",
        title: "Drive migration failed",
        message: err instanceof Error ? err.message : "Unable to upload local Excel files to Drive.",
      });
    } finally {
      setMigratingLocal(false);
    }
  }

  async function handleConfirmLocalCleanup() {
    setCleaningLocal(true);
    try {
      const res = await cleanupLocalVerifiedFiles(true);
      setConfirmCleanupOpen(false);
      addToast({
        type: "success",
        title: "Verified local files cleaned",
        message: res.detail,
      });
      await loadDriveRegistry();
    } catch (err) {
      addToast({
        type: "error",
        title: "Local cleanup failed",
        message: err instanceof Error ? err.message : "Cleanup aborted safely.",
      });
    } finally {
      setCleaningLocal(false);
    }
  }

  async function handleRetryFailed() {
    setRetryingFailed(true);
    try {
      const res = await retryFailedDriveFiles();
      setLastSyncResult(res);
      addToast({
        type: res.files_failed > 0 ? "warning" : "success",
        title: "Retry failed files complete",
        message: `Added ${res.files_added}, updated ${res.files_updated}, failed ${res.files_failed}.`,
      });
      await onSyncCompleted();
      await loadDriveRegistry();
    } catch (err) {
      addToast({
        type: "error",
        title: "Retry failed",
        message: err instanceof Error ? err.message : "Retry operation failed.",
      });
    } finally {
      setRetryingFailed(false);
    }
  }

  async function handleGenerateSamples() {
    setGeneratingSample(true);
    try {
      const res = await generateSampleFiles();
      addToast({
        type: "success",
        title: "Sample Excel files ready",
        message: `Generated ${res.files_created} .xlsx files for FY ${res.year} (expected sum Rs. ${res.expected_total_profit}).`,
      });
      await onSyncCompleted();
    } catch (err) {
      addToast({
        type: "error",
        title: "Generation failed",
        message: err instanceof Error ? err.message : "Unable to generate files.",
      });
    } finally {
      setGeneratingSample(false);
    }
  }

  async function handleLocalSync() {
    setSyncingLocal(true);
    try {
      const res = await syncLocalDirectory();
      setLastSyncResult(res);
      addToast({
        type: res.files_failed > 0 ? "warning" : "success",
        title: `Local sync ${res.status}`,
        message: `Added ${res.files_added}, updated ${res.files_updated}, unchanged ${res.files_unchanged}, deleted ${res.files_deleted}.`,
      });
      await onSyncCompleted();
    } catch (err) {
      addToast({
        type: "error",
        title: "Local sync failed",
        message: err instanceof Error ? err.message : "Unable to synchronize local files.",
      });
    } finally {
      setSyncingLocal(false);
    }
  }

  if (loading && !driveStatus && !ingestionStatus) {
    return (
      <div className="grid gap-6 lg:grid-cols-2">
        <CardSkeleton rows={5} />
        <CardSkeleton rows={5} />
      </div>
    );
  }

  const completeness = ingestionStatus?.completeness;
  const latestRun = ingestionStatus?.latest_run;
  const driveConnected = Boolean(driveStatus?.connected);
  const oauthAuthorized = Boolean(driveStatus?.oauth_authorized);
  const authMode = driveStatus?.auth_mode || "oauth";
  const isOAuthMode = authMode === "oauth";
  const hasWriteScope = Boolean(driveStatus?.has_write_scope);
  const reauthRequired = Boolean(driveStatus?.reauthorization_required);
  const rawConnState = driveStatus?.connection_state || (
    driveConnected
      ? "connected"
      : oauthAuthorized
      ? "authorization_required"
      : "not_connected"
  );
  const effectiveConnState = connectingOAuth ? "connecting" : rawConnState;

  const CONNECTION_BADGE = {
    connecting: { label: "Connecting", tone: "info" },
    connected: { label: "Connected", tone: "success" },
    authorization_required: { label: "Authorization Required", tone: "warning" },
    token_expired: { label: "Token Expired", tone: "warning" },
    authorization_revoked: { label: "Authorization Revoked", tone: "error" },
    connection_failed: { label: "Connection Failed", tone: "error" },
    not_connected: { label: authMode === "local" ? "Local Mode" : "Not Connected", tone: "neutral" },
  };
  const badgeInfo = CONNECTION_BADGE[effectiveConnState] || CONNECTION_BADGE.not_connected;
  const needsReconnect =
    oauthAuthorized ||
    reauthRequired ||
    ["authorization_required", "token_expired", "authorization_revoked", "connection_failed"].includes(
      effectiveConnState
    );
  const canSyncDrive =
    authMode !== "local" &&
    (!isOAuthMode || (oauthAuthorized && !reauthRequired && hasWriteScope)) &&
    Boolean((driveStatus?.folder_id || folderId || "").trim());

  const registryFiles = driveFilesData?.files || [];
  const filteredRegistryFiles = registryFiles.filter((f) => {
    if (fileFilter === "indexed") return f.ingestion_status === "indexed" && f.is_active;
    if (fileFilter === "failed") return f.ingestion_status === "failed";
    if (fileFilter === "deleted") return !f.is_active || f.ingestion_status === "deleted";
    return true;
  });

  return (
    <div className="space-y-6">
      <div className="grid gap-6 lg:grid-cols-2">
        {/* Google Drive OAuth & Folder Config */}
        <section className="rounded-xl border border-slate-200 bg-white p-5">
          <div className="flex items-start justify-between gap-3 border-b border-slate-100 pb-4">
            <div className="flex items-center gap-2.5">
              <div className="flex h-9 w-9 items-center justify-center rounded-lg border border-slate-200 bg-slate-50 text-slate-700">
                <Cloud className="h-4 w-4" />
              </div>
              <div>
                <h2 className="text-sm font-semibold text-slate-900">
                  Google Drive Connection
                </h2>
                <p className="text-xs text-slate-500">
                  Auth mode: <span className="font-mono font-medium">{authMode}</span> (backend-only tokens)
                </p>
              </div>
            </div>
            <StatusBadge tone={badgeInfo.tone}>{badgeInfo.label}</StatusBadge>
          </div>

          <div
            className={`mt-4 flex items-start gap-2.5 rounded-lg border p-3 text-xs ${
              effectiveConnState === "connected"
                ? "border-emerald-200 bg-emerald-50 text-emerald-900"
                : effectiveConnState === "authorization_revoked" || effectiveConnState === "connection_failed"
                ? "border-red-200 bg-red-50 text-red-900"
                : effectiveConnState === "token_expired" || effectiveConnState === "authorization_required"
                ? "border-amber-200 bg-amber-50 text-amber-900"
                : "border-slate-200 bg-slate-50 text-slate-700"
            }`}
          >
            {effectiveConnState === "connected" ? (
              <CheckCircle2 className="mt-0.5 h-4 w-4 shrink-0 text-emerald-600" />
            ) : effectiveConnState === "authorization_revoked" || effectiveConnState === "connection_failed" ? (
              <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 text-red-600" />
            ) : (
              <ShieldAlert className="mt-0.5 h-4 w-4 shrink-0 text-amber-600" />
            )}
            <div className="min-w-0 flex-1 space-y-1.5">
              <p className="font-medium">
                {effectiveConnState === "connected"
                  ? `Connected to folder "${driveStatus.folder_name || driveStatus.folder_id}"`
                  : driveStatus?.detail || "Google Drive is not connected yet."}
              </p>
              {driveStatus?.connected_account && (
                <p className="inline-flex items-center gap-1.5 font-medium text-slate-800">
                  <UserCheck className="h-3.5 w-3.5 text-emerald-600" />
                  <span>Account: {driveStatus.connected_account}</span>
                </p>
              )}
              {driveStatus?.granted_scopes?.length > 0 && (
                <p className="text-[11px] text-slate-600">
                  Granted scopes:{" "}
                  <span className="font-mono">{driveStatus.granted_scopes.join(", ")}</span>
                </p>
              )}
              {isOAuthMode && !driveStatus?.client_secrets_configured && (
                <p className="text-slate-600">
                  Place your Google OAuth Web Client JSON at{" "}
                  <code className="font-mono">backend/credentials/oauth-client.json</code> to enable sign-in.
                </p>
              )}
            </div>
          </div>

          {reauthRequired && (
            <div className="mt-3 rounded-lg border border-amber-200 bg-amber-50 p-3 text-xs text-amber-900">
              <p className="font-semibold">Drive Authorization Update Required</p>
              <p className="mt-0.5">
                {driveStatus?.reauthorization_reason ||
                  "Click Reconnect Google Drive below once to grant full Drive read/write access (https://www.googleapis.com/auth/drive) for folder creation and local-to-Drive migration."}
              </p>
            </div>
          )}

          {isOAuthMode && (
            <div className="mt-4 flex flex-wrap items-center gap-2">
              <button
                type="button"
                onClick={handleConnectGoogleDrive}
                disabled={connectingOAuth}
                className="inline-flex items-center gap-1.5 rounded-lg bg-brand-600 px-3.5 py-2 text-xs font-medium text-white hover:bg-brand-700 disabled:opacity-60"
              >
                <LogIn className="h-3.5 w-3.5" />
                <span>
                  {connectingOAuth
                    ? "Connecting to Google..."
                    : needsReconnect
                    ? "Reconnect Google Drive"
                    : "Connect Google Drive"}
                </span>
              </button>

              {oauthAuthorized && (
                <button
                  type="button"
                  onClick={handleDisconnectOAuth}
                  disabled={disconnectingOAuth}
                  className="inline-flex items-center gap-1.5 rounded-lg border border-slate-300 bg-white px-3 py-2 text-xs font-medium text-slate-700 hover:bg-slate-50 disabled:opacity-60"
                >
                  <LogOut className="h-3.5 w-3.5" />
                  <span>{disconnectingOAuth ? "Disconnecting..." : "Disconnect"}</span>
                </button>
              )}
            </div>
          )}

          <form onSubmit={handleSaveFolder} className="mt-4 space-y-3" noValidate>
            <div>
              <label
                htmlFor="drive-folder-id"
                className="block text-xs font-medium text-slate-700"
              >
                Google Drive Folder ID
              </label>
              <div className="mt-1.5 flex gap-2">
                <input
                  id="drive-folder-id"
                  type="text"
                  value={folderId}
                  onChange={(e) => {
                    setFolderId(e.target.value);
                    if (folderError) setFolderError("");
                  }}
                  placeholder="e.g., 1AbCDeFgHiJkLmNoPqRsTuVwXyZ"
                  className="flex-1 rounded-lg border border-slate-300 px-3 py-2 font-mono text-xs text-slate-900 placeholder:text-slate-400 focus:border-brand-600 focus:outline-none focus:ring-2 focus:ring-brand-500/20"
                />
                <button
                  type="submit"
                  disabled={savingFolder}
                  className="inline-flex items-center gap-1.5 rounded-lg border border-slate-300 bg-white px-3 py-2 text-xs font-medium text-slate-700 hover:bg-slate-50 disabled:opacity-60"
                >
                  <Save className="h-3.5 w-3.5" />
                  <span>{savingFolder ? "Saving..." : "Save"}</span>
                </button>
              </div>
              {folderError && (
                <p className="mt-1.5 text-xs text-red-600" role="alert">
                  {folderError}
                </p>
              )}
            </div>

            {oauthAuthorized && (
              <div className="rounded-lg border border-slate-200 bg-slate-50/60 p-3">
                <label
                  htmlFor="new-drive-folder-name"
                  className="block text-[11px] font-medium text-slate-600"
                >
                  Or Create Dedicated Google Drive Folder
                </label>
                <div className="mt-1.5 flex gap-2">
                  <input
                    id="new-drive-folder-name"
                    type="text"
                    value={newFolderName}
                    onChange={(e) => setNewFolderName(e.target.value)}
                    placeholder="ExcelRAG Source Files"
                    className="flex-1 rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-xs text-slate-900"
                  />
                  <button
                    type="button"
                    onClick={handleCreateFolder}
                    disabled={creatingFolder || reauthRequired}
                    className="inline-flex items-center gap-1.5 rounded-lg border border-slate-300 bg-white px-3 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-50 disabled:opacity-60"
                  >
                    <FolderPlus className="h-3.5 w-3.5" />
                    <span>{creatingFolder ? "Creating..." : "Create Folder"}</span>
                  </button>
                </div>
              </div>
            )}
          </form>

          <div className="mt-4 flex flex-wrap items-center justify-between gap-2 border-t border-slate-100 pt-4">
            <p className="text-xs text-slate-500">
              Incremental Changes API skips unchanged files and tracks renames/deletes.
            </p>
            <div className="flex flex-wrap items-center gap-2">
              {driveFilesData?.failed_count > 0 && (
                <button
                  type="button"
                  onClick={handleRetryFailed}
                  disabled={retryingFailed || syncingDrive}
                  className="inline-flex items-center gap-1.5 rounded-lg border border-amber-300 bg-amber-50 px-3 py-2 text-xs font-medium text-amber-800 hover:bg-amber-100 disabled:opacity-60"
                >
                  <RotateCw className={`h-3.5 w-3.5 ${retryingFailed ? "animate-spin" : ""}`} />
                  <span>
                    {retryingFailed ? "Retrying..." : `Retry Failed (${driveFilesData.failed_count})`}
                  </span>
                </button>
              )}
              <button
                type="button"
                onClick={handleDriveSync}
                disabled={syncingDrive || !canSyncDrive}
                title={
                  !canSyncDrive
                    ? "Authorize Google Drive and configure a Folder ID before syncing."
                    : "Sync Excel files from Google Drive"
                }
                className="inline-flex items-center gap-1.5 rounded-lg bg-slate-900 px-3.5 py-2 text-xs font-medium text-white hover:bg-slate-800 disabled:cursor-not-allowed disabled:opacity-60"
              >
                <FolderSync className={`h-3.5 w-3.5 ${syncingDrive ? "animate-spin" : ""}`} />
                <span>{syncingDrive ? "Syncing Drive..." : "Sync Now"}</span>
              </button>
            </div>
          </div>
        </section>

        {/* Local Ingestion & Sample Dataset */}
        <section className="rounded-xl border border-slate-200 bg-white p-5">
          <div className="flex items-start justify-between gap-3 border-b border-slate-100 pb-4">
            <div className="flex items-center gap-2.5">
              <div className="flex h-9 w-9 items-center justify-center rounded-lg border border-slate-200 bg-slate-50 text-slate-700">
                <HardDrive className="h-4 w-4" />
              </div>
              <div>
                <h2 className="text-sm font-semibold text-slate-900">
                  Local Excel Pipeline &amp; 2026 Dataset
                </h2>
                <p className="text-xs text-slate-500">
                  Supports .xlsx, .xlsm (OpenPyXL), and .xls (xlrd) with 3-layer validation
                </p>
              </div>
            </div>
            <StatusBadge tone={completeness?.is_complete_2026 ? "success" : "warning"}>
              {completeness
                ? `${completeness.indexed_unique_dates}/${completeness.expected_dates} Indexed`
                : "0/365 Indexed"}
            </StatusBadge>
          </div>

          <div className="mt-4 grid grid-cols-3 gap-3">
            <div className="rounded-lg border border-slate-200 bg-slate-50/70 p-3">
              <p className="text-[11px] font-medium text-slate-500">Expected Days</p>
              <p className="mt-0.5 text-lg font-semibold text-slate-900 tabular-nums">
                {completeness?.expected_dates ?? 365}
              </p>
            </div>
            <div className="rounded-lg border border-slate-200 bg-slate-50/70 p-3">
              <p className="text-[11px] font-medium text-slate-500">Unique Dates</p>
              <p className="mt-0.5 text-lg font-semibold text-slate-900 tabular-nums">
                {completeness?.indexed_unique_dates ?? 0}
              </p>
            </div>
            <div className="rounded-lg border border-slate-200 bg-slate-50/70 p-3">
              <p className="text-[11px] font-medium text-slate-500">Missing 2026</p>
              <p className="mt-0.5 text-lg font-semibold text-slate-900 tabular-nums">
                {completeness?.missing_dates_2026?.length ?? 365}
              </p>
            </div>
          </div>

          <p className="mt-4 text-xs leading-relaxed text-slate-600">
            Generate 365 sequential 2026 daily profit <code className="font-mono">.xlsx</code> files
            (Rs. 1 to Rs. 365, total Rs. 66,795) and synchronize them into PostgreSQL with unique date
            indexing.
          </p>

          <div className="mt-4 flex flex-wrap items-center gap-2.5 border-t border-slate-100 pt-4">
            <button
              type="button"
              onClick={handleGenerateSamples}
              disabled={generatingSample || syncingLocal}
              className="inline-flex items-center gap-1.5 rounded-lg border border-slate-300 bg-white px-3.5 py-2 text-xs font-medium text-slate-700 hover:bg-slate-50 disabled:opacity-60"
            >
              <FilePlus2 className="h-3.5 w-3.5" />
              <span>
                {generatingSample ? "Generating 365 Files..." : "Generate 365 Sample Files"}
              </span>
            </button>

            <button
              type="button"
              onClick={handleLocalSync}
              disabled={syncingLocal || generatingSample}
              className="inline-flex items-center gap-1.5 rounded-lg border border-slate-300 bg-slate-900 px-3.5 py-2 text-xs font-medium text-white hover:bg-slate-800 disabled:opacity-60"
            >
              <FolderSync className={`h-3.5 w-3.5 ${syncingLocal ? "animate-spin" : ""}`} />
              <span>{syncingLocal ? "Syncing Local..." : "Sync Local Directory"}</span>
            </button>
          </div>

          {/* Verified Local -> Google Drive Migration */}
          <div className="mt-4 space-y-3 rounded-lg border border-slate-200 bg-slate-50/70 p-3.5">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div>
                <p className="text-xs font-semibold text-slate-900">
                  Verified Local &rarr; Google Drive Migration
                </p>
                <p className="text-[11px] text-slate-500">
                  Uploads to Drive, downloads back to verify checksum &amp; workbook, registers in PostgreSQL. Local files are preserved until you explicitly delete them.
                </p>
              </div>
              <StatusBadge tone={driveFilesData?.local_files_remaining ? "info" : "neutral"}>
                {driveFilesData?.local_files_remaining ?? 0} local file(s)
              </StatusBadge>
            </div>

            <div className="flex flex-wrap items-center gap-2">
              <button
                type="button"
                onClick={handleMigrateLocalToDrive}
                disabled={migratingLocal || reauthRequired || !oauthAuthorized}
                className="inline-flex items-center gap-1.5 rounded-lg bg-brand-600 px-3 py-1.5 text-xs font-medium text-white hover:bg-brand-700 disabled:opacity-60"
              >
                <UploadCloud className={`h-3.5 w-3.5 ${migratingLocal ? "animate-pulse" : ""}`} />
                <span>{migratingLocal ? "Uploading & Verifying..." : "Migrate Local Excel to Drive"}</span>
              </button>

              {driveFilesData?.local_files_remaining > 0 && driveFilesData?.indexed_count > 0 && !confirmCleanupOpen && (
                <button
                  type="button"
                  onClick={() => setConfirmCleanupOpen(true)}
                  className="inline-flex items-center gap-1.5 rounded-lg border border-red-200 bg-white px-3 py-1.5 text-xs font-medium text-red-700 hover:bg-red-50"
                >
                  <Trash2 className="h-3.5 w-3.5" />
                  <span>Delete Verified Local Copies</span>
                </button>
              )}
            </div>

            {!hasWriteScope && oauthAuthorized && (
              <p className="text-[11px] text-amber-800">
                Reconnect Google Drive above to grant write permissions before migrating local files.
              </p>
            )}

            {lastMigrationResult && (
              <div className="rounded border border-slate-200 bg-white px-3 py-2 text-[11px] text-slate-700">
                Uploaded &amp; verified: <strong>{lastMigrationResult.files_verified}</strong> · Skipped duplicates: <strong>{lastMigrationResult.files_skipped_duplicate}</strong> · Failed: <strong>{lastMigrationResult.files_failed}</strong>
              </div>
            )}

            {confirmCleanupOpen && (
              <div className="rounded-lg border border-red-200 bg-red-50 p-3 text-xs text-red-900">
                <p className="font-semibold">Confirm local Excel file cleanup?</p>
                <p className="mt-0.5 text-[11px]">
                  Only files already verified on Google Drive (matching checksum &amp; active DB registration) will be removed from local disk.
                </p>
                <div className="mt-2 flex items-center gap-2">
                  <button
                    type="button"
                    onClick={handleConfirmLocalCleanup}
                    disabled={cleaningLocal}
                    className="rounded-md bg-red-700 px-3 py-1 text-xs font-medium text-white hover:bg-red-800 disabled:opacity-60"
                  >
                    {cleaningLocal ? "Cleaning..." : "Yes, Delete Verified Local Files"}
                  </button>
                  <button
                    type="button"
                    onClick={() => setConfirmCleanupOpen(false)}
                    className="rounded-md border border-slate-300 bg-white px-3 py-1 text-xs font-medium text-slate-700 hover:bg-slate-50"
                  >
                    Cancel
                  </button>
                </div>
              </div>
            )}
          </div>
        </section>
      </div>

      {/* Per-File Google Drive Ingestion Registry */}
      <section className="rounded-xl border border-slate-200 bg-white p-5">
        <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-100 pb-3">
          <div>
            <h3 className="text-sm font-semibold text-slate-900">
              Google Drive Source Registry ({driveFilesData?.total_registered ?? 0} Excel files)
            </h3>
            <p className="text-xs text-slate-500">
              Per-file ingestion status, checksum tracking, revisions, and soft-delete history
            </p>
          </div>
          <div className="flex items-center gap-1.5 text-xs">
            {[
              { id: "all", label: `All (${driveFilesData?.total_registered ?? 0})` },
              { id: "indexed", label: `Indexed (${driveFilesData?.indexed_count ?? 0})` },
              { id: "failed", label: `Failed (${driveFilesData?.failed_count ?? 0})` },
              { id: "deleted", label: `Deleted (${driveFilesData?.deleted_count ?? 0})` },
            ].map((tab) => (
              <button
                key={tab.id}
                type="button"
                onClick={() => setFileFilter(tab.id)}
                className={`rounded-md px-2.5 py-1 font-medium ${
                  fileFilter === tab.id
                    ? "bg-slate-900 text-white"
                    : "border border-slate-200 bg-white text-slate-600 hover:bg-slate-50"
                }`}
              >
                {tab.label}
              </button>
            ))}
          </div>
        </div>

        {filteredRegistryFiles.length === 0 ? (
          <p className="py-6 text-center text-xs text-slate-500">
            No registered Google Drive files match the selected filter yet.
          </p>
        ) : (
          <div className="mt-3 max-h-72 overflow-x-auto overflow-y-auto rounded-lg border border-slate-200">
            <table className="w-full border-collapse text-left text-xs">
              <thead className="sticky top-0 border-b border-slate-200 bg-slate-50 text-[11px] font-medium uppercase text-slate-500">
                <tr>
                  <th className="px-3 py-2">File Name</th>
                  <th className="px-3 py-2">Drive File ID</th>
                  <th className="px-3 py-2">Status</th>
                  <th className="px-3 py-2">Checksum</th>
                  <th className="px-3 py-2">Last Synced</th>
                  <th className="px-3 py-2">Detail / Error</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {filteredRegistryFiles.slice(0, 100).map((f) => (
                  <tr key={f.id} className={!f.is_active ? "bg-slate-50/70 text-slate-400" : "hover:bg-slate-50"}>
                    <td className="px-3 py-2 font-mono font-medium text-slate-800">{f.file_name}</td>
                    <td className="px-3 py-2 font-mono text-[11px] text-slate-500">
                      {f.drive_file_id.slice(0, 22)}
                    </td>
                    <td className="px-3 py-2">
                      <StatusBadge
                        tone={
                          f.ingestion_status === "indexed" && f.is_active
                            ? "success"
                            : f.ingestion_status === "failed"
                            ? "error"
                            : "warning"
                        }
                      >
                        {!f.is_active ? "deleted" : f.ingestion_status}
                      </StatusBadge>
                    </td>
                    <td className="px-3 py-2 font-mono text-[11px] text-slate-500">
                      {f.md5_checksum ? f.md5_checksum.slice(0, 10) : "-"}
                    </td>
                    <td className="px-3 py-2 text-[11px] text-slate-500">
                      {formatDateTime(f.last_synced_at)}
                    </td>
                    <td className="px-3 py-2 text-[11px] text-red-700">{f.last_error || "-"}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}

        {ingestionLogs.length > 0 && (
          <div className="mt-4">
            <p className="mb-1.5 text-xs font-semibold text-slate-700">Recent File Audit Events</p>
            <div className="max-h-36 overflow-y-auto rounded-lg border border-slate-200 bg-slate-50/60 divide-y divide-slate-100 text-[11px]">
              {ingestionLogs.slice(0, 15).map((log) => (
                <div key={log.id} className="flex flex-wrap items-center justify-between gap-2 px-3 py-1.5">
                  <span>
                    <strong className="font-mono text-slate-800">{log.file_name}</strong>{" "}
                    <span className="rounded bg-slate-200 px-1.5 py-0.5 font-mono text-[10px] text-slate-700">
                      {log.action}
                    </span>{" "}
                    <span className={log.status === "failed" ? "text-red-700" : "text-emerald-700"}>
                      ({log.status})
                    </span>
                    {log.detail ? ` — ${log.detail}` : ""}
                  </span>
                  <span className="text-slate-400">{formatDateTime(log.created_at)}</span>
                </div>
              ))}
            </div>
          </div>
        )}
      </section>

      {/* Latest Sync Run Audit */}
      <section className="rounded-xl border border-slate-200 bg-white p-5">
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-100 pb-3">
          <div>
            <h3 className="text-sm font-semibold text-slate-900">
              Latest Synchronization Run
            </h3>
            <p className="text-xs text-slate-500">
              Audit trail for Excel files discovered, added, updated, unchanged, deleted, and rejected
            </p>
          </div>
          {latestRun && (
            <StatusBadge
              tone={
                latestRun.status === "completed"
                  ? "success"
                  : latestRun.status === "partial"
                  ? "warning"
                  : "error"
              }
            >
              {latestRun.status}
            </StatusBadge>
          )}
        </div>

        {!latestRun ? (
          <p className="py-6 text-center text-xs text-slate-500">
            No synchronization runs have been executed yet.
          </p>
        ) : (
          <div className="mt-4 space-y-4">
            <div className="grid grid-cols-2 gap-3 sm:grid-cols-6">
              <StatCell label="Source" value={latestRun.source_type} />
              <StatCell label="Excel Discovered" value={latestRun.files_listed} />
              <StatCell label="Added" value={latestRun.files_added} />
              <StatCell label="Updated" value={latestRun.files_updated} />
              <StatCell label="Unchanged" value={latestRun.files_unchanged} />
              <StatCell label="Failed" value={latestRun.files_failed} />
            </div>

            <div className="flex flex-wrap items-center justify-between gap-2 text-xs text-slate-500">
              <span>
                Listing complete:{" "}
                <strong className="text-slate-800">
                  {latestRun.listing_complete ? "Yes (safe deletions enabled)" : "No (deletions blocked)"}
                </strong>
              </span>
              <span>Completed: {formatDateTime(latestRun.completed_at)}</span>
            </div>

            {latestRun.error_summary && (
              <div className="flex items-start gap-2 rounded-lg border border-red-200 bg-red-50 p-3 text-xs text-red-800">
                <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 text-red-600" />
                <span>{latestRun.error_summary}</span>
              </div>
            )}

            {lastSyncResult?.errors?.length > 0 && (
              <div className="rounded-lg border border-slate-200">
                <div className="border-b border-slate-200 bg-slate-50 px-3 py-2 text-xs font-medium text-slate-700">
                  Rejected Files ({lastSyncResult.errors.length})
                </div>
                <ul className="divide-y divide-slate-100 text-xs">
                  {lastSyncResult.errors.map((err, idx) => (
                    <li key={idx} className="px-3 py-2">
                      <span className="font-mono font-medium text-slate-900">
                        {err.file_name}
                      </span>
                      <span className="text-slate-500"> — {err.reason}</span>
                    </li>
                  ))}
                </ul>
              </div>
            )}
          </div>
        )}
      </section>
    </div>
  );
}

function StatCell({ label, value }) {
  return (
    <div className="rounded-lg border border-slate-200 bg-slate-50/60 px-3 py-2">
      <p className="text-[11px] text-slate-500">{label}</p>
      <p className="mt-0.5 text-sm font-semibold text-slate-900 tabular-nums">
        {value}
      </p>
    </div>
  );
}
