import { useCallback, useEffect, useState } from "react";
import Sidebar from "./components/Sidebar.jsx";
import TopBar from "./components/TopBar.jsx";
import QueryWorkspace from "./components/QueryWorkspace.jsx";
import DriveSyncPanel from "./components/DriveSyncPanel.jsx";
import RecordsExplorer from "./components/RecordsExplorer.jsx";
import TokenAnalyticsView from "./components/TokenAnalyticsView.jsx";
import PipelineSettingsDashboard from "./components/PipelineSettings/PipelineSettingsDashboard.jsx";
import ToastContainer from "./components/ToastContainer.jsx";
import {
  fetchDriveStatus,
  fetchHealth,
  fetchIngestionStatus,
} from "./services/api.js";

export default function App() {
  const [activeTab, setActiveTab] = useState("workspace");
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);

  const [health, setHealth] = useState(null);
  const [driveStatus, setDriveStatus] = useState(null);
  const [ingestionStatus, setIngestionStatus] = useState(null);
  const [loadingStatus, setLoadingStatus] = useState(true);
  const [refreshing, setRefreshing] = useState(false);
  const [toasts, setToasts] = useState([]);

  const dismissToast = useCallback((id) => {
    setToasts((prev) => prev.filter((t) => t.id !== id));
  }, []);

  const addToast = useCallback(
    ({ type = "info", title, message }) => {
      const id = `${Date.now()}-${Math.random().toString(36).slice(2, 7)}`;
      setToasts((prev) => [...prev, { id, type, title, message }]);
      setTimeout(() => {
        setToasts((prev) => prev.filter((t) => t.id !== id));
      }, 5000);
    },
    []
  );

  const loadSystemStatus = useCallback(
    async ({ silent = false } = {}) => {
      if (!silent) {
        setRefreshing(true);
      }
      try {
        const [healthRes, driveRes, ingestionRes] = await Promise.all([
          fetchHealth(),
          fetchDriveStatus(),
          fetchIngestionStatus(),
        ]);
        setHealth(healthRes);
        setDriveStatus(driveRes);
        setIngestionStatus(ingestionRes);
      } catch (err) {
        addToast({
          type: "error",
          title: "Backend connection issue",
          message:
            err instanceof Error
              ? err.message
              : "Could not reach FastAPI status endpoints.",
        });
      } finally {
        setLoadingStatus(false);
        setRefreshing(false);
      }
    },
    [addToast]
  );

  useEffect(() => {
    const params = new URLSearchParams(window.location.search);
    const oauthResult = params.get("oauth");
    if (oauthResult) {
      if (oauthResult === "connected") {
        const account = params.get("account");
        addToast({
          type: "success",
          title: "Google Drive connected",
          message: account
            ? `Authorized Google account: ${account}.`
            : "OAuth authorization succeeded. Configure your Drive folder ID and sync.",
        });
        setActiveTab("sync");
      } else if (oauthResult === "error") {
        addToast({
          type: "error",
          title: "Google Drive authorization failed",
          message: params.get("message") || "OAuth authorization was not completed.",
        });
        setActiveTab("sync");
      }
      window.history.replaceState({}, "", window.location.pathname);
    }
    loadSystemStatus({ silent: true });
  }, [loadSystemStatus, addToast]);

  const completeness = ingestionStatus?.completeness || null;

  return (
    <div className="flex min-h-screen bg-slate-50 text-slate-900">
      <Sidebar
        activeTab={activeTab}
        onSelectTab={setActiveTab}
        completeness={completeness}
        health={health}
        mobileOpen={mobileMenuOpen}
        onCloseMobile={() => setMobileMenuOpen(false)}
      />

      <div className="flex min-w-0 flex-1 flex-col">
        <TopBar
          activeTab={activeTab}
          health={health}
          driveStatus={driveStatus}
          completeness={completeness}
          refreshing={refreshing}
          onRefresh={() => loadSystemStatus()}
          onOpenMobileMenu={() => setMobileMenuOpen(true)}
        />

        <main className="mx-auto w-full max-w-7xl flex-1 p-4 sm:p-6">
          {activeTab === "workspace" && (
            <QueryWorkspace
              completeness={completeness}
              onQueryCompleted={() => loadSystemStatus({ silent: true })}
              addToast={addToast}
            />
          )}

          {activeTab === "sync" && (
            <DriveSyncPanel
              driveStatus={driveStatus}
              ingestionStatus={ingestionStatus}
              loading={loadingStatus}
              onSyncCompleted={() => loadSystemStatus({ silent: true })}
              addToast={addToast}
            />
          )}

          {activeTab === "records" && <RecordsExplorer addToast={addToast} />}

          {activeTab === "analytics" && <TokenAnalyticsView addToast={addToast} />}

          {activeTab === "pipeline" && (
            <PipelineSettingsDashboard addToast={addToast} />
          )}
        </main>
      </div>

      <ToastContainer toasts={toasts} onDismiss={dismissToast} />
    </div>
  );
}
