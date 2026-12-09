import { useCallback, useEffect, useMemo, useState } from "react";
import {
  LayoutGrid,
  Cpu,
  Layers,
  Scissors,
  Search,
  CalendarRange,
  FlaskConical,
  ArrowUpDown,
  GitMerge,
  FileText,
  Sparkles,
  Activity,
  Gauge,
  Settings2,
  Save,
  RotateCcw,
  CheckCircle2,
  AlertTriangle,
} from "lucide-react";
import StatusBadge from "../StatusBadge.jsx";
import { CardSkeleton } from "../SkeletonLoader.jsx";
import OverviewSection from "./OverviewSection.jsx";
import LLMSection from "./LLMSection.jsx";
import { EmbeddingSection, ChunkingSection } from "./EmbeddingChunkingSections.jsx";
import {
  RetrievalSection,
  RerankingSection,
  HybridSearchSection,
} from "./RetrievalRerankHybridSections.jsx";
import {
  ContextSection,
  QueryOptimizationSection,
  AdvancedSection,
} from "./ContextQueryOptAdvancedSections.jsx";
import TemporalFilteringSection from "./TemporalFilteringSection.jsx";
import TestQueryDebugSection from "./TestQueryDebugSection.jsx";
import TokenBudgetSection from "./TokenBudgetSection.jsx";
import MonitoringSection from "./MonitoringSection.jsx";
import {
  activatePipelineConfigVersion,
  exportPipelineConfig,
  fetchPipelineConfig,
  fetchPipelineConfigHistory,
  fetchPipelineModelStatus,
  importPipelineConfig,
  previewProfilePreset,
  reindexDocuments,
  resetPipelineConfig,
  savePipelineConfig,
  validatePipelineConfig,
} from "../../services/api.js";

const SECTIONS = [
  { id: "overview", label: "Overview", icon: LayoutGrid },
  { id: "llm", label: "LLM Configuration", icon: Cpu },
  { id: "embedding", label: "Embedding Configuration", icon: Layers },
  { id: "chunking", label: "Chunking Configuration", icon: Scissors },
  { id: "retrieval", label: "Retrieval Configuration", icon: Search },
  { id: "temporal", label: "Temporal Filtering", icon: CalendarRange },
  { id: "reranking", label: "Reranking Configuration", icon: ArrowUpDown },
  { id: "hybrid", label: "Hybrid Search Configuration", icon: GitMerge },
  { id: "context", label: "Context Management", icon: FileText },
  { id: "query_opt", label: "Query Optimization", icon: Sparkles },
  { id: "test_query", label: "Test Query Debug", icon: FlaskConical },
  { id: "token_budget", label: "Token Budget & Quotas", icon: Gauge },
  { id: "monitoring", label: "Performance & Monitoring", icon: Activity },
  { id: "advanced", label: "Advanced Settings", icon: Settings2 },
];

export default function PipelineSettingsDashboard({ addToast }) {
  const [activeSection, setActiveSection] = useState("overview");
  const [loading, setLoading] = useState(true);
  const [saving, setSaving] = useState(false);
  const [validating, setValidating] = useState(false);
  const [reindexing, setReindexing] = useState(false);

  const [savedConfig, setSavedConfig] = useState(null);
  const [draftConfig, setDraftConfig] = useState(null);
  const [version, setVersion] = useState(1);
  const [compatibility, setCompatibility] = useState(null);
  const [apiKeyConfigured, setApiKeyConfigured] = useState(false);
  const [apiKeyMasked, setApiKeyMasked] = useState(null);
  const [history, setHistory] = useState([]);
  const [modelStatus, setModelStatus] = useState(null);

  const [confirmModal, setConfirmModal] = useState(null);

  const loadPipelineState = useCallback(async () => {
    setLoading(true);
    try {
      const [cfgRes, histRes, modRes] = await Promise.all([
        fetchPipelineConfig(),
        fetchPipelineConfigHistory(25),
        fetchPipelineModelStatus(),
      ]);
      setSavedConfig(cfgRes.config);
      setDraftConfig(cfgRes.config);
      setVersion(cfgRes.version);
      setCompatibility(cfgRes.compatibility);
      setApiKeyConfigured(cfgRes.api_key_configured);
      setApiKeyMasked(cfgRes.api_key_masked);
      setHistory(histRes);
      setModelStatus(modRes);
    } catch (err) {
      addToast({
        type: "error",
        title: "Failed to load pipeline settings",
        message: err instanceof Error ? err.message : "Backend unavailable.",
      });
    } finally {
      setLoading(false);
    }
  }, [addToast]);

  useEffect(() => {
    loadPipelineState();
  }, [loadPipelineState]);

  const hasUnsavedChanges = useMemo(() => {
    if (!savedConfig || !draftConfig) return false;
    return JSON.stringify(savedConfig) !== JSON.stringify(draftConfig);
  }, [savedConfig, draftConfig]);

  function updateSectionDraft(key, nextSectionValue) {
    setDraftConfig((prev) => ({
      ...prev,
      profile: "custom",
      [key]: nextSectionValue,
    }));
  }

  async function handleSave({ confirmReindex = false } = {}) {
    if (!draftConfig) return;
    setSaving(true);
    try {
      const res = await savePipelineConfig(draftConfig, {
        confirmReindex,
      });
      setSavedConfig(res.config);
      setDraftConfig(res.config);
      setVersion(res.version);
      setCompatibility(res.compatibility);
      setConfirmModal(null);

      const [histRes, modRes] = await Promise.all([
        fetchPipelineConfigHistory(25),
        fetchPipelineModelStatus(),
      ]);
      setHistory(histRes);
      setModelStatus(modRes);

      addToast({
        type: res.compatibility?.reindex_required ? "warning" : "success",
        title: `Configuration v${res.version} saved`,
        message: res.compatibility?.reindex_required
          ? "Saved. Remember to run Re-index Documents to rebuild vectors for the updated embedding/chunking settings."
          : "Active pipeline configuration updated and persisted.",
      });
    } catch (err) {
      if (err?.status === 409 && err?.detail?.detail?.compatibility) {
        setConfirmModal({
          type: "reindex_save",
          compatibility: err.detail.detail.compatibility,
        });
      } else {
        addToast({
          type: "error",
          title: "Save failed",
          message: err instanceof Error ? err.message : "Validation error.",
        });
      }
    } finally {
      setSaving(false);
    }
  }

  async function handleTestConfiguration() {
    if (!draftConfig) return;
    setValidating(true);
    try {
      const res = await validatePipelineConfig(draftConfig);
      setCompatibility(res.compatibility);
      addToast({
        type: res.compatibility?.reindex_required ? "warning" : "success",
        title: "Configuration validated",
        message: res.compatibility?.reindex_required
          ? "Valid schema, but embedding/chunking changes require re-indexing."
          : "All pipeline configuration sections passed backend validation.",
      });
    } catch (err) {
      addToast({
        type: "error",
        title: "Configuration invalid",
        message: err instanceof Error ? err.message : "Validation failed.",
      });
    } finally {
      setValidating(false);
    }
  }

  async function handleConfirmReset() {
    setSaving(true);
    try {
      const res = await resetPipelineConfig("balanced");
      setSavedConfig(res.config);
      setDraftConfig(res.config);
      setVersion(res.version);
      setCompatibility(res.compatibility);
      setConfirmModal(null);
      const histRes = await fetchPipelineConfigHistory(25);
      setHistory(histRes);
      addToast({
        type: "info",
        title: "Configuration reset",
        message: `Restored Balanced Mode defaults (v${res.version}).`,
      });
    } catch (err) {
      addToast({
        type: "error",
        title: "Reset failed",
        message: err instanceof Error ? err.message : "Could not reset defaults.",
      });
    } finally {
      setSaving(false);
    }
  }

  async function handleSelectProfile(profile) {
    if (profile === "custom") {
      setDraftConfig((prev) => ({ ...prev, profile: "custom" }));
      return;
    }
    try {
      const res = await previewProfilePreset(profile);
      setDraftConfig(res.config);
      setCompatibility(res.compatibility);
      addToast({
        type: "info",
        title: `Loaded ${profile} profile`,
        message: "Review changes and click Save Configuration to apply.",
      });
    } catch (err) {
      addToast({
        type: "error",
        title: "Profile load failed",
        message: err instanceof Error ? err.message : "Failed to load profile.",
      });
    }
  }

  async function handleExportJson() {
    try {
      const bundle = await exportPipelineConfig();
      const blob = new Blob([JSON.stringify(bundle, null, 2)], {
        type: "application/json",
      });
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = `excelrag-pipeline-v${bundle.version}.json`;
      a.click();
      URL.revokeObjectURL(url);
      addToast({
        type: "success",
        title: "Configuration exported",
        message: `Downloaded excelrag-pipeline-v${bundle.version}.json.`,
      });
    } catch (err) {
      addToast({
        type: "error",
        title: "Export failed",
        message: err instanceof Error ? err.message : "Unable to export.",
      });
    }
  }

  async function handleImportJson(importedConfig) {
    if (!importedConfig) {
      addToast({
        type: "error",
        title: "Invalid JSON file",
        message: "Selected file could not be parsed as valid JSON.",
      });
      return;
    }
    try {
      const res = await importPipelineConfig(importedConfig, { confirmReindex: true });
      setSavedConfig(res.config);
      setDraftConfig(res.config);
      setVersion(res.version);
      setCompatibility(res.compatibility);
      setHistory(await fetchPipelineConfigHistory(25));
      addToast({
        type: "success",
        title: `Imported configuration v${res.version}`,
        message: "Imported JSON validated and activated.",
      });
    } catch (err) {
      addToast({
        type: "error",
        title: "Import failed",
        message: err instanceof Error ? err.message : "Invalid configuration schema.",
      });
    }
  }

  async function handleActivateVersion(verNum) {
    try {
      const res = await activatePipelineConfigVersion(verNum, { confirmReindex: true });
      setSavedConfig(res.config);
      setDraftConfig(res.config);
      setVersion(res.version);
      setCompatibility(res.compatibility);
      setHistory(await fetchPipelineConfigHistory(25));
      addToast({
        type: "success",
        title: `Activated v${res.version}`,
        message: "Historical configuration restored.",
      });
    } catch (err) {
      addToast({
        type: "error",
        title: "Activation failed",
        message: err instanceof Error ? err.message : "Could not activate version.",
      });
    }
  }

  async function handleConfirmReindex() {
    setConfirmModal(null);
    setReindexing(true);
    try {
      // Save pending embedding/chunking changes first if unsaved
      if (hasUnsavedChanges && draftConfig) {
        await savePipelineConfig(draftConfig, {
          note: "Saved before re-index",
          confirmReindex: true,
        });
      }
      const res = await reindexDocuments();
      setCompatibility(res.compatibility);
      await loadPipelineState();
      addToast({
        type: "success",
        title: `Re-indexed ${res.reindex.total_chunks} chunks`,
        message: `Index v${res.reindex.index_version} (${res.reindex.embedding_model}) built in ${res.reindex.latency_ms} ms.`,
      });
    } catch (err) {
      addToast({
        type: "error",
        title: "Re-index failed",
        message: err instanceof Error ? err.message : "Existing index preserved.",
      });
    } finally {
      setReindexing(false);
    }
  }

  if (loading || !draftConfig) {
    return (
      <div className="space-y-4">
        <CardSkeleton rows={3} />
        <CardSkeleton rows={6} />
      </div>
    );
  }

  return (
    <div className="space-y-5">
      {/* Top Action & Status Bar */}
      <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-slate-200 bg-white px-4 py-3">
        <div className="flex flex-wrap items-center gap-2.5">
          <StatusBadge tone="info" showIcon={false}>
            Active: v{version} ({draftConfig.profile})
          </StatusBadge>
          <span className="font-mono text-xs text-slate-600">
            Model: <strong className="text-slate-900">{draftConfig.llm.primary_model}</strong>
          </span>
          {hasUnsavedChanges ? (
            <StatusBadge tone="warning">Unsaved Changes</StatusBadge>
          ) : (
            <StatusBadge tone="success">Synced with Backend</StatusBadge>
          )}
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            onClick={handleTestConfiguration}
            disabled={validating}
            className="inline-flex items-center gap-1.5 rounded-lg border border-slate-300 bg-white px-3 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-50 disabled:opacity-60"
          >
            <CheckCircle2 className="h-3.5 w-3.5" />
            <span>{validating ? "Validating..." : "Test Configuration"}</span>
          </button>

          <button
            type="button"
            onClick={() => setConfirmModal({ type: "reset" })}
            disabled={saving}
            className="inline-flex items-center gap-1.5 rounded-lg border border-slate-300 bg-white px-3 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-50 disabled:opacity-60"
          >
            <RotateCcw className="h-3.5 w-3.5" />
            <span>Reset to Defaults</span>
          </button>

          <button
            type="button"
            onClick={() => handleSave()}
            disabled={saving || !hasUnsavedChanges}
            className="inline-flex items-center gap-1.5 rounded-lg bg-brand-600 px-3.5 py-1.5 text-xs font-medium text-white hover:bg-brand-700 disabled:cursor-not-allowed disabled:opacity-50"
          >
            <Save className="h-3.5 w-3.5" />
            <span>{saving ? "Saving..." : "Save Configuration"}</span>
          </button>
        </div>
      </div>

      {/* Category Sidebar + Main Workspace */}
      <div className="grid gap-6 lg:grid-cols-12">
        <aside className="lg:col-span-3">
          <nav
            aria-label="Pipeline Configuration Categories"
            className="flex gap-1 overflow-x-auto rounded-xl border border-slate-200 bg-white p-2 lg:flex-col"
          >
            {SECTIONS.map((sec) => {
              const Icon = sec.icon;
              const isActive = activeSection === sec.id;
              return (
                <button
                  key={sec.id}
                  type="button"
                  onClick={() => setActiveSection(sec.id)}
                  className={`flex shrink-0 items-center gap-2 rounded-lg px-3 py-2 text-left text-xs font-medium transition-colors ${
                    isActive
                      ? "bg-slate-100 text-slate-900"
                      : "text-slate-600 hover:bg-slate-50 hover:text-slate-900"
                  }`}
                >
                  <Icon
                    className={`h-3.5 w-3.5 shrink-0 ${
                      isActive ? "text-brand-600" : "text-slate-400"
                    }`}
                  />
                  <span>{sec.label}</span>
                </button>
              );
            })}
          </nav>
        </aside>

        <div className="min-w-0 lg:col-span-9">
          {activeSection === "overview" && (
            <OverviewSection
              config={draftConfig}
              savedConfig={savedConfig}
              version={version}
              compatibility={compatibility}
              history={history}
              onSelectProfile={handleSelectProfile}
              onExportJson={handleExportJson}
              onImportJson={handleImportJson}
              onActivateVersion={handleActivateVersion}
              onLoadHistory={async () =>
                setHistory(await fetchPipelineConfigHistory(25))
              }
            />
          )}

          {activeSection === "llm" && (
            <LLMSection
              llm={draftConfig.llm}
              apiKeyConfigured={apiKeyConfigured}
              apiKeyMasked={apiKeyMasked}
              modelStatus={modelStatus}
              onChange={(nextLlm) => updateSectionDraft("llm", nextLlm)}
              onSaveConfig={() => handleSave()}
              onApiKeyUpdated={loadPipelineState}
              addToast={addToast}
            />
          )}

          {activeSection === "embedding" && (
            <EmbeddingSection
              embedding={draftConfig.embedding}
              compatibility={compatibility}
              reindexing={reindexing}
              onChange={(nextEmb) => updateSectionDraft("embedding", nextEmb)}
              onRequestReindex={() => setConfirmModal({ type: "reindex_now" })}
              addToast={addToast}
            />
          )}

          {activeSection === "chunking" && (
            <ChunkingSection
              chunking={draftConfig.chunking}
              onChange={(nextChunk) => updateSectionDraft("chunking", nextChunk)}
              addToast={addToast}
            />
          )}

          {activeSection === "retrieval" && (
            <RetrievalSection
              retrieval={draftConfig.retrieval}
              hybrid={draftConfig.hybrid}
              temporalFiltering={draftConfig.temporal_filtering}
              onChange={(nextRet) => updateSectionDraft("retrieval", nextRet)}
              addToast={addToast}
            />
          )}

          {activeSection === "temporal" && (
            <TemporalFilteringSection
              temporal={draftConfig.temporal_filtering}
              onChange={(nextTemporal) =>
                updateSectionDraft("temporal_filtering", nextTemporal)
              }
            />
          )}

          {activeSection === "reranking" && (
            <RerankingSection
              reranking={draftConfig.reranking}
              retrieval={draftConfig.retrieval}
              temporalFiltering={draftConfig.temporal_filtering}
              onChange={(nextRerank) => updateSectionDraft("reranking", nextRerank)}
              addToast={addToast}
            />
          )}

          {activeSection === "hybrid" && (
            <HybridSearchSection
              hybrid={draftConfig.hybrid}
              onChange={(nextHybrid) => updateSectionDraft("hybrid", nextHybrid)}
            />
          )}

          {activeSection === "context" && (
            <ContextSection
              context={draftConfig.context}
              onChange={(nextCtx) => updateSectionDraft("context", nextCtx)}
            />
          )}

          {activeSection === "query_opt" && (
            <QueryOptimizationSection
              queryOpt={draftConfig.query_optimization}
              onChange={(nextQo) =>
                updateSectionDraft("query_optimization", nextQo)
              }
            />
          )}

          {activeSection === "test_query" && (
            <TestQueryDebugSection
              temporalFiltering={draftConfig.temporal_filtering}
              retrieval={draftConfig.retrieval}
              reranking={draftConfig.reranking}
              addToast={addToast}
            />
          )}

          {activeSection === "token_budget" && (
            <TokenBudgetSection
              tokenBudget={draftConfig.token_budget}
              onChange={(nextBudget) => updateSectionDraft("token_budget", nextBudget)}
            />
          )}

          {activeSection === "monitoring" && (
            <MonitoringSection addToast={addToast} />
          )}

          {activeSection === "advanced" && (
            <AdvancedSection
              advanced={draftConfig.advanced}
              onChange={(nextAdv) => updateSectionDraft("advanced", nextAdv)}
            />
          )}
        </div>
      </div>

      {/* Confirmation Dialogs */}
      {confirmModal && (
        <div
          role="dialog"
          aria-modal="true"
          className="fixed inset-0 z-50 flex items-center justify-center bg-slate-900/40 p-4"
        >
          <div className="w-full max-w-md rounded-xl border border-slate-200 bg-white p-5 shadow-lg">
            <div className="flex items-start gap-3">
              <AlertTriangle className="mt-0.5 h-5 w-5 shrink-0 text-amber-600" />
              <div className="space-y-2">
                <h3 className="text-sm font-semibold text-slate-900">
                  {confirmModal.type === "reset"
                    ? "Reset Pipeline Configuration?"
                    : confirmModal.type === "reindex_save"
                    ? "Re-indexing Required for Embedding/Chunking Changes"
                    : "Rebuild Document Vector Index?"}
                </h3>
                <p className="text-xs leading-relaxed text-slate-600">
                  {confirmModal.type === "reset"
                    ? "This will create a new active version restoring Balanced Mode defaults."
                    : confirmModal.type === "reindex_save"
                    ? "The existing vector index will be preserved until you explicitly run Re-index Documents. Save this configuration anyway?"
                    : "This will chunk and embed all indexed 2026 Excel records using your active configuration, preserving the existing index until validation succeeds."}
                </p>
                {confirmModal.compatibility?.reasons?.length > 0 && (
                  <ul className="list-disc pl-4 text-xs text-amber-800">
                    {confirmModal.compatibility.reasons.map((r, i) => (
                      <li key={i}>{r}</li>
                    ))}
                  </ul>
                )}
              </div>
            </div>

            <div className="mt-5 flex justify-end gap-2">
              <button
                type="button"
                onClick={() => setConfirmModal(null)}
                className="rounded-lg border border-slate-300 bg-white px-3 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-50"
              >
                Cancel
              </button>
              <button
                type="button"
                onClick={() => {
                  if (confirmModal.type === "reset") {
                    handleConfirmReset();
                  } else if (confirmModal.type === "reindex_save") {
                    handleSave({ confirmReindex: true });
                  } else {
                    handleConfirmReindex();
                  }
                }}
                className="rounded-lg bg-slate-900 px-3.5 py-1.5 text-xs font-medium text-white hover:bg-slate-800"
              >
                {confirmModal.type === "reset"
                  ? "Confirm Reset"
                  : confirmModal.type === "reindex_save"
                  ? "Save Configuration"
                  : "Confirm Re-index"}
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
