import { useRef, useState } from "react";
import {
  Zap,
  Scale,
  Target,
  Sliders,
  Download,
  Upload,
  History,
  CheckCircle2,
  AlertTriangle,
  RotateCcw,
} from "lucide-react";
import StatusBadge from "../StatusBadge.jsx";
import { formatDateTime } from "../../utils/formatters.js";

const PROFILES = [
  {
    id: "fast",
    title: "Fast Mode",
    description: "Lower latency and token cost using Gemini Flash-Lite, BM25, K=5, and exact caching.",
    icon: Zap,
  },
  {
    id: "balanced",
    title: "Balanced Mode",
    description: "Balanced latency and quality with Gemini 3.8 Flash, fallback, hybrid RRF, and local reranking.",
    icon: Scale,
  },
  {
    id: "high_accuracy",
    title: "High Accuracy Mode",
    description: "Maximum retrieval depth with MMR diversification, K=15, reranking, and deduplication.",
    icon: Target,
  },
  {
    id: "custom",
    title: "Custom Mode",
    description: "Manual control over every LLM, embedding, chunking, retrieval, and context parameter.",
    icon: Sliders,
  },
];

export default function OverviewSection({
  config,
  savedConfig,
  version,
  compatibility,
  history,
  onSelectProfile,
  onExportJson,
  onImportJson,
  onActivateVersion,
  onLoadHistory,
}) {
  const fileInputRef = useRef(null);
  const [compareVersion, setCompareVersion] = useState(null);

  const comparedEntry = history.find((h) => h.version === compareVersion) || null;

  function handleFileChange(e) {
    const file = e.target.files?.[0];
    if (!file) return;
    const reader = new FileReader();
    reader.onload = () => {
      try {
        const parsed = JSON.parse(String(reader.result || "{}"));
        const cfgPayload = parsed.config ? parsed.config : parsed;
        onImportJson(cfgPayload);
      } catch {
        onImportJson(null);
      }
    };
    reader.readAsText(file);
    e.target.value = "";
  }

  return (
    <div className="space-y-6">
      {/* Active Configuration Summary Grid */}
      <section className="rounded-xl border border-slate-200 bg-white p-5">
        <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-100 pb-4">
          <div>
            <h2 className="text-sm font-semibold text-slate-900">
              Active RAG Pipeline Overview
            </h2>
            <p className="text-xs text-slate-500">
              Live backend configuration (Version <span className="font-mono">v{version}</span>)
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            <StatusBadge tone="info" showIcon={false}>
              Profile: {config.profile}
            </StatusBadge>
            <StatusBadge
              tone={compatibility?.reindex_required ? "warning" : "success"}
            >
              {compatibility?.reindex_required
                ? "Re-index Required"
                : compatibility?.index_exists
                ? `Index v${compatibility.active_index_version} (${compatibility.total_chunks} chunks)`
                : "Lazy Index Ready"}
            </StatusBadge>
          </div>
        </div>

        <div className="mt-4 grid gap-3 sm:grid-cols-2 lg:grid-cols-3">
          <SummaryItem label="Active LLM Provider" value={config.llm.provider} />
          <SummaryItem label="Primary LLM Model" value={config.llm.primary_model} />
          <SummaryItem
            label="Fallback Model"
            value={
              config.llm.fallback_enabled && config.llm.fallback_model
                ? config.llm.fallback_model
                : "Disabled"
            }
          />
          <SummaryItem label="Embedding Provider" value={config.embedding.provider} />
          <SummaryItem
            label="Embedding Model"
            value={`${config.embedding.model} (${config.embedding.dimensions}d)`}
          />
          <SummaryItem
            label="Chunking Strategy"
            value={`${config.chunking.strategy} (${config.chunking.chunk_size} / ${config.chunking.chunk_overlap})`}
          />
          <SummaryItem
            label="Retrieval Strategy & K"
            value={`${config.retrieval.strategy} (K=${config.retrieval.final_k})`}
          />
          <SummaryItem
            label="Temporal Filtering"
            value={
              config.temporal_filtering?.enabled !== false
                ? `Enabled (1st wk=${config.temporal_filtering?.first_week_days ?? 7}d, cap=${config.temporal_filtering?.max_files_cap ?? 366})`
                : "Disabled"
            }
          />
          <SummaryItem
            label="Reranking Status"
            value={
              config.reranking.enabled
                ? `Enabled (${config.reranking.provider})`
                : "Disabled"
            }
          />
          <SummaryItem
            label="Hybrid Search"
            value={
              config.hybrid.enabled
                ? `${config.hybrid.fusion_algorithm.toUpperCase()} (${config.hybrid.dense_weight}/${config.hybrid.sparse_weight})`
                : "Disabled"
            }
          />
          <SummaryItem
            label="Vector Database"
            value="PostgreSQL (document_chunks)"
          />
          <SummaryItem
            label="Context Budget"
            value={`${config.context.max_chunks} chunks · ${config.context.max_context_tokens} tok`}
          />
          <SummaryItem
            label="Query Cache"
            value={
              config.query_optimization.exact_cache_enabled ||
              config.query_optimization.semantic_cache_enabled
                ? `Enabled (TTL ${config.query_optimization.cache_ttl_seconds}s)`
                : "Disabled"
            }
          />
        </div>

        {compatibility?.reindex_required && (
          <div className="mt-4 flex items-start gap-2.5 rounded-lg border border-amber-200 bg-amber-50 p-3 text-xs text-amber-900">
            <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-amber-600" />
            <div>
              <p className="font-semibold">Index Compatibility Warning</p>
              <ul className="mt-1 list-disc pl-4">
                {compatibility.reasons.map((r, i) => (
                  <li key={i}>{r}</li>
                ))}
              </ul>
            </div>
          </div>
        )}
      </section>

      {/* Configuration Profiles */}
      <section className="rounded-xl border border-slate-200 bg-white p-5">
        <div className="border-b border-slate-100 pb-3">
          <h3 className="text-sm font-semibold text-slate-900">
            Configuration Profiles
          </h3>
          <p className="text-xs text-slate-500">
            Apply a validated preset or switch to Custom Mode for manual tuning.
          </p>
        </div>

        <div className="mt-4 grid gap-3 sm:grid-cols-2">
          {PROFILES.map((p) => {
            const Icon = p.icon;
            const active = config.profile === p.id;
            return (
              <button
                key={p.id}
                type="button"
                onClick={() => onSelectProfile(p.id)}
                className={`flex items-start gap-3 rounded-xl border p-4 text-left transition-colors ${
                  active
                    ? "border-brand-600 bg-brand-50/40"
                    : "border-slate-200 bg-white hover:border-slate-300 hover:bg-slate-50"
                }`}
              >
                <div
                  className={`flex h-8 w-8 shrink-0 items-center justify-center rounded-lg border ${
                    active
                      ? "border-brand-600/30 bg-brand-50 text-brand-600"
                      : "border-slate-200 bg-slate-50 text-slate-600"
                  }`}
                >
                  <Icon className="h-4 w-4" />
                </div>
                <div className="min-w-0 flex-1">
                  <div className="flex items-center justify-between gap-2">
                    <span className="text-xs font-semibold text-slate-900">
                      {p.title}
                    </span>
                    {active && <CheckCircle2 className="h-4 w-4 text-brand-600" />}
                  </div>
                  <p className="mt-1 text-xs leading-relaxed text-slate-500">
                    {p.description}
                  </p>
                </div>
              </button>
            );
          })}
        </div>
      </section>

      {/* Export / Import & Version History */}
      <section className="rounded-xl border border-slate-200 bg-white p-5">
        <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-100 pb-3">
          <div className="flex items-center gap-2">
            <History className="h-4 w-4 text-slate-500" />
            <div>
              <h3 className="text-sm font-semibold text-slate-900">
                Configuration Portability &amp; Version History
              </h3>
              <p className="text-xs text-slate-500">
                Export/import JSON configs, compare versions, and rollback safely.
              </p>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <button
              type="button"
              onClick={onExportJson}
              className="inline-flex items-center gap-1.5 rounded-lg border border-slate-300 bg-white px-3 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-50"
            >
              <Download className="h-3.5 w-3.5" />
              <span>Export JSON</span>
            </button>
            <button
              type="button"
              onClick={() => fileInputRef.current?.click()}
              className="inline-flex items-center gap-1.5 rounded-lg border border-slate-300 bg-white px-3 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-50"
            >
              <Upload className="h-3.5 w-3.5" />
              <span>Import JSON</span>
            </button>
            <input
              ref={fileInputRef}
              type="file"
              accept="application/json,.json"
              onChange={handleFileChange}
              className="hidden"
            />
            <button
              type="button"
              onClick={onLoadHistory}
              className="rounded-lg border border-slate-200 px-2.5 py-1.5 text-xs text-slate-600 hover:bg-slate-50"
            >
              Refresh History
            </button>
          </div>
        </div>

        <div className="mt-4 overflow-x-auto">
          <table className="w-full border-collapse text-left text-xs">
            <thead className="border-b border-slate-200 bg-slate-50 text-[11px] font-medium uppercase tracking-wider text-slate-500">
              <tr>
                <th className="px-3 py-2">Version</th>
                <th className="px-3 py-2">Profile</th>
                <th className="px-3 py-2">Primary / Fallback</th>
                <th className="px-3 py-2">Note</th>
                <th className="px-3 py-2">Saved</th>
                <th className="px-3 py-2 text-right">Actions</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {history.map((item) => (
                <tr key={item.id} className="hover:bg-slate-50/70">
                  <td className="px-3 py-2 font-mono font-semibold text-slate-900">
                    v{item.version}
                  </td>
                  <td className="px-3 py-2">
                    <StatusBadge tone={item.is_active ? "success" : "neutral"} showIcon={false}>
                      {item.profile_name}
                      {item.is_active ? " (Active)" : ""}
                    </StatusBadge>
                  </td>
                  <td className="px-3 py-2 font-mono text-[11px] text-slate-700">
                    {item.config.llm.primary_model} /{" "}
                    {item.config.llm.fallback_enabled ? item.config.llm.fallback_model || "none" : "off"}
                  </td>
                  <td className="px-3 py-2 text-slate-600">{item.note || "—"}</td>
                  <td className="whitespace-nowrap px-3 py-2 text-slate-500">
                    {formatDateTime(item.created_at)}
                  </td>
                  <td className="whitespace-nowrap px-3 py-2 text-right space-x-2">
                    <button
                      type="button"
                      onClick={() =>
                        setCompareVersion(
                          compareVersion === item.version ? null : item.version
                        )
                      }
                      className="rounded border border-slate-200 px-2 py-1 text-[11px] font-medium text-slate-700 hover:bg-slate-50"
                    >
                      {compareVersion === item.version ? "Hide Diff" : "Compare"}
                    </button>
                    {!item.is_active && (
                      <button
                        type="button"
                        onClick={() => onActivateVersion(item.version)}
                        className="inline-flex items-center gap-1 rounded bg-slate-900 px-2 py-1 text-[11px] font-medium text-white hover:bg-slate-800"
                      >
                        <RotateCcw className="h-3 w-3" />
                        <span>Activate</span>
                      </button>
                    )}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>

        {comparedEntry && (
          <div className="mt-4 rounded-lg border border-slate-200 bg-slate-50 p-3">
            <p className="text-xs font-semibold text-slate-800">
              Diff: Active (v{version}) vs Selected (v{comparedEntry.version})
            </p>
            <div className="mt-2 grid gap-2 sm:grid-cols-2 font-mono text-[11px]">
              <pre className="max-h-56 overflow-auto rounded border border-slate-200 bg-white p-2.5 text-slate-700">
                {JSON.stringify(savedConfig, null, 2)}
              </pre>
              <pre className="max-h-56 overflow-auto rounded border border-slate-200 bg-white p-2.5 text-slate-700">
                {JSON.stringify(comparedEntry.config, null, 2)}
              </pre>
            </div>
          </div>
        )}
      </section>
    </div>
  );
}

function SummaryItem({ label, value }) {
  return (
    <div className="rounded-lg border border-slate-200 bg-slate-50/70 px-3 py-2.5">
      <p className="text-[11px] font-medium text-slate-500">{label}</p>
      <p className="mt-0.5 truncate font-mono text-xs font-semibold text-slate-900" title={value}>
        {value}
      </p>
    </div>
  );
}
