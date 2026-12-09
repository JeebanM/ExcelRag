import { useCallback, useEffect, useState } from "react";
import {
  Activity,
  RefreshCw,
  RotateCcw,
  ArrowRight,
  CheckCircle2,
  AlertTriangle,
  XCircle,
  SkipForward,
} from "lucide-react";
import StatusBadge from "../StatusBadge.jsx";
import { CardSkeleton } from "../SkeletonLoader.jsx";
import {
  fetchPipelineMetrics,
  fetchPipelineTraces,
  resetCircuitBreakers,
} from "../../services/api.js";
import { formatDateTime, formatNumber } from "../../utils/formatters.js";

export default function MonitoringSection({ addToast }) {
  const [metrics, setMetrics] = useState(null);
  const [traces, setTraces] = useState([]);
  const [selectedTraceId, setSelectedTraceId] = useState(null);
  const [loading, setLoading] = useState(true);
  const [resetting, setResetting] = useState(false);

  const loadData = useCallback(async () => {
    setLoading(true);
    try {
      const [m, t] = await Promise.all([
        fetchPipelineMetrics(),
        fetchPipelineTraces(25),
      ]);
      setMetrics(m);
      setTraces(t);
      if (t.length > 0) {
        setSelectedTraceId((prev) => prev || t[0].id);
      }
    } catch (err) {
      addToast({
        type: "error",
        title: "Failed to load monitoring data",
        message: err instanceof Error ? err.message : "Monitoring endpoint error.",
      });
    } finally {
      setLoading(false);
    }
  }, [addToast]);

  useEffect(() => {
    loadData();
  }, [loadData]);

  async function handleResetBreakers() {
    setResetting(true);
    try {
      const res = await resetCircuitBreakers();
      addToast({ type: "success", title: "Breakers reset", message: res.detail });
      await loadData();
    } catch (err) {
      addToast({
        type: "error",
        title: "Reset failed",
        message: err instanceof Error ? err.message : "Failed to reset breakers.",
      });
    } finally {
      setResetting(false);
    }
  }

  if (loading && !metrics) {
    return (
      <div className="space-y-4">
        <CardSkeleton rows={3} />
        <CardSkeleton rows={5} />
      </div>
    );
  }

  const selectedTrace =
    traces.find((t) => t.id === selectedTraceId) || traces[0] || null;

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h2 className="text-sm font-semibold text-slate-900">
            Performance, Circuit Breakers &amp; Pipeline Traces
          </h2>
          <p className="text-xs text-slate-500">
            Real execution metrics recorded from PostgreSQL query_analytics and pipeline_traces.
          </p>
        </div>
        <button
          type="button"
          onClick={loadData}
          className="inline-flex items-center gap-1.5 rounded-lg border border-slate-300 bg-white px-3 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-50"
        >
          <RefreshCw className={`h-3.5 w-3.5 ${loading ? "animate-spin" : ""}`} />
          <span>Refresh Metrics</span>
        </button>
      </div>

      {/* KPI Metrics */}
      {metrics && (
        <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
          <MetricCard
            label="Queries (Total / OK / Failed)"
            value={`${metrics.total_queries} / ${metrics.successful_queries} / ${metrics.failed_queries}`}
            sub={`Cache Hit Rate: ${metrics.cache_hit_rate}%`}
          />
          <MetricCard
            label="Avg Response / LLM Latency"
            value={`${metrics.avg_response_time_ms} ms`}
            sub={`LLM: ${metrics.avg_llm_latency_ms} ms · Retrieval: ${metrics.avg_retrieval_latency_ms} ms`}
          />
          <MetricCard
            label="Gemini Calls & Tokens"
            value={formatNumber(metrics.total_gemini_api_calls)}
            sub={`In: ${formatNumber(metrics.total_input_tokens)} · Out: ${formatNumber(metrics.total_output_tokens)}`}
          />
          <MetricCard
            label="Fallback & Failures"
            value={`${metrics.fallback_activation_count} fallbacks`}
            sub={`Model Failures: ${metrics.primary_model_failures} · Rerank Avg: ${metrics.avg_reranking_latency_ms} ms`}
          />
        </div>
      )}

      {/* Circuit Breakers */}
      <section className="rounded-xl border border-slate-200 bg-white p-5">
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-100 pb-3">
          <div className="flex items-center gap-2">
            <Activity className="h-4 w-4 text-slate-500" />
            <h3 className="text-sm font-semibold text-slate-900">
              Model Circuit Breakers
            </h3>
          </div>
          <button
            type="button"
            onClick={handleResetBreakers}
            disabled={resetting}
            className="inline-flex items-center gap-1.5 rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-50 disabled:opacity-60"
          >
            <RotateCcw className="h-3.5 w-3.5" />
            <span>Reset Breakers</span>
          </button>
        </div>

        {!metrics?.circuit_breakers?.length ? (
          <p className="py-5 text-center text-xs text-slate-500">
            No model invocations recorded in this process yet (all breakers CLOSED).
          </p>
        ) : (
          <div className="mt-3 overflow-x-auto">
            <table className="w-full border-collapse text-left text-xs">
              <thead className="border-b border-slate-200 bg-slate-50 text-[11px] uppercase text-slate-500">
                <tr>
                  <th className="px-3 py-2">Model</th>
                  <th className="px-3 py-2">State</th>
                  <th className="px-3 py-2 text-right">Consecutive Failures</th>
                  <th className="px-3 py-2 text-right">Total OK / Fail</th>
                  <th className="px-3 py-2 text-right">Cooldown</th>
                  <th className="px-3 py-2">Last Error</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 font-mono text-[11px]">
                {metrics.circuit_breakers.map((cb) => (
                  <tr key={cb.model_name}>
                    <td className="px-3 py-2 font-semibold text-slate-900">
                      {cb.model_name}
                    </td>
                    <td className="px-3 py-2">
                      <StatusBadge
                        tone={
                          cb.state === "CLOSED"
                            ? "success"
                            : cb.state === "HALF_OPEN"
                            ? "warning"
                            : "error"
                        }
                        showIcon={false}
                      >
                        {cb.state}
                      </StatusBadge>
                    </td>
                    <td className="px-3 py-2 text-right tabular-nums">
                      {cb.failure_count} / {cb.failure_threshold}
                    </td>
                    <td className="px-3 py-2 text-right tabular-nums">
                      {cb.total_successes} / {cb.total_failures}
                    </td>
                    <td className="px-3 py-2 text-right tabular-nums">
                      {cb.cooldown_remaining_seconds}s
                    </td>
                    <td className="px-3 py-2 text-slate-600">
                      {cb.last_error_code || "—"}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>

      {/* Visual Pipeline Execution Trace */}
      <section className="rounded-xl border border-slate-200 bg-white p-5 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-100 pb-3">
          <div>
            <h3 className="text-sm font-semibold text-slate-900">
              Visual Pipeline Execution Trace
            </h3>
            <p className="text-xs text-slate-500">
              Stage-by-stage timing, status, and model fallback trace.
            </p>
          </div>
          {traces.length > 0 && (
            <select
              value={selectedTrace?.id || ""}
              onChange={(e) => setSelectedTraceId(Number(e.target.value))}
              className="max-w-xs rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-xs text-slate-800"
            >
              {traces.map((t) => (
                <option key={t.id} value={t.id}>
                  #{t.id} · {t.status} · {t.user_query.slice(0, 42)}
                </option>
              ))}
            </select>
          )}
        </div>

        {!selectedTrace ? (
          <p className="py-6 text-center text-xs text-slate-500">
            No pipeline execution traces recorded yet. Execute a query in Query Workspace.
          </p>
        ) : (
          <div className="space-y-4">
            <div className="flex flex-wrap items-center gap-3 rounded-lg border border-slate-200 bg-slate-50 p-3 text-xs">
              <StatusBadge
                tone={selectedTrace.status === "completed" ? "success" : "error"}
                showIcon={false}
              >
                {selectedTrace.status}
              </StatusBadge>
              <span className="font-mono text-slate-700">
                Primary: <strong>{selectedTrace.primary_model}</strong>
              </span>
              <span className="font-mono text-slate-700">
                Active: <strong>{selectedTrace.active_model}</strong>
              </span>
              {selectedTrace.fallback_used && (
                <StatusBadge tone="warning" showIcon={false}>
                  Fallback Activated
                </StatusBadge>
              )}
              {selectedTrace.cache_hit && (
                <StatusBadge tone="info" showIcon={false}>
                  Cache Hit
                </StatusBadge>
              )}
              <span className="ml-auto font-mono text-slate-600 tabular-nums">
                {selectedTrace.total_latency_ms} ms · {formatDateTime(selectedTrace.created_at)}
              </span>
            </div>

            {selectedTrace.error_message && (
              <div className="rounded-lg border border-red-200 bg-red-50 p-3 text-xs text-red-800">
                {selectedTrace.error_message}
              </div>
            )}

            {/* Stage Flow Cards */}
            <div className="flex flex-wrap items-stretch gap-2">
              {(selectedTrace.stages || []).map((st, idx) => {
                const Icon =
                  st.status === "completed"
                    ? CheckCircle2
                    : st.status === "skipped"
                    ? SkipForward
                    : st.status === "failed"
                    ? XCircle
                    : AlertTriangle;
                const tone =
                  st.status === "completed"
                    ? "border-emerald-200 bg-emerald-50/50 text-emerald-900"
                    : st.status === "skipped"
                    ? "border-slate-200 bg-slate-50 text-slate-500"
                    : "border-red-200 bg-red-50 text-red-900";

                return (
                  <div key={`${st.stage}-${idx}`} className="flex items-center gap-2">
                    <div className={`min-w-[140px] rounded-lg border p-2.5 text-xs ${tone}`}>
                      <div className="flex items-center justify-between gap-1.5">
                        <span className="font-semibold">{st.stage}</span>
                        <Icon className="h-3.5 w-3.5 shrink-0" />
                      </div>
                      <p className="mt-1 font-mono text-[11px] tabular-nums">
                        {Number(st.duration_ms || 0).toFixed(2)} ms
                      </p>
                      {st.metrics && Object.keys(st.metrics).length > 0 && (
                        <p className="mt-1 truncate font-mono text-[10px] opacity-80" title={JSON.stringify(st.metrics)}>
                          {Object.entries(st.metrics)
                            .slice(0, 2)
                            .map(([k, v]) => `${k}=${v}`)
                            .join(" · ")}
                        </p>
                      )}
                    </div>
                    {idx < selectedTrace.stages.length - 1 && (
                      <ArrowRight className="h-3.5 w-3.5 shrink-0 text-slate-400" />
                    )}
                  </div>
                );
              })}
            </div>
          </div>
        )}
      </section>
    </div>
  );
}

function MetricCard({ label, value, sub }) {
  return (
    <div className="rounded-xl border border-slate-200 bg-white p-4">
      <p className="text-xs font-medium text-slate-500">{label}</p>
      <p className="mt-1 text-lg font-semibold text-slate-900 tabular-nums">{value}</p>
      <p className="mt-0.5 text-[11px] text-slate-500 tabular-nums">{sub}</p>
    </div>
  );
}
