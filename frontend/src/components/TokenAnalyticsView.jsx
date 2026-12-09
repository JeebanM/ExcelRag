import { useCallback, useEffect, useState } from "react";
import { AlertTriangle, Cpu, RefreshCw, Search, ShieldCheck } from "lucide-react";
import StatusBadge from "./StatusBadge.jsx";
import { CardSkeleton, TableSkeleton } from "./SkeletonLoader.jsx";
import { fetchLLMUsage, fetchTokenAnalytics } from "../services/api.js";
import { formatDateTime, formatINR, formatNumber } from "../utils/formatters.js";

export default function TokenAnalyticsView({ addToast }) {
  const [search, setSearch] = useState("");
  const [statusFilter, setStatusFilter] = useState("");
  const [data, setData] = useState(null);
  const [llmUsage, setLlmUsage] = useState(null);
  const [startDateFilter, setStartDateFilter] = useState("");
  const [endDateFilter, setEndDateFilter] = useState("");
  const [modelFilter, setModelFilter] = useState("");
  const [operationFilter, setOperationFilter] = useState("");
  const [llmStatusFilter, setLlmStatusFilter] = useState("");
  const [loading, setLoading] = useState(true);

  const loadAnalytics = useCallback(async () => {
    setLoading(true);
    try {
      const [res, llmRes] = await Promise.all([
        fetchTokenAnalytics({
          limit: 100,
          status: statusFilter,
          search,
        }),
        fetchLLMUsage({
          startDate: startDateFilter,
          endDate: endDateFilter,
          model: modelFilter,
          operationType: operationFilter,
          status: llmStatusFilter,
          limit: 100,
        }),
      ]);
      setData(res);
      setLlmUsage(llmRes);
    } catch (err) {
      addToast({
        type: "error",
        title: "Analytics unavailable",
        message: err instanceof Error ? err.message : "Failed to load token analytics.",
      });
    } finally {
      setLoading(false);
    }
  }, [
    statusFilter,
    search,
    startDateFilter,
    endDateFilter,
    modelFilter,
    operationFilter,
    llmStatusFilter,
    addToast,
  ]);

  useEffect(() => {
    loadAnalytics();
  }, [loadAnalytics]);

  const agg = data?.aggregate;
  const history = data?.history || [];
  const budgetStatus = llmUsage?.budget_status;
  const knownModels = (llmUsage?.by_model || []).map((m) => m.model_name);

  return (
    <div className="space-y-6">
      {/* LLM Usage & Cost Monitoring (Phase 6 & 9) */}
      <section className="rounded-xl border border-slate-200 bg-white p-5 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-100 pb-3">
          <div className="flex items-center gap-2.5">
            <div className="flex h-8 w-8 items-center justify-center rounded-lg border border-slate-200 bg-slate-50 text-slate-700">
              <Cpu className="h-4 w-4" />
            </div>
            <div>
              <h2 className="text-sm font-semibold text-slate-900">
                LLM Usage &amp; Cost Monitoring
              </h2>
              <p className="text-xs text-slate-500">
                Real Gemini response usage_metadata telemetry across query understanding, embeddings, reranking &amp; phrasing
              </p>
            </div>
          </div>

          <div className="flex items-center gap-2">
            <StatusBadge tone={llmUsage?.billing_tier === "paid" ? "info" : "success"}>
              {llmUsage?.billing_tier === "paid" ? "Paid Tier Estimate" : "Free Tier ($0 Billing)"}
            </StatusBadge>
            <button
              type="button"
              onClick={loadAnalytics}
              className="inline-flex items-center gap-1 rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-50"
            >
              <RefreshCw className="h-3.5 w-3.5" />
              <span>Refresh</span>
            </button>
          </div>
        </div>

        {llmUsage?.cost_note && (
          <div className="flex items-start gap-2 rounded-lg border border-slate-200 bg-slate-50 p-3 text-xs text-slate-700">
            <ShieldCheck className="mt-0.5 h-4 w-4 shrink-0 text-emerald-600" />
            <span>{llmUsage.cost_note}</span>
          </div>
        )}

        {budgetStatus?.warnings?.length > 0 && (
          <div
            className={`flex items-start gap-2 rounded-lg border p-3 text-xs ${
              budgetStatus.hard_stop_active
                ? "border-red-200 bg-red-50 text-red-900"
                : "border-amber-200 bg-amber-50 text-amber-900"
            }`}
          >
            <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0" />
            <div className="space-y-0.5">
              {budgetStatus.warnings.map((w, i) => (
                <p key={i} className="font-medium">
                  {w}
                </p>
              ))}
            </div>
          </div>
        )}

        {/* Operation-Level Filter Bar */}
        <div className="grid gap-2.5 sm:grid-cols-2 lg:grid-cols-5">
          <input
            type="date"
            value={startDateFilter}
            onChange={(e) => setStartDateFilter(e.target.value)}
            aria-label="Filter start date"
            className="rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-xs text-slate-800"
          />
          <input
            type="date"
            value={endDateFilter}
            onChange={(e) => setEndDateFilter(e.target.value)}
            aria-label="Filter end date"
            className="rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-xs text-slate-800"
          />
          <select
            value={modelFilter}
            onChange={(e) => setModelFilter(e.target.value)}
            aria-label="Filter by Gemini model"
            className="rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-xs text-slate-800"
          >
            <option value="">All Models</option>
            {knownModels.map((m) => (
              <option key={m} value={m}>
                {m}
              </option>
            ))}
          </select>
          <select
            value={operationFilter}
            onChange={(e) => setOperationFilter(e.target.value)}
            aria-label="Filter by operation type"
            className="rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-xs text-slate-800"
          >
            <option value="">All Operations</option>
            <option value="query_understanding">Query Understanding</option>
            <option value="embedding_generation">Embedding Generation</option>
            <option value="reranking">Reranking</option>
            <option value="answer_generation">Answer Generation</option>
          </select>
          <select
            value={llmStatusFilter}
            onChange={(e) => setLlmStatusFilter(e.target.value)}
            aria-label="Filter by request outcome"
            className="rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-xs text-slate-800"
          >
            <option value="">All Outcomes</option>
            <option value="success">Succeeded</option>
            <option value="failed">Failed / Errors</option>
          </select>
        </div>

        {/* Granular Usage KPIs */}
        <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-5">
          <KpiCard
            label="Gemini Tokens (Real)"
            value={formatNumber(llmUsage?.total_tokens ?? 0)}
            sub={`In: ${formatNumber(llmUsage?.total_input_tokens ?? 0)} · Out: ${formatNumber(llmUsage?.total_output_tokens ?? 0)} · Cached: ${formatNumber(llmUsage?.total_cached_tokens ?? 0)}`}
          />
          <KpiCard
            label="Gemini Requests"
            value={formatNumber(llmUsage?.total_gemini_requests ?? 0)}
            sub={`${llmUsage?.usage_unavailable_requests ?? 0} usage unavailable`}
          />
          <KpiCard
            label="Cache Hit Rate"
            value={`${llmUsage?.cache_hit_rate_pct ?? 0}%`}
            sub={`${llmUsage?.cache_hits ?? 0} cache hit(s)`}
          />
          <KpiCard
            label="Errors (429 / 503)"
            value={`${llmUsage?.error_429_count ?? 0} / ${llmUsage?.error_503_count ?? 0}`}
            sub={`${llmUsage?.failed_requests ?? 0} failed total`}
          />
          <KpiCard
            label="Estimated Cost"
            value={
              llmUsage?.estimated_cost_usd != null
                ? `$${Number(llmUsage.estimated_cost_usd).toFixed(4)}`
                : "N/A"
            }
            sub={`Daily: ${formatNumber(llmUsage?.daily_tokens_used ?? 0)} · Monthly: ${formatNumber(llmUsage?.monthly_tokens_used ?? 0)}`}
          />
        </div>

        {budgetStatus && (
          <div className="grid gap-3 sm:grid-cols-2">
            <BudgetBar
              label="Daily Token Budget"
              used={budgetStatus.daily_tokens_used}
              budget={budgetStatus.daily_token_budget}
              pct={budgetStatus.daily_utilization_pct}
            />
            <BudgetBar
              label="Monthly Token Budget"
              used={budgetStatus.monthly_tokens_used}
              budget={budgetStatus.monthly_token_budget}
              pct={budgetStatus.monthly_utilization_pct}
            />
          </div>
        )}

        {/* Usage by Model & Operation */}
        <div className="grid gap-4 lg:grid-cols-2">
          <div className="rounded-lg border border-slate-200 overflow-hidden">
            <div className="border-b border-slate-200 bg-slate-50 px-3 py-2 text-xs font-semibold text-slate-700">
              Usage by Model
            </div>
            {(llmUsage?.by_model || []).length === 0 ? (
              <p className="p-4 text-center text-xs text-slate-400">No model calls recorded.</p>
            ) : (
              <table className="w-full text-left text-xs">
                <thead className="border-b border-slate-100 text-[11px] text-slate-500">
                  <tr>
                    <th className="px-3 py-2">Model</th>
                    <th className="px-3 py-2 text-right">Reqs</th>
                    <th className="px-3 py-2 text-right">Fail</th>
                    <th className="px-3 py-2 text-right">Tokens</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100">
                  {llmUsage.by_model.map((m) => (
                    <tr key={m.model_name}>
                      <td className="px-3 py-2 font-mono text-[11px] text-slate-800">{m.model_name}</td>
                      <td className="px-3 py-2 text-right tabular-nums">{m.requests}</td>
                      <td className="px-3 py-2 text-right tabular-nums text-red-700">{m.failed_requests}</td>
                      <td className="px-3 py-2 text-right font-semibold tabular-nums">{formatNumber(m.total_tokens)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            )}
          </div>

          <div className="rounded-lg border border-slate-200 overflow-hidden">
            <div className="border-b border-slate-200 bg-slate-50 px-3 py-2 text-xs font-semibold text-slate-700">
              Usage by Operation
            </div>
            {(llmUsage?.by_operation || []).length === 0 ? (
              <p className="p-4 text-center text-xs text-slate-400">No operation telemetry yet.</p>
            ) : (
              <table className="w-full text-left text-xs">
                <thead className="border-b border-slate-100 text-[11px] text-slate-500">
                  <tr>
                    <th className="px-3 py-2">Operation</th>
                    <th className="px-3 py-2 text-right">Reqs</th>
                    <th className="px-3 py-2 text-right">Avg ms</th>
                    <th className="px-3 py-2 text-right">Tokens</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100">
                  {llmUsage.by_operation.map((op) => (
                    <tr key={op.operation_type}>
                      <td className="px-3 py-2 font-mono text-[11px] text-slate-800">{op.operation_type}</td>
                      <td className="px-3 py-2 text-right tabular-nums">{op.requests}</td>
                      <td className="px-3 py-2 text-right tabular-nums">{op.avg_latency_ms}</td>
                      <td className="px-3 py-2 text-right font-semibold tabular-nums">{formatNumber(op.total_tokens)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            )}
          </div>
        </div>

        {/* Daily Token Trend */}
        {(llmUsage?.daily_trends || []).length > 0 && (
          <div className="rounded-lg border border-slate-200 overflow-hidden">
            <div className="border-b border-slate-200 bg-slate-50 px-3 py-2 text-xs font-semibold text-slate-700">
              Daily Token Usage Trend
            </div>
            <div className="divide-y divide-slate-100 text-xs">
              {llmUsage.daily_trends.slice(-10).map((d) => (
                <div key={d.date} className="flex flex-wrap items-center justify-between gap-2 px-3 py-2">
                  <span className="font-mono text-slate-800">{d.date}</span>
                  <span className="text-slate-600 tabular-nums">
                    Reqs: <strong>{d.requests}</strong> · Cache Hits: <strong>{d.cache_hits}</strong> · In/Out:{" "}
                    {formatNumber(d.input_tokens)}/{formatNumber(d.output_tokens)} · Total:{" "}
                    <strong>{formatNumber(d.total_tokens)}</strong>
                    {d.error_429_count + d.error_503_count > 0
                      ? ` · Errors (429:${d.error_429_count}, 503:${d.error_503_count})`
                      : ""}
                  </span>
                </div>
              ))}
            </div>
          </div>
        )}
      </section>

      {/* Aggregate Token & Latency Cards */}
      {loading && !agg ? (
        <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
          <CardSkeleton rows={2} />
          <CardSkeleton rows={2} />
          <CardSkeleton rows={2} />
          <CardSkeleton rows={2} />
        </div>
      ) : (
        <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
          <KpiCard
            label="Total Queries"
            value={formatNumber(agg?.total_queries ?? 0)}
            sub={`${formatNumber(agg?.successful_queries ?? 0)} completed`}
          />
          <KpiCard
            label="Total Tokens Consumed"
            value={formatNumber(agg?.total_tokens ?? 0)}
            sub={`In: ${formatNumber(agg?.total_input_tokens ?? 0)} · Out: ${formatNumber(agg?.total_output_tokens ?? 0)}`}
          />
          <KpiCard
            label="Avg Tokens / Query"
            value={formatNumber(agg?.avg_tokens_per_query ?? 0)}
            sub={`${agg?.actual_usage_queries ?? 0} actual · ${agg?.estimated_usage_queries ?? 0} estimated`}
          />
          <KpiCard
            label="Avg Query Latency"
            value={`${agg?.avg_latency_ms ?? 0} ms`}
            sub={`${formatNumber(agg?.total_records_retrieved ?? 0)} SQL rows retrieved total`}
          />
        </div>
      )}

      {/* Filter Bar */}
      <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-slate-200 bg-white p-4">
        <div className="relative flex-1 min-w-[220px]">
          <Search className="pointer-events-none absolute left-3 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-slate-400" />
          <input
            type="text"
            value={search}
            onChange={(e) => setSearch(e.target.value)}
            placeholder="Search query history..."
            aria-label="Search query history"
            className="w-full rounded-lg border border-slate-300 py-1.5 pl-8 pr-3 text-xs text-slate-900 placeholder:text-slate-400 focus:border-brand-600 focus:outline-none"
          />
        </div>

        <div className="flex items-center gap-2">
          <label htmlFor="status-filter" className="text-xs font-medium text-slate-600">
            Status
          </label>
          <select
            id="status-filter"
            value={statusFilter}
            onChange={(e) => setStatusFilter(e.target.value)}
            className="rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-xs text-slate-800 focus:border-brand-600 focus:outline-none"
          >
            <option value="">All</option>
            <option value="completed">Completed</option>
            <option value="clarification_needed">Clarification Needed</option>
            <option value="unsupported">Unsupported</option>
            <option value="rejected">Rejected</option>
          </select>
        </div>
      </div>

      {/* History Table */}
      {loading ? (
        <TableSkeleton rows={6} cols={5} />
      ) : (
        <div className="overflow-hidden rounded-xl border border-slate-200 bg-white">
          <div className="border-b border-slate-200 px-4 py-3 text-xs font-semibold text-slate-900">
            Query Execution &amp; Token History ({history.length})
          </div>

          {history.length === 0 ? (
            <div className="p-10 text-center text-xs text-slate-500">
              No query analytics recorded yet. Run a query in Query Workspace to capture live token metrics.
            </div>
          ) : (
            <div className="overflow-x-auto">
              <table className="w-full border-collapse text-left text-xs">
                <thead className="border-b border-slate-200 bg-slate-50 text-[11px] font-medium uppercase tracking-wider text-slate-500">
                  <tr>
                    <th className="px-4 py-2.5">Query</th>
                    <th className="px-4 py-2.5">Range / Op</th>
                    <th className="px-4 py-2.5 text-right">Result</th>
                    <th className="px-4 py-2.5 text-right">Rows</th>
                    <th className="px-4 py-2.5 text-right">Tokens (In / Out / Total)</th>
                    <th className="px-4 py-2.5">Usage Type</th>
                    <th className="px-4 py-2.5 text-right">Latency</th>
                    <th className="px-4 py-2.5">Status</th>
                    <th className="px-4 py-2.5">Executed</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100">
                  {history.map((item) => (
                    <tr key={item.id} className="hover:bg-slate-50/70">
                      <td className="max-w-[240px] truncate px-4 py-2.5 font-medium text-slate-900" title={item.user_query}>
                        {item.user_query}
                      </td>
                      <td className="whitespace-nowrap px-4 py-2.5 font-mono text-[11px] text-slate-600 tabular-nums">
                        {item.aggregation_type || "—"}
                        {item.start_date && item.end_date
                          ? ` (${item.start_date}..${item.end_date})`
                          : ""}
                      </td>
                      <td className="whitespace-nowrap px-4 py-2.5 text-right font-medium text-slate-900 tabular-nums">
                        {item.result_value !== null
                          ? item.aggregation_type === "COUNT"
                            ? formatNumber(item.result_value)
                            : formatINR(item.result_value)
                          : "—"}
                      </td>
                      <td className="whitespace-nowrap px-4 py-2.5 text-right text-slate-700 tabular-nums">
                        {item.retrieved_record_count}
                      </td>
                      <td className="whitespace-nowrap px-4 py-2.5 text-right font-mono text-[11px] text-slate-800 tabular-nums">
                        {item.input_tokens} / {item.output_tokens} /{" "}
                        <strong>{item.total_tokens}</strong>
                      </td>
                      <td className="whitespace-nowrap px-4 py-2.5">
                        <StatusBadge
                          tone={item.is_estimated ? "warning" : "info"}
                          showIcon={false}
                        >
                          {item.is_estimated ? "Estimated" : "Actual"}
                        </StatusBadge>
                      </td>
                      <td className="whitespace-nowrap px-4 py-2.5 text-right text-slate-600 tabular-nums">
                        {item.latency_ms} ms
                      </td>
                      <td className="whitespace-nowrap px-4 py-2.5">
                        <StatusBadge
                          tone={
                            item.status === "completed"
                              ? "success"
                              : item.status === "clarification_needed"
                              ? "warning"
                              : item.status === "rejected"
                              ? "error"
                              : "neutral"
                          }
                          showIcon={false}
                        >
                          {item.status}
                        </StatusBadge>
                      </td>
                      <td className="whitespace-nowrap px-4 py-2.5 text-slate-500">
                        {formatDateTime(item.created_at)}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </div>
      )}
    </div>
  );
}

function KpiCard({ label, value, sub }) {
  return (
    <div className="rounded-xl border border-slate-200 bg-white p-4">
      <p className="text-xs font-medium text-slate-500">{label}</p>
      <p className="mt-1.5 text-2xl font-semibold tracking-tight text-slate-900 tabular-nums">
        {value}
      </p>
      <p className="mt-1 text-xs text-slate-500 tabular-nums">{sub}</p>
    </div>
  );
}

function BudgetBar({ label, used, budget, pct }) {
  const clamped = Math.min(100, Math.max(0, Number(pct || 0)));
  const barTone =
    clamped >= 100
      ? "bg-red-600"
      : clamped >= 85
      ? "bg-amber-600"
      : clamped >= 70
      ? "bg-amber-400"
      : "bg-emerald-600";

  return (
    <div className="rounded-lg border border-slate-200 bg-slate-50/70 p-3">
      <div className="flex items-center justify-between text-xs">
        <span className="font-medium text-slate-700">{label}</span>
        <span className="font-mono text-[11px] text-slate-600 tabular-nums">
          {formatNumber(used)} / {formatNumber(budget)} ({clamped.toFixed(1)}%)
        </span>
      </div>
      <div className="mt-2 h-2 w-full overflow-hidden rounded-full bg-slate-200">
        <div className={`h-full transition-all ${barTone}`} style={{ width: `${clamped}%` }} />
      </div>
    </div>
  );
}
