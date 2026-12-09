import { useCallback, useEffect, useState } from "react";
import { Search } from "lucide-react";
import StatusBadge from "./StatusBadge.jsx";
import { CardSkeleton, TableSkeleton } from "./SkeletonLoader.jsx";
import { fetchTokenAnalytics } from "../services/api.js";
import { formatDateTime, formatINR, formatNumber } from "../utils/formatters.js";

export default function TokenAnalyticsView({ addToast }) {
  const [search, setSearch] = useState("");
  const [statusFilter, setStatusFilter] = useState("");
  const [data, setData] = useState(null);
  const [loading, setLoading] = useState(true);

  const loadAnalytics = useCallback(async () => {
    setLoading(true);
    try {
      const res = await fetchTokenAnalytics({
        limit: 100,
        status: statusFilter,
        search,
      });
      setData(res);
    } catch (err) {
      addToast({
        type: "error",
        title: "Analytics unavailable",
        message: err instanceof Error ? err.message : "Failed to load token analytics.",
      });
    } finally {
      setLoading(false);
    }
  }, [statusFilter, search, addToast]);

  useEffect(() => {
    loadAnalytics();
  }, [loadAnalytics]);

  const agg = data?.aggregate;
  const history = data?.history || [];

  return (
    <div className="space-y-6">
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
