import { useState } from "react";
import { AlertTriangle, Calculator, CalendarRange, Database, Play } from "lucide-react";
import StatusBadge from "../StatusBadge.jsx";
import { testQueryPipeline } from "../../services/api.js";
import { formatINR } from "../../utils/formatters.js";

const QUICK_QUERIES = [
  "first week January profit",
  "Jan 3 to Jan 10 profit",
  "Q1 2026 average profit",
  "profit on Jan 7",
  "how is profit calculated?",
];

export default function TestQueryDebugSection({
  temporalFiltering,
  retrieval,
  reranking,
  addToast,
}) {
  const [query, setQuery] = useState("first week January profit");
  const [running, setRunning] = useState(false);
  const [debugResult, setDebugResult] = useState(null);

  async function handleRunDebug(targetQuery = query) {
    const trimmed = targetQuery.trim();
    if (!trimmed) return;
    setRunning(true);
    try {
      const res = await testQueryPipeline(trimmed, {
        temporalFilteringConfig: temporalFiltering,
        retrievalConfig: retrieval,
        rerankingConfig: reranking,
      });
      setDebugResult(res);
      addToast({
        type: "success",
        title: "Test query completed",
        message: `Matched ${res.files_matched.length} file(s) in ${res.latency_ms} ms.`,
      });
    } catch (err) {
      addToast({
        type: "error",
        title: "Test query failed",
        message: err instanceof Error ? err.message : "Failed to run test query.",
      });
    } finally {
      setRunning(false);
    }
  }

  return (
    <div className="space-y-6">
      <section className="rounded-xl border border-slate-200 bg-white p-5 space-y-4">
        <div>
          <h2 className="text-sm font-semibold text-slate-900">
            Test Query Debug View
          </h2>
          <p className="text-xs text-slate-500">
            Inspect parsed temporal intent, SQL filter applied, matched files, and deterministic SQL/Python aggregate.
          </p>
        </div>

        <div className="flex flex-col gap-2 sm:flex-row">
          <input
            type="text"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="Enter a test query (e.g., first week January profit)..."
            className="flex-1 rounded-lg border border-slate-300 px-3 py-2 text-xs"
          />
          <button
            type="button"
            onClick={() => handleRunDebug()}
            disabled={running}
            className="inline-flex items-center justify-center gap-1.5 rounded-lg bg-slate-900 px-3.5 py-2 text-xs font-medium text-white hover:bg-slate-800 disabled:opacity-60"
          >
            <Play className="h-3.5 w-3.5" />
            <span>{running ? "Running..." : "Run Debug Query"}</span>
          </button>
        </div>

        <div className="flex flex-wrap items-center gap-1.5">
          <span className="text-[11px] text-slate-400">Presets:</span>
          {QUICK_QUERIES.map((q) => (
            <button
              key={q}
              type="button"
              onClick={() => {
                setQuery(q);
                handleRunDebug(q);
              }}
              className="rounded border border-slate-200 bg-slate-50 px-2 py-1 text-[11px] text-slate-600 hover:bg-slate-100 hover:text-slate-900"
            >
              {q}
            </button>
          ))}
        </div>
      </section>

      {debugResult && (
        <div className="space-y-4">
          {/* Parsed Intent + SQL Filter + Aggregate Summary */}
          <div className="grid gap-4 lg:grid-cols-2">
            <section className="rounded-xl border border-slate-200 bg-white p-4 space-y-3">
              <div className="flex items-center justify-between">
                <div className="flex items-center gap-2">
                  <CalendarRange className="h-4 w-4 text-slate-500" />
                  <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-600">
                    Parsed Temporal Intent
                  </h3>
                </div>
                <StatusBadge
                  tone={debugResult.date_filter_applied ? "success" : "neutral"}
                  showIcon={false}
                >
                  {debugResult.parsed_temporal?.parser_source || "rules"} · conf{" "}
                  {(debugResult.parsed_temporal?.confidence ?? 0).toFixed(2)}
                </StatusBadge>
              </div>

              <pre className="overflow-x-auto rounded-lg border border-slate-200 bg-slate-50 p-3 font-mono text-[11px] text-slate-800">
                {JSON.stringify(debugResult.parsed_temporal, null, 2)}
              </pre>

              <div className="rounded-lg border border-slate-200 bg-slate-50/70 p-2.5 text-xs">
                <div className="flex items-center gap-1.5 font-medium text-slate-700">
                  <Database className="h-3.5 w-3.5 text-slate-500" />
                  <span>SQL Filter Applied</span>
                </div>
                <p className="mt-1 font-mono text-[11px] text-slate-800 break-all">
                  {debugResult.sql_filter_applied || "None (full-index semantic/keyword search)"}
                </p>
              </div>
            </section>

            <section className="rounded-xl border border-slate-200 bg-white p-4 space-y-3">
              <div className="flex items-center justify-between">
                <div className="flex items-center gap-2">
                  <Calculator className="h-4 w-4 text-slate-500" />
                  <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-600">
                    Computed Aggregate &amp; Answer
                  </h3>
                </div>
                <StatusBadge
                  tone={debugResult.reranking_skipped ? "info" : "neutral"}
                  showIcon={false}
                >
                  {debugResult.reranking_skipped
                    ? `Rerank Skipped (${debugResult.reranking_skip_reason || "skipped"})`
                    : "Reranker Applied"}
                </StatusBadge>
              </div>

              {debugResult.computed_aggregate ? (
                <div className="grid grid-cols-2 gap-2.5 text-xs">
                  <div className="rounded-lg border border-slate-200 bg-slate-50 px-3 py-2">
                    <p className="text-[11px] text-slate-500">Computed Result</p>
                    <p className="font-mono text-base font-semibold text-slate-900">
                      {debugResult.computed_aggregate.formatted_result}
                    </p>
                  </div>
                  <div className="rounded-lg border border-slate-200 bg-slate-50 px-3 py-2">
                    <p className="text-[11px] text-slate-500">Operation / Coverage</p>
                    <p className="font-mono text-sm font-semibold text-slate-900">
                      {debugResult.computed_aggregate.operation} ·{" "}
                      {debugResult.computed_aggregate.record_count}/
                      {debugResult.computed_aggregate.expected_days} days
                    </p>
                  </div>
                </div>
              ) : (
                <p className="text-xs text-slate-500">
                  No deterministic numeric aggregate for this query.
                </p>
              )}

              {debugResult.computed_aggregate?.missing_dates?.length > 0 && (
                <div className="flex items-start gap-2 rounded-lg border border-amber-200 bg-amber-50 p-2.5 text-xs text-amber-900">
                  <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-amber-600" />
                  <div>
                    <span className="font-semibold">Missing days: </span>
                    <span className="font-mono">
                      {debugResult.computed_aggregate.missing_dates.join(", ")}
                    </span>
                  </div>
                </div>
              )}

              <div className="rounded-lg border border-slate-200 bg-slate-50/70 p-3 text-xs leading-relaxed text-slate-800">
                {debugResult.answer_preview}
              </div>
            </section>
          </div>

          {/* Matched Files Table */}
          <section className="rounded-xl border border-slate-200 bg-white p-4">
            <div className="mb-3 flex items-center justify-between">
              <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-600">
                Files Matched ({debugResult.files_matched.length})
              </h3>
              <span className="font-mono text-[11px] text-slate-500">
                {debugResult.latency_ms} ms
              </span>
            </div>

            {debugResult.files_matched.length === 0 ? (
              <p className="text-xs text-slate-500">No files matched.</p>
            ) : (
              <div className="max-h-72 overflow-auto rounded-lg border border-slate-200">
                <table className="w-full border-collapse text-left text-xs">
                  <thead className="sticky top-0 border-b border-slate-200 bg-slate-50 text-[11px] font-medium uppercase text-slate-500">
                    <tr>
                      <th className="px-3 py-2">Date</th>
                      <th className="px-3 py-2">Filename</th>
                      <th className="px-3 py-2 text-right">Profit</th>
                      <th className="px-3 py-2">Range Check</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100">
                    {debugResult.files_matched.map((f, i) => (
                      <tr
                        key={`${f.source_id}-${i}`}
                        className={f.in_date_range ? "hover:bg-slate-50/70" : "bg-red-50 text-red-800"}
                      >
                        <td className="px-3 py-2 font-mono">{f.date || "n/a"}</td>
                        <td className="px-3 py-2 font-mono text-[11px]">{f.file_name}</td>
                        <td className="px-3 py-2 text-right font-mono tabular-nums">
                          {f.profit !== null && f.profit !== undefined ? formatINR(f.profit) : "—"}
                        </td>
                        <td className="px-3 py-2">
                          <StatusBadge
                            tone={f.in_date_range ? "success" : "error"}
                            showIcon={false}
                          >
                            {f.in_date_range ? "In Range" : "Out of Range"}
                          </StatusBadge>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </section>
        </div>
      )}
    </div>
  );
}
