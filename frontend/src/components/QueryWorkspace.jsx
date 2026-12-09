import { useState } from "react";
import {
  Send,
  AlertTriangle,
  AlertCircle,
  HelpCircle,
  FileSpreadsheet,
  Clock,
  Cpu,
  CalendarRange,
  Calculator,
  Sparkles,
} from "lucide-react";
import StatusBadge from "./StatusBadge.jsx";
import { CardSkeleton } from "./SkeletonLoader.jsx";
import { submitFinancialQuery } from "../services/api.js";
import { formatINR, formatNumber } from "../utils/formatters.js";

const SAMPLE_PROMPTS = [
  "Give me the total profit for the first week of January.",
  "Calculate profit from 1 March to 15 March.",
  "What is the total profit for February?",
  "Give me the average profit for the last 10 days of June.",
  "Which day had the highest profit?",
];

export default function QueryWorkspace({
  completeness,
  onQueryCompleted,
  addToast,
}) {
  const [queryText, setQueryText] = useState("");
  const [enableLlmPhrasing, setEnableLlmPhrasing] = useState(true);
  const [submitting, setSubmitting] = useState(false);
  const [validationError, setValidationError] = useState("");
  const [apiError, setApiError] = useState("");
  const [entries, setEntries] = useState([]);
  const [selectedEntryId, setSelectedEntryId] = useState(null);

  const selectedEntry =
    entries.find((e) => e.id === selectedEntryId) || entries[0] || null;

  async function executeQuery(textToRun) {
    const trimmed = textToRun.trim();
    if (!trimmed) {
      setValidationError("Enter a financial question to query the 2026 profit dataset.");
      return;
    }

    setValidationError("");
    setApiError("");
    setSubmitting(true);

    try {
      const result = await submitFinancialQuery(trimmed, enableLlmPhrasing);
      const item = {
        id: `${result.query_id}-${Date.now()}`,
        prompt: trimmed,
        response: result,
        timestamp: new Date().toISOString(),
      };
      setEntries((prev) => [item, ...prev]);
      setSelectedEntryId(item.id);
      setQueryText("");
      if (onQueryCompleted) {
        onQueryCompleted();
      }
    } catch (err) {
      const msg =
        err instanceof Error
          ? err.message
          : "Unable to process financial query.";
      setApiError(msg);
      addToast({
        type: "error",
        title: "Query failed",
        message: msg,
      });
    } finally {
      setSubmitting(false);
    }
  }

  function handleSubmit(e) {
    e.preventDefault();
    executeQuery(queryText);
  }

  const indexed = completeness?.indexed_unique_dates ?? 0;

  return (
    <div className="space-y-6">
      {indexed === 0 && (
        <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-amber-200 bg-amber-50 px-4 py-3 text-sm text-amber-900">
          <div className="flex items-start gap-2.5">
            <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-amber-600" />
            <div>
              <p className="font-medium">No indexed 2026 profit records found</p>
              <p className="text-xs text-amber-800">
                Synchronize Excel files from Google Drive or the local sample directory in{" "}
                <span className="font-semibold">Drive &amp; Ingestion</span> before querying.
              </p>
            </div>
          </div>
        </div>
      )}

      {/* Query composer */}
      <section className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm sm:p-5">
        <form onSubmit={handleSubmit} noValidate>
          <label
            htmlFor="financial-query-input"
            className="block text-xs font-medium uppercase tracking-wider text-slate-500"
          >
            Ask a natural-language question about 2026 daily profit
          </label>
          <div className="mt-2 flex flex-col gap-2.5 sm:flex-row">
            <input
              id="financial-query-input"
              type="text"
              value={queryText}
              onChange={(e) => {
                setQueryText(e.target.value);
                if (validationError) setValidationError("");
              }}
              placeholder="e.g., Give me the total profit for the first week of January."
              disabled={submitting}
              className="flex-1 rounded-lg border border-slate-300 bg-white px-3.5 py-2.5 text-sm text-slate-900 placeholder:text-slate-400 focus:border-brand-600 focus:outline-none focus:ring-2 focus:ring-brand-500/20 disabled:bg-slate-50"
            />
            <button
              type="submit"
              disabled={submitting}
              className="inline-flex items-center justify-center gap-2 rounded-lg bg-slate-900 px-4 py-2.5 text-sm font-medium text-white hover:bg-slate-800 focus:outline-none focus:ring-2 focus:ring-slate-900/20 disabled:cursor-not-allowed disabled:opacity-60"
            >
              <Send className="h-4 w-4" />
              <span>{submitting ? "Analyzing..." : "Run Query"}</span>
            </button>
          </div>
          <div className="mt-3 flex flex-wrap items-center justify-between gap-2">
            <label className="inline-flex items-center gap-2 text-xs text-slate-600">
              <input
                type="checkbox"
                checked={enableLlmPhrasing}
                onChange={(e) => setEnableLlmPhrasing(e.target.checked)}
                disabled={submitting}
                className="h-3.5 w-3.5 rounded border-slate-300 text-brand-600"
              />
              <span>Use Gemini for natural-language phrasing (math stays deterministic)</span>
            </label>
          </div>
          {validationError && (
            <p className="mt-2 text-xs font-medium text-red-600" role="alert">
              {validationError}
            </p>
          )}
        </form>

        <div className="mt-3 flex flex-wrap items-center gap-1.5">
          <span className="mr-1 text-xs text-slate-400">Examples:</span>
          {SAMPLE_PROMPTS.map((sample) => (
            <button
              key={sample}
              type="button"
              disabled={submitting}
              onClick={() => {
                setQueryText(sample);
                executeQuery(sample);
              }}
              className="rounded-md border border-slate-200 bg-slate-50 px-2.5 py-1 text-xs text-slate-600 transition-colors hover:border-slate-300 hover:bg-slate-100 hover:text-slate-900 disabled:opacity-50"
            >
              {sample}
            </button>
          ))}
        </div>
      </section>

      {apiError && (
        <div
          role="alert"
          className="flex items-start gap-2.5 rounded-xl border border-red-200 bg-red-50 p-4 text-sm text-red-800"
        >
          <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 text-red-600" />
          <div>
            <p className="font-medium">Unable to execute query</p>
            <p className="mt-0.5 text-xs text-red-700">{apiError}</p>
          </div>
        </div>
      )}

      {submitting && (
        <div className="grid gap-4 lg:grid-cols-3">
          <div className="lg:col-span-2">
            <CardSkeleton rows={4} />
          </div>
          <CardSkeleton rows={4} />
        </div>
      )}

      {!submitting && !selectedEntry && (
        <div className="rounded-xl border border-dashed border-slate-300 bg-white p-10 text-center">
          <Sparkles className="mx-auto h-6 w-6 text-slate-400" />
          <h2 className="mt-3 text-sm font-semibold text-slate-900">
            Ready for structured financial retrieval
          </h2>
          <p className="mx-auto mt-1 max-w-md text-xs leading-relaxed text-slate-500">
            Gemini converts your question into validated date parameters, PostgreSQL fetches only
            matching records, and Python computes exact totals with zero spreadsheet rows sent to the LLM.
          </p>
        </div>
      )}

      {!submitting && selectedEntry && (
        <div className="grid gap-6 lg:grid-cols-12">
          {/* Left / Main inspection */}
          <div className="space-y-4 lg:col-span-8">
            <ResultInspector response={selectedEntry.response} prompt={selectedEntry.prompt} />
          </div>

          {/* Right / Session conversation thread + structured parse */}
          <div className="space-y-4 lg:col-span-4">
            <ParsedQueryCard response={selectedEntry.response} />

            <div className="rounded-xl border border-slate-200 bg-white p-4">
              <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-500">
                Session Queries ({entries.length})
              </h3>
              <ul className="mt-3 space-y-1.5">
                {entries.map((entry) => {
                  const isSelected = entry.id === selectedEntry.id;
                  return (
                    <li key={entry.id}>
                      <button
                        type="button"
                        onClick={() => setSelectedEntryId(entry.id)}
                        className={`w-full rounded-lg border px-3 py-2 text-left transition-colors ${
                          isSelected
                            ? "border-brand-600/40 bg-brand-50/50 text-slate-900"
                            : "border-slate-200 bg-white text-slate-700 hover:bg-slate-50"
                        }`}
                      >
                        <p className="truncate text-xs font-medium">
                          {entry.prompt}
                        </p>
                        <div className="mt-1 flex items-center justify-between text-[11px] text-slate-500 tabular-nums">
                          <span>
                            {entry.response.calculation?.formatted_result ||
                              entry.response.status}
                          </span>
                          <span>
                            {entry.response.tokens?.usage_available === false
                              ? "unavail"
                              : `${entry.response.tokens?.total_tokens ?? 0} tok`}
                          </span>
                        </div>
                      </button>
                    </li>
                  );
                })}
              </ul>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}

function ResultInspector({ response, prompt }) {
  const calc = response.calculation;
  const tokens = response.tokens;

  if (response.status === "clarification_needed") {
    return (
      <div className="rounded-xl border border-amber-200 bg-white p-5">
        <div className="flex items-start gap-3">
          <HelpCircle className="mt-0.5 h-5 w-5 shrink-0 text-amber-600" />
          <div>
            <StatusBadge tone="warning">Clarification Needed</StatusBadge>
            <p className="mt-2 text-xs text-slate-500">Query: &ldquo;{prompt}&rdquo;</p>
            <p className="mt-2 text-sm font-medium text-slate-900">
              {response.answer}
            </p>
          </div>
        </div>
        <ExecutionDetailsCard response={response} />
        <TelemetryStrip
          tokens={tokens}
          latencyMs={response.latency_ms}
          performanceMetrics={response.performance_metrics}
          fallbackUsed={response.fallback_used}
          cacheHit={response.cache_hit}
          recordCount={0}
        />
      </div>
    );
  }

  if (response.status === "unsupported" || (!calc && response.status !== "completed")) {
    return (
      <div className="rounded-xl border border-slate-200 bg-white p-5">
        <StatusBadge tone="neutral">Unsupported Request</StatusBadge>
        <p className="mt-2 text-sm text-slate-800">{response.answer}</p>
        <ExecutionDetailsCard response={response} />
        <TelemetryStrip
          tokens={tokens}
          latencyMs={response.latency_ms}
          performanceMetrics={response.performance_metrics}
          fallbackUsed={response.fallback_used}
          cacheHit={response.cache_hit}
          recordCount={0}
        />
      </div>
    );
  }

  if (!calc) {
    return (
      <div className="space-y-4">
        <div className="rounded-xl border border-slate-200 bg-white p-5">
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-100 pb-3">
            <p className="text-xs font-medium text-slate-500">{prompt}</p>
            <StatusBadge tone="success">
              {response.execution_mode === "rag_gemini" ? "RAG + Gemini" : "SQL Deterministic"}
            </StatusBadge>
          </div>
          <p className="mt-3 whitespace-pre-line text-sm leading-relaxed text-slate-800">
            {response.answer}
          </p>
          <ExecutionDetailsCard response={response} />
          <TelemetryStrip
            tokens={tokens}
            latencyMs={response.latency_ms}
            performanceMetrics={response.performance_metrics}
            fallbackUsed={response.fallback_used}
            cacheHit={response.cache_hit}
            recordCount={response.sources?.length ?? 0}
          />
        </div>
        {response.sources?.length > 0 && (
          <div className="rounded-xl border border-slate-200 bg-white p-4">
            <div className="mb-2 flex items-center justify-between text-xs font-semibold text-slate-800">
              <span>Drive Source Files ({response.sources.length})</span>
            </div>
            <div className="flex flex-wrap gap-2 text-[11px]">
              {response.sources.map((s) => (
                <span
                  key={`${s.date}-${s.drive_file_id}`}
                  className="rounded border border-slate-200 bg-slate-50 px-2 py-1 font-mono text-slate-700"
                >
                  {s.file_name} ({s.date})
                </span>
              ))}
            </div>
          </div>
        )}
      </div>
    );
  }

  return (
    <div className="space-y-4">
      <div className="rounded-xl border border-slate-200 bg-white p-5">
        <div className="flex flex-wrap items-start justify-between gap-3 border-b border-slate-100 pb-4">
          <div>
            <p className="text-xs font-medium text-slate-500">
              {prompt}
            </p>
            <div className="mt-1.5 flex flex-wrap items-baseline gap-3">
              <span className="text-2xl font-semibold tracking-tight text-slate-900 tabular-nums sm:text-3xl">
                {calc.formatted_result}
              </span>
              <StatusBadge tone={calc.is_range_complete ? "success" : "warning"}>
                {calc.aggregation_type}
              </StatusBadge>
            </div>
          </div>

          <div className="text-right">
            <div className="inline-flex items-center gap-1.5 rounded-md border border-slate-200 bg-slate-50 px-2.5 py-1 font-mono text-xs text-slate-700 tabular-nums">
              <CalendarRange className="h-3.5 w-3.5 text-slate-500" />
              <span>
                {calc.start_date} &rarr; {calc.end_date}
              </span>
            </div>
          </div>
        </div>

        <p className="mt-3 text-sm leading-relaxed text-slate-700">
          {response.answer}
        </p>

        {calc.warnings && calc.warnings.length > 0 && (
          <div className="mt-4 rounded-lg border border-amber-200 bg-amber-50 p-3.5">
            <div className="flex items-start gap-2.5">
              <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-amber-600" />
              <div className="space-y-1 text-xs text-amber-900">
                <p className="font-semibold">Dataset Completeness Warning</p>
                {calc.warnings.map((w, idx) => (
                  <p key={idx}>{w}</p>
                ))}
                {calc.missing_dates.length > 0 && (
                  <p className="font-mono text-[11px] text-amber-800">
                    Missing ({calc.missing_dates.length}):{" "}
                    {calc.missing_dates.slice(0, 12).join(", ")}
                    {calc.missing_dates.length > 12 ? " ..." : ""}
                  </p>
                )}
              </div>
            </div>
          </div>
        )}

        {/* Calculation Breakdown */}
        <div className="mt-4 grid grid-cols-2 gap-3 sm:grid-cols-4">
          <MetricBox
            label="Operation"
            value={calc.aggregation_type}
            icon={Calculator}
          />
          <MetricBox
            label="Retrieved Records"
            value={`${calc.record_count} / ${calc.expected_days}`}
          />
          <MetricBox
            label="Range Coverage"
            value={calc.is_range_complete ? "Complete" : "Partial"}
          />
          <MetricBox
            label={calc.extremum_dates?.length ? "Matched Date(s)" : "Missing Days"}
            value={
              calc.extremum_dates?.length
                ? calc.extremum_dates.join(", ")
                : String(calc.missing_dates.length)
            }
          />
        </div>

        <ExecutionDetailsCard response={response} />

        <TelemetryStrip
          tokens={tokens}
          latencyMs={response.latency_ms}
          performanceMetrics={response.performance_metrics}
          fallbackUsed={response.fallback_used}
          cacheHit={response.cache_hit}
          recordCount={calc.record_count}
        />
      </div>

      {/* Supporting Excel Source Files Table */}
      <div className="rounded-xl border border-slate-200 bg-white">
        <div className="flex items-center justify-between border-b border-slate-200 px-5 py-3.5">
          <div className="flex items-center gap-2">
            <FileSpreadsheet className="h-4 w-4 text-slate-500" />
            <h3 className="text-sm font-semibold text-slate-900">
              Retrieved Excel Source Files
            </h3>
          </div>
          <span className="font-mono text-xs text-slate-500 tabular-nums">
            {response.sources.length} file(s)
          </span>
        </div>

        {response.sources.length === 0 ? (
          <div className="p-6 text-center text-xs text-slate-500">
            No source records matched this date range.
          </div>
        ) : (
          <div className="max-h-80 overflow-auto">
            <table className="w-full border-collapse text-left text-xs">
              <thead className="sticky top-0 border-b border-slate-200 bg-slate-50 text-[11px] font-medium uppercase tracking-wider text-slate-500">
                <tr>
                  <th className="px-4 py-2.5">Date</th>
                  <th className="px-4 py-2.5 text-right">Profit</th>
                  <th className="px-4 py-2.5">Excel Filename</th>
                  <th className="px-4 py-2.5">Source ID</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {response.sources.map((src) => (
                  <tr key={`${src.date}-${src.drive_file_id}`} className="hover:bg-slate-50/70">
                    <td className="whitespace-nowrap px-4 py-2 font-mono text-slate-800 tabular-nums">
                      {src.date}
                    </td>
                    <td className="whitespace-nowrap px-4 py-2 text-right font-medium text-slate-900 tabular-nums">
                      {formatINR(src.profit)}
                    </td>
                    <td className="px-4 py-2 text-slate-700">{src.file_name}</td>
                    <td className="max-w-[200px] truncate px-4 py-2 font-mono text-[11px] text-slate-500" title={src.drive_file_id}>
                      {src.drive_file_id}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </div>
  );
}

function MetricBox({ label, value }) {
  return (
    <div className="rounded-lg border border-slate-200 bg-slate-50/60 px-3 py-2.5">
      <p className="text-[11px] font-medium text-slate-500">{label}</p>
      <p className="mt-0.5 truncate text-sm font-semibold text-slate-900 tabular-nums" title={value}>
        {value}
      </p>
    </div>
  );
}

function ExecutionDetailsCard({ response }) {
  const mode = response.execution_mode || "deterministic_sql";
  const pathLabel =
    mode === "deterministic_sql"
      ? "Deterministic SQL"
      : mode === "rag_gemini"
      ? "RAG + Gemini"
      : mode === "cache"
      ? "Query Cache"
      : "Clarification";

  return (
    <div className="mt-4 rounded-lg border border-slate-200 bg-slate-50/70 p-3 text-xs space-y-2">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <span className="font-semibold text-slate-800">Query Execution Details</span>
        <div className="flex flex-wrap items-center gap-1.5">
          <StatusBadge tone={mode === "deterministic_sql" || mode === "cache" ? "success" : "info"} showIcon={false}>
            Path: {pathLabel}
          </StatusBadge>
          <StatusBadge tone={response.gemini_called ? "info" : "neutral"} showIcon={false}>
            Gemini: {response.gemini_called ? "Called" : "Not Called (0 LLM calls)"}
          </StatusBadge>
          <StatusBadge tone={response.cache_hit ? "success" : "neutral"} showIcon={false}>
            {response.cache_hit ? "Cache Hit" : "Cache Miss"}
          </StatusBadge>
        </div>
      </div>

      {response.route_reason && (
        <p className="text-[11px] text-slate-600">{response.route_reason}</p>
      )}

      <div className="flex flex-wrap items-center gap-x-4 gap-y-1 font-mono text-[11px] text-slate-600">
        <span>Drive files: {response.sources?.length ?? 0}</span>
        <span>Data version: v{response.data_version ?? 1}</span>
        <span>Latency: {response.latency_ms} ms</span>
      </div>

      {response.budget_status?.warnings?.length > 0 && (
        <div className="rounded border border-amber-200 bg-amber-50 px-2.5 py-1.5 text-[11px] text-amber-900">
          {response.budget_status.warnings.join(" ")}
        </div>
      )}
    </div>
  );
}

function TelemetryStrip({
  tokens,
  latencyMs,
  performanceMetrics,
  fallbackUsed = false,
  cacheHit = false,
  recordCount,
}) {
  const usageUnavailable = tokens?.usage_available === false;
  return (
    <div className="mt-4 space-y-2.5 border-t border-slate-100 pt-3 text-xs text-slate-600">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex flex-wrap items-center gap-3 tabular-nums">
          <span className="inline-flex items-center gap-1 font-medium text-slate-800">
            <Cpu className="h-3.5 w-3.5 text-slate-400" />
            {tokens.model_name}
          </span>
          {fallbackUsed && (
            <StatusBadge tone="warning" showIcon={false}>
              Fallback Activated
            </StatusBadge>
          )}
          {cacheHit && (
            <StatusBadge tone="success" showIcon={false}>
              Cache Hit
            </StatusBadge>
          )}
          <span>
            Input:{" "}
            <strong className="text-slate-900">
              {usageUnavailable || tokens.input_tokens == null
                ? "unavailable"
                : formatNumber(tokens.input_tokens)}
            </strong>
          </span>
          <span>
            Output:{" "}
            <strong className="text-slate-900">
              {usageUnavailable || tokens.output_tokens == null
                ? "unavailable"
                : formatNumber(tokens.output_tokens)}
            </strong>
          </span>
          <span>
            Total:{" "}
            <strong className="text-slate-900">
              {usageUnavailable || tokens.total_tokens == null
                ? "unavailable"
                : formatNumber(tokens.total_tokens)}
            </strong>
          </span>
          <StatusBadge
            tone={usageUnavailable ? "neutral" : tokens.is_estimated ? "warning" : "info"}
            showIcon={false}
          >
            {usageUnavailable
              ? "Usage Unavailable"
              : tokens.is_estimated
              ? "Estimated Usage"
              : "Actual Gemini Usage"}
          </StatusBadge>
        </div>
        <div className="flex items-center gap-3 tabular-nums text-slate-500">
          <span>{recordCount} SQL row(s)</span>
          <span className="inline-flex items-center gap-1 font-medium text-slate-700">
            <Clock className="h-3.5 w-3.5" />
            {performanceMetrics ? `${performanceMetrics.total_api_ms.toFixed(1)} ms` : `${latencyMs} ms`}
          </span>
        </div>
      </div>

      {performanceMetrics && (
        <div className="flex flex-wrap items-center gap-x-4 gap-y-1 rounded-md border border-slate-200 bg-slate-50/70 px-3 py-1.5 font-mono text-[11px] text-slate-600 tabular-nums">
          <span>Gemini: {performanceMetrics.gemini_parse_ms.toFixed(2)} ms</span>
          <span>SQL: {performanceMetrics.postgres_retrieval_ms.toFixed(2)} ms</span>
          <span>Python: {performanceMetrics.python_calculation_ms.toFixed(2)} ms</span>
          <span>Log: {performanceMetrics.analytics_logging_ms.toFixed(2)} ms</span>
          <span className="font-semibold text-slate-800">
            Total: {performanceMetrics.total_api_ms.toFixed(2)} ms
          </span>
        </div>
      )}
    </div>
  );
}

function ParsedQueryCard({ response }) {
  return (
    <div className="rounded-xl border border-slate-200 bg-white p-4 space-y-3">
      <div>
        <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-500">
          Structured Query JSON
        </h3>
        <p className="mt-1 text-xs text-slate-500">
          Validated parameters sent to PostgreSQL date index (LLM never touches Excel rows).
        </p>
      </div>
      {response.sql_filter_applied && (
        <div className="rounded-lg border border-slate-200 bg-slate-50 px-3 py-2 font-mono text-[11px] text-slate-700 break-all">
          <span className="font-semibold text-slate-900">SQL Filter: </span>
          {response.sql_filter_applied}
        </div>
      )}
      <pre className="overflow-x-auto rounded-lg border border-slate-200 bg-slate-50 p-3 font-mono text-[11px] leading-relaxed text-slate-800">
        {JSON.stringify(
          response.temporal_parse
            ? { parsed_query: response.parsed_query, temporal_parse: response.temporal_parse }
            : response.parsed_query,
          null,
          2
        )}
      </pre>
    </div>
  );
}
