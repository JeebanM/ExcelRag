import { useState } from "react";
import { Search, ArrowUpDown, GitMerge, Play } from "lucide-react";
import StatusBadge from "../StatusBadge.jsx";
import {
  testRerankingPipeline,
  testRetrievalPipeline,
} from "../../services/api.js";

export function RetrievalSection({ retrieval, hybrid, temporalFiltering, onChange, addToast }) {
  const [testQuery, setTestQuery] = useState("profit January 2026");
  const [testing, setTesting] = useState(false);
  const [result, setResult] = useState(null);

  async function handleTestRetrieval() {
    if (!testQuery.trim()) return;
    setTesting(true);
    try {
      const res = await testRetrievalPipeline(testQuery, retrieval, hybrid, temporalFiltering);
      setResult(res);
      addToast({
        type: "success",
        title: "Retrieval test completed",
        message: `Returned ${res.final_count} chunk(s) in ${res.total_latency_ms} ms.`,
      });
    } catch (err) {
      addToast({
        type: "error",
        title: "Retrieval test failed",
        message: err instanceof Error ? err.message : "Failed to run retrieval.",
      });
    } finally {
      setTesting(false);
    }
  }

  return (
    <div className="space-y-6">
      <section className="rounded-xl border border-slate-200 bg-white p-5">
        <div className="flex items-center gap-2.5 border-b border-slate-100 pb-4">
          <Search className="h-4 w-4 text-slate-500" />
          <div>
            <h2 className="text-sm font-semibold text-slate-900">
              Retrieval Configuration
            </h2>
            <p className="text-xs text-slate-500">
              Controls candidate retrieval counts (Retrieval K) separately from LLM sampling Top K.
            </p>
          </div>
        </div>

        <div className="mt-4 grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
          <div>
            <label className="block text-xs font-medium text-slate-700">
              Retrieval Strategy
            </label>
            <select
              value={retrieval.strategy}
              onChange={(e) => onChange({ ...retrieval, strategy: e.target.value })}
              className="mt-1.5 w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-xs text-slate-900"
            >
              <option value="hybrid">Hybrid Retrieval</option>
              <option value="dense">Dense Vector Retrieval</option>
              <option value="sparse_bm25">Sparse / BM25 Retrieval</option>
              <option value="metadata_filtered">Metadata-Filtered Retrieval</option>
              <option value="mmr">MMR Diversified Retrieval</option>
            </select>
          </div>

          <div>
            <label className="block text-xs font-medium text-slate-700">
              Similarity Metric
            </label>
            <select
              value={retrieval.similarity_metric}
              onChange={(e) =>
                onChange({ ...retrieval, similarity_metric: e.target.value })
              }
              className="mt-1.5 w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-xs text-slate-900"
            >
              <option value="cosine">Cosine</option>
              <option value="dot">Dot Product</option>
              <option value="euclidean">Euclidean</option>
            </select>
          </div>

          <NumBox
            label="Dense Retrieval K"
            value={retrieval.dense_k}
            min={1}
            max={100}
            integer
            onChange={(v) => onChange({ ...retrieval, dense_k: v })}
          />
          <NumBox
            label="Sparse Retrieval K"
            value={retrieval.sparse_k}
            min={1}
            max={100}
            integer
            onChange={(v) => onChange({ ...retrieval, sparse_k: v })}
          />
          <NumBox
            label="Final Retrieval K"
            value={retrieval.final_k}
            min={1}
            max={100}
            integer
            onChange={(v) => onChange({ ...retrieval, final_k: v })}
          />
          <NumBox
            label="Candidate Retrieval Count"
            value={retrieval.candidate_count}
            min={1}
            max={200}
            integer
            onChange={(v) => onChange({ ...retrieval, candidate_count: v })}
          />
          <NumBox
            label="Min Similarity Threshold"
            value={retrieval.min_similarity}
            min={0}
            max={1}
            step={0.05}
            onChange={(v) => onChange({ ...retrieval, min_similarity: v })}
          />
          <NumBox
            label="MMR Lambda (Diversity)"
            value={retrieval.mmr_lambda}
            min={0}
            max={1}
            step={0.05}
            onChange={(v) => onChange({ ...retrieval, mmr_lambda: v })}
          />
        </div>

        <div className="mt-4 grid gap-4 border-t border-slate-100 pt-4 sm:grid-cols-3">
          <div>
            <label className="block text-xs font-medium text-slate-700">
              Metadata Filter: Month (YYYY-MM)
            </label>
            <input
              type="text"
              value={retrieval.metadata_filters?.month || ""}
              onChange={(e) =>
                onChange({
                  ...retrieval,
                  metadata_filters: {
                    ...retrieval.metadata_filters,
                    month: e.target.value,
                  },
                })
              }
              placeholder="e.g., 2026-01"
              className="mt-1.5 w-full rounded-lg border border-slate-300 px-3 py-1.5 font-mono text-xs"
            />
          </div>
          <div>
            <label className="block text-xs font-medium text-slate-700">
              Metadata Filter: Start Date
            </label>
            <input
              type="date"
              value={retrieval.metadata_filters?.start_date || ""}
              onChange={(e) =>
                onChange({
                  ...retrieval,
                  metadata_filters: {
                    ...retrieval.metadata_filters,
                    start_date: e.target.value,
                  },
                })
              }
              className="mt-1.5 w-full rounded-lg border border-slate-300 px-3 py-1.5 font-mono text-xs"
            />
          </div>
          <div>
            <label className="block text-xs font-medium text-slate-700">
              Metadata Filter: End Date
            </label>
            <input
              type="date"
              value={retrieval.metadata_filters?.end_date || ""}
              onChange={(e) =>
                onChange({
                  ...retrieval,
                  metadata_filters: {
                    ...retrieval.metadata_filters,
                    end_date: e.target.value,
                  },
                })
              }
              className="mt-1.5 w-full rounded-lg border border-slate-300 px-3 py-1.5 font-mono text-xs"
            />
          </div>
        </div>
      </section>

      {/* Live Retrieval Test */}
      <section className="rounded-xl border border-slate-200 bg-white p-5">
        <h3 className="text-sm font-semibold text-slate-900">Retrieval Testing</h3>
        <div className="mt-3 flex flex-col gap-2 sm:flex-row">
          <input
            type="text"
            value={testQuery}
            onChange={(e) => setTestQuery(e.target.value)}
            placeholder="Enter a test query..."
            className="flex-1 rounded-lg border border-slate-300 px-3 py-2 text-xs"
          />
          <button
            type="button"
            onClick={handleTestRetrieval}
            disabled={testing}
            className="inline-flex items-center justify-center gap-1.5 rounded-lg bg-slate-900 px-3.5 py-2 text-xs font-medium text-white hover:bg-slate-800 disabled:opacity-60"
          >
            <Play className="h-3.5 w-3.5" />
            <span>{testing ? "Retrieving..." : "Test Retrieval"}</span>
          </button>
        </div>

        {result && (
          <div className="mt-4 space-y-3">
            <div className="flex flex-wrap items-center gap-3 text-xs text-slate-600 font-mono tabular-nums">
              <StatusBadge tone="info" showIcon={false}>
                {result.retrieval_method}
              </StatusBadge>
              {result.date_filter_applied && (
                <StatusBadge tone="success" showIcon={false}>
                  Date Range: {result.date_start} &rarr; {result.date_end}
                </StatusBadge>
              )}
              <span>Returned: {result.final_count}</span>
              <span>Dense: {result.dense_latency_ms} ms</span>
              <span>Sparse: {result.sparse_latency_ms} ms</span>
              <span>Total: {result.total_latency_ms} ms</span>
            </div>

            {result.sql_filter_applied && (
              <div className="rounded-lg border border-slate-200 bg-slate-50 px-3 py-2 font-mono text-[11px] text-slate-700">
                <span className="font-semibold text-slate-900">SQL Filter: </span>
                {result.sql_filter_applied}
              </div>
            )}

            <div className="max-h-72 overflow-auto rounded-lg border border-slate-200">
              <table className="w-full border-collapse text-left text-xs">
                <thead className="sticky top-0 border-b border-slate-200 bg-slate-50 text-[11px] font-medium uppercase text-slate-500">
                  <tr>
                    <th className="px-3 py-2">Rank</th>
                    <th className="px-3 py-2">Workbook</th>
                    <th className="px-3 py-2">Sheet / Row</th>
                    <th className="px-3 py-2 text-right">Score</th>
                    <th className="px-3 py-2 text-right">Dense / Sparse</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100">
                  {result.candidates.map((c) => (
                    <tr key={c.chunk_id} className="hover:bg-slate-50/70">
                      <td className="px-3 py-2 font-mono font-semibold">#{c.rank}</td>
                      <td className="px-3 py-2 font-mono text-[11px] text-slate-800">
                        {c.file_name}
                      </td>
                      <td className="px-3 py-2 font-mono text-[11px] text-slate-600">
                        {c.sheet_name} · row {c.row_number}
                      </td>
                      <td className="px-3 py-2 text-right font-mono font-semibold tabular-nums">
                        {c.score.toFixed(4)}
                      </td>
                      <td className="px-3 py-2 text-right font-mono text-[11px] text-slate-500 tabular-nums">
                        {c.dense_score.toFixed(3)} / {c.sparse_score.toFixed(3)}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        )}
      </section>
    </div>
  );
}

export function RerankingSection({
  reranking,
  retrieval,
  temporalFiltering,
  onChange,
  addToast,
}) {
  const [testQuery, setTestQuery] = useState("first week January profit");
  const [testing, setTesting] = useState(false);
  const [result, setResult] = useState(null);

  async function handleTestReranking() {
    if (!testQuery.trim()) return;
    setTesting(true);
    try {
      const res = await testRerankingPipeline(
        testQuery,
        reranking,
        retrieval,
        temporalFiltering
      );
      setResult(res);
      addToast({
        type: "success",
        title: res.skipped
          ? `Reranking skipped (${res.skip_reason || "disabled"})`
          : "Reranking completed",
        message: `${res.output_count} chunk(s) in ${res.latency_ms} ms.`,
      });
    } catch (err) {
      addToast({
        type: "error",
        title: "Reranking test failed",
        message: err instanceof Error ? err.message : "Reranking failed.",
      });
    } finally {
      setTesting(false);
    }
  }

  return (
    <div className="space-y-6">
      <section className="rounded-xl border border-slate-200 bg-white p-5">
        <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-100 pb-4">
          <div className="flex items-center gap-2.5">
            <ArrowUpDown className="h-4 w-4 text-slate-500" />
            <div>
              <h2 className="text-sm font-semibold text-slate-900">
                Reranking Configuration
              </h2>
              <p className="text-xs text-slate-500">
                Implemented providers: Local Cross-Scorer and Gemini Listwise Reranker.
              </p>
            </div>
          </div>
          <label className="inline-flex items-center gap-2 text-xs font-semibold text-slate-800">
            <input
              type="checkbox"
              checked={reranking.enabled}
              onChange={(e) => onChange({ ...reranking, enabled: e.target.checked })}
              className="h-4 w-4 rounded border-slate-300 text-brand-600"
            />
            <span>Enable Reranking</span>
          </label>
        </div>

        <div className="mt-4 grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
          <div>
            <label className="block text-xs font-medium text-slate-700">
              Reranking Provider
            </label>
            <select
              value={reranking.provider}
              disabled={!reranking.enabled}
              onChange={(e) =>
                onChange({
                  ...reranking,
                  provider: e.target.value,
                  model:
                    e.target.value === "gemini_reranker"
                      ? "gemini-3.5-flash-lite"
                      : "local-cross-scorer-v1",
                  strategy:
                    e.target.value === "gemini_reranker"
                      ? "llm_listwise"
                      : "score_fusion",
                })
              }
              className="mt-1.5 w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-xs disabled:bg-slate-50"
            >
              <option value="local_cross_scorer">Local Cross-Scorer (Zero-Cost)</option>
              <option value="gemini_reranker">Gemini Listwise Reranker</option>
            </select>
          </div>

          <div>
            <label className="block text-xs font-medium text-slate-700">
              Reranking Model
            </label>
            <input
              type="text"
              value={reranking.model}
              disabled={!reranking.enabled}
              onChange={(e) => onChange({ ...reranking, model: e.target.value })}
              className="mt-1.5 w-full rounded-lg border border-slate-300 px-3 py-2 font-mono text-xs disabled:bg-slate-50"
            />
          </div>

          <div>
            <label className="block text-xs font-medium text-slate-700">
              Fallback Behavior
            </label>
            <select
              value={reranking.fallback_behavior}
              disabled={!reranking.enabled}
              onChange={(e) =>
                onChange({ ...reranking, fallback_behavior: e.target.value })
              }
              className="mt-1.5 w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-xs disabled:bg-slate-50"
            >
              <option value="keep_original_order">Keep Original Retrieval Order</option>
              <option value="raise_error">Fail Request on Error</option>
            </select>
          </div>

          <NumBox
            label="Candidate Count Before Rerank"
            value={reranking.candidate_count}
            min={1}
            max={100}
            integer
            onChange={(v) => onChange({ ...reranking, candidate_count: v })}
          />
          <NumBox
            label="Final Chunk Count After Rerank"
            value={reranking.final_k}
            min={1}
            max={100}
            integer
            onChange={(v) => onChange({ ...reranking, final_k: v })}
          />
          <NumBox
            label="Score Threshold"
            value={reranking.score_threshold}
            min={0}
            max={1}
            step={0.05}
            onChange={(v) => onChange({ ...reranking, score_threshold: v })}
          />
          <NumBox
            label="Batch Size"
            value={reranking.batch_size}
            min={1}
            max={64}
            integer
            onChange={(v) => onChange({ ...reranking, batch_size: v })}
          />
          <NumBox
            label="Timeout (s)"
            value={reranking.timeout_seconds}
            min={1}
            max={120}
            onChange={(v) => onChange({ ...reranking, timeout_seconds: v })}
          />
        </div>
      </section>

      <section className="rounded-xl border border-slate-200 bg-white p-5">
        <h3 className="text-sm font-semibold text-slate-900">
          Test Reranking (Before &amp; After Ranking)
        </h3>
        <div className="mt-3 flex flex-col gap-2 sm:flex-row">
          <input
            type="text"
            value={testQuery}
            onChange={(e) => setTestQuery(e.target.value)}
            className="flex-1 rounded-lg border border-slate-300 px-3 py-2 text-xs"
          />
          <button
            type="button"
            onClick={handleTestReranking}
            disabled={testing}
            className="inline-flex items-center justify-center gap-1.5 rounded-lg bg-slate-900 px-3.5 py-2 text-xs font-medium text-white hover:bg-slate-800 disabled:opacity-60"
          >
            <Play className="h-3.5 w-3.5" />
            <span>{testing ? "Reranking..." : "Test Reranking"}</span>
          </button>
        </div>

        {result && (
          <div className="mt-4 space-y-3">
            <div className="flex flex-wrap items-center gap-3 text-xs font-mono">
              <StatusBadge tone={result.skipped ? "neutral" : "success"} showIcon={false}>
                {result.skipped
                  ? `Skipped (${result.skip_reason || "Disabled"})`
                  : `${result.provider} · ${result.latency_ms} ms`}
              </StatusBadge>
              <span>In: {result.input_count} &rarr; Out: {result.output_count}</span>
              {result.effective_final_k > 0 && (
                <span>Effective K: {result.effective_final_k}</span>
              )}
              {result.out_of_range_count > 0 && (
                <StatusBadge tone="error" showIcon={false}>
                  {result.out_of_range_count} Out of Range
                </StatusBadge>
              )}
            </div>

            {(result.date_filter_applied || result.sql_filter_applied || result.parsed_temporal) && (
              <div className="rounded-lg border border-slate-200 bg-slate-50 p-3 text-xs space-y-1">
                <div className="flex flex-wrap items-center gap-3 font-mono text-[11px]">
                  <span>
                    <strong className="text-slate-700">Parsed Date Range:</strong>{" "}
                    {result.date_start && result.date_end
                      ? `${result.date_start} to ${result.date_end}`
                      : "None (non-temporal)"}
                  </span>
                  {result.parsed_temporal && (
                    <span className="text-slate-600">
                      granularity={result.parsed_temporal.granularity}, op={result.parsed_temporal.operation}
                    </span>
                  )}
                </div>
                <div className="font-mono text-[11px] text-slate-700 break-all">
                  <strong className="text-slate-800">SQL Filter:</strong>{" "}
                  {result.sql_filter_applied || "None"}
                </div>
              </div>
            )}

            <div className="max-h-72 overflow-auto rounded-lg border border-slate-200">
              <table className="w-full border-collapse text-left text-xs">
                <thead className="sticky top-0 border-b border-slate-200 bg-slate-50 text-[11px] font-medium uppercase text-slate-500">
                  <tr>
                    <th className="px-3 py-2">Before</th>
                    <th className="px-3 py-2">After</th>
                    <th className="px-3 py-2">File</th>
                    <th className="px-3 py-2">Range</th>
                    <th className="px-3 py-2 text-right">Orig Score</th>
                    <th className="px-3 py-2 text-right">Rerank Score</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100">
                  {result.comparisons.map((row) => {
                    const outOfRange = row.in_date_range === false;
                    return (
                      <tr
                        key={row.chunk_id}
                        className={
                          outOfRange
                            ? "bg-red-50 text-red-900 hover:bg-red-100/70"
                            : "hover:bg-slate-50/70"
                        }
                      >
                        <td className="px-3 py-2 font-mono text-slate-500">#{row.before_rank}</td>
                        <td className="px-3 py-2 font-mono font-semibold">
                          #{row.after_rank}
                        </td>
                        <td
                          className={`px-3 py-2 font-mono text-[11px] ${
                            outOfRange ? "font-semibold text-red-700" : "text-slate-800"
                          }`}
                        >
                          {row.file_name}
                        </td>
                        <td className="px-3 py-2">
                          <StatusBadge
                            tone={outOfRange ? "error" : "success"}
                            showIcon={false}
                          >
                            {outOfRange ? "Out of range" : "In range"}
                          </StatusBadge>
                        </td>
                        <td className="px-3 py-2 text-right font-mono tabular-nums text-slate-600">
                          {row.original_score.toFixed(4)}
                        </td>
                        <td className="px-3 py-2 text-right font-mono font-semibold tabular-nums text-brand-700">
                          {row.rerank_score.toFixed(4)}
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </div>
        )}
      </section>
    </div>
  );
}

export function HybridSearchSection({ hybrid, onChange }) {
  const totalW = Math.max(0.01, hybrid.dense_weight + hybrid.sparse_weight);
  const densePct = Math.round((hybrid.dense_weight / totalW) * 100);
  const sparsePct = 100 - densePct;

  return (
    <section className="rounded-xl border border-slate-200 bg-white p-5 space-y-5">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-100 pb-4">
        <div className="flex items-center gap-2.5">
          <GitMerge className="h-4 w-4 text-slate-500" />
          <div>
            <h2 className="text-sm font-semibold text-slate-900">
              Hybrid Search &amp; Fusion Configuration
            </h2>
            <p className="text-xs text-slate-500">
              Combine dense vector similarity and sparse BM25 scores via RRF or weighted fusion.
            </p>
          </div>
        </div>
        <label className="inline-flex items-center gap-2 text-xs font-semibold text-slate-800">
          <input
            type="checkbox"
            checked={hybrid.enabled}
            onChange={(e) => onChange({ ...hybrid, enabled: e.target.checked })}
            className="h-4 w-4 rounded border-slate-300 text-brand-600"
          />
          <span>Enable Hybrid Fusion</span>
        </label>
      </div>

      {/* Weight Sliders */}
      <div className="grid gap-6 sm:grid-cols-2">
        <div>
          <div className="flex justify-between text-xs font-medium">
            <span className="text-slate-700">Dense Retrieval Weight</span>
            <span className="font-mono tabular-nums text-slate-900">
              {hybrid.dense_weight.toFixed(2)} ({densePct}%)
            </span>
          </div>
          <input
            type="range"
            min="0"
            max="1"
            step="0.05"
            value={hybrid.dense_weight}
            onChange={(e) => {
              const d = parseFloat(e.target.value);
              onChange({
                ...hybrid,
                dense_weight: d,
                sparse_weight: Number(Math.max(0, 1 - d).toFixed(2)),
              });
            }}
            className="mt-2 w-full accent-brand-600"
          />
        </div>

        <div>
          <div className="flex justify-between text-xs font-medium">
            <span className="text-slate-700">Sparse BM25 Weight</span>
            <span className="font-mono tabular-nums text-slate-900">
              {hybrid.sparse_weight.toFixed(2)} ({sparsePct}%)
            </span>
          </div>
          <input
            type="range"
            min="0"
            max="1"
            step="0.05"
            value={hybrid.sparse_weight}
            onChange={(e) => {
              const s = parseFloat(e.target.value);
              onChange({
                ...hybrid,
                sparse_weight: s,
                dense_weight: Number(Math.max(0, 1 - s).toFixed(2)),
              });
            }}
            className="mt-2 w-full accent-slate-800"
          />
        </div>
      </div>

      {/* Contribution Bar */}
      <div className="rounded-lg border border-slate-200 bg-slate-50 p-3">
        <div className="flex justify-between text-[11px] font-medium text-slate-600">
          <span>Dense Vector Contribution: {densePct}%</span>
          <span>Sparse BM25 Contribution: {sparsePct}%</span>
        </div>
        <div className="mt-2 flex h-2 w-full overflow-hidden rounded-full bg-slate-200">
          <div className="bg-brand-600 transition-all" style={{ width: `${densePct}%` }} />
          <div className="bg-slate-700 transition-all" style={{ width: `${sparsePct}%` }} />
        </div>
      </div>

      <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-5">
        <div>
          <label className="block text-xs font-medium text-slate-700">
            Fusion Algorithm
          </label>
          <select
            value={hybrid.fusion_algorithm}
            onChange={(e) =>
              onChange({ ...hybrid, fusion_algorithm: e.target.value })
            }
            className="mt-1.5 w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-xs"
          >
            <option value="rrf">Reciprocal Rank Fusion (RRF)</option>
            <option value="weighted">Weighted Score Fusion</option>
          </select>
        </div>

        <NumBox
          label="RRF Constant (k)"
          value={hybrid.rrf_k}
          min={1}
          max={200}
          integer
          onChange={(v) => onChange({ ...hybrid, rrf_k: v })}
        />
        <NumBox
          label="Dense Candidate Count"
          value={hybrid.dense_candidate_count}
          min={1}
          max={100}
          integer
          onChange={(v) => onChange({ ...hybrid, dense_candidate_count: v })}
        />
        <NumBox
          label="Sparse Candidate Count"
          value={hybrid.sparse_candidate_count}
          min={1}
          max={100}
          integer
          onChange={(v) => onChange({ ...hybrid, sparse_candidate_count: v })}
        />
        <NumBox
          label="Final Candidate Count"
          value={hybrid.final_candidate_count}
          min={1}
          max={100}
          integer
          onChange={(v) => onChange({ ...hybrid, final_candidate_count: v })}
        />
      </div>
    </section>
  );
}

function NumBox({ label, value, min, max, step = 1, integer = false, onChange }) {
  return (
    <div>
      <label className="block text-xs font-medium text-slate-700">{label}</label>
      <input
        type="number"
        value={value}
        min={min}
        max={max}
        step={step}
        onChange={(e) => {
          const parsed = integer
            ? parseInt(e.target.value, 10)
            : parseFloat(e.target.value);
          if (!Number.isNaN(parsed)) onChange(parsed);
        }}
        className="mt-1.5 w-full rounded-lg border border-slate-300 px-3 py-2 font-mono text-xs text-slate-900 tabular-nums"
      />
    </div>
  );
}
