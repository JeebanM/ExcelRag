import { FileText, Sparkles, Settings2, Info } from "lucide-react";

export function ContextSection({ context, onChange }) {
  return (
    <section className="rounded-xl border border-slate-200 bg-white p-5 space-y-5">
      <div className="flex items-center gap-2.5 border-b border-slate-100 pb-4">
        <FileText className="h-4 w-4 text-slate-500" />
        <div>
          <h2 className="text-sm font-semibold text-slate-900">
            Context Management &amp; Prompt Construction
          </h2>
          <p className="text-xs text-slate-500">
            Control context token budget, chunk ordering, deduplication, citations, and instructions.
          </p>
        </div>
      </div>

      <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <NumField
          label="Max Context Tokens"
          value={context.max_context_tokens}
          min={128}
          max={32000}
          onChange={(v) => onChange({ ...context, max_context_tokens: v })}
        />
        <NumField
          label="Max Retrieved Chunks"
          value={context.max_chunks}
          min={1}
          max={100}
          onChange={(v) => onChange({ ...context, max_chunks: v })}
        />

        <div>
          <label className="block text-xs font-medium text-slate-700">
            Context Ordering
          </label>
          <select
            value={context.ordering}
            onChange={(e) => onChange({ ...context, ordering: e.target.value })}
            className="mt-1.5 w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-xs"
          >
            <option value="relevance_desc">Relevance Descending</option>
            <option value="chronological">Chronological Date Order</option>
            <option value="reverse">Reverse Order</option>
          </select>
        </div>

        <div>
          <label className="block text-xs font-medium text-slate-700">
            Truncation Strategy
          </label>
          <select
            value={context.truncation_strategy}
            onChange={(e) =>
              onChange({ ...context, truncation_strategy: e.target.value })
            }
            className="mt-1.5 w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-xs"
          >
            <option value="drop_tail">Drop Overflowing Chunks</option>
            <option value="truncate_chunk">Truncate Final Chunk to Budget</option>
          </select>
        </div>
      </div>

      <div className="grid gap-3 border-t border-slate-100 pt-4 text-xs sm:grid-cols-2 lg:grid-cols-4">
        {[
          ["compression_enabled", "Context Compression"],
          ["deduplication_enabled", "Deduplicate Redundant Chunks"],
          ["include_citations", "Include Chunk Citations"],
          ["include_source_metadata", "Include Source Metadata"],
        ].map(([key, label]) => (
          <label key={key} className="inline-flex items-center gap-2 font-medium text-slate-700">
            <input
              type="checkbox"
              checked={Boolean(context[key])}
              onChange={(e) => onChange({ ...context, [key]: e.target.checked })}
              className="h-4 w-4 rounded border-slate-300 text-brand-600"
            />
            <span>{label}</span>
          </label>
        ))}
      </div>

      <div className="grid gap-4 border-t border-slate-100 pt-4 lg:grid-cols-2">
        <div>
          <label className="block text-xs font-medium text-slate-700">
            Prompt Template (<code className="font-mono">{"{query}, {context}, {expected_year}"}</code>)
          </label>
          <textarea
            rows={4}
            value={context.prompt_template}
            onChange={(e) =>
              onChange({ ...context, prompt_template: e.target.value })
            }
            className="mt-1.5 w-full rounded-lg border border-slate-300 p-2.5 font-mono text-xs text-slate-800"
          />
        </div>

        <div>
          <label className="block text-xs font-medium text-slate-700">
            System Instruction Override (leave blank for minimal default)
          </label>
          <textarea
            rows={4}
            value={context.system_instruction}
            onChange={(e) =>
              onChange({ ...context, system_instruction: e.target.value })
            }
            placeholder="Optional custom system instruction for Gemini query parser..."
            className="mt-1.5 w-full rounded-lg border border-slate-300 p-2.5 font-mono text-xs text-slate-800"
          />
        </div>
      </div>
    </section>
  );
}

export function QueryOptimizationSection({ queryOpt, onChange }) {
  const estExtraMs =
    (queryOpt.query_rewriting ? 15 : 0) +
    (queryOpt.query_expansion ? 10 : 0) +
    (queryOpt.multi_query ? 20 : 0) +
    (queryOpt.query_decomposition ? 15 : 0) +
    (queryOpt.hyde ? 20 : 0);

  return (
    <section className="rounded-xl border border-slate-200 bg-white p-5 space-y-5">
      <div className="flex items-center gap-2.5 border-b border-slate-100 pb-4">
        <Sparkles className="h-4 w-4 text-slate-500" />
        <div>
          <h2 className="text-sm font-semibold text-slate-900">
            Query Optimization &amp; Caching
          </h2>
          <p className="text-xs text-slate-500">
            Deterministic transformations + TTL exact/semantic caching (zero extra Gemini calls).
          </p>
        </div>
      </div>

      <div className="flex items-start gap-2.5 rounded-lg border border-blue-200 bg-blue-50 p-3 text-xs text-blue-900">
        <Info className="mt-0.5 h-4 w-4 shrink-0 text-blue-600" />
        <span>
          Estimated overhead from active transformations:{" "}
          <strong className="font-mono tabular-nums">+{estExtraMs} ms</strong> local processing,{" "}
          <strong className="font-mono">0 extra Gemini API calls</strong>.
        </span>
      </div>

      <div className="grid gap-3 text-xs sm:grid-cols-2 lg:grid-cols-3">
        {[
          ["query_rewriting", "Query Rewriting (Lexical Normalization)"],
          ["query_expansion", "Query Expansion (Calendar Aliases)"],
          ["multi_query", "Multi-Query Variant Retrieval"],
          ["query_decomposition", "Query Decomposition"],
          ["hyde", "HyDE Pseudo-Document Expansion"],
          ["exact_cache_enabled", "Exact Query TTL Cache"],
          ["semantic_cache_enabled", "Semantic Similarity Cache"],
        ].map(([key, label]) => (
          <label key={key} className="inline-flex items-center gap-2 font-medium text-slate-700">
            <input
              type="checkbox"
              checked={Boolean(queryOpt[key])}
              onChange={(e) => onChange({ ...queryOpt, [key]: e.target.checked })}
              className="h-4 w-4 rounded border-slate-300 text-brand-600"
            />
            <span>{label}</span>
          </label>
        ))}
      </div>

      <div className="grid gap-4 border-t border-slate-100 pt-4 sm:grid-cols-2">
        <NumField
          label="Cache TTL (seconds)"
          value={queryOpt.cache_ttl_seconds}
          min={10}
          max={86400}
          onChange={(v) => onChange({ ...queryOpt, cache_ttl_seconds: v })}
        />
        <NumField
          label="Max Parallel Retrieval Variants"
          value={queryOpt.max_parallel_requests}
          min={1}
          max={8}
          onChange={(v) => onChange({ ...queryOpt, max_parallel_requests: v })}
        />
      </div>
    </section>
  );
}

export function AdvancedSection({ advanced, onChange }) {
  return (
    <section className="rounded-xl border border-slate-200 bg-white p-5 space-y-5">
      <div className="flex items-center gap-2.5 border-b border-slate-100 pb-4">
        <Settings2 className="h-4 w-4 text-slate-500" />
        <div>
          <h2 className="text-sm font-semibold text-slate-900">
            Advanced Reliability, Circuit Breaker &amp; Resource Limits
          </h2>
          <p className="text-xs text-slate-500">
            Validated server-side and client-side boundaries for concurrency, breakers, and tracing.
          </p>
        </div>
      </div>

      <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <NumField
          label="Max Concurrent Requests"
          value={advanced.max_concurrent_requests}
          min={1}
          max={100}
          onChange={(v) => onChange({ ...advanced, max_concurrent_requests: v })}
        />
        <NumField
          label="Request Queue Size"
          value={advanced.request_queue_size}
          min={1}
          max={500}
          onChange={(v) => onChange({ ...advanced, request_queue_size: v })}
        />
        <NumField
          label="Global Timeout (s)"
          value={advanced.global_timeout_seconds}
          min={5}
          max={600}
          onChange={(v) => onChange({ ...advanced, global_timeout_seconds: v })}
        />
        <NumField
          label="Breaker Failure Threshold"
          value={advanced.circuit_breaker_failure_threshold}
          min={1}
          max={20}
          onChange={(v) =>
            onChange({ ...advanced, circuit_breaker_failure_threshold: v })
          }
        />
        <NumField
          label="Breaker Recovery Timeout (s)"
          value={advanced.circuit_breaker_recovery_seconds}
          min={5}
          max={3600}
          onChange={(v) =>
            onChange({ ...advanced, circuit_breaker_recovery_seconds: v })
          }
        />
        <NumField
          label="Batch Size"
          value={advanced.batch_size}
          min={1}
          max={256}
          onChange={(v) => onChange({ ...advanced, batch_size: v })}
        />
        <NumField
          label="Max Chunks per Re-index"
          value={advanced.max_chunks_per_reindex}
          min={50}
          max={50000}
          onChange={(v) => onChange({ ...advanced, max_chunks_per_reindex: v })}
        />
        <NumField
          label="Cache Max Entries"
          value={advanced.cache_max_entries}
          min={16}
          max={10000}
          onChange={(v) => onChange({ ...advanced, cache_max_entries: v })}
        />
      </div>

      <div className="flex flex-wrap gap-6 border-t border-slate-100 pt-4 text-xs">
        <label className="inline-flex items-center gap-2 font-medium text-slate-700">
          <input
            type="checkbox"
            checked={advanced.debug_logging}
            onChange={(e) =>
              onChange({ ...advanced, debug_logging: e.target.checked })
            }
            className="h-4 w-4 rounded border-slate-300 text-brand-600"
          />
          <span>Enable Debug Logging</span>
        </label>
        <label className="inline-flex items-center gap-2 font-medium text-slate-700">
          <input
            type="checkbox"
            checked={advanced.pipeline_tracing}
            onChange={(e) =>
              onChange({ ...advanced, pipeline_tracing: e.target.checked })
            }
            className="h-4 w-4 rounded border-slate-300 text-brand-600"
          />
          <span>Persist 8-Stage Pipeline Execution Traces</span>
        </label>
      </div>
    </section>
  );
}

function NumField({ label, value, min, max, onChange }) {
  return (
    <div>
      <label className="block text-xs font-medium text-slate-700">{label}</label>
      <input
        type="number"
        value={value}
        min={min}
        max={max}
        onChange={(e) => {
          const parsed = parseInt(e.target.value, 10);
          if (!Number.isNaN(parsed)) onChange(parsed);
        }}
        className="mt-1.5 w-full rounded-lg border border-slate-300 px-3 py-2 font-mono text-xs text-slate-900 tabular-nums"
      />
    </div>
  );
}
