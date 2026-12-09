import { useState } from "react";
import {
  Layers,
  Scissors,
  Play,
  RefreshCw,
  AlertTriangle,
  CheckCircle2,
} from "lucide-react";
import StatusBadge from "../StatusBadge.jsx";
import {
  testChunkingPipeline,
  testEmbeddingPipeline,
} from "../../services/api.js";

const EMBEDDING_MODELS = {
  local_tfidf: ["tfidf-local"],
  google_gemini: ["gemini-embedding-001", "gemini-embedding-2"],
};

export function EmbeddingSection({
  embedding,
  compatibility,
  reindexing,
  onChange,
  onRequestReindex,
  addToast,
}) {
  const [sampleText, setSampleText] = useState(
    "Profit for 2026-01-01 was Rs. 1 in profit_2026-01-01.xlsx"
  );
  const [testing, setTesting] = useState(false);
  const [preview, setPreview] = useState(null);

  async function handleTestEmbedding() {
    setTesting(true);
    try {
      const res = await testEmbeddingPipeline(sampleText, embedding);
      setPreview(res);
      addToast({
        type: "success",
        title: "Embedding generated",
        message: `${res.model} (${res.dimensions}d) computed in ${res.latency_ms} ms.`,
      });
    } catch (err) {
      addToast({
        type: "error",
        title: "Embedding test failed",
        message: err instanceof Error ? err.message : "Failed to generate embedding.",
      });
    } finally {
      setTesting(false);
    }
  }

  function handleProviderChange(provider) {
    const models = EMBEDDING_MODELS[provider] || ["tfidf-local"];
    const nextModel = models[0];
    const nextDims = provider === "google_gemini" ? 768 : 256;
    onChange({
      ...embedding,
      provider,
      model: nextModel,
      dimensions: nextDims,
    });
  }

  return (
    <div className="space-y-6">
      <section className="rounded-xl border border-slate-200 bg-white p-5">
        <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-100 pb-4">
          <div className="flex items-center gap-2.5">
            <Layers className="h-4 w-4 text-slate-500" />
            <div>
              <h2 className="text-sm font-semibold text-slate-900">
                Embedding Configuration &amp; Vector Compatibility
              </h2>
              <p className="text-xs text-slate-500">
                Current active model: <span className="font-mono">{embedding.model}</span> ({embedding.dimensions} dims)
              </p>
            </div>
          </div>
          <div className="flex items-center gap-2">
            <StatusBadge
              tone={compatibility?.reindex_required ? "warning" : "success"}
            >
              {compatibility?.reindex_required
                ? "Re-index Required"
                : compatibility?.index_exists
                ? `Healthy (${compatibility.total_chunks} chunks)`
                : "Ready"}
            </StatusBadge>
            <button
              type="button"
              onClick={onRequestReindex}
              disabled={reindexing}
              className="inline-flex items-center gap-1.5 rounded-lg bg-slate-900 px-3 py-1.5 text-xs font-medium text-white hover:bg-slate-800 disabled:opacity-60"
            >
              <RefreshCw className={`h-3.5 w-3.5 ${reindexing ? "animate-spin" : ""}`} />
              <span>{reindexing ? "Re-indexing..." : "Re-index Documents"}</span>
            </button>
          </div>
        </div>

        {compatibility?.reindex_required && (
          <div className="mt-4 flex items-start gap-2.5 rounded-lg border border-amber-200 bg-amber-50 p-3 text-xs text-amber-900">
            <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-amber-600" />
            <div>
              <p className="font-semibold">
                Incompatible Embedding / Vector Settings Detected
              </p>
              <p className="mt-0.5 text-amber-800">
                Existing index (v{compatibility.active_index_version}:{" "}
                {compatibility.indexed_embedding_model}, {compatibility.indexed_embedding_dimensions}d)
                will remain preserved until you save with confirmation and re-index.
              </p>
              <ul className="mt-1 list-disc pl-4">
                {compatibility.reasons.map((r, i) => (
                  <li key={i}>{r}</li>
                ))}
              </ul>
            </div>
          </div>
        )}

        <div className="mt-4 grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
          <div>
            <label className="block text-xs font-medium text-slate-700">
              Embedding Provider
            </label>
            <select
              value={embedding.provider}
              onChange={(e) => handleProviderChange(e.target.value)}
              className="mt-1.5 w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-xs text-slate-900"
            >
              <option value="local_tfidf">Local TF-IDF (Zero-Cost)</option>
              <option value="google_gemini">Google Gemini Embeddings</option>
            </select>
          </div>

          <div>
            <label className="block text-xs font-medium text-slate-700">
              Embedding Model
            </label>
            <select
              value={embedding.model}
              onChange={(e) => onChange({ ...embedding, model: e.target.value })}
              className="mt-1.5 w-full rounded-lg border border-slate-300 bg-white px-3 py-2 font-mono text-xs text-slate-900"
            >
              {(EMBEDDING_MODELS[embedding.provider] || ["tfidf-local"]).map((m) => (
                <option key={m} value={m}>
                  {m}
                </option>
              ))}
            </select>
          </div>

          <div>
            <label className="block text-xs font-medium text-slate-700">
              Similarity Metric
            </label>
            <select
              value={embedding.similarity_metric}
              onChange={(e) =>
                onChange({ ...embedding, similarity_metric: e.target.value })
              }
              className="mt-1.5 w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-xs text-slate-900"
            >
              <option value="cosine">Cosine Similarity</option>
              <option value="dot">Dot Product</option>
              <option value="euclidean">Euclidean Distance</option>
            </select>
          </div>

          <NumInput
            label="Embedding Dimensions"
            value={embedding.dimensions}
            min={32}
            max={3072}
            onChange={(v) => onChange({ ...embedding, dimensions: v })}
          />
          <NumInput
            label="Batch Size"
            value={embedding.batch_size}
            min={1}
            max={256}
            onChange={(v) => onChange({ ...embedding, batch_size: v })}
          />
          <NumInput
            label="Max Input Tokens"
            value={embedding.max_input_tokens}
            min={32}
            max={8192}
            onChange={(v) => onChange({ ...embedding, max_input_tokens: v })}
          />
          <NumInput
            label="Cache Size"
            value={embedding.cache_size}
            min={0}
            max={20000}
            onChange={(v) => onChange({ ...embedding, cache_size: v })}
          />
          <NumInput
            label="Timeout (s)"
            value={embedding.timeout_seconds}
            min={1}
            max={120}
            onChange={(v) => onChange({ ...embedding, timeout_seconds: v })}
          />
          <NumInput
            label="Retry Attempts"
            value={embedding.max_retries}
            min={1}
            max={5}
            onChange={(v) => onChange({ ...embedding, max_retries: v })}
          />
        </div>

        <div className="mt-4 flex flex-wrap gap-6 border-t border-slate-100 pt-4 text-xs">
          <label className="inline-flex items-center gap-2 font-medium text-slate-700">
            <input
              type="checkbox"
              checked={embedding.normalize}
              onChange={(e) => onChange({ ...embedding, normalize: e.target.checked })}
              className="h-4 w-4 rounded border-slate-300 text-brand-600"
            />
            <span>L2 Normalize Vectors</span>
          </label>
          <label className="inline-flex items-center gap-2 font-medium text-slate-700">
            <input
              type="checkbox"
              checked={embedding.cache_enabled}
              onChange={(e) =>
                onChange({ ...embedding, cache_enabled: e.target.checked })
              }
              className="h-4 w-4 rounded border-slate-300 text-brand-600"
            />
            <span>Enable Embedding LRU Cache</span>
          </label>
        </div>
      </section>

      {/* Test & Preview Embedding */}
      <section className="rounded-xl border border-slate-200 bg-white p-5">
        <h3 className="text-sm font-semibold text-slate-900">
          Test &amp; Preview Embedding
        </h3>
        <div className="mt-3 flex flex-col gap-2 sm:flex-row">
          <input
            type="text"
            value={sampleText}
            onChange={(e) => setSampleText(e.target.value)}
            className="flex-1 rounded-lg border border-slate-300 px-3 py-2 text-xs text-slate-900"
          />
          <button
            type="button"
            onClick={handleTestEmbedding}
            disabled={testing}
            className="inline-flex items-center justify-center gap-1.5 rounded-lg border border-slate-300 bg-white px-3.5 py-2 text-xs font-medium text-slate-700 hover:bg-slate-50 disabled:opacity-60"
          >
            <Play className="h-3.5 w-3.5" />
            <span>{testing ? "Embedding..." : "Test Embedding"}</span>
          </button>
        </div>

        {preview && (
          <div className="mt-4 space-y-2 rounded-lg border border-slate-200 bg-slate-50 p-3 text-xs">
            <div className="flex flex-wrap items-center gap-4 font-mono text-slate-700 tabular-nums">
              <span className="inline-flex items-center gap-1 text-emerald-700 font-semibold">
                <CheckCircle2 className="h-3.5 w-3.5" />
                {preview.model}
              </span>
              <span>Dims: {preview.dimensions}</span>
              <span>L2 Norm: {preview.norm}</span>
              <span>Latency: {preview.latency_ms} ms</span>
              <span>Cache Hits: {preview.cache_hits}</span>
            </div>
            <p className="font-mono text-[11px] text-slate-600">
              Preview [0..11]: [{preview.preview_values.join(", ")}]
            </p>
          </div>
        )}
      </section>
    </div>
  );
}

export function ChunkingSection({ chunking, onChange, addToast }) {
  const [testing, setTesting] = useState(false);
  const [preview, setPreview] = useState(null);

  async function handleTestChunking() {
    setTesting(true);
    try {
      const res = await testChunkingPipeline(chunking, 5);
      setPreview(res);
      addToast({
        type: "success",
        title: "Chunk preview generated",
        message: `Generated ${res.total_chunks} chunk(s) from ${res.total_source_rows} Excel row(s).`,
      });
    } catch (err) {
      addToast({
        type: "error",
        title: "Chunking test failed",
        message: err instanceof Error ? err.message : "Failed to preview chunks.",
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
            <Scissors className="h-4 w-4 text-slate-500" />
            <div>
              <h2 className="text-sm font-semibold text-slate-900">
                Chunking Configuration
              </h2>
              <p className="text-xs text-slate-500">
                Control how Excel rows and sheets are segmented for vector/BM25 indexing.
              </p>
            </div>
          </div>
          <button
            type="button"
            onClick={handleTestChunking}
            disabled={testing}
            className="inline-flex items-center gap-1.5 rounded-lg bg-slate-900 px-3.5 py-2 text-xs font-medium text-white hover:bg-slate-800 disabled:opacity-60"
          >
            <Play className="h-3.5 w-3.5" />
            <span>{testing ? "Chunking..." : "Test Chunking"}</span>
          </button>
        </div>

        <div className="mt-4 grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
          <div>
            <label className="block text-xs font-medium text-slate-700">
              Chunking Strategy
            </label>
            <select
              value={chunking.strategy}
              onChange={(e) => onChange({ ...chunking, strategy: e.target.value })}
              className="mt-1.5 w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-xs text-slate-900"
            >
              <option value="excel_row">Excel Row-Based Chunking</option>
              <option value="excel_sheet">Excel Sheet-Based Chunking</option>
              <option value="fixed_size">Fixed-Size Chunking</option>
              <option value="recursive_character">Recursive Character Chunking</option>
              <option value="sentence">Sentence-Based Chunking</option>
              <option value="token_based">Token-Based Chunking</option>
            </select>
          </div>

          <div>
            <label className="block text-xs font-medium text-slate-700">
              Tokenizer
            </label>
            <select
              value={chunking.tokenizer}
              onChange={(e) => onChange({ ...chunking, tokenizer: e.target.value })}
              className="mt-1.5 w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-xs text-slate-900"
            >
              <option value="whitespace">Whitespace Tokens</option>
              <option value="tiktoken_approx">Subword Approx Tokenizer</option>
            </select>
          </div>

          <NumInput
            label="Chunk Size"
            value={chunking.chunk_size}
            min={50}
            max={4000}
            onChange={(v) => onChange({ ...chunking, chunk_size: v })}
          />
          <NumInput
            label="Chunk Overlap"
            value={chunking.chunk_overlap}
            min={0}
            max={1000}
            onChange={(v) => onChange({ ...chunking, chunk_overlap: v })}
          />
          <NumInput
            label="Min Chunk Size"
            value={chunking.min_chunk_size}
            min={1}
            max={1000}
            onChange={(v) => onChange({ ...chunking, min_chunk_size: v })}
          />
          <NumInput
            label="Max Chunk Size"
            value={chunking.max_chunk_size}
            min={100}
            max={8000}
            onChange={(v) => onChange({ ...chunking, max_chunk_size: v })}
          />
        </div>

        <div className="mt-4 grid gap-3 border-t border-slate-100 pt-4 text-xs sm:grid-cols-2 lg:grid-cols-3">
          {[
            ["preserve_headers", "Preserve Excel Headers"],
            ["preserve_table_structure", "Preserve Table Structure"],
            ["include_sheet_name", "Include Sheet Name"],
            ["include_row_numbers", "Include Row Numbers"],
            ["include_column_names", "Include Column Names"],
            ["include_workbook_metadata", "Include Workbook Metadata"],
          ].map(([key, label]) => (
            <label key={key} className="inline-flex items-center gap-2 font-medium text-slate-700">
              <input
                type="checkbox"
                checked={Boolean(chunking[key])}
                onChange={(e) => onChange({ ...chunking, [key]: e.target.checked })}
                className="h-4 w-4 rounded border-slate-300 text-brand-600"
              />
              <span>{label}</span>
            </label>
          ))}
        </div>
      </section>

      {preview && (
        <section className="rounded-xl border border-slate-200 bg-white p-5 space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <h3 className="text-sm font-semibold text-slate-900">
              Chunk Preview ({preview.total_chunks} chunks · {preview.latency_ms} ms)
            </h3>
            {preview.reindex_required && (
              <StatusBadge tone="warning">
                Saving these chunk changes requires re-indexing
              </StatusBadge>
            )}
          </div>

          <div className="grid gap-4 lg:grid-cols-2">
            <div className="rounded-lg border border-slate-200 bg-slate-50 p-3">
              <p className="text-xs font-semibold text-slate-700">
                Original Excel Content ({preview.original_preview.length} sample rows)
              </p>
              <pre className="mt-2 max-h-72 overflow-auto font-mono text-[11px] text-slate-700">
                {JSON.stringify(preview.original_preview, null, 2)}
              </pre>
            </div>

            <div className="space-y-2.5 max-h-80 overflow-auto">
              {preview.chunks.map((c) => (
                <div
                  key={c.chunk_id}
                  className="rounded-lg border border-slate-200 bg-white p-3 text-xs"
                >
                  <div className="flex flex-wrap items-center justify-between gap-2 font-mono text-[11px] text-slate-500">
                    <span className="font-semibold text-slate-800">{c.chunk_id}</span>
                    <span>
                      Sheet: {c.sheet_name} · Row: {c.row_number} · {c.token_count} tok
                    </span>
                  </div>
                  <pre className="mt-2 whitespace-pre-wrap rounded bg-slate-50 p-2 font-mono text-[11px] text-slate-800">
                    {c.content}
                  </pre>
                </div>
              ))}
            </div>
          </div>
        </section>
      )}
    </div>
  );
}

function NumInput({ label, value, min, max, onChange }) {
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
