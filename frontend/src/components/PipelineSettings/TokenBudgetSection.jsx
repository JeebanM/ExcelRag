import { Gauge } from "lucide-react";

export default function TokenBudgetSection({ tokenBudget, onChange }) {
  const tb = tokenBudget || {
    enabled: true,
    daily_token_budget: 250000,
    monthly_token_budget: 5000000,
    warning_threshold_pct: 70,
    context_reduction_threshold_pct: 85,
    sql_cache_prefer_threshold_pct: 95,
    hard_stop_threshold_pct: 100,
    max_input_context_tokens: 2000,
    max_output_tokens: 512,
    max_concurrent_gemini_requests: 5,
    enable_gemini_reranking: true,
    enable_llm_phrasing: true,
    high_usage_protection_enabled: true,
    context_caching_enabled: false,
    context_cache_min_tokens: 1500,
    billing_tier: "free",
  };

  function update(patch) {
    onChange({ ...tb, ...patch });
  }

  return (
    <section className="rounded-xl border border-slate-200 bg-white p-5 space-y-5">
      <div className="flex items-start justify-between gap-3 border-b border-slate-100 pb-4">
        <div className="flex items-center gap-2.5">
          <div className="flex h-9 w-9 items-center justify-center rounded-lg border border-slate-200 bg-slate-50 text-slate-700">
            <Gauge className="h-4 w-4" />
          </div>
          <div>
            <h3 className="text-sm font-semibold text-slate-900">
              Token Budget &amp; High-Usage Protection
            </h3>
            <p className="text-xs text-slate-500">
              Configure Gemini free-tier / paid quotas, progressive protection thresholds (70% / 85% / 95% / 100%), concurrency caps, and optional LLM controls
            </p>
          </div>
        </div>

        <label className="inline-flex items-center gap-2 text-xs font-medium text-slate-700">
          <input
            type="checkbox"
            checked={Boolean(tb.enabled)}
            onChange={(e) => update({ enabled: e.target.checked })}
            className="h-4 w-4 rounded border-slate-300 text-brand-600"
          />
          <span>Budget Guard Enabled</span>
        </label>
      </div>

      <div className="grid gap-4 sm:grid-cols-3">
        <div>
          <label className="block text-xs font-medium text-slate-700">Billing Tier Mode</label>
          <select
            value={tb.billing_tier || "free"}
            onChange={(e) => update({ billing_tier: e.target.value })}
            className="mt-1.5 w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-xs text-slate-900"
          >
            <option value="free">Free Tier ($0 Billing / Provider Quotas)</option>
            <option value="paid">Paid Tier (USD Rate-Card Estimates)</option>
          </select>
        </div>

        <div>
          <label className="block text-xs font-medium text-slate-700">Daily Token Budget</label>
          <input
            type="number"
            min={1000}
            value={tb.daily_token_budget}
            onChange={(e) => update({ daily_token_budget: Number(e.target.value) || 1000 })}
            className="mt-1.5 w-full rounded-lg border border-slate-300 px-3 py-2 text-xs text-slate-900 tabular-nums"
          />
        </div>

        <div>
          <label className="block text-xs font-medium text-slate-700">Monthly Token Budget</label>
          <input
            type="number"
            min={5000}
            value={tb.monthly_token_budget}
            onChange={(e) => update({ monthly_token_budget: Number(e.target.value) || 5000 })}
            className="mt-1.5 w-full rounded-lg border border-slate-300 px-3 py-2 text-xs text-slate-900 tabular-nums"
          />
        </div>
      </div>

      <div className="grid gap-4 sm:grid-cols-4">
        <div>
          <label className="block text-xs font-medium text-slate-700">Warning Threshold (%)</label>
          <input
            type="number"
            min={1}
            max={100}
            value={tb.warning_threshold_pct}
            onChange={(e) => update({ warning_threshold_pct: Number(e.target.value) || 70 })}
            className="mt-1.5 w-full rounded-lg border border-slate-300 px-3 py-2 text-xs text-slate-900 tabular-nums"
          />
        </div>
        <div>
          <label className="block text-xs font-medium text-slate-700">Reduce Context (%)</label>
          <input
            type="number"
            min={1}
            max={100}
            value={tb.context_reduction_threshold_pct}
            onChange={(e) =>
              update({ context_reduction_threshold_pct: Number(e.target.value) || 85 })
            }
            className="mt-1.5 w-full rounded-lg border border-slate-300 px-3 py-2 text-xs text-slate-900 tabular-nums"
          />
        </div>
        <div>
          <label className="block text-xs font-medium text-slate-700">Prefer SQL/Cache (%)</label>
          <input
            type="number"
            min={1}
            max={100}
            value={tb.sql_cache_prefer_threshold_pct}
            onChange={(e) =>
              update({ sql_cache_prefer_threshold_pct: Number(e.target.value) || 95 })
            }
            className="mt-1.5 w-full rounded-lg border border-slate-300 px-3 py-2 text-xs text-slate-900 tabular-nums"
          />
        </div>
        <div>
          <label className="block text-xs font-medium text-slate-700">Hard Stop (%)</label>
          <input
            type="number"
            min={1}
            max={100}
            value={tb.hard_stop_threshold_pct}
            onChange={(e) => update({ hard_stop_threshold_pct: Number(e.target.value) || 100 })}
            className="mt-1.5 w-full rounded-lg border border-slate-300 px-3 py-2 text-xs text-slate-900 tabular-nums"
          />
        </div>
      </div>

      <div className="grid gap-4 sm:grid-cols-3">
        <div>
          <label className="block text-xs font-medium text-slate-700">Max Input Context Tokens</label>
          <input
            type="number"
            min={200}
            max={32000}
            value={tb.max_input_context_tokens}
            onChange={(e) =>
              update({ max_input_context_tokens: Number(e.target.value) || 2000 })
            }
            className="mt-1.5 w-full rounded-lg border border-slate-300 px-3 py-2 text-xs text-slate-900 tabular-nums"
          />
        </div>
        <div>
          <label className="block text-xs font-medium text-slate-700">Max Output Tokens</label>
          <input
            type="number"
            min={64}
            max={8192}
            value={tb.max_output_tokens}
            onChange={(e) => update({ max_output_tokens: Number(e.target.value) || 512 })}
            className="mt-1.5 w-full rounded-lg border border-slate-300 px-3 py-2 text-xs text-slate-900 tabular-nums"
          />
        </div>
        <div>
          <label className="block text-xs font-medium text-slate-700">
            Max Concurrent Gemini Requests
          </label>
          <input
            type="number"
            min={1}
            max={50}
            value={tb.max_concurrent_gemini_requests}
            onChange={(e) =>
              update({ max_concurrent_gemini_requests: Number(e.target.value) || 5 })
            }
            className="mt-1.5 w-full rounded-lg border border-slate-300 px-3 py-2 text-xs text-slate-900 tabular-nums"
          />
        </div>
      </div>

      <div className="grid gap-3 border-t border-slate-100 pt-4 sm:grid-cols-2 lg:grid-cols-4">
        <label className="flex items-center gap-2 text-xs text-slate-700">
          <input
            type="checkbox"
            checked={Boolean(tb.high_usage_protection_enabled)}
            onChange={(e) => update({ high_usage_protection_enabled: e.target.checked })}
            className="h-4 w-4 rounded border-slate-300 text-brand-600"
          />
          <span>High-Usage Auto Protection</span>
        </label>
        <label className="flex items-center gap-2 text-xs text-slate-700">
          <input
            type="checkbox"
            checked={Boolean(tb.enable_gemini_reranking)}
            onChange={(e) => update({ enable_gemini_reranking: e.target.checked })}
            className="h-4 w-4 rounded border-slate-300 text-brand-600"
          />
          <span>Allow Optional Gemini Reranking</span>
        </label>
        <label className="flex items-center gap-2 text-xs text-slate-700">
          <input
            type="checkbox"
            checked={Boolean(tb.enable_llm_phrasing)}
            onChange={(e) => update({ enable_llm_phrasing: e.target.checked })}
            className="h-4 w-4 rounded border-slate-300 text-brand-600"
          />
          <span>Allow Optional LLM Answer Phrasing</span>
        </label>
        <label className="flex items-center gap-2 text-xs text-slate-700">
          <input
            type="checkbox"
            checked={Boolean(tb.context_caching_enabled)}
            onChange={(e) => update({ context_caching_enabled: e.target.checked })}
            className="h-4 w-4 rounded border-slate-300 text-brand-600"
          />
          <span>Context Caching Eligible (&ge; {tb.context_cache_min_tokens} tok)</span>
        </label>
      </div>
    </section>
  );
}
