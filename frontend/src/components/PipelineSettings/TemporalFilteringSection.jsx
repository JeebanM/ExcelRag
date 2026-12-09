import { CalendarRange, Info } from "lucide-react";

const DEFAULT_TEMPORAL = {
  enabled: true,
  first_week_days: 7,
  default_year_behavior: "latest_data_year",
  max_files_cap: 366,
};

export default function TemporalFilteringSection({ temporal, onChange }) {
  const cfg = { ...DEFAULT_TEMPORAL, ...(temporal || {}) };

  return (
    <section className="rounded-xl border border-slate-200 bg-white p-5 space-y-5">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-100 pb-4">
        <div className="flex items-center gap-2.5">
          <CalendarRange className="h-4 w-4 text-slate-500" />
          <div>
            <h2 className="text-sm font-semibold text-slate-900">
              Temporal Filtering &amp; Date-Range Pre-Filter
            </h2>
            <p className="text-xs text-slate-500">
              Parses temporal intent deterministically and pushes SQL date bounds before vector/BM25 retrieval.
            </p>
          </div>
        </div>
        <label className="inline-flex items-center gap-2 text-xs font-semibold text-slate-800">
          <input
            type="checkbox"
            checked={Boolean(cfg.enabled)}
            onChange={(e) => onChange({ ...cfg, enabled: e.target.checked })}
            className="h-4 w-4 rounded border-slate-300 text-brand-600"
          />
          <span>Enable Temporal Filtering</span>
        </label>
      </div>

      <div className="grid gap-4 sm:grid-cols-3">
        <div>
          <label className="block text-xs font-medium text-slate-700">
            First-Week Definition (Days 1..N)
          </label>
          <input
            type="number"
            min={1}
            max={14}
            value={cfg.first_week_days}
            disabled={!cfg.enabled}
            onChange={(e) => {
              const parsed = parseInt(e.target.value, 10);
              if (!Number.isNaN(parsed)) {
                onChange({ ...cfg, first_week_days: Math.max(1, Math.min(14, parsed)) });
              }
            }}
            className="mt-1.5 w-full rounded-lg border border-slate-300 px-3 py-2 font-mono text-xs text-slate-900 tabular-nums disabled:bg-slate-50"
          />
          <p className="mt-1 text-[11px] text-slate-500">
            &ldquo;first week of &lt;month&gt;&rdquo; resolves to days 1&ndash;{cfg.first_week_days}.
          </p>
        </div>

        <div>
          <label className="block text-xs font-medium text-slate-700">
            Default Year Behavior (When Omitted)
          </label>
          <select
            value={cfg.default_year_behavior}
            disabled={!cfg.enabled}
            onChange={(e) => onChange({ ...cfg, default_year_behavior: e.target.value })}
            className="mt-1.5 w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-xs text-slate-900 disabled:bg-slate-50"
          >
            <option value="latest_data_year">Latest Year with Indexed Data</option>
            <option value="clock_year">Current Calendar Clock Year</option>
          </select>
          <p className="mt-1 text-[11px] text-slate-500">
            Never uses a hardcoded year literal.
          </p>
        </div>

        <div>
          <label className="block text-xs font-medium text-slate-700">
            Max Files Cap (In-Range Bypass)
          </label>
          <input
            type="number"
            min={1}
            max={2000}
            value={cfg.max_files_cap}
            disabled={!cfg.enabled}
            onChange={(e) => {
              const parsed = parseInt(e.target.value, 10);
              if (!Number.isNaN(parsed)) {
                onChange({ ...cfg, max_files_cap: Math.max(1, Math.min(2000, parsed)) });
              }
            }}
            className="mt-1.5 w-full rounded-lg border border-slate-300 px-3 py-2 font-mono text-xs text-slate-900 tabular-nums disabled:bg-slate-50"
          />
          <p className="mt-1 text-[11px] text-slate-500">
            Bypasses top-K limits up to this cap and logs if reached.
          </p>
        </div>
      </div>

      <div className="flex items-start gap-2.5 rounded-lg border border-blue-200 bg-blue-50 p-3 text-xs text-blue-900">
        <Info className="mt-0.5 h-4 w-4 shrink-0 text-blue-600" />
        <span>
          When a date range is matched, SQL filtering runs before embedding/BM25 search,
          top-K caps are expanded dynamically, and the LLM reranker is skipped automatically.
        </span>
      </div>
    </section>
  );
}
