import { useCallback, useEffect, useState } from "react";
import { Search, ChevronLeft, ChevronRight, AlertTriangle } from "lucide-react";
import StatusBadge from "./StatusBadge.jsx";
import { TableSkeleton } from "./SkeletonLoader.jsx";
import { fetchIndexedRecords } from "../services/api.js";
import { formatDateTime, formatINR } from "../utils/formatters.js";

const PAGE_SIZE = 50;

export default function RecordsExplorer({ addToast }) {
  const [startDate, setStartDate] = useState("");
  const [endDate, setEndDate] = useState("");
  const [appliedFilter, setAppliedFilter] = useState({ start: "", end: "" });
  const [filterError, setFilterError] = useState("");
  const [offset, setOffset] = useState(0);
  const [data, setData] = useState(null);
  const [loading, setLoading] = useState(true);

  const loadRecords = useCallback(async () => {
    setLoading(true);
    try {
      const res = await fetchIndexedRecords({
        startDate: appliedFilter.start,
        endDate: appliedFilter.end,
        limit: PAGE_SIZE,
        offset,
      });
      setData(res);
    } catch (err) {
      addToast({
        type: "error",
        title: "Failed to load records",
        message: err instanceof Error ? err.message : "Database query failed.",
      });
    } finally {
      setLoading(false);
    }
  }, [appliedFilter.start, appliedFilter.end, offset, addToast]);

  useEffect(() => {
    loadRecords();
  }, [loadRecords]);

  function handleApplyFilter(e) {
    e.preventDefault();
    if (startDate && endDate && startDate > endDate) {
      setFilterError("Start date must be on or before end date.");
      return;
    }
    setFilterError("");
    setOffset(0);
    setAppliedFilter({ start: startDate, end: endDate });
  }

  function handleReset() {
    setStartDate("");
    setEndDate("");
    setFilterError("");
    setOffset(0);
    setAppliedFilter({ start: "", end: "" });
  }

  const completeness = data?.completeness;
  const records = data?.records || [];
  const total = data?.total || 0;

  return (
    <div className="space-y-5">
      {/* 2026 Dataset Completeness Banner */}
      {completeness && (
        <div className="rounded-xl border border-slate-200 bg-white p-4">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div>
              <h2 className="text-sm font-semibold text-slate-900">
                2026 Dataset Completeness
              </h2>
              <p className="text-xs text-slate-500">
                Unique-date PostgreSQL index (<code className="font-mono">ix_daily_profits_date</code>)
              </p>
            </div>
            <div className="flex items-center gap-2.5">
              <span className="font-mono text-sm font-semibold text-slate-900 tabular-nums">
                {completeness.indexed_unique_dates} / {completeness.expected_dates}
              </span>
              <StatusBadge tone={completeness.is_complete_2026 ? "success" : "warning"}>
                {completeness.is_complete_2026 ? "Complete 2026" : "Incomplete"}
              </StatusBadge>
            </div>
          </div>

          {!completeness.is_complete_2026 && completeness.missing_dates_2026.length > 0 && (
            <div className="mt-3 flex items-start gap-2 rounded-lg border border-amber-200 bg-amber-50 p-3 text-xs text-amber-900">
              <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-amber-600" />
              <div>
                <span className="font-semibold">
                  {completeness.missing_dates_2026.length} missing date(s) in 2026:{" "}
                </span>
                <span className="font-mono">
                  {completeness.missing_dates_2026.slice(0, 15).join(", ")}
                  {completeness.missing_dates_2026.length > 15 ? " ..." : ""}
                </span>
              </div>
            </div>
          )}
        </div>
      )}

      {/* Date Filter */}
      <form
        onSubmit={handleApplyFilter}
        className="flex flex-wrap items-end gap-3 rounded-xl border border-slate-200 bg-white p-4"
        noValidate
      >
        <div>
          <label htmlFor="rec-start" className="block text-xs font-medium text-slate-600">
            Start Date
          </label>
          <input
            id="rec-start"
            type="date"
            min="2026-01-01"
            max="2026-12-31"
            value={startDate}
            onChange={(e) => setStartDate(e.target.value)}
            className="mt-1 rounded-lg border border-slate-300 px-3 py-1.5 text-xs text-slate-900 focus:border-brand-600 focus:outline-none"
          />
        </div>
        <div>
          <label htmlFor="rec-end" className="block text-xs font-medium text-slate-600">
            End Date
          </label>
          <input
            id="rec-end"
            type="date"
            min="2026-01-01"
            max="2026-12-31"
            value={endDate}
            onChange={(e) => setEndDate(e.target.value)}
            className="mt-1 rounded-lg border border-slate-300 px-3 py-1.5 text-xs text-slate-900 focus:border-brand-600 focus:outline-none"
          />
        </div>
        <button
          type="submit"
          className="inline-flex items-center gap-1.5 rounded-lg bg-slate-900 px-3.5 py-2 text-xs font-medium text-white hover:bg-slate-800"
        >
          <Search className="h-3.5 w-3.5" />
          <span>Filter</span>
        </button>
        {(appliedFilter.start || appliedFilter.end) && (
          <button
            type="button"
            onClick={handleReset}
            className="rounded-lg border border-slate-300 bg-white px-3 py-2 text-xs font-medium text-slate-700 hover:bg-slate-50"
          >
            Reset
          </button>
        )}
        {filterError && (
          <p className="w-full text-xs font-medium text-red-600" role="alert">
            {filterError}
          </p>
        )}
      </form>

      {/* Table */}
      {loading ? (
        <TableSkeleton rows={8} cols={5} />
      ) : (
        <div className="overflow-hidden rounded-xl border border-slate-200 bg-white">
          <div className="flex items-center justify-between border-b border-slate-200 px-4 py-3 text-xs text-slate-600">
            <span className="font-medium text-slate-900">
              Showing {records.length} of {total} matching record(s)
            </span>
            <span className="font-mono tabular-nums">
              Offset {offset}
            </span>
          </div>

          {records.length === 0 ? (
            <div className="p-10 text-center text-xs text-slate-500">
              No indexed daily profit records match the current filter.
            </div>
          ) : (
            <div className="overflow-x-auto">
              <table className="w-full border-collapse text-left text-xs">
                <thead className="border-b border-slate-200 bg-slate-50 text-[11px] font-medium uppercase tracking-wider text-slate-500">
                  <tr>
                    <th className="px-4 py-2.5">Date</th>
                    <th className="px-4 py-2.5 text-right">Profit</th>
                    <th className="px-4 py-2.5">Excel File</th>
                    <th className="px-4 py-2.5">Source</th>
                    <th className="px-4 py-2.5">Source / Drive ID</th>
                    <th className="px-4 py-2.5">Last Synced</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100">
                  {records.map((rec) => (
                    <tr key={rec.id} className="hover:bg-slate-50/70">
                      <td className="whitespace-nowrap px-4 py-2.5 font-mono text-slate-900 tabular-nums">
                        {rec.date}
                      </td>
                      <td className="whitespace-nowrap px-4 py-2.5 text-right font-semibold text-slate-900 tabular-nums">
                        {formatINR(rec.profit)}
                      </td>
                      <td className="px-4 py-2.5 text-slate-700">{rec.file_name}</td>
                      <td className="px-4 py-2.5">
                        <StatusBadge
                          tone={rec.source_type === "google_drive" ? "info" : "neutral"}
                          showIcon={false}
                        >
                          {rec.source_type}
                        </StatusBadge>
                      </td>
                      <td
                        className="max-w-[180px] truncate px-4 py-2.5 font-mono text-[11px] text-slate-500"
                        title={rec.drive_file_id}
                      >
                        {rec.drive_file_id}
                      </td>
                      <td className="whitespace-nowrap px-4 py-2.5 text-slate-500">
                        {formatDateTime(rec.last_synced_at)}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}

          {total > PAGE_SIZE && (
            <div className="flex items-center justify-between border-t border-slate-200 px-4 py-3 text-xs">
              <button
                type="button"
                disabled={offset === 0}
                onClick={() => setOffset((prev) => Math.max(0, prev - PAGE_SIZE))}
                className="inline-flex items-center gap-1 rounded-md border border-slate-200 px-2.5 py-1.5 font-medium text-slate-700 hover:bg-slate-50 disabled:opacity-40"
              >
                <ChevronLeft className="h-3.5 w-3.5" />
                <span>Previous</span>
              </button>
              <span className="text-slate-500 tabular-nums">
                Page {Math.floor(offset / PAGE_SIZE) + 1} of{" "}
                {Math.ceil(total / PAGE_SIZE)}
              </span>
              <button
                type="button"
                disabled={offset + PAGE_SIZE >= total}
                onClick={() => setOffset((prev) => prev + PAGE_SIZE)}
                className="inline-flex items-center gap-1 rounded-md border border-slate-200 px-2.5 py-1.5 font-medium text-slate-700 hover:bg-slate-50 disabled:opacity-40"
              >
                <span>Next</span>
                <ChevronRight className="h-3.5 w-3.5" />
              </button>
            </div>
          )}
        </div>
      )}
    </div>
  );
}
