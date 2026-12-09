import {
  MessageSquareText,
  CloudCog,
  Table2,
  Activity,
  SlidersHorizontal,
  FileSpreadsheet,
  Database,
  X,
} from "lucide-react";

const NAV_ITEMS = [
  {
    id: "workspace",
    label: "Query Workspace",
    icon: MessageSquareText,
  },
  {
    id: "sync",
    label: "Drive & Ingestion",
    icon: CloudCog,
  },
  {
    id: "records",
    label: "Indexed Records",
    icon: Table2,
  },
  {
    id: "analytics",
    label: "Token Analytics",
    icon: Activity,
  },
  {
    id: "pipeline",
    label: "Pipeline Settings",
    icon: SlidersHorizontal,
  },
];

export default function Sidebar({
  activeTab,
  onSelectTab,
  completeness,
  health,
  mobileOpen,
  onCloseMobile,
}) {
  const indexed = completeness?.indexed_unique_dates ?? 0;
  const expected = completeness?.expected_dates ?? 365;
  const pct = expected > 0 ? Math.min(100, Math.round((indexed / expected) * 100)) : 0;

  const content = (
    <div className="flex h-full flex-col border-r border-slate-200 bg-white">
      <div className="flex h-14 items-center justify-between border-b border-slate-200 px-4">
        <div className="flex items-center gap-2.5">
          <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-slate-900 text-white">
            <FileSpreadsheet className="h-4 w-4" />
          </div>
          <div>
            <div className="flex items-center gap-1.5">
              <span className="text-sm font-semibold tracking-tight text-slate-900">
                ExcelRAG
              </span>
              <span className="rounded border border-slate-200 bg-slate-50 px-1.5 py-0.5 font-mono text-[10px] font-medium text-slate-600">
                FY26
              </span>
            </div>
            <p className="text-[11px] text-slate-500">Financial Analytics</p>
          </div>
        </div>

        <button
          type="button"
          onClick={onCloseMobile}
          className="rounded-md p-1 text-slate-400 hover:bg-slate-100 hover:text-slate-600 lg:hidden"
          aria-label="Close navigation menu"
        >
          <X className="h-4 w-4" />
        </button>
      </div>

      <nav aria-label="Primary Navigation" className="flex-1 space-y-1 p-3">
        <p className="px-2.5 pb-1.5 text-[11px] font-medium uppercase tracking-wider text-slate-400">
          Platform
        </p>
        {NAV_ITEMS.map((item) => {
          const Icon = item.icon;
          const isActive = activeTab === item.id;
          return (
            <button
              key={item.id}
              type="button"
              onClick={() => {
                onSelectTab(item.id);
                onCloseMobile();
              }}
              aria-current={isActive ? "page" : undefined}
              className={`flex w-full items-center gap-2.5 rounded-lg px-2.5 py-2 text-left text-sm font-medium transition-colors ${
                isActive
                  ? "bg-slate-100 text-slate-900"
                  : "text-slate-600 hover:bg-slate-50 hover:text-slate-900"
              }`}
            >
              <Icon
                className={`h-4 w-4 shrink-0 ${
                  isActive ? "text-brand-600" : "text-slate-400"
                }`}
              />
              <span>{item.label}</span>
            </button>
          );
        })}
      </nav>

      <div className="border-t border-slate-200 p-3">
        <div className="rounded-lg border border-slate-200 bg-slate-50/70 p-3">
          <div className="flex items-center justify-between text-xs">
            <span className="font-medium text-slate-700">2026 Coverage</span>
            <span className="font-mono tabular-nums font-semibold text-slate-900">
              {indexed}/{expected}
            </span>
          </div>
          <div className="mt-2 h-1.5 w-full overflow-hidden rounded-full bg-slate-200">
            <div
              className={`h-full rounded-full transition-all ${
                completeness?.is_complete_2026
                  ? "bg-emerald-600"
                  : indexed > 0
                  ? "bg-amber-500"
                  : "bg-slate-400"
              }`}
              style={{ width: `${pct}%` }}
            />
          </div>
          <div className="mt-2.5 flex items-center justify-between text-[11px] text-slate-500">
            <span className="inline-flex items-center gap-1">
              <Database className="h-3 w-3" />
              PostgreSQL
            </span>
            <span
              className={
                health?.database?.connected
                  ? "font-medium text-emerald-700"
                  : "font-medium text-red-600"
              }
            >
              {health?.database?.connected ? "Healthy" : "Unavailable"}
            </span>
          </div>
        </div>
      </div>
    </div>
  );

  return (
    <>
      <aside className="hidden w-60 shrink-0 lg:block">{content}</aside>
      {mobileOpen && (
        <div className="fixed inset-0 z-40 flex lg:hidden">
          <div
            className="fixed inset-0 bg-slate-900/30 backdrop-blur-[1px]"
            onClick={onCloseMobile}
            aria-hidden="true"
          />
          <aside className="relative z-50 w-64 max-w-[80vw]">{content}</aside>
        </div>
      )}
    </>
  );
}
