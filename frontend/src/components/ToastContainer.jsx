import { CheckCircle2, AlertTriangle, XCircle, Info, X } from "lucide-react";

const TOAST_STYLES = {
  success: "border-emerald-200 bg-white text-slate-900",
  warning: "border-amber-200 bg-white text-slate-900",
  error: "border-red-200 bg-white text-slate-900",
  info: "border-slate-200 bg-white text-slate-900",
};

const ICON_COLORS = {
  success: "text-emerald-600",
  warning: "text-amber-600",
  error: "text-red-600",
  info: "text-blue-600",
};

const ICONS = {
  success: CheckCircle2,
  warning: AlertTriangle,
  error: XCircle,
  info: Info,
};

export default function ToastContainer({ toasts, onDismiss }) {
  if (!toasts.length) return null;

  return (
    <div
      aria-live="polite"
      className="fixed bottom-4 right-4 z-50 flex w-full max-w-sm flex-col gap-2 px-4 sm:px-0"
    >
      {toasts.map((toast) => {
        const Icon = ICONS[toast.type] || Info;
        return (
          <div
            key={toast.id}
            role="status"
            className={`flex items-start gap-3 rounded-lg border p-3.5 shadow-md ${
              TOAST_STYLES[toast.type] || TOAST_STYLES.info
            }`}
          >
            <Icon
              className={`mt-0.5 h-4 w-4 shrink-0 ${
                ICON_COLORS[toast.type] || ICON_COLORS.info
              }`}
            />
            <div className="min-w-0 flex-1">
              {toast.title && (
                <p className="text-xs font-semibold text-slate-900">
                  {toast.title}
                </p>
              )}
              <p className="text-xs leading-relaxed text-slate-600">
                {toast.message}
              </p>
            </div>
            <button
              type="button"
              onClick={() => onDismiss(toast.id)}
              className="rounded p-0.5 text-slate-400 hover:bg-slate-100 hover:text-slate-600"
              aria-label="Dismiss notification"
            >
              <X className="h-3.5 w-3.5" />
            </button>
          </div>
        );
      })}
    </div>
  );
}
