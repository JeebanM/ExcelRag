import {
  CheckCircle2,
  AlertTriangle,
  XCircle,
  Clock,
  Info,
} from "lucide-react";

const TONE_STYLES = {
  success: "border-emerald-200 bg-emerald-50 text-emerald-700",
  warning: "border-amber-200 bg-amber-50 text-amber-800",
  error: "border-red-200 bg-red-50 text-red-700",
  neutral: "border-slate-200 bg-slate-100 text-slate-700",
  info: "border-blue-200 bg-blue-50 text-blue-700",
};

const TONE_ICONS = {
  success: CheckCircle2,
  warning: AlertTriangle,
  error: XCircle,
  neutral: Clock,
  info: Info,
};

export default function StatusBadge({
  tone = "neutral",
  children,
  showIcon = true,
  className = "",
}) {
  const Icon = TONE_ICONS[tone] || Info;
  const style = TONE_STYLES[tone] || TONE_STYLES.neutral;

  return (
    <span
      className={`inline-flex items-center gap-1.5 rounded-md border px-2 py-0.5 text-xs font-medium leading-5 ${style} ${className}`}
    >
      {showIcon && <Icon className="h-3.5 w-3.5 shrink-0" />}
      <span>{children}</span>
    </span>
  );
}
