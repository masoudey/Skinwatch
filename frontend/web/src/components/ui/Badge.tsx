import type { TriageLevel } from "../../types";
import { TRIAGE_META } from "../../types";

interface TriageBadgeProps {
  level: TriageLevel;
  size?: "sm" | "md";
}

export function TriageBadge({ level, size = "md" }: TriageBadgeProps) {
  const meta = TRIAGE_META[level] ?? TRIAGE_META["HOME_CARE"];
  const sizeClass = size === "sm" ? "px-2 py-0.5 text-xs" : "px-3 py-1 text-sm";
  return (
    <span
      className={`inline-flex items-center gap-1.5 rounded-full border font-semibold ${sizeClass} ${meta.bg} ${meta.text} ${meta.border}`}
      role="status"
      aria-label={`Triage level: ${meta.label}`}
    >
      {level === "EMERGENCY" && <span aria-hidden="true">⚠</span>}
      {meta.label}
    </span>
  );
}

interface BadgeProps {
  children: React.ReactNode;
  variant?: "default" | "success" | "warning" | "error" | "info";
}

export function Badge({ children, variant = "default" }: BadgeProps) {
  const styles = {
    default: "bg-slate-100 text-slate-700 border-slate-200",
    success: "bg-green-100 text-green-700 border-green-200",
    warning: "bg-yellow-100 text-yellow-700 border-yellow-200",
    error:   "bg-red-100   text-red-700   border-red-200",
    info:    "bg-blue-100  text-blue-700  border-blue-200",
  };
  return (
    <span className={`inline-flex items-center rounded-full border px-2 py-0.5 text-xs font-medium ${styles[variant]}`}>
      {children}
    </span>
  );
}
