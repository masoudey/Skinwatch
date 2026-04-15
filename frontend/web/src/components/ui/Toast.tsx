import { useToast } from "../../context/ToastContext";
import type { ToastType } from "../../context/ToastContext";

const ICONS: Record<ToastType, string> = {
  success: "✓",
  error:   "✕",
  warning: "⚠",
  info:    "ℹ",
};

const STYLES: Record<ToastType, string> = {
  success: "bg-green-50  border-green-200 text-green-800",
  error:   "bg-red-50    border-red-200   text-red-800",
  warning: "bg-yellow-50 border-yellow-200 text-yellow-800",
  info:    "bg-blue-50   border-blue-200  text-blue-800",
};

const ICON_STYLES: Record<ToastType, string> = {
  success: "bg-green-100  text-green-600",
  error:   "bg-red-100    text-red-600",
  warning: "bg-yellow-100 text-yellow-600",
  info:    "bg-blue-100   text-blue-600",
};

export function ToastContainer() {
  const { toasts, dismiss } = useToast();

  if (toasts.length === 0) return null;

  return (
    <div
      aria-live="polite"
      aria-atomic="false"
      className="pointer-events-none fixed bottom-6 right-6 z-50 flex flex-col gap-2"
    >
      {toasts.map((t) => (
        <div
          key={t.id}
          role="alert"
          className={`pointer-events-auto flex items-start gap-3 rounded-xl border px-4 py-3 shadow-lg transition-all ${STYLES[t.type]}`}
        >
          <span className={`flex h-6 w-6 shrink-0 items-center justify-center rounded-full text-xs font-bold ${ICON_STYLES[t.type]}`}>
            {ICONS[t.type]}
          </span>
          <span className="flex-1 text-sm font-medium">{t.message}</span>
          <button
            onClick={() => dismiss(t.id)}
            aria-label="Dismiss notification"
            className="ml-1 shrink-0 text-current opacity-50 hover:opacity-100"
          >
            ✕
          </button>
        </div>
      ))}
    </div>
  );
}
