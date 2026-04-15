interface EmptyStateProps {
  icon?: string;
  title: string;
  description?: string;
  action?: React.ReactNode;
}

export function EmptyState({ icon = "○", title, description, action }: EmptyStateProps) {
  return (
    <div className="flex flex-col items-center justify-center py-12 text-center" role="status">
      <div className="mb-3 text-4xl text-slate-300" aria-hidden="true">{icon}</div>
      <h3 className="mb-1 text-sm font-semibold text-slate-600">{title}</h3>
      {description && <p className="mb-4 max-w-xs text-xs text-slate-400">{description}</p>}
      {action}
    </div>
  );
}
