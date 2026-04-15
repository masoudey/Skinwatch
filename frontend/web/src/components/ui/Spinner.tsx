interface SpinnerProps {
  size?: "sm" | "md" | "lg";
  className?: string;
}

export function Spinner({ size = "md", className = "" }: SpinnerProps) {
  const sizeMap = { sm: "h-4 w-4 border-2", md: "h-6 w-6 border-2", lg: "h-8 w-8 border-[3px]" };
  return (
    <span
      role="status"
      aria-label="Loading"
      className={`inline-block rounded-full border-slate-300 border-t-brand-500 animate-spin ${sizeMap[size]} ${className}`}
    />
  );
}
