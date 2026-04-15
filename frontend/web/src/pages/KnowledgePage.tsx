import { useCallback, useEffect, useRef, useState } from "react";
import { searchGuidelines } from "../lib/api";
import type { RAGHit } from "../types";
import { Badge } from "../components/ui/Badge";
import { Skeleton } from "../components/ui/Skeleton";
import { EmptyState } from "../components/ui/EmptyState";

const SUGGESTIONS = [
  "eczema treatment",
  "red itchy rash",
  "skin infection signs",
  "when to see a doctor",
  "wound care elderly",
  "psoriasis self-care",
];

function HitCard({ hit }: { hit: RAGHit }) {
  const [expanded, setExpanded] = useState(false);
  const isLong = hit.content.length > 300;

  return (
    <article className="rounded-2xl border border-slate-200 bg-white p-4 shadow-sm">
      <header className="mb-2 flex items-start gap-2">
        <div className="min-w-0 flex-1">
          <h3 className="text-sm font-semibold text-slate-800">{hit.title}</h3>
          <div className="mt-1 flex flex-wrap gap-1.5">
            <Badge variant="info">{hit.source}</Badge>
            {hit.condition && <Badge>{hit.condition}</Badge>}
            {hit.severity && <Badge variant="warning">{hit.severity}</Badge>}
            <span className="inline-flex items-center rounded-full border border-slate-100 bg-slate-50 px-2 py-0.5 text-xs text-slate-500">
              score: {hit.score.toFixed(2)}
            </span>
          </div>
        </div>
      </header>

      <p
        className={`text-sm text-slate-600 whitespace-pre-wrap ${!expanded && isLong ? "line-clamp-4" : ""}`}
      >
        {hit.content}
      </p>

      {isLong && (
        <button
          onClick={() => setExpanded((v) => !v)}
          className="mt-2 text-xs font-medium text-brand-600 hover:underline"
        >
          {expanded ? "Show less" : "Show more"}
        </button>
      )}
    </article>
  );
}

export function KnowledgePage() {
  const [query, setQuery] = useState("");
  const [hits, setHits] = useState<RAGHit[]>([]);
  const [loading, setLoading] = useState(false);
  const [searched, setSearched] = useState(false);
  const debounceRef = useRef<ReturnType<typeof setTimeout> | null>(null);

  const search = useCallback(async (q: string) => {
    if (!q.trim()) {
      setHits([]);
      setSearched(false);
      return;
    }
    setLoading(true);
    setSearched(true);
    try {
      const results = await searchGuidelines(q, 6);
      setHits(results);
    } catch {
      setHits([]);
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    if (debounceRef.current) clearTimeout(debounceRef.current);
    debounceRef.current = setTimeout(() => search(query), 500);
    return () => {
      if (debounceRef.current) clearTimeout(debounceRef.current);
    };
  }, [query, search]);

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-xl font-bold text-slate-900">Knowledge Base</h1>
        <p className="text-sm text-slate-500">
          Search curated dermatology guidelines from NICE, NHS, and CDC via RAG.
        </p>
      </div>

      {/* Search box */}
      <div>
        <label htmlFor="knowledge-search" className="sr-only">Search guidelines</label>
        <div className="relative">
          <div className="pointer-events-none absolute inset-y-0 left-4 flex items-center" aria-hidden="true">
            <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth={2} className="h-4 w-4 text-slate-400">
              <circle cx="11" cy="11" r="8" /><line x1="21" y1="21" x2="16.65" y2="16.65" />
            </svg>
          </div>
          <input
            id="knowledge-search"
            type="search"
            className="w-full rounded-2xl border border-slate-300 bg-white py-3 pl-11 pr-4 text-sm shadow-sm transition focus:border-brand-500 focus:outline-none focus:ring-2 focus:ring-brand-200"
            placeholder="Search guidelines… e.g. eczema flare management"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
          />
          {loading && (
            <div className="absolute inset-y-0 right-4 flex items-center" aria-hidden="true">
              <div className="h-4 w-4 animate-spin rounded-full border-2 border-slate-200 border-t-brand-500" />
            </div>
          )}
        </div>
      </div>

      {/* Suggestions */}
      {!query && (
        <div>
          <p className="mb-2 text-xs font-medium text-slate-500">Suggested searches</p>
          <div className="flex flex-wrap gap-2">
            {SUGGESTIONS.map((s) => (
              <button
                key={s}
                onClick={() => setQuery(s)}
                className="rounded-full border border-slate-200 bg-white px-3 py-1 text-xs font-medium text-slate-600 hover:border-brand-300 hover:text-brand-700"
              >
                {s}
              </button>
            ))}
          </div>
        </div>
      )}

      {/* Results */}
      {loading ? (
        <div className="space-y-3">
          {[1, 2, 3].map((i) => (
            <div key={i} className="rounded-2xl border border-slate-200 bg-white p-4 shadow-sm">
              <Skeleton className="mb-2 h-4 w-2/5" />
              <Skeleton className="mb-1.5 h-3 w-full" />
              <Skeleton className="mb-1.5 h-3 w-full" />
              <Skeleton className="h-3 w-3/4" />
            </div>
          ))}
        </div>
      ) : searched && hits.length === 0 ? (
        <EmptyState
          icon="📖"
          title="No guidelines found"
          description="Try different keywords or a more general search term."
        />
      ) : (
        <div className="space-y-3">
          {hits.map((hit) => <HitCard key={hit.id} hit={hit} />)}
        </div>
      )}
    </div>
  );
}
