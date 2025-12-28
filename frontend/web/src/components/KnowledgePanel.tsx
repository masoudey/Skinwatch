import { useEffect, useState } from "react";
import { searchGuidelines } from "../lib/api";
import type { RAGHit } from "../types";

interface KnowledgePanelProps {
  query: string;
}

export function KnowledgePanel({ query }: KnowledgePanelProps) {
  const [snippets, setSnippets] = useState<RAGHit[]>([]);
  const [loading, setLoading] = useState(false);

  useEffect(() => {
    if (!query.trim()) {
      setSnippets([]);
      return;
    }
    let cancelled = false;
    (async () => {
      setLoading(true);
      try {
        const results = await searchGuidelines(query);
        if (!cancelled) setSnippets(results);
      } finally {
        if (!cancelled) setLoading(false);
      }
    })();
    return () => {
      cancelled = true;
    };
  }, [query]);

  return (
    <div className="rounded-2xl border border-slate-200 bg-white p-4 shadow-sm">
      <div className="mb-3 flex items-center justify-between">
        <h3 className="text-base font-semibold text-slate-800">Knowledge snippets</h3>
        {loading ? <span className="text-xs text-slate-500">Searching...</span> : null}
      </div>
      <div className="space-y-3">
        {snippets.length === 0 ? (
          <p className="text-sm text-slate-500">Type a symptom or question to load curated guidance.</p>
        ) : (
          snippets.map((hit) => (
            <article key={hit.id} className="rounded-xl border border-slate-100 bg-slate-50 p-3 text-sm text-slate-600">
              <header className="mb-1 text-xs font-semibold uppercase tracking-wide text-brand-700">{hit.title}</header>
              <p className="whitespace-pre-line">{hit.content}</p>
              <footer className="mt-2 text-xs text-slate-400">{hit.source}</footer>
            </article>
          ))
        )}
      </div>
    </div>
  );
}
