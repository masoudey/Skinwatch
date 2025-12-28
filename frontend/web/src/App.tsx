import { useEffect, useState } from "react";
import type { Patient } from "./types";
import { PatientLookup } from "./components/PatientLookup";
import { PatientSummary } from "./components/PatientSummary";
import { ChatPanel } from "./components/ChatPanel";
import { KnowledgePanel } from "./components/KnowledgePanel";
import { TriagePanel } from "./components/TriagePanel";
import { AuthPanel } from "./components/AuthPanel";
import { getStoredToken, setAuthToken } from "./lib/api";

function App() {
  const [patient, setPatient] = useState<Patient | null>(null);
  const [query, setQuery] = useState("");
  const [token, setToken] = useState<string | null>(getStoredToken());

  useEffect(() => {
    setAuthToken(token);
  }, [token]);

  return (
    <div className="min-h-screen bg-slate-100">
      <header className="border-b border-slate-200 bg-white/70 backdrop-blur">
        <div className="mx-auto flex max-w-6xl flex-col gap-2 px-4 py-4 sm:flex-row sm:items-center sm:justify-between">
          <div>
            <p className="text-xs uppercase tracking-wide text-brand-700">SkinWatch</p>
            <h1 className="text-2xl font-semibold text-slate-900">Safety-first caregiver console</h1>
            <p className="text-sm text-slate-500">
              Connect n8n workflows, NLU routing, and triage with guardrails from a single pane.
            </p>
          </div>
          <span className="rounded-full bg-brand-100 px-3 py-1 text-xs font-medium text-brand-700">
            API base: {import.meta.env.VITE_API_BASE_URL ?? "http://localhost:8000"}
          </span>
        </div>
      </header>

      <main className="mx-auto grid max-w-6xl gap-6 px-4 py-6 lg:grid-cols-3">
        <aside className="space-y-4">
          <AuthPanel onAuth={setToken} token={token} />
          <PatientLookup onSelect={setPatient} />
          <PatientSummary patient={patient} />
          <div className="rounded-2xl border border-slate-200 bg-white p-4 shadow-sm">
            <label className="text-sm font-medium text-slate-600" htmlFor="guidelineQuery">
              Retrieval query
            </label>
            <input
              id="guidelineQuery"
              className="mt-2 w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm shadow-sm focus:border-brand-500 focus:outline-none focus:ring-1 focus:ring-brand-200"
              placeholder="e.g. swelling and fever"
              value={query}
              onChange={(event) => setQuery(event.target.value)}
            />
            <p className="mt-2 text-xs text-slate-500">We&apos;ll fetch curated snippets via `/rag/search`.</p>
          </div>
        </aside>

        <section className="space-y-4 lg:col-span-2">
          <TriagePanel patient={patient} />
          <ChatPanel patient={patient} />
          <KnowledgePanel query={query} />
        </section>
      </main>
    </div>
  );
}

export default App;
