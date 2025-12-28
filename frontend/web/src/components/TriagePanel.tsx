import { useState } from "react";
import type { NLUResult, Patient, TriageResponsePayload } from "../types";
import { parseNLU, submitTriage } from "../lib/api";

interface TriagePanelProps {
  patient?: Patient | null;
}

export function TriagePanel({ patient }: TriagePanelProps) {
  const [symptoms, setSymptoms] = useState("");
  const [nluResult, setNluResult] = useState<NLUResult | null>(null);
  const [triageResult, setTriageResult] = useState<TriageResponsePayload | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const runNLU = async () => {
    if (!symptoms.trim()) return;
    try {
      const parsed = await parseNLU(symptoms, patient?.id);
      setNluResult(parsed);
    } catch (err) {
      setError((err as Error).message);
    }
  };

  const runTriage = async () => {
    if (!patient || !symptoms.trim()) return;
    setLoading(true);
    setError(null);
    try {
      const result = await submitTriage({ patient_id: patient.id, symptoms_text: symptoms });
      setTriageResult(result);
    } catch (err) {
      setError((err as Error).message);
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="rounded-2xl border border-slate-200 bg-white p-4 shadow-sm">
      <div className="mb-3 flex items-center justify-between">
        <div>
          <h3 className="text-base font-semibold text-slate-800">Triage + NLU</h3>
          <p className="text-sm text-slate-500">Run intent/entities and guardrailed triage on patient input.</p>
        </div>
        {!patient && <span className="text-xs text-slate-500">Select a patient</span>}
      </div>
      <textarea
        className="w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm shadow-sm focus:border-brand-500 focus:outline-none focus:ring-1 focus:ring-brand-200"
        placeholder="Describe symptoms or requests..."
        value={symptoms}
        onChange={(e) => setSymptoms(e.target.value)}
        disabled={!patient}
      />
      <div className="mt-3 flex gap-2">
        <button
          className="rounded-lg border border-brand-200 bg-brand-50 px-3 py-2 text-sm font-semibold text-brand-700 hover:bg-brand-100 disabled:opacity-50"
          onClick={runNLU}
          disabled={!patient || !symptoms.trim()}
        >
          Analyze intent/entities
        </button>
        <button
          className="rounded-lg bg-brand-500 px-4 py-2 text-sm font-semibold text-white shadow hover:bg-brand-700 disabled:opacity-50"
          onClick={runTriage}
          disabled={!patient || !symptoms.trim() || loading}
        >
          {loading ? "Running..." : "Run triage"}
        </button>
      </div>
      {error && <p className="mt-2 text-xs text-red-600">{error}</p>}
      {nluResult && (
        <div className="mt-4 rounded-lg border border-slate-100 bg-slate-50 p-3 text-sm text-slate-700">
          <div className="flex items-center justify-between">
            <span className="font-semibold">NLU</span>
            <span className="text-xs uppercase tracking-wide text-brand-700">{nluResult.intent}</span>
          </div>
          <pre className="mt-2 whitespace-pre-wrap text-xs text-slate-600">{JSON.stringify(nluResult.entities, null, 2)}</pre>
        </div>
      )}
      {triageResult && (
        <div className="mt-4 space-y-3 rounded-lg border border-green-100 bg-green-50 p-3 text-sm text-slate-800">
          <div className="flex items-center justify-between">
            <span className="font-semibold">Triage</span>
            <span className="rounded-full bg-green-100 px-2 py-1 text-xs font-medium text-green-700">{triageResult.triage}</span>
          </div>
          <div>
            <h4 className="text-xs font-semibold uppercase text-slate-600">Why</h4>
            <ul className="list-disc space-y-1 pl-5 text-xs text-slate-700">
              {triageResult.why.map((item, idx) => (
                <li key={idx}>{item}</li>
              ))}
            </ul>
          </div>
          <div className="grid gap-3 md:grid-cols-2">
            <div>
              <h4 className="text-xs font-semibold uppercase text-slate-600">Do now</h4>
              <ul className="list-disc space-y-1 pl-5 text-xs text-slate-700">
                {triageResult.what_to_do_now.map((item, idx) => (
                  <li key={idx}>{item}</li>
                ))}
              </ul>
            </div>
            <div>
              <h4 className="text-xs font-semibold uppercase text-slate-600">Watch out</h4>
              <ul className="list-disc space-y-1 pl-5 text-xs text-slate-700">
                {triageResult.watch_out.map((item, idx) => (
                  <li key={idx}>{item}</li>
                ))}
              </ul>
            </div>
          </div>
          {triageResult.guardrails?.length ? (
            <div>
              <h4 className="text-xs font-semibold uppercase text-slate-600">Guardrails</h4>
              <ul className="list-disc space-y-1 pl-5 text-xs text-slate-700">
                {triageResult.guardrails.map((hit, idx) => (
                  <li key={idx}>
                    <span className="font-medium">{hit.triage || hit.outcome}</span>: {hit.message}
                  </li>
                ))}
              </ul>
            </div>
          ) : null}
        </div>
      )}
    </div>
  );
}
