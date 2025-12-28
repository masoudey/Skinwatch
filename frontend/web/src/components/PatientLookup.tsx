import { useState } from "react";
import type { FormEvent } from "react";
import type { Patient } from "../types";
import { fetchPatientByExternal } from "../lib/api";

interface PatientLookupProps {
  onSelect(patient: Patient): void;
}

export function PatientLookup({ onSelect }: PatientLookupProps) {
  const [externalId, setExternalId] = useState("demo-patient");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const handleSubmit = async (evt: FormEvent) => {
    evt.preventDefault();
    if (!externalId.trim()) return;
    try {
      setLoading(true);
      setError(null);
      const patient = await fetchPatientByExternal(externalId.trim());
      onSelect(patient);
    } catch (err) {
      setError((err as Error).message);
    } finally {
      setLoading(false);
    }
  };

  return (
    <form onSubmit={handleSubmit} className="space-y-2">
      <label className="text-sm font-medium text-slate-500" htmlFor="externalId">
        Load patient by external ID
      </label>
      <div className="flex gap-2">
        <input
          id="externalId"
          className="flex-1 rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm shadow-sm focus:border-brand-500 focus:outline-none focus:ring-1 focus:ring-brand-200"
          placeholder="e.g. telegram-123"
          value={externalId}
          onChange={(e) => setExternalId(e.target.value)}
        />
        <button
          type="submit"
          disabled={loading}
          className="rounded-lg bg-brand-500 px-4 py-2 text-sm font-semibold text-white shadow hover:bg-brand-700 disabled:opacity-50"
        >
          {loading ? "Loading..." : "Load"}
        </button>
      </div>
      {error ? <p className="text-sm text-red-600">{error}</p> : null}
    </form>
  );
}
