import { useState } from "react";
import { fetchPatientByExternal } from "../lib/api";
import { usePatient } from "../context/PatientContext";
import { useToast } from "../context/ToastContext";
import type { Patient } from "../types";
import { Badge } from "../components/ui/Badge";
import { Spinner } from "../components/ui/Spinner";

function toArray(val: string | string[] | undefined): string[] {
  if (!val) return [];
  return Array.isArray(val) ? val : val.split(",").map((s) => s.trim()).filter(Boolean);
}

function PatientProfile({ patient }: { patient: Patient }) {
  const conditions = toArray(patient.conditions);
  const medications = toArray(patient.medications);
  const allergies = toArray(patient.allergies);

  return (
    <div className="space-y-4" aria-label={`Profile: ${patient.name}`}>
      {/* Identity card */}
      <div className="flex items-center gap-4 rounded-2xl border border-brand-200 bg-brand-50 px-5 py-4">
        <div className="flex h-14 w-14 shrink-0 items-center justify-center rounded-full bg-brand-500 text-xl font-bold text-white">
          {patient.name.charAt(0).toUpperCase()}
        </div>
        <div className="min-w-0 flex-1">
          <h2 className="truncate text-lg font-bold text-slate-900">{patient.name}</h2>
          <div className="mt-1 flex flex-wrap gap-2">
            {patient.age && <Badge variant="info">{patient.age} yrs</Badge>}
            {patient.gender && <Badge>{patient.gender}</Badge>}
            {patient.language && <Badge>{patient.language}</Badge>}
            <Badge variant={patient.is_active ? "success" : "error"}>
              {patient.is_active ? "Active" : "Inactive"}
            </Badge>
          </div>
        </div>
      </div>

      {/* Details grid */}
      <div className="grid gap-4 sm:grid-cols-2">
        {/* Conditions */}
        <div className="rounded-2xl border border-slate-200 bg-white p-4 shadow-sm">
          <h3 className="mb-3 flex items-center gap-2 text-sm font-semibold text-slate-700">
            <span className="text-red-400" aria-hidden="true">⚕</span> Conditions
          </h3>
          {conditions.length ? (
            <ul className="space-y-1">
              {conditions.map((c, i) => (
                <li key={i} className="flex items-center gap-2 text-sm text-slate-700">
                  <span className="h-1.5 w-1.5 rounded-full bg-red-400" aria-hidden="true" />
                  {c}
                </li>
              ))}
            </ul>
          ) : (
            <p className="text-sm text-slate-400">None recorded</p>
          )}
        </div>

        {/* Medications */}
        <div className="rounded-2xl border border-slate-200 bg-white p-4 shadow-sm">
          <h3 className="mb-3 flex items-center gap-2 text-sm font-semibold text-slate-700">
            <span className="text-blue-400" aria-hidden="true">💊</span> Medications
          </h3>
          {medications.length ? (
            <ul className="space-y-1">
              {medications.map((m, i) => (
                <li key={i} className="flex items-center gap-2 text-sm text-slate-700">
                  <span className="h-1.5 w-1.5 rounded-full bg-blue-400" aria-hidden="true" />
                  {m}
                </li>
              ))}
            </ul>
          ) : (
            <p className="text-sm text-slate-400">None recorded</p>
          )}
        </div>

        {/* Allergies */}
        <div className="rounded-2xl border border-slate-200 bg-white p-4 shadow-sm">
          <h3 className="mb-3 flex items-center gap-2 text-sm font-semibold text-slate-700">
            <span className="text-amber-400" aria-hidden="true">⚠</span> Allergies
          </h3>
          {allergies.length ? (
            <ul className="space-y-1">
              {allergies.map((a, i) => (
                <li key={i} className="flex items-center gap-2 text-sm text-amber-800">
                  <span className="h-1.5 w-1.5 rounded-full bg-amber-400" aria-hidden="true" />
                  {a}
                </li>
              ))}
            </ul>
          ) : (
            <p className="text-sm text-slate-400">None recorded</p>
          )}
        </div>

        {/* Contact & notifications */}
        <div className="rounded-2xl border border-slate-200 bg-white p-4 shadow-sm">
          <h3 className="mb-3 text-sm font-semibold text-slate-700">Notifications</h3>
          <dl className="space-y-1.5 text-sm">
            <div className="flex gap-2">
              <dt className="w-28 shrink-0 text-slate-500">Channel</dt>
              <dd className="font-medium text-slate-800">{patient.preferred_channel ?? "—"}</dd>
            </div>
            <div className="flex gap-2">
              <dt className="w-28 shrink-0 text-slate-500">Handle</dt>
              <dd className="font-medium text-slate-800">{patient.channel_handle ?? "—"}</dd>
            </div>
            <div className="flex gap-2">
              <dt className="w-28 shrink-0 text-slate-500">Morning</dt>
              <dd><Badge variant={patient.morning_reminder ? "success" : "default"}>{patient.morning_reminder ? "On" : "Off"}</Badge></dd>
            </div>
            <div className="flex gap-2">
              <dt className="w-28 shrink-0 text-slate-500">Evening</dt>
              <dd><Badge variant={patient.evening_reminder ? "success" : "default"}>{patient.evening_reminder ? "On" : "Off"}</Badge></dd>
            </div>
          </dl>
        </div>
      </div>
    </div>
  );
}

export function PatientPage() {
  const { patient, setPatient, clearPatient } = usePatient();
  const { toast } = useToast();
  const [query, setQuery] = useState("");
  const [loading, setLoading] = useState(false);

  const lookup = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!query.trim()) return;
    setLoading(true);
    try {
      const p = await fetchPatientByExternal(query.trim());
      setPatient(p);
      toast({ type: "success", message: `Loaded: ${p.name}` });
    } catch (err) {
      toast({ type: "error", message: (err as Error).message });
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-xl font-bold text-slate-900">Patient</h1>
        <p className="text-sm text-slate-500">Look up a patient by their external ID to load their profile.</p>
      </div>

      {/* Search */}
      <form onSubmit={lookup} className="flex gap-2" aria-label="Patient lookup">
        <label htmlFor="patient-id" className="sr-only">Patient external ID</label>
        <input
          id="patient-id"
          type="text"
          className="flex-1 rounded-xl border border-slate-300 px-4 py-2.5 text-sm shadow-sm transition focus:border-brand-500 focus:outline-none focus:ring-2 focus:ring-brand-200"
          placeholder="External ID (e.g. demo-patient)"
          value={query}
          onChange={(e) => setQuery(e.target.value)}
        />
        <button
          type="submit"
          disabled={!query.trim() || loading}
          className="flex items-center gap-2 rounded-xl bg-brand-500 px-5 py-2.5 text-sm font-semibold text-white shadow hover:bg-brand-700 disabled:opacity-50"
        >
          {loading ? <Spinner size="sm" /> : null}
          {loading ? "Looking up…" : "Look up"}
        </button>
        {patient && (
          <button
            type="button"
            onClick={clearPatient}
            className="rounded-xl border border-slate-300 px-4 py-2.5 text-sm font-medium text-slate-600 hover:bg-slate-100"
          >
            Clear
          </button>
        )}
      </form>

      {/* Profile */}
      {patient ? (
        <PatientProfile patient={patient} />
      ) : (
        <div className="flex h-48 items-center justify-center rounded-2xl border-2 border-dashed border-slate-200 text-center">
          <div>
            <p className="text-3xl text-slate-300" aria-hidden="true">👤</p>
            <p className="mt-2 text-sm font-medium text-slate-500">No patient loaded</p>
            <p className="text-xs text-slate-400">Enter an external ID above and click Look up</p>
          </div>
        </div>
      )}
    </div>
  );
}
