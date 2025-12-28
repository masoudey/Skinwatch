import type { Patient } from "../types";

interface Props {
  patient?: Patient | null;
}

export function PatientSummary({ patient }: Props) {
  if (!patient) {
    return (
      <div className="rounded-2xl border border-dashed border-slate-300 bg-white/60 p-4 text-sm text-slate-500">
        Patient profile will appear here once loaded.
      </div>
    );
  }

  const formatList = (value?: string | string[]) => {
    if (!value) return "—";
    if (Array.isArray(value)) return value.join(", ");
    return value;
  };

  return (
    <div className="rounded-2xl border border-slate-200 bg-white p-4 shadow-sm">
      <h3 className="text-base font-semibold text-slate-800">Patient overview</h3>
      <dl className="mt-3 space-y-2 text-sm text-slate-600">
        <div className="flex justify-between gap-3">
          <dt className="font-medium">Name</dt>
          <dd>{patient.name}</dd>
        </div>
        <div className="flex justify-between gap-3">
          <dt className="font-medium">Age</dt>
          <dd>{patient.age ?? "—"}</dd>
        </div>
        <div className="flex justify-between gap-3">
          <dt className="font-medium">Language</dt>
          <dd className="uppercase">{patient.language ?? "EN"}</dd>
        </div>
        <div>
          <dt className="font-medium text-slate-700">Conditions</dt>
          <dd>{formatList(patient.conditions)}</dd>
        </div>
        <div>
          <dt className="font-medium text-slate-700">Medications</dt>
          <dd>{formatList(patient.medications)}</dd>
        </div>
        <div>
          <dt className="font-medium text-slate-700">Preferred channel</dt>
          <dd>{patient.preferred_channel ?? "web"}</dd>
        </div>
      </dl>
    </div>
  );
}
