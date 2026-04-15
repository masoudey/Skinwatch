import { useCallback, useEffect, useState } from "react";
import { createRecord, getRecords } from "../lib/api";
import { usePatient } from "../context/PatientContext";
import { useToast } from "../context/ToastContext";
import type { MedicalRecord, ResourceType } from "../types";
import { Badge } from "../components/ui/Badge";
import { Spinner } from "../components/ui/Spinner";
import { Skeleton } from "../components/ui/Skeleton";
import { EmptyState } from "../components/ui/EmptyState";

const RESOURCE_TYPES: { id: ResourceType; label: string; icon: string }[] = [
  { id: "Condition",            label: "Conditions",   icon: "❤" },
  { id: "MedicationStatement",  label: "Medications",  icon: "💊" },
  { id: "Observation",          label: "Observations", icon: "📊" },
  { id: "AllergyIntolerance",   label: "Allergies",    icon: "⚠" },
];

const DEFAULT_TEMPLATES: Record<ResourceType, object> = {
  Condition: {
    code: { coding: [{ system: "http://snomed.info/sct", code: "", display: "" }] },
    clinicalStatus: { coding: [{ code: "active" }] },
    onsetDateTime: new Date().toISOString().split("T")[0],
  },
  MedicationStatement: {
    medicationCodeableConcept: { coding: [{ system: "http://www.nlm.nih.gov/research/umls/rxnorm", code: "", display: "" }] },
    status: "active",
    dosage: [{ text: "" }],
  },
  Observation: {
    code: { coding: [{ system: "http://loinc.org", code: "", display: "" }] },
    status: "final",
    effectiveDateTime: new Date().toISOString(),
    valueString: "",
  },
  AllergyIntolerance: {
    code: { coding: [{ system: "http://snomed.info/sct", code: "", display: "" }] },
    clinicalStatus: { coding: [{ code: "active" }] },
    type: "allergy",
    category: ["medication"],
  },
};

function RecordRow({ record }: { record: MedicalRecord }) {
  const [expanded, setExpanded] = useState(false);
  const res = record.resource;
  const name =
    (res["code"] as { text?: string; coding?: { display?: string }[] } | undefined)?.text ??
    (res["code"] as { coding?: { display?: string }[] } | undefined)?.coding?.[0]?.display ??
    (res["medicationCodeableConcept"] as { coding?: { display?: string }[] } | undefined)?.coding?.[0]?.display ??
    "—";
  const status = String(res["status"] ?? (res["clinicalStatus"] as { coding?: { code?: string }[] } | undefined)?.coding?.[0]?.code ?? "—");

  return (
    <div className="rounded-xl border border-slate-100 bg-slate-50 p-3">
      <div className="flex items-center gap-2">
        <div className="min-w-0 flex-1">
          <p className="truncate text-sm font-medium text-slate-800">{name}</p>
          {record.indexed_at && (
            <p className="text-xs text-slate-400">{new Date(record.indexed_at).toLocaleDateString()}</p>
          )}
        </div>
        <Badge variant={status === "active" ? "success" : "default"}>{status}</Badge>
        <button
          onClick={() => setExpanded((v) => !v)}
          aria-expanded={expanded}
          className="ml-1 text-xs text-slate-400 hover:text-brand-600"
        >
          {expanded ? "Hide" : "JSON"}
        </button>
      </div>
      {expanded && (
        <pre className="mt-2 overflow-auto rounded-lg bg-white p-2 text-xs text-slate-600 border border-slate-100">
          {JSON.stringify(res, null, 2)}
        </pre>
      )}
    </div>
  );
}

interface AddFormProps {
  resourceType: ResourceType;
  patientId: string;
  onSaved: () => void;
}

function AddRecordForm({ resourceType, patientId, onSaved }: AddFormProps) {
  const { toast } = useToast();
  const [json, setJson] = useState(JSON.stringify(DEFAULT_TEMPLATES[resourceType], null, 2));
  const [saving, setSaving] = useState(false);
  const [jsonError, setJsonError] = useState<string | null>(null);

  const validate = (v: string) => {
    try {
      JSON.parse(v);
      setJsonError(null);
    } catch {
      setJsonError("Invalid JSON");
    }
  };

  const save = async (e: React.FormEvent) => {
    e.preventDefault();
    try {
      const resource = JSON.parse(json);
      setSaving(true);
      await createRecord({ resource_type: resourceType, patient_id: patientId, resource });
      toast({ type: "success", message: "Record saved" });
      onSaved();
    } catch (err) {
      toast({ type: "error", message: (err as Error).message });
    } finally {
      setSaving(false);
    }
  };

  return (
    <form onSubmit={save} className="mt-4 space-y-3 rounded-2xl border border-brand-200 bg-brand-50 p-4">
      <h4 className="text-sm font-semibold text-brand-800">Add new {resourceType}</h4>
      <div>
        <label htmlFor="record-json" className="mb-1 block text-xs font-medium text-slate-600">
          Resource JSON
        </label>
        <textarea
          id="record-json"
          rows={10}
          spellCheck={false}
          className={`w-full resize-y rounded-xl border bg-white px-3 py-2 font-mono text-xs focus:outline-none focus:ring-2 focus:ring-brand-200 ${
            jsonError ? "border-red-300" : "border-slate-300"
          }`}
          value={json}
          onChange={(e) => { setJson(e.target.value); validate(e.target.value); }}
        />
        {jsonError && <p className="mt-1 text-xs text-red-600">{jsonError}</p>}
      </div>
      <div className="flex gap-2">
        <button
          type="submit"
          disabled={saving || !!jsonError}
          className="flex items-center gap-2 rounded-xl bg-brand-500 px-4 py-2 text-sm font-semibold text-white shadow hover:bg-brand-700 disabled:opacity-50"
        >
          {saving ? <Spinner size="sm" /> : null}
          {saving ? "Saving…" : "Save record"}
        </button>
      </div>
    </form>
  );
}

export function RecordsPage() {
  const { patient } = usePatient();
  const { toast } = useToast();
  const [activeType, setActiveType] = useState<ResourceType>("Condition");
  const [records, setRecords] = useState<MedicalRecord[]>([]);
  const [loading, setLoading] = useState(false);
  const [showAdd, setShowAdd] = useState(false);

  const loadRecords = useCallback(async () => {
    if (!patient) return;
    setLoading(true);
    try {
      const data = await getRecords(activeType, patient.id);
      setRecords(data);
    } catch (err) {
      toast({ type: "error", message: (err as Error).message });
      setRecords([]);
    } finally {
      setLoading(false);
    }
  }, [activeType, patient, toast]);

  useEffect(() => {
    setShowAdd(false);
    loadRecords();
  }, [loadRecords]);

  if (!patient) {
    return (
      <div className="flex h-full items-center justify-center">
        <EmptyState
          icon="📋"
          title="No patient loaded"
          description="Load a patient profile from the Patient page to view their records."
        />
      </div>
    );
  }

  const tab = RESOURCE_TYPES.find((t) => t.id === activeType)!;

  return (
    <div className="space-y-5">
      <div className="flex items-center justify-between">
        <div>
          <h1 className="text-xl font-bold text-slate-900">Medical Records</h1>
          <p className="text-sm text-slate-500">{patient.name}</p>
        </div>
        <button
          onClick={() => setShowAdd((v) => !v)}
          className="flex items-center gap-1.5 rounded-xl bg-brand-500 px-4 py-2 text-sm font-semibold text-white shadow hover:bg-brand-700"
        >
          {showAdd ? "Cancel" : "+ Add record"}
        </button>
      </div>

      {/* Tabs */}
      <div className="flex gap-1 rounded-xl border border-slate-200 bg-slate-100 p-1" role="tablist" aria-label="Record types">
        {RESOURCE_TYPES.map((rt) => (
          <button
            key={rt.id}
            role="tab"
            aria-selected={activeType === rt.id}
            onClick={() => setActiveType(rt.id)}
            className={`flex flex-1 items-center justify-center gap-1.5 rounded-lg py-1.5 text-xs font-medium transition ${
              activeType === rt.id
                ? "bg-white text-slate-900 shadow-sm"
                : "text-slate-500 hover:text-slate-700"
            }`}
          >
            <span aria-hidden="true">{rt.icon}</span>
            <span className="hidden sm:inline">{rt.label}</span>
          </button>
        ))}
      </div>

      {/* Add form */}
      {showAdd && (
        <AddRecordForm
          resourceType={activeType}
          patientId={patient.id}
          onSaved={() => { setShowAdd(false); loadRecords(); }}
        />
      )}

      {/* Records list */}
      <div role="tabpanel" aria-label={tab.label}>
        {loading ? (
          <div className="space-y-2">
            {[1, 2, 3].map((i) => <Skeleton key={i} className="h-14 w-full rounded-xl" />)}
          </div>
        ) : records.length === 0 ? (
          <EmptyState
            icon={tab.icon}
            title={`No ${tab.label.toLowerCase()} recorded`}
            description={`Add a ${activeType} record using the button above.`}
          />
        ) : (
          <div className="space-y-2">
            {records.map((r, i) => <RecordRow key={r.id ?? i} record={r} />)}
          </div>
        )}
      </div>
    </div>
  );
}
