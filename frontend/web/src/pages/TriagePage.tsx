import { useRef, useState } from "react";
import { parseNLU, submitTriage, uploadMedia } from "../lib/api";
import { usePatient } from "../context/PatientContext";
import { useToast } from "../context/ToastContext";
import type { NLUResult, TriageResponsePayload } from "../types";
import { TRIAGE_META } from "../types";
import { TriageBadge } from "../components/ui/Badge";
import { Spinner } from "../components/ui/Spinner";
import { EmptyState } from "../components/ui/EmptyState";

// ── Media attachment ───────────────────────────────────────────────────────────
interface AttachedFile {
  file: File;
  preview: string;
  mediaId?: string;
  uploading?: boolean;
  error?: string;
}

function MediaUploader({
  attachments,
  onChange,
}: {
  attachments: AttachedFile[];
  onChange: (files: AttachedFile[]) => void;
}) {
  const inputRef = useRef<HTMLInputElement>(null);
  const { toast } = useToast();

  const handleFiles = async (files: FileList | null) => {
    if (!files) return;
    const newFiles: AttachedFile[] = Array.from(files).map((f) => ({
      file: f,
      preview: f.type.startsWith("image/") ? URL.createObjectURL(f) : "",
      uploading: true,
    }));
    onChange([...attachments, ...newFiles]);

    for (let i = 0; i < newFiles.length; i++) {
      const af = newFiles[i];
      try {
        const id = await uploadMedia(af.file);
        af.mediaId = id;
        af.uploading = false;
      } catch (err) {
        af.error = (err as Error).message;
        af.uploading = false;
        toast({ type: "error", message: `Upload failed: ${af.file.name}` });
      }
      onChange([...attachments, ...newFiles]);
    }
  };

  const remove = (idx: number) => {
    const updated = attachments.filter((_, i) => i !== idx);
    onChange(updated);
  };

  return (
    <div>
      <div className="flex flex-wrap gap-2">
        {attachments.map((af, idx) => (
          <div key={idx} className="relative h-20 w-20 rounded-xl border border-slate-200 bg-slate-50 overflow-hidden">
            {af.preview ? (
              <img src={af.preview} alt={af.file.name} className="h-full w-full object-cover" />
            ) : (
              <div className="flex h-full w-full items-center justify-center text-xs text-slate-500 text-center px-1 leading-tight">
                {af.file.name}
              </div>
            )}
            {af.uploading && (
              <div className="absolute inset-0 flex items-center justify-center bg-white/70">
                <Spinner size="sm" />
              </div>
            )}
            {af.error && (
              <div className="absolute inset-0 flex items-center justify-center bg-red-50/90">
                <span className="text-xs text-red-600 text-center px-1">Failed</span>
              </div>
            )}
            <button
              onClick={() => remove(idx)}
              aria-label={`Remove ${af.file.name}`}
              className="absolute right-1 top-1 flex h-5 w-5 items-center justify-center rounded-full bg-slate-800/60 text-white text-xs hover:bg-red-600"
            >
              ✕
            </button>
          </div>
        ))}

        <button
          type="button"
          onClick={() => inputRef.current?.click()}
          className="flex h-20 w-20 items-center justify-center rounded-xl border-2 border-dashed border-slate-300 text-slate-400 hover:border-brand-300 hover:text-brand-500"
          aria-label="Add image"
        >
          <span className="text-2xl">+</span>
        </button>
      </div>
      <input
        ref={inputRef}
        type="file"
        accept="image/*,audio/*"
        multiple
        className="hidden"
        aria-hidden="true"
        onChange={(e) => handleFiles(e.target.files)}
      />
    </div>
  );
}

// ── Triage result display ─────────────────────────────────────────────────────
function TriageResult({ result }: { result: TriageResponsePayload }) {
  const meta = TRIAGE_META[result.triage] ?? TRIAGE_META["HOME_CARE"];

  return (
    <div className={`rounded-2xl border p-5 ${meta.border} ${meta.bg}`} role="region" aria-label="Triage result">
      {/* Header */}
      <div className="mb-4 flex items-center gap-3">
        <TriageBadge level={result.triage} />
        {result.generated_at && (
          <span className="ml-auto text-xs text-slate-400">
            {new Date(result.generated_at).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" })}
          </span>
        )}
      </div>

      <div className="grid gap-4 sm:grid-cols-2">
        {/* Why */}
        <div>
          <h4 className="mb-2 text-xs font-semibold uppercase tracking-wide text-slate-600">Why</h4>
          <ul className="space-y-1">
            {result.why.map((item, i) => (
              <li key={i} className="flex gap-2 text-sm text-slate-700">
                <span className="mt-1 h-1.5 w-1.5 shrink-0 rounded-full bg-slate-400" aria-hidden="true" />
                {item}
              </li>
            ))}
          </ul>
        </div>

        {/* What to do now */}
        <div>
          <h4 className="mb-2 text-xs font-semibold uppercase tracking-wide text-slate-600">What to do now</h4>
          <ol className="space-y-1">
            {result.what_to_do_now.map((item, i) => (
              <li key={i} className="flex gap-2 text-sm text-slate-700">
                <span className="shrink-0 font-semibold text-brand-600">{i + 1}.</span>
                {item}
              </li>
            ))}
          </ol>
        </div>

        {/* Watch out */}
        {result.watch_out.length > 0 && (
          <div>
            <h4 className="mb-2 text-xs font-semibold uppercase tracking-wide text-slate-600">Watch out for</h4>
            <ul className="space-y-1">
              {result.watch_out.map((item, i) => (
                <li key={i} className="flex gap-2 text-sm text-amber-800">
                  <span className="mt-0.5 text-amber-500" aria-hidden="true">⚠</span>
                  {item}
                </li>
              ))}
            </ul>
          </div>
        )}

        {/* Citations */}
        {result.citations.length > 0 && (
          <div>
            <h4 className="mb-2 text-xs font-semibold uppercase tracking-wide text-slate-600">Sources</h4>
            <ul className="space-y-1">
              {result.citations.map((c, i) => (
                <li key={i} className="text-xs text-slate-500">{c}</li>
              ))}
            </ul>
          </div>
        )}
      </div>

      {/* Guardrails */}
      {result.guardrails?.length > 0 && (
        <div className="mt-4 rounded-xl border border-red-200 bg-red-50 px-4 py-3">
          <h4 className="mb-2 text-xs font-semibold uppercase tracking-wide text-red-700">Safety guardrails triggered</h4>
          <ul className="space-y-1">
            {result.guardrails.map((g, i) => (
              <li key={i} className="text-sm text-red-800">
                <span className="font-semibold">{g.rule_id}</span> ({g.outcome}): {g.message}
              </li>
            ))}
          </ul>
        </div>
      )}
    </div>
  );
}

// ── Page ──────────────────────────────────────────────────────────────────────
export function TriagePage() {
  const { patient } = usePatient();
  const { toast } = useToast();

  const [symptoms, setSymptoms] = useState("");
  const [attachments, setAttachments] = useState<AttachedFile[]>([]);
  const [nluResult, setNluResult] = useState<NLUResult | null>(null);
  const [triageResult, setTriageResult] = useState<TriageResponsePayload | null>(null);
  const [nluLoading, setNluLoading] = useState(false);
  const [triageLoading, setTriageLoading] = useState(false);

  const handleNLU = async () => {
    if (!symptoms.trim()) return;
    setNluLoading(true);
    try {
      const result = await parseNLU(symptoms, patient?.id);
      setNluResult(result);
    } catch (err) {
      toast({ type: "error", message: (err as Error).message });
    } finally {
      setNluLoading(false);
    }
  };

  const handleTriage = async () => {
    if (!patient || !symptoms.trim()) return;
    const pending = attachments.filter((a) => a.uploading);
    if (pending.length > 0) {
      toast({ type: "warning", message: "Wait for all images to finish uploading." });
      return;
    }
    setTriageLoading(true);
    try {
      const mediaIds = attachments.filter((a) => a.mediaId).map((a) => a.mediaId as string);
      const result = await submitTriage({
        patient_id: patient.id,
        symptoms_text: symptoms,
        media_ids: mediaIds.length ? mediaIds : undefined,
      });
      setTriageResult(result);
      toast({ type: "success", message: `Triage complete: ${result.triage}` });
    } catch (err) {
      toast({ type: "error", message: (err as Error).message });
    } finally {
      setTriageLoading(false);
    }
  };

  if (!patient) {
    return (
      <div className="flex h-full items-center justify-center">
        <EmptyState
          icon="👤"
          title="No patient loaded"
          description="Load a patient profile from the Patient page before running triage."
        />
      </div>
    );
  }

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-xl font-bold text-slate-900">Triage</h1>
        <p className="text-sm text-slate-500">
          Analyzing symptoms for <span className="font-medium text-slate-700">{patient.name}</span>
        </p>
      </div>

      <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm">
        {/* Symptoms */}
        <div className="mb-4">
          <label htmlFor="symptoms" className="mb-1.5 block text-sm font-medium text-slate-700">
            Describe symptoms or concerns
          </label>
          <textarea
            id="symptoms"
            rows={4}
            className="w-full rounded-xl border border-slate-300 px-4 py-3 text-sm shadow-sm transition focus:border-brand-500 focus:outline-none focus:ring-2 focus:ring-brand-200 resize-none"
            placeholder="e.g. Red, itchy patch on forearm for 3 days. Slightly raised. No fever."
            value={symptoms}
            onChange={(e) => setSymptoms(e.target.value)}
          />
        </div>

        {/* Media upload */}
        <div className="mb-4">
          <p className="mb-2 text-sm font-medium text-slate-700">Skin photos (optional)</p>
          <MediaUploader attachments={attachments} onChange={setAttachments} />
        </div>

        {/* Actions */}
        <div className="flex flex-wrap gap-2">
          <button
            onClick={handleNLU}
            disabled={!symptoms.trim() || nluLoading}
            className="flex items-center gap-2 rounded-xl border border-brand-200 bg-brand-50 px-4 py-2 text-sm font-semibold text-brand-700 hover:bg-brand-100 disabled:opacity-50"
          >
            {nluLoading ? <Spinner size="sm" /> : null}
            Parse intent
          </button>
          <button
            onClick={handleTriage}
            disabled={!symptoms.trim() || triageLoading}
            className="flex items-center gap-2 rounded-xl bg-brand-500 px-5 py-2 text-sm font-semibold text-white shadow hover:bg-brand-700 disabled:opacity-50"
          >
            {triageLoading ? <Spinner size="sm" /> : null}
            {triageLoading ? "Running triage…" : "Run triage"}
          </button>
        </div>
      </div>

      {/* NLU result */}
      {nluResult && (
        <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm">
          <div className="mb-3 flex items-center justify-between">
            <h3 className="text-sm font-semibold text-slate-700">Intent analysis</h3>
            <span className="rounded-full bg-brand-100 px-2.5 py-0.5 text-xs font-semibold text-brand-700">
              {nluResult.intent}
            </span>
          </div>
          {Object.keys(nluResult.entities).length > 0 && (
            <div className="flex flex-wrap gap-2">
              {Object.entries(nluResult.entities).map(([k, v]) => (
                <span key={k} className="rounded-lg bg-slate-100 px-2.5 py-1 text-xs">
                  <span className="font-medium text-slate-600">{k}:</span>{" "}
                  <span className="text-slate-700">{String(v)}</span>
                </span>
              ))}
            </div>
          )}
        </div>
      )}

      {/* Triage result */}
      {triageResult && <TriageResult result={triageResult} />}
    </div>
  );
}
