import type { Page } from "../components/layout/Sidebar";
import { usePatient } from "../context/PatientContext";

interface Props {
  onNavigate: (page: Page) => void;
}

interface QuickActionProps {
  icon: React.ReactNode;
  title: string;
  description: string;
  onClick: () => void;
  color: string;
}

function QuickAction({ icon, title, description, onClick, color }: QuickActionProps) {
  return (
    <button
      onClick={onClick}
      className={`group flex flex-col gap-3 rounded-2xl border bg-white p-5 text-left shadow-sm transition hover:shadow-md focus:outline-none focus:ring-2 focus:ring-brand-200 ${color}`}
    >
      <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-slate-100 text-slate-600 transition group-hover:scale-105">
        {icon}
      </div>
      <div>
        <p className="text-sm font-semibold text-slate-800">{title}</p>
        <p className="mt-0.5 text-xs text-slate-500">{description}</p>
      </div>
    </button>
  );
}

export function DashboardPage({ onNavigate }: Props) {
  const { patient } = usePatient();

  return (
    <div className="space-y-6">
      {/* Header */}
      <div>
        <h1 className="text-xl font-bold text-slate-900">Dashboard</h1>
        <p className="text-sm text-slate-500">Safety-first dermatology triage assistant for older adults.</p>
      </div>

      {/* Patient status banner */}
      {patient ? (
        <div className="flex items-center gap-4 rounded-2xl border border-brand-200 bg-brand-50 px-5 py-4">
          <div className="flex h-10 w-10 shrink-0 items-center justify-center rounded-full bg-brand-500 text-white text-sm font-bold">
            {patient.name.charAt(0).toUpperCase()}
          </div>
          <div className="min-w-0 flex-1">
            <p className="truncate font-semibold text-brand-800">{patient.name}</p>
            <p className="text-xs text-brand-600">
              {[patient.age ? `${patient.age} yrs` : null, patient.gender, patient.language]
                .filter(Boolean)
                .join(" · ")}
            </p>
          </div>
          <button
            onClick={() => onNavigate("triage")}
            className="shrink-0 rounded-lg bg-brand-500 px-3 py-1.5 text-xs font-semibold text-white hover:bg-brand-700"
          >
            Start triage →
          </button>
        </div>
      ) : (
        <div className="flex items-center gap-4 rounded-2xl border border-slate-200 bg-slate-50 px-5 py-4">
          <div className="flex h-10 w-10 shrink-0 items-center justify-center rounded-full bg-slate-200 text-slate-500 text-xl">
            +
          </div>
          <div>
            <p className="font-semibold text-slate-700">No patient loaded</p>
            <p className="text-xs text-slate-500">Load a patient profile to enable triage and chat.</p>
          </div>
          <button
            onClick={() => onNavigate("patient")}
            className="ml-auto shrink-0 rounded-lg border border-slate-300 bg-white px-3 py-1.5 text-xs font-semibold text-slate-700 hover:bg-slate-100"
          >
            Load patient →
          </button>
        </div>
      )}

      {/* Quick actions */}
      <section aria-labelledby="quick-actions-heading">
        <h2 id="quick-actions-heading" className="mb-3 text-xs font-semibold uppercase tracking-wide text-slate-500">
          Quick actions
        </h2>
        <div className="grid grid-cols-2 gap-3 sm:grid-cols-3 lg:grid-cols-4">
          <QuickAction
            icon={
              <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth={1.75} className="h-5 w-5">
                <polyline points="22 12 18 12 15 21 9 3 6 12 2 12" />
              </svg>
            }
            title="Run Triage"
            description="Analyze symptoms with guardrails"
            onClick={() => onNavigate("triage")}
            color="hover:border-brand-200"
          />
          <QuickAction
            icon={
              <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth={1.75} className="h-5 w-5">
                <path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z" />
              </svg>
            }
            title="Chat"
            description="Message via n8n workflow"
            onClick={() => onNavigate("chat")}
            color="hover:border-blue-200"
          />
          <QuickAction
            icon={
              <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth={1.75} className="h-5 w-5">
                <circle cx="11" cy="11" r="8" /><line x1="21" y1="21" x2="16.65" y2="16.65" />
              </svg>
            }
            title="Search Guidelines"
            description="RAG over NICE, NHS, CDC"
            onClick={() => onNavigate("knowledge")}
            color="hover:border-purple-200"
          />
          <QuickAction
            icon={
              <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth={1.75} className="h-5 w-5">
                <path d="M18 8A6 6 0 0 0 6 8c0 7-3 9-3 9h18s-3-2-3-9" />
                <path d="M13.73 21a2 2 0 0 1-3.46 0" />
              </svg>
            }
            title="Notify"
            description="Send alerts and reminders"
            onClick={() => onNavigate("notify")}
            color="hover:border-amber-200"
          />
        </div>
      </section>

      {/* Safety notice */}
      <div className="rounded-2xl border border-amber-200 bg-amber-50 px-5 py-4">
        <div className="flex items-start gap-3">
          <span className="text-lg" aria-hidden="true">⚠</span>
          <div>
            <p className="text-sm font-semibold text-amber-800">Triage guidance only</p>
            <p className="mt-0.5 text-xs text-amber-700">
              SkinWatch provides triage-level guidance for caregivers. It is not a substitute for professional medical diagnosis or treatment. Always escalate emergencies immediately.
            </p>
          </div>
        </div>
      </div>

      {/* Quality gate badges */}
      <section aria-labelledby="standards-heading">
        <h2 id="standards-heading" className="mb-3 text-xs font-semibold uppercase tracking-wide text-slate-500">
          System standards
        </h2>
        <div className="grid grid-cols-2 gap-2 sm:grid-cols-3">
          {[
            { label: "Red-flag recall", value: "≥ 98%", ok: true },
            { label: "Reading level", value: "≤ Grade 7", ok: true },
            { label: "Schema validity", value: "≥ 90%", ok: true },
            { label: "RAG sources", value: "NICE · NHS · CDC", ok: true },
            { label: "Data policy", value: "Public datasets only", ok: true },
            { label: "Agent runtime", value: "LangGraph", ok: true },
          ].map((s) => (
            <div key={s.label} className="flex items-center gap-2 rounded-xl border border-slate-100 bg-white px-3 py-2.5">
              <span className={`h-2 w-2 rounded-full ${s.ok ? "bg-green-400" : "bg-red-400"}`} aria-hidden="true" />
              <div>
                <p className="text-xs text-slate-500">{s.label}</p>
                <p className="text-xs font-semibold text-slate-800">{s.value}</p>
              </div>
            </div>
          ))}
        </div>
      </section>
    </div>
  );
}
