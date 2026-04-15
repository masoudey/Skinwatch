import type { ReactNode } from "react";
import { usePatient } from "../../context/PatientContext";
import { useAuth } from "../../context/AuthContext";

export type Page = "dashboard" | "triage" | "chat" | "patient" | "records" | "knowledge" | "notify";

interface NavItem {
  id: Page;
  label: string;
  icon: ReactNode;
}

function IconDashboard() {
  return (
    <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth={1.75} className="h-5 w-5" aria-hidden="true">
      <rect x="3" y="3" width="7" height="7" rx="1.5" />
      <rect x="14" y="3" width="7" height="7" rx="1.5" />
      <rect x="3" y="14" width="7" height="7" rx="1.5" />
      <rect x="14" y="14" width="7" height="7" rx="1.5" />
    </svg>
  );
}
function IconTriage() {
  return (
    <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth={1.75} className="h-5 w-5" aria-hidden="true">
      <polyline points="22 12 18 12 15 21 9 3 6 12 2 12" />
    </svg>
  );
}
function IconChat() {
  return (
    <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth={1.75} className="h-5 w-5" aria-hidden="true">
      <path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z" />
    </svg>
  );
}
function IconPatient() {
  return (
    <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth={1.75} className="h-5 w-5" aria-hidden="true">
      <path d="M20 21v-2a4 4 0 0 0-4-4H8a4 4 0 0 0-4 4v2" />
      <circle cx="12" cy="7" r="4" />
    </svg>
  );
}
function IconRecords() {
  return (
    <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth={1.75} className="h-5 w-5" aria-hidden="true">
      <path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z" />
      <polyline points="14 2 14 8 20 8" />
      <line x1="8" y1="13" x2="16" y2="13" />
      <line x1="8" y1="17" x2="12" y2="17" />
    </svg>
  );
}
function IconKnowledge() {
  return (
    <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth={1.75} className="h-5 w-5" aria-hidden="true">
      <circle cx="11" cy="11" r="8" />
      <line x1="21" y1="21" x2="16.65" y2="16.65" />
    </svg>
  );
}
function IconNotify() {
  return (
    <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth={1.75} className="h-5 w-5" aria-hidden="true">
      <path d="M18 8A6 6 0 0 0 6 8c0 7-3 9-3 9h18s-3-2-3-9" />
      <path d="M13.73 21a2 2 0 0 1-3.46 0" />
    </svg>
  );
}
function IconLogout() {
  return (
    <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth={1.75} className="h-5 w-5" aria-hidden="true">
      <path d="M9 21H5a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h4" />
      <polyline points="16 17 21 12 16 7" />
      <line x1="21" y1="12" x2="9" y2="12" />
    </svg>
  );
}

const NAV_ITEMS: NavItem[] = [
  { id: "dashboard",  label: "Dashboard",  icon: <IconDashboard /> },
  { id: "triage",     label: "Triage",     icon: <IconTriage /> },
  { id: "chat",       label: "Chat",       icon: <IconChat /> },
  { id: "patient",    label: "Patient",    icon: <IconPatient /> },
  { id: "records",    label: "Records",    icon: <IconRecords /> },
  { id: "knowledge",  label: "Knowledge",  icon: <IconKnowledge /> },
  { id: "notify",     label: "Notify",     icon: <IconNotify /> },
];

interface SidebarProps {
  current: Page;
  onNavigate: (page: Page) => void;
  collapsed: boolean;
  onToggle: () => void;
}

export function Sidebar({ current, onNavigate, collapsed, onToggle }: SidebarProps) {
  const { patient } = usePatient();
  const { logout } = useAuth();

  return (
    <nav
      className={`flex h-full flex-col border-r border-slate-200 bg-white transition-all duration-200 ${collapsed ? "w-16" : "w-56"}`}
      aria-label="Main navigation"
    >
      {/* Logo */}
      <div className="flex h-14 shrink-0 items-center gap-3 border-b border-slate-100 px-3">
        <button
          onClick={onToggle}
          aria-label={collapsed ? "Expand sidebar" : "Collapse sidebar"}
          className="flex h-8 w-8 shrink-0 items-center justify-center rounded-lg text-brand-600 hover:bg-brand-50"
        >
          <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth={2} className="h-5 w-5" aria-hidden="true">
            <line x1="3" y1="6"  x2="21" y2="6" />
            <line x1="3" y1="12" x2="21" y2="12" />
            <line x1="3" y1="18" x2="21" y2="18" />
          </svg>
        </button>
        {!collapsed && (
          <div className="min-w-0 truncate">
            <p className="truncate text-xs font-bold uppercase tracking-widest text-brand-700">SkinWatch</p>
          </div>
        )}
      </div>

      {/* Patient pill */}
      {!collapsed && patient && (
        <div className="mx-3 mt-3 rounded-xl bg-brand-50 px-3 py-2">
          <p className="truncate text-xs font-semibold text-brand-700">{patient.name}</p>
          <p className="truncate text-xs text-brand-500">{patient.age ? `${patient.age} yrs` : ""} {patient.gender ?? ""}</p>
        </div>
      )}

      {/* Nav items */}
      <ul className="mt-3 flex-1 space-y-0.5 px-2" role="list">
        {NAV_ITEMS.map((item) => {
          const active = current === item.id;
          return (
            <li key={item.id}>
              <button
                onClick={() => onNavigate(item.id)}
                aria-current={active ? "page" : undefined}
                title={collapsed ? item.label : undefined}
                className={`flex w-full items-center gap-3 rounded-lg px-2 py-2 text-sm font-medium transition-colors ${
                  active
                    ? "bg-brand-50 text-brand-700"
                    : "text-slate-600 hover:bg-slate-100 hover:text-slate-900"
                }`}
              >
                <span className={`shrink-0 ${active ? "text-brand-600" : ""}`}>{item.icon}</span>
                {!collapsed && <span className="truncate">{item.label}</span>}
              </button>
            </li>
          );
        })}
      </ul>

      {/* Logout */}
      <div className="border-t border-slate-100 px-2 py-3">
        <button
          onClick={logout}
          title={collapsed ? "Logout" : undefined}
          className="flex w-full items-center gap-3 rounded-lg px-2 py-2 text-sm font-medium text-slate-500 hover:bg-red-50 hover:text-red-600"
        >
          <span className="shrink-0"><IconLogout /></span>
          {!collapsed && <span>Logout</span>}
        </button>
      </div>
    </nav>
  );
}
