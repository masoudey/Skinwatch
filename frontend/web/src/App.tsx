import { useState } from "react";
import { AuthProvider, useAuth } from "./context/AuthContext";
import { ToastProvider } from "./context/ToastContext";
import { PatientProvider } from "./context/PatientContext";
import { ToastContainer } from "./components/ui/Toast";
import { Sidebar } from "./components/layout/Sidebar";
import type { Page } from "./components/layout/Sidebar";
import { LoginPage } from "./pages/LoginPage";
import { DashboardPage } from "./pages/DashboardPage";
import { TriagePage } from "./pages/TriagePage";
import { ChatPage } from "./pages/ChatPage";
import { PatientPage } from "./pages/PatientPage";
import { KnowledgePage } from "./pages/KnowledgePage";
import { NotifyPage } from "./pages/NotifyPage";
import { RecordsPage } from "./pages/RecordsPage";

// ── Page titles for the header ────────────────────────────────────────────────
const PAGE_TITLES: Record<Page, string> = {
  dashboard: "Dashboard",
  triage:    "Triage",
  chat:      "Chat",
  patient:   "Patient",
  records:   "Records",
  knowledge: "Knowledge",
  notify:    "Notify",
};

// ── Main app shell (authenticated) ────────────────────────────────────────────
function AppShell() {
  const [page, setPage] = useState<Page>("dashboard");
  const [sidebarCollapsed, setSidebarCollapsed] = useState(false);
  const [mobileNavOpen, setMobileNavOpen] = useState(false);

  function renderPage() {
    switch (page) {
      case "dashboard": return <DashboardPage onNavigate={(p) => setPage(p)} />;
      case "triage":    return <TriagePage />;
      case "chat":      return <ChatPage />;
      case "patient":   return <PatientPage />;
      case "records":   return <RecordsPage />;
      case "knowledge": return <KnowledgePage />;
      case "notify":    return <NotifyPage />;
    }
  }

  const navigate = (p: Page) => {
    setPage(p);
    setMobileNavOpen(false);
  };

  return (
    <div className="flex h-screen overflow-hidden bg-slate-100">
      {/* Desktop sidebar */}
      <div className="hidden md:flex">
        <Sidebar
          current={page}
          onNavigate={navigate}
          collapsed={sidebarCollapsed}
          onToggle={() => setSidebarCollapsed((v) => !v)}
        />
      </div>

      {/* Mobile sidebar overlay */}
      {mobileNavOpen && (
        <div className="fixed inset-0 z-40 flex md:hidden">
          <div
            className="absolute inset-0 bg-black/40"
            onClick={() => setMobileNavOpen(false)}
            aria-hidden="true"
          />
          <div className="relative z-50 flex">
            <Sidebar
              current={page}
              onNavigate={navigate}
              collapsed={false}
              onToggle={() => setMobileNavOpen(false)}
            />
          </div>
        </div>
      )}

      {/* Main content */}
      <div className="flex flex-1 flex-col overflow-hidden">
        {/* Top bar (mobile hamburger + page title) */}
        <header className="flex h-14 shrink-0 items-center gap-3 border-b border-slate-200 bg-white px-4 md:px-6">
          <button
            onClick={() => setMobileNavOpen(true)}
            className="flex h-8 w-8 items-center justify-center rounded-lg text-slate-500 hover:bg-slate-100 md:hidden"
            aria-label="Open navigation"
          >
            <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth={2} className="h-5 w-5" aria-hidden="true">
              <line x1="3" y1="6"  x2="21" y2="6" />
              <line x1="3" y1="12" x2="21" y2="12" />
              <line x1="3" y1="18" x2="21" y2="18" />
            </svg>
          </button>

          <h1 className="text-base font-semibold text-slate-800">{PAGE_TITLES[page]}</h1>

          <div className="ml-auto flex items-center gap-2">
            <span className="hidden rounded-full bg-brand-100 px-2.5 py-0.5 text-xs font-medium text-brand-700 sm:inline">
              {import.meta.env.VITE_API_BASE_URL ?? "localhost:8000"}
            </span>
          </div>
        </header>

        {/* Page content */}
        <main
          id="main-content"
          className="flex-1 overflow-y-auto px-4 py-6 md:px-8"
          tabIndex={-1}
        >
          {renderPage()}
        </main>
      </div>
    </div>
  );
}

// ── Root with auth gate ───────────────────────────────────────────────────────
function AuthGate() {
  const { token } = useAuth();
  return token ? <AppShell /> : <LoginPage />;
}

// ── App entry point ───────────────────────────────────────────────────────────
export default function App() {
  return (
    <ToastProvider>
      <AuthProvider>
        <PatientProvider>
          <AuthGate />
          <ToastContainer />
        </PatientProvider>
      </AuthProvider>
    </ToastProvider>
  );
}
