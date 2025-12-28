import { useState } from "react";
import { login } from "../lib/api";

interface AuthPanelProps {
  token: string | null;
  onAuth: (token: string | null) => void;
}

export function AuthPanel({ token, onAuth }: AuthPanelProps) {
  const [username, setUsername] = useState("");
  const [password, setPassword] = useState("");
  const [status, setStatus] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);

  const handleLogin = async () => {
    setLoading(true);
    setStatus(null);
    try {
      const tok = await login(username, password);
      onAuth(tok);
      setStatus("Authenticated");
    } catch (error) {
      setStatus((error as Error).message);
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="rounded-2xl border border-slate-200 bg-white p-4 shadow-sm">
      <div className="mb-2 flex items-center justify-between">
        <h3 className="text-sm font-semibold text-slate-800">Auth</h3>
        {token ? <span className="text-xs text-green-600">Token loaded</span> : <span className="text-xs text-slate-500">Login required</span>}
      </div>
      <div className="space-y-2 text-sm">
        <input
          className="w-full rounded-lg border border-slate-300 px-3 py-2 text-sm focus:border-brand-500 focus:outline-none focus:ring-1 focus:ring-brand-200"
          placeholder="username"
          value={username}
          onChange={(e) => setUsername(e.target.value)}
        />
        <input
          type="password"
          className="w-full rounded-lg border border-slate-300 px-3 py-2 text-sm focus:border-brand-500 focus:outline-none focus:ring-1 focus:ring-brand-200"
          placeholder="password"
          value={password}
          onChange={(e) => setPassword(e.target.value)}
        />
        <button
          onClick={handleLogin}
          disabled={loading}
          className="w-full rounded-lg bg-brand-500 px-3 py-2 text-sm font-semibold text-white shadow hover:bg-brand-700 disabled:opacity-50"
        >
          {loading ? "Logging in..." : "Login"}
        </button>
        {status && <p className="text-xs text-slate-500">{status}</p>}
      </div>
    </div>
  );
}
