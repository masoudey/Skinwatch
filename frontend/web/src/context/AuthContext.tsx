import { createContext, useCallback, useContext, useEffect, useState } from "react";
import type { ReactNode } from "react";
import { getStoredToken, logout as apiLogout, setAuthToken } from "../lib/api";

interface AuthContextValue {
  token: string | null;
  setToken: (t: string | null) => void;
  logout: () => void;
}

const AuthContext = createContext<AuthContextValue | null>(null);

export function AuthProvider({ children }: { children: ReactNode }) {
  const [token, setTokenState] = useState<string | null>(getStoredToken);

  const setToken = useCallback((t: string | null) => {
    setAuthToken(t);
    setTokenState(t);
  }, []);

  const logout = useCallback(() => {
    apiLogout();
    setTokenState(null);
  }, []);

  // Sync on mount in case localStorage changed externally
  useEffect(() => {
    const stored = getStoredToken();
    if (stored !== token) setTokenState(stored);
  }, []); // eslint-disable-line react-hooks/exhaustive-deps

  return <AuthContext.Provider value={{ token, setToken, logout }}>{children}</AuthContext.Provider>;
}

export function useAuth(): AuthContextValue {
  const ctx = useContext(AuthContext);
  if (!ctx) throw new Error("useAuth must be used inside AuthProvider");
  return ctx;
}
