import { createContext, useCallback, useContext, useState } from "react";
import type { ReactNode } from "react";
import type { Patient } from "../types";

interface PatientContextValue {
  patient: Patient | null;
  setPatient: (p: Patient | null) => void;
  clearPatient: () => void;
}

const PatientContext = createContext<PatientContextValue | null>(null);

export function PatientProvider({ children }: { children: ReactNode }) {
  const [patient, setPatientState] = useState<Patient | null>(null);

  const setPatient = useCallback((p: Patient | null) => {
    setPatientState(p);
  }, []);

  const clearPatient = useCallback(() => {
    setPatientState(null);
  }, []);

  return (
    <PatientContext.Provider value={{ patient, setPatient, clearPatient }}>
      {children}
    </PatientContext.Provider>
  );
}

export function usePatient(): PatientContextValue {
  const ctx = useContext(PatientContext);
  if (!ctx) throw new Error("usePatient must be used inside PatientProvider");
  return ctx;
}
