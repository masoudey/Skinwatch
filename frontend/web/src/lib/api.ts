import type { NLUResult, Patient, RAGHit, TriageRequestPayload, TriageResponsePayload } from "../types";

const API_BASE_URL = import.meta.env.VITE_API_BASE_URL ?? "http://localhost:8000";
let authToken: string | null = null;

export function setAuthToken(token: string | null) {
  authToken = token;
  if (token) localStorage.setItem("auth_token", token);
  else localStorage.removeItem("auth_token");
}

export function getStoredToken(): string | null {
  return authToken || localStorage.getItem("auth_token");
}

async function handleResponse<T>(resp: Response): Promise<T> {
  if (!resp.ok) {
    const detail = await resp.text();
    throw new Error(detail || resp.statusText);
  }
  return resp.json() as Promise<T>;
}

function authHeaders(): HeadersInit {
  const token = getStoredToken();
  return token ? { Authorization: `Bearer ${token}` } : {};
}

export async function login(username: string, password: string): Promise<string> {
  const resp = await fetch(`${API_BASE_URL}/auth/login`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ username, password }),
  });
  const data = await handleResponse<{ access_token: string }>(resp);
  setAuthToken(data.access_token);
  return data.access_token;
}

export async function fetchPatientByExternal(externalId: string): Promise<Patient> {
  const resp = await fetch(`${API_BASE_URL}/patients/by-external/${externalId}`, { headers: { ...authHeaders() } });
  return handleResponse<Patient>(resp);
}

export async function sendChatMessage(userId: string, text: string, channel: string = "web") {
  const resp = await fetch(`${API_BASE_URL}/webhook/n8n`, {
    method: "POST",
    headers: { "Content-Type": "application/json", ...authHeaders() },
    body: JSON.stringify({ user_id: userId, text, channel }),
  });
  return handleResponse<{ reply: string }>(resp);
}

export async function searchGuidelines(query: string): Promise<RAGHit[]> {
  const resp = await fetch(`${API_BASE_URL}/rag/search`, {
    method: "POST",
    headers: { "Content-Type": "application/json", ...authHeaders() },
    body: JSON.stringify({ query, limit: 3 }),
  });
  const data = await handleResponse<{ snippets: string[]; metadata: RAGHit[] }>(resp);
  return data.metadata?.length ? data.metadata : data.snippets.map((content, idx) => ({
    id: `snippet-${idx}`,
    title: "Guideline snippet",
    source: "local",
    score: 0.5,
    content,
  }));
}

export async function parseNLU(text: string, patientId?: string | null): Promise<NLUResult> {
  const resp = await fetch(`${API_BASE_URL}/nlu/parse`, {
    method: "POST",
    headers: { "Content-Type": "application/json", ...authHeaders() },
    body: JSON.stringify({ text, patient_id: patientId }),
  });
  const data = await handleResponse<{ result: NLUResult }>(resp);
  return data.result;
}

export async function submitTriage(payload: TriageRequestPayload): Promise<TriageResponsePayload> {
  const resp = await fetch(`${API_BASE_URL}/chat/triage`, {
    method: "POST",
    headers: { "Content-Type": "application/json", ...authHeaders() },
    body: JSON.stringify(payload),
  });
  return handleResponse<TriageResponsePayload>(resp);
}
