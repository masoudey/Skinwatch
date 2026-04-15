import type {
  MediaCommitRequest,
  MediaPresignRequest,
  MediaPresignResponse,
  MedicalRecord,
  NLUResult,
  NotifyRequest,
  NotifyWorkflowRequest,
  Patient,
  RAGHit,
  ResourceType,
  TriageRequestPayload,
  TriageResponsePayload,
} from "../types";

const API_BASE = import.meta.env.VITE_API_BASE_URL ?? "http://localhost:8000";
let _token: string | null = null;

// ── Token management ──────────────────────────────────────────────────────────
export function setAuthToken(token: string | null) {
  _token = token;
  if (token) localStorage.setItem("auth_token", token);
  else localStorage.removeItem("auth_token");
}

export function getStoredToken(): string | null {
  return _token || localStorage.getItem("auth_token");
}

// ── Helpers ───────────────────────────────────────────────────────────────────
function authHeaders(): HeadersInit {
  const token = getStoredToken();
  return token ? { Authorization: `Bearer ${token}` } : {};
}

function jsonHeaders(): HeadersInit {
  return { "Content-Type": "application/json", ...authHeaders() };
}

async function handle<T>(resp: Response): Promise<T> {
  if (!resp.ok) {
    let detail = resp.statusText;
    try {
      const body = await resp.json();
      detail = body.detail ?? body.message ?? detail;
    } catch {
      detail = (await resp.text()) || detail;
    }
    throw new Error(String(detail));
  }
  return resp.json() as Promise<T>;
}

// ── Auth ──────────────────────────────────────────────────────────────────────
export async function login(username: string, password: string): Promise<string> {
  const resp = await fetch(`${API_BASE}/auth/login`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ username, password }),
  });
  const data = await handle<{ access_token: string }>(resp);
  setAuthToken(data.access_token);
  return data.access_token;
}

export async function logout() {
  setAuthToken(null);
}

// ── Patients ──────────────────────────────────────────────────────────────────
export async function fetchPatientByExternal(externalId: string): Promise<Patient> {
  const resp = await fetch(`${API_BASE}/patients/by-external/${encodeURIComponent(externalId)}`, {
    headers: authHeaders(),
  });
  return handle<Patient>(resp);
}

// ── Triage ────────────────────────────────────────────────────────────────────
export async function submitTriage(payload: TriageRequestPayload): Promise<TriageResponsePayload> {
  const resp = await fetch(`${API_BASE}/chat/triage`, {
    method: "POST",
    headers: jsonHeaders(),
    body: JSON.stringify(payload),
  });
  return handle<TriageResponsePayload>(resp);
}

// ── NLU ───────────────────────────────────────────────────────────────────────
export async function parseNLU(text: string, patientId?: string | null): Promise<NLUResult> {
  const resp = await fetch(`${API_BASE}/nlu/parse`, {
    method: "POST",
    headers: jsonHeaders(),
    body: JSON.stringify({ text, patient_id: patientId }),
  });
  const data = await handle<{ result: NLUResult }>(resp);
  return data.result;
}

// ── RAG ───────────────────────────────────────────────────────────────────────
export async function searchGuidelines(query: string, limit = 5): Promise<RAGHit[]> {
  const resp = await fetch(`${API_BASE}/rag/search`, {
    method: "POST",
    headers: jsonHeaders(),
    body: JSON.stringify({ query, limit }),
  });
  const data = await handle<{ snippets: string[]; metadata?: RAGHit[] }>(resp);
  if (data.metadata?.length) return data.metadata;
  return data.snippets.map((content, idx) => ({
    id: `snippet-${idx}`,
    title: "Guideline snippet",
    source: "local",
    score: 0.5,
    content,
  }));
}

// ── Media upload ──────────────────────────────────────────────────────────────
export async function presignMedia(req: MediaPresignRequest): Promise<MediaPresignResponse> {
  const resp = await fetch(`${API_BASE}/media/presign`, {
    method: "POST",
    headers: jsonHeaders(),
    body: JSON.stringify(req),
  });
  return handle<MediaPresignResponse>(resp);
}

export async function uploadToPresignedUrl(url: string, fields: Record<string, string>, file: File): Promise<void> {
  const form = new FormData();
  for (const [k, v] of Object.entries(fields)) form.append(k, v);
  form.append("file", file);
  const resp = await fetch(url, { method: "POST", body: form });
  if (!resp.ok) throw new Error(`Upload failed: ${resp.statusText}`);
}

export async function commitMedia(req: MediaCommitRequest): Promise<void> {
  const resp = await fetch(`${API_BASE}/media/commit`, {
    method: "POST",
    headers: jsonHeaders(),
    body: JSON.stringify(req),
  });
  await handle<unknown>(resp);
}

// Full media upload flow → returns media_id
export async function uploadMedia(file: File): Promise<string> {
  const kind = file.type.startsWith("image/") ? "image" : file.type.startsWith("audio/") ? "audio" : "document";
  const presign = await presignMedia({ filename: file.name, content_type: file.type, kind });
  await uploadToPresignedUrl(presign.url, presign.fields, file);
  await commitMedia({
    media_id: presign.media_id,
    s3_uri: `${presign.url}/${presign.fields["key"] ?? file.name}`,
    kind,
    meta: { filename: file.name, size: file.size, content_type: file.type },
  });
  return presign.media_id;
}

// ── Medical records ───────────────────────────────────────────────────────────
export async function getRecords(resourceType: ResourceType, patientId?: string): Promise<MedicalRecord[]> {
  const params = new URLSearchParams();
  if (patientId) params.set("patient_id", patientId);
  const resp = await fetch(`${API_BASE}/records/${resourceType}?${params}`, {
    headers: authHeaders(),
  });
  return handle<MedicalRecord[]>(resp);
}

export async function createRecord(record: MedicalRecord): Promise<MedicalRecord> {
  const resp = await fetch(`${API_BASE}/records/${record.resource_type}`, {
    method: "POST",
    headers: jsonHeaders(),
    body: JSON.stringify(record),
  });
  return handle<MedicalRecord>(resp);
}

// ── Notifications ─────────────────────────────────────────────────────────────
export async function sendNotification(req: NotifyRequest): Promise<{ status: string; channel: string }> {
  const resp = await fetch(`${API_BASE}/notify`, {
    method: "POST",
    headers: jsonHeaders(),
    body: JSON.stringify(req),
  });
  return handle<{ status: string; channel: string }>(resp);
}

export async function launchNotifyWorkflow(req: NotifyWorkflowRequest): Promise<{ status: string; workflow_id?: string }> {
  const resp = await fetch(`${API_BASE}/notify/workflow`, {
    method: "POST",
    headers: jsonHeaders(),
    body: JSON.stringify(req),
  });
  return handle<{ status: string; workflow_id?: string }>(resp);
}

// ── Chat (n8n webhook) ────────────────────────────────────────────────────────
export async function sendChatMessage(userId: string, text: string, channel = "web"): Promise<{ reply: string }> {
  const resp = await fetch(`${API_BASE}/webhook/n8n`, {
    method: "POST",
    headers: jsonHeaders(),
    body: JSON.stringify({ user_id: userId, text, channel }),
  });
  return handle<{ reply: string }>(resp);
}
