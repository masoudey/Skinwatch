// ── Triage ────────────────────────────────────────────────────────────────────
export type TriageLevel = "EMERGENCY" | "URGENT_TODAY" | "GP_24_72H" | "HOME_CARE";

export const TRIAGE_META: Record<TriageLevel, { label: string; bg: string; text: string; border: string; ring: string }> = {
  EMERGENCY:    { label: "Emergency",     bg: "bg-red-100",    text: "text-red-700",    border: "border-red-300",    ring: "ring-red-200" },
  URGENT_TODAY: { label: "Urgent Today",  bg: "bg-orange-100", text: "text-orange-700", border: "border-orange-300", ring: "ring-orange-200" },
  GP_24_72H:    { label: "See GP 24–72h", bg: "bg-yellow-100", text: "text-yellow-700", border: "border-yellow-300", ring: "ring-yellow-200" },
  HOME_CARE:    { label: "Home Care",     bg: "bg-green-100",  text: "text-green-700",  border: "border-green-300",  ring: "ring-green-200" },
};

// ── Patient ───────────────────────────────────────────────────────────────────
export type NotifyChannel = "telegram" | "whatsapp" | "web";

export interface Patient {
  id: string;
  external_id?: string;
  name: string;
  age?: number;
  gender?: string;
  language?: string;
  conditions?: string | string[];
  allergies?: string | string[];
  medications?: string | string[];
  preferred_channel?: NotifyChannel;
  channel_handle?: string;
  morning_reminder?: boolean;
  evening_reminder?: boolean;
  is_active: boolean;
}

// ── Chat ──────────────────────────────────────────────────────────────────────
export interface ChatMessage {
  id: string;
  sender: "patient" | "assistant";
  text: string;
  createdAt: string;
}

// ── RAG ───────────────────────────────────────────────────────────────────────
export interface RAGHit {
  id: string;
  title: string;
  source: string;
  score: number;
  content: string;
  condition?: string;
  severity?: string;
}

// ── NLU ───────────────────────────────────────────────────────────────────────
export interface NLUResult {
  intent: string;
  entities: Record<string, unknown>;
}

// ── Guardrails ────────────────────────────────────────────────────────────────
export interface GuardrailFinding {
  rule_id: string;
  outcome: string;
  triage?: TriageLevel | null;
  message: string;
}

// ── Triage request / response ─────────────────────────────────────────────────
export interface QuestionnaireItem {
  code: string;
  answer: string | number | boolean;
}

export interface TriageRequestPayload {
  patient_id: string;
  symptoms_text: string;
  media_ids?: string[];
  audio_id?: string | null;
  questionnaire?: { items: QuestionnaireItem[] };
}

export interface TriageResponsePayload {
  triage: TriageLevel;
  why: string[];
  what_to_do_now: string[];
  watch_out: string[];
  citations: string[];
  careplan: Record<string, unknown>;
  guardrails: GuardrailFinding[];
  careplan_id?: string;
  generated_at?: string;
}

// ── Media ─────────────────────────────────────────────────────────────────────
export type MediaKind = "image" | "audio" | "document";

export interface MediaPresignRequest {
  filename: string;
  content_type: string;
  kind: MediaKind;
}

export interface MediaPresignResponse {
  url: string;
  fields: Record<string, string>;
  media_id: string;
}

export interface MediaCommitRequest {
  media_id: string;
  s3_uri: string;
  kind: MediaKind;
  meta: Record<string, unknown>;
}

// ── Medical records ───────────────────────────────────────────────────────────
export type ResourceType = "Condition" | "MedicationStatement" | "Observation" | "AllergyIntolerance";

export interface MedicalRecord {
  id?: string;
  resource_type: ResourceType;
  patient_id: string;
  resource: Record<string, unknown>;
  indexed_at?: string;
}

// ── Notifications ─────────────────────────────────────────────────────────────
export interface NotifyRequest {
  channel: NotifyChannel;
  handle: string;
  text: string;
}

export interface NotifyWorkflowRequest extends NotifyRequest {
  patient_id?: string;
  followup_after_minutes?: number;
  followup_text?: string;
  escalate?: boolean;
  escalation_severity?: string;
  escalation_reason?: string;
}

// ── MCP ───────────────────────────────────────────────────────────────────────
export interface MCPTool {
  name: string;
  description: string;
  parameters?: Record<string, unknown>;
  requires_approval?: boolean;
}
