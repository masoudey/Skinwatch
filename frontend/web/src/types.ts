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
  preferred_channel?: string;
  channel_handle?: string;
  morning_reminder?: boolean;
  evening_reminder?: boolean;
  is_active: boolean;
}

export interface ChatMessage {
  id: string;
  sender: "patient" | "assistant";
  text: string;
  risk?: string;
  createdAt: string;
}

export interface RAGHit {
  id: string;
  title: string;
  source: string;
  score: number;
  content: string;
}

export interface NotifyRequest {
  channel: string;
  handle: string;
  text: string;
}

export interface TriageRequestPayload {
  patient_id: string;
  symptoms_text: string;
  media_ids?: string[];
  audio_id?: string | null;
}

export interface GuardrailFinding {
  rule_id: string;
  outcome: string;
  triage?: string | null;
  message: string;
}

export interface TriageResponsePayload {
  triage: string;
  why: string[];
  what_to_do_now: string[];
  watch_out: string[];
  citations: string[];
  careplan: Record<string, unknown>;
  guardrails: GuardrailFinding[];
  careplan_id?: string;
  generated_at?: string;
}

export interface NLUResult {
  intent: string;
  entities: Record<string, unknown>;
}
