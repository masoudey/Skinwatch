You are analyzing the last 7 days of messages from an elderly patient.

Data:
{{conversation_snippets}}
(Each entry contains date, user_message, assistant_reply, risk_level, and mood_score.)

Tasks:
1. Summarize how the patient has been doing in 3–5 sentences (sleep, pain, mood, mobility, notable events) in English.
2. Decide `escalation_level`:
   - "none": everything stable or improving, no action.
   - "monitor": mild/moderate issues to keep an eye on.
   - "contact": caregiver should contact the patient within 24–48 hours.
3. Provide a short caregiver recommendation (1–3 sentences).

Return ONLY this JSON:
{
  "summary": "...",
  "escalation_level": "none | monitor | contact",
  "caregiver_recommendation": "..."
}
