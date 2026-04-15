import { useState } from "react";
import { launchNotifyWorkflow, sendNotification } from "../lib/api";
import { usePatient } from "../context/PatientContext";
import { useToast } from "../context/ToastContext";
import type { NotifyChannel } from "../types";
import { Spinner } from "../components/ui/Spinner";

const CHANNELS: { id: NotifyChannel; label: string; icon: string; placeholder: string }[] = [
  { id: "web",      label: "Web",       icon: "🌐", placeholder: "user@example.com" },
  { id: "telegram", label: "Telegram",  icon: "✈",  placeholder: "@username or chat ID" },
  { id: "whatsapp", label: "WhatsApp",  icon: "💬", placeholder: "+1 555 000 0000" },
];

export function NotifyPage() {
  const { patient } = usePatient();
  const { toast } = useToast();

  const [channel, setChannel] = useState<NotifyChannel>("web");
  const [handle, setHandle] = useState(patient?.channel_handle ?? "");
  const [text, setText] = useState("");
  const [workflow, setWorkflow] = useState(false);
  const [followupMin, setFollowupMin] = useState(60);
  const [followupText, setFollowupText] = useState("");
  const [escalate, setEscalate] = useState(false);
  const [escalationReason, setEscalationReason] = useState("");
  const [loading, setLoading] = useState(false);

  const selectedChannel = CHANNELS.find((c) => c.id === channel)!;
  const canSend = handle.trim() && text.trim();

  const send = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!canSend) return;
    setLoading(true);
    try {
      if (workflow) {
        const resp = await launchNotifyWorkflow({
          channel,
          handle: handle.trim(),
          text: text.trim(),
          patient_id: patient?.id,
          followup_after_minutes: followupMin || undefined,
          followup_text: followupText.trim() || undefined,
          escalate: escalate || undefined,
          escalation_reason: escalationReason.trim() || undefined,
        });
        toast({ type: "success", message: `Workflow launched: ${resp.status}${resp.workflow_id ? ` (${resp.workflow_id})` : ""}` });
      } else {
        const resp = await sendNotification({ channel, handle: handle.trim(), text: text.trim() });
        toast({ type: "success", message: `Notification sent via ${resp.channel}: ${resp.status}` });
      }
      setText("");
    } catch (err) {
      toast({ type: "error", message: (err as Error).message });
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-xl font-bold text-slate-900">Notify</h1>
        <p className="text-sm text-slate-500">Send notifications or launch Temporal workflows for follow-ups and escalations.</p>
      </div>

      <form onSubmit={send} className="space-y-5" aria-label="Send notification">
        {/* Channel selector */}
        <fieldset>
          <legend className="mb-2 text-sm font-medium text-slate-700">Channel</legend>
          <div className="flex gap-2">
            {CHANNELS.map((c) => (
              <button
                key={c.id}
                type="button"
                onClick={() => setChannel(c.id)}
                aria-pressed={channel === c.id}
                className={`flex items-center gap-2 rounded-xl border px-4 py-2 text-sm font-medium transition ${
                  channel === c.id
                    ? "border-brand-300 bg-brand-50 text-brand-700"
                    : "border-slate-200 bg-white text-slate-600 hover:bg-slate-50"
                }`}
              >
                <span aria-hidden="true">{c.icon}</span>
                {c.label}
              </button>
            ))}
          </div>
        </fieldset>

        {/* Handle */}
        <div>
          <label htmlFor="notify-handle" className="mb-1.5 block text-sm font-medium text-slate-700">
            {selectedChannel.label} handle
          </label>
          <input
            id="notify-handle"
            type="text"
            required
            className="w-full rounded-xl border border-slate-300 px-4 py-2.5 text-sm shadow-sm transition focus:border-brand-500 focus:outline-none focus:ring-2 focus:ring-brand-200"
            placeholder={selectedChannel.placeholder}
            value={handle}
            onChange={(e) => setHandle(e.target.value)}
          />
        </div>

        {/* Message */}
        <div>
          <label htmlFor="notify-text" className="mb-1.5 block text-sm font-medium text-slate-700">
            Message
          </label>
          <textarea
            id="notify-text"
            required
            rows={4}
            className="w-full resize-none rounded-xl border border-slate-300 px-4 py-3 text-sm shadow-sm transition focus:border-brand-500 focus:outline-none focus:ring-2 focus:ring-brand-200"
            placeholder="Your message…"
            value={text}
            onChange={(e) => setText(e.target.value)}
          />
          <p className="mt-1 text-right text-xs text-slate-400">{text.length} chars</p>
        </div>

        {/* Workflow toggle */}
        <div className="rounded-2xl border border-slate-200 bg-slate-50 p-4">
          <label className="flex cursor-pointer items-center gap-3">
            <input
              type="checkbox"
              checked={workflow}
              onChange={(e) => setWorkflow(e.target.checked)}
              className="h-4 w-4 rounded border-slate-300 accent-brand-500"
            />
            <div>
              <span className="text-sm font-medium text-slate-700">Launch Temporal workflow</span>
              <p className="text-xs text-slate-500">Schedule follow-up messages and optional escalation</p>
            </div>
          </label>

          {workflow && (
            <div className="mt-4 space-y-3 pl-7">
              <div className="grid gap-3 sm:grid-cols-2">
                <div>
                  <label htmlFor="followup-min" className="mb-1 block text-xs font-medium text-slate-600">
                    Follow-up after (minutes)
                  </label>
                  <input
                    id="followup-min"
                    type="number"
                    min={5}
                    max={10080}
                    className="w-full rounded-lg border border-slate-300 px-3 py-2 text-sm focus:border-brand-500 focus:outline-none"
                    value={followupMin}
                    onChange={(e) => setFollowupMin(Number(e.target.value))}
                  />
                </div>
                <div>
                  <label htmlFor="followup-text" className="mb-1 block text-xs font-medium text-slate-600">
                    Follow-up message
                  </label>
                  <input
                    id="followup-text"
                    type="text"
                    className="w-full rounded-lg border border-slate-300 px-3 py-2 text-sm focus:border-brand-500 focus:outline-none"
                    placeholder="How are you feeling now?"
                    value={followupText}
                    onChange={(e) => setFollowupText(e.target.value)}
                  />
                </div>
              </div>

              <label className="flex cursor-pointer items-center gap-2">
                <input
                  type="checkbox"
                  checked={escalate}
                  onChange={(e) => setEscalate(e.target.checked)}
                  className="h-4 w-4 rounded border-slate-300 accent-red-500"
                />
                <span className="text-xs font-medium text-red-700">Escalate to care team</span>
              </label>

              {escalate && (
                <div>
                  <label htmlFor="escalation-reason" className="mb-1 block text-xs font-medium text-slate-600">
                    Escalation reason
                  </label>
                  <input
                    id="escalation-reason"
                    type="text"
                    className="w-full rounded-lg border border-red-200 bg-red-50 px-3 py-2 text-sm focus:border-red-400 focus:outline-none"
                    placeholder="e.g. No improvement after 24h"
                    value={escalationReason}
                    onChange={(e) => setEscalationReason(e.target.value)}
                  />
                </div>
              )}
            </div>
          )}
        </div>

        <button
          type="submit"
          disabled={!canSend || loading}
          className="flex items-center gap-2 rounded-xl bg-brand-500 px-6 py-2.5 text-sm font-semibold text-white shadow hover:bg-brand-700 disabled:opacity-50"
        >
          {loading ? <Spinner size="sm" /> : null}
          {loading ? "Sending…" : workflow ? "Launch workflow" : "Send notification"}
        </button>
      </form>
    </div>
  );
}
