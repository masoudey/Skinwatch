import { useEffect, useRef, useState } from "react";
import { sendChatMessage } from "../lib/api";
import { usePatient } from "../context/PatientContext";
import { useToast } from "../context/ToastContext";
import type { ChatMessage } from "../types";
import { Spinner } from "../components/ui/Spinner";
import { EmptyState } from "../components/ui/EmptyState";

function ChatBubble({ message }: { message: ChatMessage }) {
  const isPatient = message.sender === "patient";
  return (
    <div className={`flex ${isPatient ? "justify-end" : "justify-start"}`} role="listitem">
      {!isPatient && (
        <div className="mr-2 flex h-7 w-7 shrink-0 items-center justify-center rounded-full bg-brand-100 text-xs font-bold text-brand-700" aria-hidden="true">
          AI
        </div>
      )}
      <div
        className={`max-w-[75%] rounded-2xl px-4 py-2.5 text-sm shadow-sm ${
          isPatient
            ? "rounded-br-sm bg-brand-500 text-white"
            : "rounded-bl-sm border border-slate-200 bg-white text-slate-800"
        }`}
      >
        <p className="whitespace-pre-wrap">{message.text}</p>
        <time
          dateTime={message.createdAt}
          className={`mt-1 block text-right text-xs ${isPatient ? "text-white/60" : "text-slate-400"}`}
        >
          {new Date(message.createdAt).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" })}
        </time>
      </div>
    </div>
  );
}

export function ChatPage() {
  const { patient } = usePatient();
  const { toast } = useToast();
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [input, setInput] = useState("");
  const [sending, setSending] = useState(false);
  const bottomRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages]);

  const send = async () => {
    if (!patient || !input.trim() || sending) return;
    const text = input.trim();
    setInput("");

    const userMsg: ChatMessage = {
      id: crypto.randomUUID(),
      sender: "patient",
      text,
      createdAt: new Date().toISOString(),
    };
    setMessages((prev) => [...prev, userMsg]);
    setSending(true);

    try {
      const resp = await sendChatMessage(
        patient.external_id ?? patient.id,
        text,
        patient.preferred_channel ?? "web",
      );
      const assistantMsg: ChatMessage = {
        id: crypto.randomUUID(),
        sender: "assistant",
        text: resp.reply ?? "Message delivered.",
        createdAt: new Date().toISOString(),
      };
      setMessages((prev) => [...prev, assistantMsg]);
    } catch (err) {
      toast({ type: "error", message: (err as Error).message });
      const errorMsg: ChatMessage = {
        id: crypto.randomUUID(),
        sender: "assistant",
        text: "Could not reach the automation workflow. Please try again.",
        createdAt: new Date().toISOString(),
      };
      setMessages((prev) => [...prev, errorMsg]);
    } finally {
      setSending(false);
    }
  };

  const handleKey = (e: React.KeyboardEvent) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      send();
    }
  };

  if (!patient) {
    return (
      <div className="flex h-full items-center justify-center">
        <EmptyState
          icon="💬"
          title="No patient loaded"
          description="Load a patient profile from the Patient page to start chatting."
        />
      </div>
    );
  }

  return (
    <div className="flex h-[calc(100vh-6rem)] flex-col">
      {/* Header */}
      <div className="mb-4 flex items-center gap-3 rounded-2xl border border-slate-200 bg-white px-4 py-3 shadow-sm">
        <div className="flex h-9 w-9 shrink-0 items-center justify-center rounded-full bg-brand-500 text-sm font-bold text-white">
          {patient.name.charAt(0).toUpperCase()}
        </div>
        <div>
          <p className="font-semibold text-slate-800">{patient.name}</p>
          <p className="text-xs text-slate-500">
            via {patient.preferred_channel ?? "web"}
            {patient.channel_handle ? ` · ${patient.channel_handle}` : ""}
          </p>
        </div>
        {messages.length > 0 && (
          <button
            onClick={() => setMessages([])}
            className="ml-auto text-xs text-slate-400 hover:text-red-500"
          >
            Clear chat
          </button>
        )}
      </div>

      {/* Messages */}
      <div
        className="flex-1 overflow-y-auto rounded-2xl border border-slate-200 bg-slate-50 p-4"
        role="list"
        aria-label="Chat messages"
        aria-live="polite"
      >
        {messages.length === 0 ? (
          <EmptyState
            icon="💬"
            title="No messages yet"
            description="Type a message below and press Enter or click Send."
          />
        ) : (
          <div className="space-y-3">
            {messages.map((m) => <ChatBubble key={m.id} message={m} />)}
          </div>
        )}
        <div ref={bottomRef} />
      </div>

      {/* Input */}
      <div className="mt-3 flex gap-2">
        <label htmlFor="chat-input" className="sr-only">Type a message</label>
        <textarea
          id="chat-input"
          className="min-h-[52px] max-h-32 flex-1 resize-none rounded-xl border border-slate-300 bg-white px-4 py-3 text-sm shadow-sm transition focus:border-brand-500 focus:outline-none focus:ring-2 focus:ring-brand-200"
          placeholder="Type a message… (Enter to send, Shift+Enter for new line)"
          value={input}
          onChange={(e) => setInput(e.target.value)}
          onKeyDown={handleKey}
          disabled={sending}
          rows={1}
        />
        <button
          onClick={send}
          disabled={!input.trim() || sending}
          aria-label="Send message"
          className="self-end flex items-center gap-2 rounded-xl bg-brand-500 px-5 py-3 text-sm font-semibold text-white shadow hover:bg-brand-700 disabled:opacity-40"
        >
          {sending ? <Spinner size="sm" /> : (
            <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth={2} className="h-4 w-4" aria-hidden="true">
              <line x1="22" y1="2" x2="11" y2="13" />
              <polygon points="22 2 15 22 11 13 2 9 22 2" />
            </svg>
          )}
          <span className="hidden sm:inline">{sending ? "Sending…" : "Send"}</span>
        </button>
      </div>
    </div>
  );
}
