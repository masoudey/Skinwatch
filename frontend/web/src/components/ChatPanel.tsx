import { useMemo, useRef, useState } from "react";
import type { ChatMessage, Patient } from "../types";
import { sendChatMessage } from "../lib/api";

interface ChatPanelProps {
  patient?: Patient | null;
}

export function ChatPanel({ patient }: ChatPanelProps) {
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [input, setInput] = useState("");
  const [isSending, setIsSending] = useState(false);
  const bottomRef = useRef<HTMLDivElement | null>(null);

  const timeline = useMemo(() => messages.sort((a, b) => a.createdAt.localeCompare(b.createdAt)), [messages]);

  const handleSend = async () => {
    if (!patient || !input.trim()) return;
    const userMsg: ChatMessage = {
      id: crypto.randomUUID(),
      sender: "patient",
      text: input,
      createdAt: new Date().toISOString(),
    };
    setMessages((prev) => [...prev, userMsg]);
    setInput("");
    try {
      setIsSending(true);
      const response = await sendChatMessage(patient.external_id || patient.id, userMsg.text, patient.preferred_channel || "web");
      const assistantMsg: ChatMessage = {
        id: crypto.randomUUID(),
        sender: "assistant",
        text: response.reply ?? "Message delivered.",
        createdAt: new Date().toISOString(),
      };
      setMessages((prev) => [...prev, assistantMsg]);
      bottomRef.current?.scrollIntoView({ behavior: "smooth" });
    } catch (error) {
      const assistantMsg: ChatMessage = {
        id: crypto.randomUUID(),
        sender: "assistant",
        text: `We could not reach the automation workflow: ${(error as Error).message}`,
        createdAt: new Date().toISOString(),
      };
      setMessages((prev) => [...prev, assistantMsg]);
    } finally {
      setIsSending(false);
    }
  };

  return (
    <section className="flex h-full flex-col rounded-2xl border border-slate-200 bg-white p-4 shadow-sm">
      <header className="mb-4 flex items-center justify-between border-b pb-3">
        <div>
          <h2 className="text-lg font-semibold text-slate-800">Chat console</h2>
          <p className="text-sm text-slate-500">{patient ? `Talking to ${patient.name}` : "Select a patient to start."}</p>
        </div>
      </header>
      <div className="flex-1 space-y-3 overflow-y-auto rounded-xl bg-slate-50 p-4">
        {timeline.length === 0 ? (
          <p className="text-sm text-slate-500">No messages yet. Say hi!</p>
        ) : (
          timeline.map((message) => (
            <div
              key={message.id}
              className={`flex ${message.sender === "assistant" ? "justify-start" : "justify-end"}`}
            >
              <div
                className={`max-w-xl rounded-2xl px-4 py-2 text-sm shadow ${
                  message.sender === "assistant"
                    ? "bg-white text-slate-700 border border-slate-200"
                    : "bg-brand-500 text-white"
                }`}
              >
                <p className="whitespace-pre-line">{message.text}</p>
                <span className="mt-1 block text-xs opacity-70">
                  {new Date(message.createdAt).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" })}
                </span>
              </div>
            </div>
          ))
        )}
        <div ref={bottomRef} />
      </div>
      <div className="mt-4 flex gap-2">
        <textarea
          className="min-h-[60px] flex-1 rounded-xl border border-slate-300 bg-white p-3 text-sm shadow focus:border-brand-500 focus:outline-none focus:ring-1 focus:ring-brand-200"
          disabled={!patient}
          placeholder={patient ? "Write a message..." : "Load a patient first"}
          value={input}
          onChange={(event) => setInput(event.target.value)}
        />
        <button
          onClick={handleSend}
          disabled={!patient || !input.trim() || isSending}
          className="self-end rounded-xl bg-brand-500 px-4 py-3 text-sm font-semibold text-white shadow-lg hover:bg-brand-700 disabled:opacity-40"
        >
          {isSending ? "Sending..." : "Send"}
        </button>
      </div>
    </section>
  );
}
