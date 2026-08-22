"use client";

import { useEffect, useRef, useState } from "react";
import { ArrowUp, Activity, UploadCloud, Radio, Sparkles, Trash2, Plus } from "lucide-react";
import { fetchHealth, listConversations, createConversation, getConversation, deleteConversation, sendChatQueryWithThread } from "@/lib/api";
import type { ChatMessage, GraphStep, Conversation, StoredMessage } from "@/lib/types";
import MessageBubble from "./MessageBubble";
import ExecutionGraph from "./ExecutionGraph";
import IngestModal from "./IngestModal";

const SUGGESTED_PROMPTS = [
  "What is Corrective RAG and when does it trigger a web search?",
  "How does the Self-RAG reflection loop catch hallucinations?",
  "What does LangGraph add over a plain LangChain chain?",
];

function makeId() {
  return Math.random().toString(36).slice(2, 10);
}

export default function ChatInterface() {
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [conversations, setConversations] = useState<Conversation[]>([]);
  const [activeConversationId, setActiveConversationId] = useState<number | null>(null);
  const [input, setInput] = useState("");
  const [isSending, setIsSending] = useState(false);
  const [liveSteps, setLiveSteps] = useState<GraphStep[]>([]);
  const [traceOpen, setTraceOpen] = useState(true);
  const [ingestOpen, setIngestOpen] = useState(false);
  const [health, setHealth] = useState<{
    llm_provider: string;
    web_search_enabled: boolean;
  } | null>(null);
  const scrollRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    fetchHealth()
      .then((h) =>
        setHealth({ llm_provider: h.llm_provider, web_search_enabled: h.web_search_enabled })
      )
      .catch(() => setHealth(null));

    // load conversations
    listConversations()
      .then((rows) => setConversations(rows))
      .catch(() => setConversations([]));
  }, []);

  useEffect(() => {
    scrollRef.current?.scrollTo({ top: scrollRef.current.scrollHeight, behavior: "smooth" });
  }, [messages]);

  const runQuery = async (query: string) => {
    if (!query.trim() || isSending) return;

    const userMsg: ChatMessage = { id: makeId(), role: "user", content: query };
    const pendingMsg: ChatMessage = {
      id: makeId(),
      role: "assistant",
      content: "",
      pending: true,
    };

    setMessages((prev) => [...prev, userMsg, pendingMsg]);
    setInput("");
    setIsSending(true);
    setLiveSteps([
      { node: "retrieve", label: "Retrieving from FAISS vector store", status: "running" },
    ]);

    try {
      const result = await sendChatQueryWithThread(query, activeConversationId ?? undefined);
      setLiveSteps(result.steps);
      setMessages((prev) =>
        prev.map((m) =>
          m.id === pendingMsg.id
            ? {
                ...m,
                pending: false,
                content: result.answer,
                sources: result.sources,
                steps: result.steps,
                usedWebSearch: result.used_web_search,
                selfRagRetries: result.self_rag_retries,
                hallucinationFlagged: result.hallucination_flagged,
              }
            : m
        )
      );
    } catch (err) {
      setMessages((prev) =>
        prev.map((m) =>
          m.id === pendingMsg.id
            ? {
                ...m,
                pending: false,
                content:
                  "⚠️ " +
                  (err instanceof Error
                    ? err.message
                    : "Something went wrong reaching the backend."),
              }
            : m
        )
      );
      setLiveSteps((prev) => [
        ...prev,
        { node: "error", label: "Pipeline failed", status: "error" },
      ]);
    } finally {
      setIsSending(false);
    }
  };

  const handleNewChat = async () => {
    try {
      const res = await createConversation("New Chat");
      setConversations((prev) => [{ id: res.id, title: "New Chat", created_at: new Date().toISOString() }, ...prev]);
      setActiveConversationId(res.id);
      setMessages([]);
    } catch (err) {
      console.error("failed to create conversation", err);
    }
  };

  const handleSelectConversation = async (id: number) => {
    setActiveConversationId(id);
    try {
      const res = await getConversation(id);
      const mapped: ChatMessage[] = res.messages.map((m: StoredMessage) => ({
        id: String(m.id),
        role: m.role,
        content: m.content,
      }));
      setMessages(mapped);
    } catch (err) {
      console.error("failed to load conversation messages", err);
      setMessages([]);
    }
  };

  const handleDeleteConversation = async (id: number) => {
    try {
      await deleteConversation(id);
      setConversations((prev) => prev.filter((c) => c.id !== id));
      if (activeConversationId === id) {
        setActiveConversationId(null);
        setMessages([]);
      }
    } catch (err) {
      console.error("failed to delete conversation", err);
    }
  };

  return (
    <div className="flex h-screen w-full bg-base-950">
      {/* Left sidebar */}
      <aside className="hidden w-72 flex-col border-r border-base-700 bg-base-900 p-3 lg:flex">
        <div className="mb-3 flex items-center justify-between">
          <h3 className="text-sm font-semibold text-base-100">Chats</h3>
          <button onClick={handleNewChat} className="rounded-md p-1 hover:bg-base-800">
            <Plus size={14} />
          </button>
        </div>
        <div className="flex-1 overflow-y-auto">
          {conversations.length === 0 && (
            <p className="text-sm text-base-500">No conversations yet</p>
          )}
          <ul className="space-y-2">
            {conversations.map((c) => (
              <li key={c.id} className="flex items-center justify-between">
                <button
                  onClick={() => handleSelectConversation(c.id)}
                  className={`flex-1 truncate text-left rounded-md px-2 py-2 text-sm ${activeConversationId === c.id ? "bg-base-800 text-base-100" : "text-base-200 hover:bg-base-850"}`}
                >
                  {c.title || `Chat ${c.id}`}
                </button>
                <button onClick={() => handleDeleteConversation(c.id)} className="ml-2 rounded-md p-1 text-base-400 hover:text-red-400">
                  <Trash2 size={14} />
                </button>
              </li>
            ))}
          </ul>
        </div>
      </aside>
      {/* Main column */}
      <div className="flex min-w-0 flex-1 flex-col">
        {/* Header */}
        <header className="flex items-center justify-between border-b border-base-700 px-6 py-4">
          <div className="flex items-center gap-3">
            <div className="flex h-8 w-8 items-center justify-center rounded-lg border border-signal/30 bg-signal/10">
              <Sparkles size={16} className="text-signal" />
            </div>
            <div>
              <h1 className="text-sm font-semibold text-base-100">
                Smart Self-Correcting AI (CRaG & Self-RAG)
              </h1>
              <p className="font-mono text-[11px] text-base-500">
                CRAG · Self-RAG · LangGraph
              </p>
            </div>
          </div>

          <div className="flex items-center gap-2">
            {health && (
              <span className="hidden items-center gap-1.5 rounded-full border border-base-700 px-2.5 py-1 font-mono text-[11px] text-base-500 sm:flex">
                <Radio size={11} className="text-signal" />
                {health.llm_provider}
                {health.web_search_enabled && (
                  <span className="text-base-600"> · web ✓</span>
                )}
              </span>
            )}
            <button
              onClick={() => setIngestOpen(true)}
              className="flex items-center gap-1.5 rounded-lg border border-base-700 px-3 py-1.5 text-xs text-base-100 hover:border-signal/40 hover:text-signal transition-colors"
            >
              <UploadCloud size={13} />
              Ingest
            </button>
            <button
              onClick={() => setTraceOpen((v) => !v)}
              className="flex items-center gap-1.5 rounded-lg border border-base-700 px-3 py-1.5 text-xs text-base-100 hover:border-signal/40 hover:text-signal transition-colors lg:hidden"
            >
              <Activity size={13} />
              Trace
            </button>
          </div>
        </header>

        {/* Messages */}
        <div ref={scrollRef} className="flex-1 overflow-y-auto px-6 py-6">
          {messages.length === 0 ? (
            <div className="mx-auto flex h-full max-w-xl flex-col items-center justify-center text-center">
              <div className="mb-4 flex h-12 w-12 items-center justify-center rounded-2xl border border-signal/30 bg-signal/10">
                <Sparkles size={22} className="text-signal" />
              </div>
              <h2 className="mb-1.5 text-lg font-semibold text-base-100">
                Ask something. Watch it self-correct.
              </h2>
              <p className="mb-6 text-sm text-base-500">
                Every answer is retrieved, graded, and reflected on before it reaches you —
                falling back to live web search when the local knowledge is thin.
              </p>
              <div className="grid w-full gap-2">
                {SUGGESTED_PROMPTS.map((p) => (
                  <button
                    key={p}
                    onClick={() => runQuery(p)}
                    className="rounded-lg border border-base-700 bg-base-850 px-4 py-2.5 text-left text-sm text-base-100/80 hover:border-signal/30 hover:text-base-100 transition-colors"
                  >
                    {p}
                  </button>
                ))}
              </div>
            </div>
          ) : (
            <div className="mx-auto max-w-3xl space-y-5">
              {messages.map((m) => (
                <MessageBubble key={m.id} message={m} />
              ))}
            </div>
          )}
        </div>

        {/* Composer */}
        <div className="border-t border-base-700 px-6 py-4">
          <div className="mx-auto flex max-w-3xl items-end gap-2 rounded-2xl border border-base-700 bg-base-850 px-3 py-2 focus-within:border-signal/40">
            <textarea
              value={input}
              onChange={(e) => setInput(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === "Enter" && !e.shiftKey) {
                  e.preventDefault();
                  runQuery(input);
                }
              }}
              rows={1}
              placeholder="Ask a question…"
              className="max-h-32 flex-1 resize-none bg-transparent px-2 py-2 text-sm text-base-100 outline-none placeholder:text-base-600"
            />
            <button
              onClick={() => runQuery(input)}
              disabled={isSending || !input.trim()}
              className="flex h-9 w-9 shrink-0 items-center justify-center rounded-xl bg-signal text-base-950 disabled:opacity-40 hover:bg-signal-dim transition-colors"
            >
              <ArrowUp size={16} />
            </button>
          </div>
          <p className="mx-auto mt-2 max-w-3xl text-center font-mono text-[10px] text-base-600">
            Retrieval can fall back to live web search · answers pass a Self-RAG groundedness check
          </p>
        </div>
      </div>

      {/* Execution trace drawer */}
      <div className="hidden lg:block lg:w-96 lg:shrink-0" />
      <ExecutionGraph
        steps={liveSteps}
        open={traceOpen}
        onClose={() => setTraceOpen(false)}
      />

      <IngestModal open={ingestOpen} onClose={() => setIngestOpen(false)} />
    </div>
  );
}
