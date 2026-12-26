"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { ArrowUp, Activity, UploadCloud, Radio, Sparkles, Trash2, Plus, RefreshCw, AlertTriangle, Menu, X } from "lucide-react";
import {
  API_BASE_URL,
  fetchHealth,
  listConversations,
  createConversation,
  getConversation,
  deleteConversation,
  streamChatQueryWithThread,
} from "@/lib/api";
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
  if (typeof crypto !== "undefined" && typeof crypto.randomUUID === "function") {
    return crypto.randomUUID();
  }
  return Math.random().toString(36).slice(2, 10);
}

export default function ChatInterface() {
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [conversations, setConversations] = useState<Conversation[]>([]);
  const [activeConversationId, setActiveConversationId] = useState<number | null>(null);
  const [input, setInput] = useState("");
  const [isSending, setIsSending] = useState(false);
  const [liveSteps, setLiveSteps] = useState<GraphStep[]>([]);
  const [sidebarOpen, setSidebarOpen] = useState(false);
  const [traceOpen, setTraceOpen] = useState(false);
  const [ingestOpen, setIngestOpen] = useState(false);
  const [backendStatus, setBackendStatus] = useState<"checking" | "connected" | "disconnected">("checking");
  const [backendError, setBackendError] = useState<string | null>(null);
  const [health, setHealth] = useState<{
    llm_provider: string;
    llm_configured?: boolean;
    web_search_enabled: boolean;
  } | null>(null);
  const scrollRef = useRef<HTMLDivElement>(null);
  const abortControllerRef = useRef<AbortController | null>(null);
  const requestTokenRef = useRef(0);

  const checkConnection = useCallback(async () => {
    setBackendStatus("checking");
    try {
      const h = await fetchHealth();
      setHealth({
        llm_provider: h.llm_provider,
        llm_configured: h.llm_configured,
        web_search_enabled: h.web_search_enabled,
      });
      setBackendStatus("connected");
      setBackendError(null);
      try {
        const rows = await listConversations();
        setConversations(rows);
      } catch {
        setConversations([]);
      }
    } catch (err) {
      setHealth(null);
      setBackendStatus("disconnected");
      setBackendError(
        err instanceof Error
          ? err.message
          : `Cannot reach backend at ${API_BASE_URL}.`
      );
    }
  }, []);

  useEffect(() => {
    checkConnection();
  }, [checkConnection]);

  useEffect(() => {
    scrollRef.current?.scrollTo({ top: scrollRef.current.scrollHeight, behavior: "smooth" });
  }, [messages]);

  const runQuery = async (query: string) => {
    if (!query.trim() || isSending) return;

    abortControllerRef.current?.abort();
    const controller = new AbortController();
    abortControllerRef.current = controller;
    const myToken = ++requestTokenRef.current;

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

    let receivedTokens = false;

    try {
      let threadId = activeConversationId;
      const cleanQuery = query.trim().replace(/\s+/g, " ");
      const autoTitle = cleanQuery.length > 48 ? `${cleanQuery.slice(0, 45)}...` : cleanQuery;
      const isConversational =
        /^\s*(hi|hii|hey|heya|hello|helo|yo|sup|good morning|good afternoon|good evening|greetings|ok|okay|k|kk|alright|alrighty|all right|sure|fine|cool|great|nice|awesome|perfect|got it|sounds good|understood|thanks|thank you|thx|ty|bye|goodbye|see you|np|no problem)[\s!.,]*$/i.test(
          query
        );

      if (threadId === null) {
        try {
          const title = (!isConversational && autoTitle) || "New Chat";
          const created = await createConversation(title);
          if (requestTokenRef.current !== myToken) return;
          threadId = created.id;
          setActiveConversationId(created.id);
          setConversations((prev) => [
            { id: created.id, title, created_at: new Date().toISOString() },
            ...prev,
          ]);
        } catch {
          // Proceed statelessly if conversation creation fails
        }
      } else if (!isConversational && autoTitle) {
        setConversations((prev) =>
          prev.map((c) =>
            c.id === threadId && (!c.title || c.title === "New Chat")
              ? { ...c, title: autoTitle }
              : c
          )
        );
      }

      await streamChatQueryWithThread(
        query,
        threadId ?? undefined,
        {
          onStep: (step) => {
            if (requestTokenRef.current !== myToken) return;
            setLiveSteps((prev) => {
              if (prev.length === 1 && prev[0].node === "retrieve" && prev[0].status === "running") {
                return [step];
              }
              return [...prev, step];
            });
          },
          onSources: (sources) => {
            if (requestTokenRef.current !== myToken) return;
            setMessages((prev) =>
              prev.map((m) => (m.id === pendingMsg.id ? { ...m, sources } : m))
            );
          },
          onToken: (token) => {
            if (requestTokenRef.current !== myToken) return;
            receivedTokens = true;
            setMessages((prev) =>
              prev.map((m) =>
                m.id === pendingMsg.id
                  ? { ...m, pending: false, content: m.content + token }
                  : m
              )
            );
          },
          onRetry: () => {
            if (requestTokenRef.current !== myToken) return;
            receivedTokens = false;
            setMessages((prev) =>
              prev.map((m) =>
                m.id === pendingMsg.id ? { ...m, pending: true, content: "" } : m
              )
            );
          },
          onDone: (result) => {
            if (requestTokenRef.current !== myToken) return;
            setBackendStatus("connected");
            setBackendError(null);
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
          },
        },
        controller.signal
      );
    } catch (err) {
      if (err instanceof DOMException && err.name === "AbortError") {
        return;
      }
      if (requestTokenRef.current !== myToken) {
        return;
      }
      const errMsg =
        err instanceof Error
          ? err.message
          : "Something went wrong reaching the backend.";
      setMessages((prev) =>
        prev.map((m) =>
          m.id === pendingMsg.id
            ? {
                ...m,
                pending: false,
                content: receivedTokens
                  ? `${m.content}\n\n_⚠️ Stream interrupted: ${errMsg}_`
                  : `⚠️ ${errMsg}`,
              }
            : m
        )
      );
      setLiveSteps((prev) => [
        ...prev,
        { node: "error", label: "Pipeline failed", status: "error", detail: errMsg },
      ]);
    } finally {
      if (requestTokenRef.current === myToken) {
        setIsSending(false);
      }
      if (abortControllerRef.current === controller) {
        abortControllerRef.current = null;
      }
    }
  };

  const handleNewChat = async () => {
    abortControllerRef.current?.abort();
    abortControllerRef.current = null;
    requestTokenRef.current += 1;
    setIsSending(false);
    try {
      const res = await createConversation("New Chat");
      setConversations((prev) => [{ id: res.id, title: "New Chat", created_at: new Date().toISOString() }, ...prev]);
      setActiveConversationId(res.id);
      setMessages([]);
      setLiveSteps([]);
      setBackendError(null);
    } catch (err) {
      setBackendError(err instanceof Error ? err.message : "Failed to create conversation.");
    }
  };

  const handleSelectConversation = async (id: number) => {
    abortControllerRef.current?.abort();
    abortControllerRef.current = null;
    const myToken = ++requestTokenRef.current;
    setIsSending(false);
    setActiveConversationId(id);
    setLiveSteps([]);
    try {
      const res = await getConversation(id);
      if (requestTokenRef.current !== myToken) return;
      const mapped: ChatMessage[] = res.messages.map((m: StoredMessage) => ({
        id: String(m.id),
        role: m.role,
        content: m.content,
      }));
      setMessages(mapped);
      setBackendError(null);
    } catch (err) {
      if (requestTokenRef.current !== myToken) return;
      setBackendError(err instanceof Error ? err.message : "Failed to load conversation messages.");
      setMessages([]);
    }
  };

  const handleDeleteConversation = async (id: number) => {
    if (activeConversationId === id) {
      abortControllerRef.current?.abort();
      abortControllerRef.current = null;
      requestTokenRef.current += 1;
      setIsSending(false);
    }
    try {
      await deleteConversation(id);
      setConversations((prev) => prev.filter((c) => c.id !== id));
      if (activeConversationId === id) {
        setActiveConversationId(null);
        setMessages([]);
        setLiveSteps([]);
      }
      setBackendError(null);
    } catch (err) {
      setBackendError(err instanceof Error ? err.message : "Failed to delete conversation.");
    }
  };

  return (
    <div className="flex h-screen h-dvh w-full overflow-hidden bg-base-950">
      {/* Mobile sidebar backdrop */}
      {sidebarOpen && (
        <div
          className="fixed inset-0 z-30 bg-black/60 backdrop-blur-sm lg:hidden"
          onClick={() => setSidebarOpen(false)}
        />
      )}

      {/* Left sidebar */}
      <aside
        className={`fixed inset-y-0 left-0 z-40 flex w-72 flex-col border-r border-base-700 bg-base-900 p-3 transition-transform duration-200 lg:static lg:translate-x-0 ${
          sidebarOpen ? "translate-x-0" : "-translate-x-full"
        }`}
      >
        <div className="mb-3 flex items-center justify-between">
          <h3 className="text-sm font-semibold text-base-100">Chats</h3>
          <div className="flex items-center gap-1">
            <button onClick={handleNewChat} title="New chat" className="rounded-md p-1 hover:bg-base-800">
              <Plus size={14} />
            </button>
            <button
              onClick={() => setSidebarOpen(false)}
              title="Close chats"
              className="rounded-md p-1 text-base-500 hover:bg-base-800 hover:text-base-100 lg:hidden"
            >
              <X size={14} />
            </button>
          </div>
        </div>
        <div className="flex-1 overflow-y-auto">
          {conversations.length === 0 && (
            <p className="text-sm text-base-500">No conversations yet</p>
          )}
          <ul className="space-y-2">
            {conversations.map((c) => (
              <li key={c.id} className="flex items-center justify-between">
                <button
                  onClick={() => {
                    handleSelectConversation(c.id);
                    setSidebarOpen(false);
                  }}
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
        <header className="flex items-center justify-between gap-2 border-b border-base-700 px-4 py-3 sm:px-6 sm:py-4">
          <div className="flex min-w-0 items-center gap-2.5 sm:gap-3">
            <button
              onClick={() => setSidebarOpen(true)}
              title="Open chats"
              className="rounded-lg border border-base-700 p-1.5 text-base-200 hover:border-signal/40 hover:text-signal lg:hidden"
            >
              <Menu size={16} />
            </button>
            <div className="flex h-8 w-8 shrink-0 items-center justify-center rounded-lg border border-signal/30 bg-signal/10">
              <Sparkles size={16} className="text-signal" />
            </div>
            <div className="min-w-0">
              <h1 className="truncate text-sm font-semibold text-base-100">
                Smart Self-Correcting AI (CRAG & Self-RAG)
              </h1>
              <p className="truncate font-mono text-[11px] text-base-500">
                CRAG · Self-RAG · LangGraph
              </p>
            </div>
          </div>

          <div className="flex items-center gap-2">
            {backendStatus === "connected" && health ? (
              <span className="hidden items-center gap-1.5 rounded-full border border-base-700 px-2.5 py-1 font-mono text-[11px] text-base-500 sm:flex">
                <Radio size={11} className="text-signal" />
                {health.llm_provider}
                {health.llm_configured === false && (
                  <span className="text-amber"> · key missing</span>
                )}
                {health.web_search_enabled && (
                  <span className="text-base-600"> · web ✓</span>
                )}
              </span>
            ) : (
              <button
                onClick={checkConnection}
                title="Retry backend connection"
                className="hidden items-center gap-1.5 rounded-full border border-rose/30 bg-rose/10 px-2.5 py-1 font-mono text-[11px] text-rose hover:bg-rose/20 transition-colors sm:flex"
              >
                <RefreshCw size={11} className={backendStatus === "checking" ? "animate-spin" : ""} />
                {backendStatus === "checking" ? "connecting…" : "backend offline"}
              </button>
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

        {backendStatus === "disconnected" && backendError && (
          <div className="flex items-center justify-between gap-3 border-b border-rose/30 bg-rose/10 px-6 py-2.5 text-xs text-rose">
            <div className="flex items-center gap-2">
              <AlertTriangle size={14} className="shrink-0" />
              <span>{backendError}</span>
            </div>
            <button
              onClick={checkConnection}
              className="flex shrink-0 items-center gap-1 rounded-md border border-rose/40 px-2.5 py-1 font-mono text-[11px] hover:bg-rose/20 transition-colors"
            >
              <RefreshCw size={11} />
              Retry
            </button>
          </div>
        )}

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
      {traceOpen && (
        <div
          className="fixed inset-0 z-30 bg-black/60 backdrop-blur-sm lg:hidden"
          onClick={() => setTraceOpen(false)}
        />
      )}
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
