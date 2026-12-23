import type {
  ChatResponse,
  EvaluationResponse,
  GraphStep,
  IngestResponse,
  SourceDocument,
} from "./types";

export const API_BASE_URL = (
  process.env.NEXT_PUBLIC_API_BASE_URL || "http://localhost:8000"
).replace(/\/+$/, "");

async function request(url: string, init?: RequestInit): Promise<Response> {
  try {
    return await fetch(url, init);
  } catch (err) {
    const msg = err instanceof Error ? err.message : "Network error";
    throw new Error(
      `Cannot reach backend at ${API_BASE_URL} (${msg}). Make sure the FastAPI server is running.`
    );
  }
}

async function handle<T>(res: Response): Promise<T> {
  if (!res.ok) {
    let detail = res.statusText;
    try {
      const body = await res.json();
      detail = body.detail || detail;
    } catch {
      // ignore
    }
    throw new Error(detail);
  }
  return res.json() as Promise<T>;
}

export async function sendChatQuery(query: string): Promise<ChatResponse> {
  const res = await request(`${API_BASE_URL}/api/chat`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ query }),
  });
  return handle<ChatResponse>(res);
}

export async function sendChatQueryWithThread(
  query: string,
  threadId?: number
): Promise<ChatResponse> {
  const body: any = { query };
  if (threadId !== undefined && threadId !== null) body.thread_id = String(threadId);
  const res = await request(`${API_BASE_URL}/api/chat`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  return handle<ChatResponse>(res);
}

export interface StreamCallbacks {
  onStep?: (step: GraphStep) => void;
  onSources?: (sources: SourceDocument[]) => void;
  onToken?: (token: string) => void;
  onRetry?: (retryCount: number) => void;
  onDone?: (response: ChatResponse) => void;
}

export async function streamChatQueryWithThread(
  query: string,
  threadId: number | undefined,
  callbacks: StreamCallbacks,
  signal?: AbortSignal
): Promise<void> {
  const body: Record<string, string> = { query };
  if (threadId !== undefined && threadId !== null) {
    body.thread_id = String(threadId);
  }
  const res = await request(`${API_BASE_URL}/api/chat/stream`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
    signal,
  });

  if (!res.ok) {
    let detail = res.statusText;
    try {
      const errBody = await res.json();
      detail = errBody.detail || detail;
    } catch {
      // ignore
    }
    throw new Error(detail);
  }

  if (!res.body) {
    throw new Error("Streaming response body is unavailable.");
  }

  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";

  const processEventBlock = (block: string) => {
    const lines = block.replace(/\r\n/g, "\n").split("\n");
    let eventName = "message";
    const dataLines: string[] = [];
    for (const line of lines) {
      if (line.startsWith("event:")) {
        eventName = line.slice(6).trim();
      } else if (line.startsWith("data:")) {
        dataLines.push(line.slice(5).trim());
      }
    }
    if (dataLines.length === 0) return;
    const payload = JSON.parse(dataLines.join("\n"));

    if (eventName === "step") {
      callbacks.onStep?.(payload as GraphStep);
    } else if (eventName === "sources") {
      callbacks.onSources?.(payload as SourceDocument[]);
    } else if (eventName === "token") {
      callbacks.onToken?.(payload.token as string);
    } else if (eventName === "retry") {
      callbacks.onRetry?.(payload.retry_count as number);
    } else if (eventName === "done") {
      callbacks.onDone?.(payload as ChatResponse);
    } else if (eventName === "error") {
      throw new Error(payload.detail || "Streaming pipeline failed.");
    }
  };

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    const normalized = buffer.replace(/\r\n/g, "\n");
    const parts = normalized.split("\n\n");
    buffer = parts.pop() ?? "";
    for (const part of parts) {
      if (part.trim()) processEventBlock(part);
    }
  }

  if (buffer.trim()) {
    processEventBlock(buffer);
  }
}

export async function createConversation(title?: string) {
  const res = await request(`${API_BASE_URL}/api/conversations`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ title }),
  });
  return handle<{ id: number }>(res);
}

export async function listConversations() {
  const res = await request(`${API_BASE_URL}/api/conversations`);
  return handle<Array<{ id: number; title: string; created_at: string }>>(res);
}

export async function getConversation(id: number) {
  const res = await request(`${API_BASE_URL}/api/conversations/${id}`);
  return handle<{ id: number; messages: Array<any> }>(res);
}

export async function deleteConversation(id: number) {
  const res = await request(`${API_BASE_URL}/api/conversations/${id}`, {
    method: "DELETE",
  });
  return handle<{ status: string }>(res);
}

export async function ingestText(
  text: string,
  sourceName: string
): Promise<IngestResponse> {
  const form = new FormData();
  form.append("text", text);
  form.append("source_name", sourceName);
  const res = await request(`${API_BASE_URL}/api/ingest`, {
    method: "POST",
    body: form,
  });
  return handle<IngestResponse>(res);
}

export async function ingestFile(
  file: File,
  sourceName?: string
): Promise<IngestResponse> {
  const form = new FormData();
  form.append("file", file);
  form.append("source_name", sourceName?.trim() || file.name);
  const res = await request(`${API_BASE_URL}/api/ingest`, {
    method: "POST",
    body: form,
  });
  return handle<IngestResponse>(res);
}

export async function fetchEvaluation(
  query?: string,
  answer?: string
): Promise<EvaluationResponse> {
  const params = new URLSearchParams();
  if (query) params.set("query", query);
  if (answer) params.set("answer", answer);
  const res = await request(`${API_BASE_URL}/api/evaluate?${params.toString()}`);
  return handle<EvaluationResponse>(res);
}

export async function fetchHealth() {
  const res = await request(`${API_BASE_URL}/api/health`);
  return handle<{
    status: string;
    llm_provider: string;
    llm_configured?: boolean;
    embedding_provider: string;
    web_search_enabled: boolean;
  }>(res);
}