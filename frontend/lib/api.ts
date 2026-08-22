import type {
  ChatResponse,
  EvaluationResponse,
  IngestResponse,
} from "./types";

const API_BASE_URL =
  process.env.NEXT_PUBLIC_API_BASE_URL || "http://localhost:8000";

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
  const res = await fetch(`${API_BASE_URL}/api/chat`, {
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
  const res = await fetch(`${API_BASE_URL}/api/chat`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  return handle<ChatResponse>(res);
}

export async function createConversation(title?: string) {
  const res = await fetch(`${API_BASE_URL}/api/conversations`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ title }),
  });
  return handle<{ id: number }>(res);
}

export async function listConversations() {
  const res = await fetch(`${API_BASE_URL}/api/conversations`);
  return handle<Array<{ id: number; title: string; created_at: string }>>(res);
}

export async function getConversation(id: number) {
  const res = await fetch(`${API_BASE_URL}/api/conversations/${id}`);
  return handle<{ id: number; messages: Array<any> }>(res);
}

export async function deleteConversation(id: number) {
  const res = await fetch(`${API_BASE_URL}/api/conversations/${id}`, {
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
  const res = await fetch(`${API_BASE_URL}/api/ingest`, {
    method: "POST",
    body: form,
  });
  return handle<IngestResponse>(res);
}

export async function ingestFile(file: File): Promise<IngestResponse> {
  const form = new FormData();
  form.append("file", file);
  form.append("source_name", file.name);
  const res = await fetch(`${API_BASE_URL}/api/ingest`, {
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
  const res = await fetch(`${API_BASE_URL}/api/evaluate?${params.toString()}`);
  return handle<EvaluationResponse>(res);
}

export async function fetchHealth() {
  const res = await fetch(`${API_BASE_URL}/api/health`);
  return handle<{
    status: string;
    llm_provider: string;
    embedding_provider: string;
    web_search_enabled: boolean;
  }>(res);
}