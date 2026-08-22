export type StepStatus = "running" | "done" | "warning" | "error";

export interface GraphStep {
  node: string;
  label: string;
  status: StepStatus;
  detail?: string | null;
}

export interface SourceDocument {
  content: string;
  source: string;
  score?: number | null;
  origin: "vectorstore" | "web";
}

export interface ChatResponse {
  answer: string;
  sources: SourceDocument[];
  steps: GraphStep[];
  used_web_search: boolean;
  self_rag_retries: number;
  hallucination_flagged: boolean;
}

export interface ChatMessage {
  id: string;
  role: "user" | "assistant";
  content: string;
  sources?: SourceDocument[];
  steps?: GraphStep[];
  usedWebSearch?: boolean;
  selfRagRetries?: number;
  hallucinationFlagged?: boolean;
  pending?: boolean;
}

export interface IngestResponse {
  chunks_added: number;
  source_name: string;
  total_vectors: number;
}

export interface Conversation {
  id: number;
  title?: string | null;
  created_at?: string | null;
}

export interface StoredMessage {
  id: number;
  conversation_id: number;
  role: "user" | "assistant";
  content: string;
  created_at?: string | null;
}

export interface EvaluationMetric {
  name: string;
  score: number;
  threshold: number;
  passed: boolean;
  reason?: string | null;
}

export interface EvaluationResponse {
  query: string;
  answer: string;
  metrics: EvaluationMetric[];
  overall_passed: boolean;
}
