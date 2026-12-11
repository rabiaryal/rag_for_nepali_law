// Typed client for the FastAPI backend (see src/nepal_law_rag/api/schemas.py).

export type Language = "auto" | "ne" | "en";

export interface Citation {
  doc_id: string;
  law_name: string;
  law_name_en: string | null;
  section_number: string | null;
  page: number | null;
  source_url: string | null;
  snippet: string;
}

export interface ToolCall {
  name: string;
  args: Record<string, unknown>;
  n_results: number;
  ms: number;
}

export interface AskResponse {
  answer: string;
  citations: Citation[];
  language: string;
  refused: boolean;
  latency_ms: number;
  usage: { total_tokens: number; cost_usd: number };
  trace_id: string | null;
  experiment: string;
  route?: string | null;
  tool_calls?: ToolCall[];
  cached?: boolean;
}

export interface Health {
  status: string;
  qdrant_reachable: boolean;
  experiment: string;
  version: string;
}

// The first question after a restart loads the models, which can take minutes.
const ASK_TIMEOUT_MS = 300_000;

async function request<T>(path: string, init: RequestInit = {}, timeoutMs = 15_000): Promise<T> {
  let response: Response;
  try {
    response = await fetch(`/api${path}`, {
      ...init,
      headers: { "Content-Type": "application/json", ...init.headers },
      signal: AbortSignal.timeout(timeoutMs),
    });
  } catch (error) {
    if (error instanceof DOMException && error.name === "TimeoutError") {
      throw new Error("The request timed out. The server may still be loading its models.");
    }
    throw new Error("Cannot reach the API. Is it running on port 8000?");
  }

  if (!response.ok) {
    const body = await response.json().catch(() => null);
    const detail = typeof body?.detail === "string" ? body.detail : response.statusText;
    throw new Error(`${response.status}: ${detail}`);
  }
  return (await response.json()) as T;
}

export const getHealth = () => request<Health>("/health");

type StreamEvent =
  | { type: "token"; text: string }
  | { type: "done"; response: AskResponse }
  | { type: "error"; detail: string };

/** POST /ask/stream: calls onToken as text arrives, resolves with the final response. */
export async function askStream(
  question: string,
  language: Language,
  onToken: (text: string) => void,
): Promise<AskResponse> {
  let response: Response;
  try {
    response = await fetch("/api/ask/stream", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question, language }),
      signal: AbortSignal.timeout(ASK_TIMEOUT_MS),
    });
  } catch {
    throw new Error("Cannot reach the API, or it took too long to respond.");
  }
  if (!response.ok || !response.body) {
    throw new Error(`${response.status}: ${response.statusText}`);
  }

  const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
  let buffer = "";
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += value;
    // One JSON event per line; the last piece may be incomplete.
    const lines = buffer.split("\n");
    buffer = lines.pop() ?? "";
    for (const line of lines) {
      if (!line) continue;
      const event = JSON.parse(line) as StreamEvent;
      if (event.type === "token") onToken(event.text);
      else if (event.type === "error") throw new Error(event.detail);
      else return event.response;
    }
  }
  throw new Error("The connection closed before the answer was complete.");
}

export const sendFeedback = (traceId: string, score: 0 | 1) =>
  request<{ status: string }>("/feedback", {
    method: "POST",
    body: JSON.stringify({ trace_id: traceId, score }),
  });
