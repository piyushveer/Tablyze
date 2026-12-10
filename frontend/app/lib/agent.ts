export type AgentEvidence = {
  finding: string;
  evidence?: string;
  source: string;
  value: unknown;
};

export type InvestigationStep = {
  step: number;
  tool: string;
  reason: string;
  summary: string;
  error?: string;
};

export type ConversationMessage = {
  role: "user" | "assistant";
  content: string;
};

export type InvestigateResponse = {
  question: string;
  answer: string;
  evidence: AgentEvidence[];
  tools_used: string[];
  investigation?: InvestigationStep[];
};

export type AgentErrorCode =
  | "no_dataset"
  | "invalid_question"
  | "llm_unavailable"
  | "llm_rate_limited"
  | "agent_failure"
  | "tool_failure"
  | "invalid_conversation_history"
  | "unknown";

export const MAX_CONVERSATION_MESSAGES = 20;
const MAX_CONVERSATION_MESSAGE_CHARS = 4_000;
const MAX_CONVERSATION_CONTEXT_CHARS = 12_000;

export class InvestigateError extends Error {
  readonly code: AgentErrorCode;

  constructor(message: string, code: AgentErrorCode) {
    super(message);
    this.name = "InvestigateError";
    this.code = code;
  }
}

const ERROR_MESSAGES: Record<string, string> = {
  no_dataset:
    "No dataset is loaded on the server. Upload your CSV or PDF again, then investigate.",
  invalid_question: "Enter a question before investigating.",
  invalid_conversation_history:
    "The conversation history is invalid or too long. Clear the conversation and try again.",
  llm_unavailable:
    "The analysis assistant is unavailable. Check the configured LLM provider and API key, then try again.",
  llm_rate_limited:
    "The AI provider is temporarily at its token limit. Wait for the rate limit window to clear, then try again.",
  agent_failure: "The investigation could not be completed. Please try again.",
  tool_failure:
    "A dataset analysis step failed during investigation. Try a narrower question or re-upload your file.",
};

function normalizeErrorCode(raw: unknown): AgentErrorCode {
  const code = typeof raw === "string" ? raw : "unknown";
  if (
    code === "no_dataset" ||
    code === "invalid_question" ||
    code === "llm_unavailable" ||
    code === "llm_rate_limited" ||
    code === "agent_failure" ||
    code === "tool_failure" ||
    code === "invalid_conversation_history"
  ) {
    return code;
  }
  return "unknown";
}

function messageForCode(code: AgentErrorCode): string {
  if (code !== "unknown" && ERROR_MESSAGES[code]) {
    return ERROR_MESSAGES[code];
  }
  return "Something went wrong while investigating the dataset. Please try again.";
}

function parseSuccessPayload(data: unknown): InvestigateResponse {
  if (!data || typeof data !== "object") {
    throw new InvestigateError("Invalid response from the server.", "unknown");
  }
  const record = data as Record<string, unknown>;
  const question = record.question;
  const answer = record.answer;
  if (typeof question !== "string" || typeof answer !== "string") {
    throw new InvestigateError("Invalid response from the server.", "unknown");
  }

  const evidenceRaw = record.evidence;
  const evidence: AgentEvidence[] = Array.isArray(evidenceRaw)
    ? evidenceRaw
        .filter(
          (item): item is Record<string, unknown> =>
            Boolean(item) && typeof item === "object"
        )
        .map((item) => ({
          finding: String(item.finding ?? ""),
          evidence: typeof item.evidence === "string" ? item.evidence : undefined,
          source: String(item.source ?? ""),
          value: item.value,
        }))
        .filter((item) => item.finding && item.source)
    : [];

  const toolsRaw = record.tools_used;
  const tools_used = Array.isArray(toolsRaw)
    ? toolsRaw.filter((t): t is string => typeof t === "string" && t.length > 0)
    : [];
  const traceRaw = record.investigation;
  const investigation = Array.isArray(traceRaw)
    ? traceRaw
        .filter(
          (item): item is Record<string, unknown> =>
            Boolean(item) && typeof item === "object"
        )
        .map((item, index) => ({
          step: Number(item.step ?? index + 1),
          tool: String(item.tool ?? ""),
          reason: String(item.reason ?? ""),
          summary: String(item.summary ?? ""),
          error: typeof item.error === "string" ? item.error : undefined,
        }))
        .filter((item) => Number.isInteger(item.step) && item.tool.length > 0)
    : undefined;

  return {
    question,
    answer,
    evidence,
    tools_used,
    investigation,
  };
}

function limitConversationHistory(
  history: ConversationMessage[]
): ConversationMessage[] | null {
  if (!Array.isArray(history) || history.length % 2 !== 0) return null;

  const recent = history.slice(-MAX_CONVERSATION_MESSAGES);
  const bounded: ConversationMessage[] = [];
  let totalChars = 0;

  for (let index = recent.length - 2; index >= 0; index -= 2) {
    const userMessage = recent[index];
    const assistantMessage = recent[index + 1];
    if (
      userMessage.role !== "user" ||
      assistantMessage.role !== "assistant" ||
      !userMessage.content.trim() ||
      !assistantMessage.content.trim()
    ) {
      return null;
    }

    const userContent = userMessage.content.trim();
    const assistantContent = assistantMessage.content.trim();
    if (
      userContent.length > MAX_CONVERSATION_MESSAGE_CHARS ||
      assistantContent.length > MAX_CONVERSATION_MESSAGE_CHARS
    ) {
      continue;
    }

    const exchangeChars = userContent.length + assistantContent.length;
    if (totalChars + exchangeChars > MAX_CONVERSATION_CONTEXT_CHARS) continue;

    totalChars += exchangeChars;
    bounded.unshift(
      { role: "user", content: userContent },
      { role: "assistant", content: assistantContent }
    );
  }

  return bounded;
}

export async function investigateDataset(
  question: string,
  conversationHistory: ConversationMessage[] = []
): Promise<InvestigateResponse> {
  const trimmed = question.trim();
  if (!trimmed) {
    throw new InvestigateError(ERROR_MESSAGES.invalid_question, "invalid_question");
  }
  if (trimmed.length > 4_000) {
    throw new InvestigateError(
      "Questions must be 4000 characters or fewer.",
      "invalid_question"
    );
  }
  const boundedConversationHistory =
    limitConversationHistory(conversationHistory);
  if (!boundedConversationHistory) {
    throw new InvestigateError(
      ERROR_MESSAGES.invalid_conversation_history,
      "invalid_conversation_history"
    );
  }

  let response: Response;
  try {
    response = await fetch("/api/agent/investigate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        question: trimmed,
        conversation_history: boundedConversationHistory,
      }),
    });
  } catch {
    throw new InvestigateError(
      "Unable to reach the investigation service. Check your network and try again.",
      "unknown"
    );
  }

  let data: unknown;
  try {
    data = await response.json();
  } catch {
    throw new InvestigateError("Invalid response from the server.", "unknown");
  }

  if (!response.ok) {
    const record =
      data && typeof data === "object" ? (data as Record<string, unknown>) : {};
    const code = normalizeErrorCode(record.code);
    throw new InvestigateError(messageForCode(code), code);
  }

  return parseSuccessPayload(data);
}
