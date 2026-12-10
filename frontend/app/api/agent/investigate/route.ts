import { NextRequest, NextResponse } from "next/server";

const MAX_BODY_BYTES = 64 * 1024;
const MAX_CONVERSATION_MESSAGES = 20;
const MAX_CONVERSATION_MESSAGE_CHARS = 4_000;
const MAX_CONVERSATION_CONTEXT_CHARS = 12_000;

type ConversationMessage = {
  role: "user" | "assistant";
  content: string;
};

function isRecord(value: unknown): value is Record<string, unknown> {
  return Boolean(value) && typeof value === "object" && !Array.isArray(value);
}

function parseConversationHistory(value: unknown): ConversationMessage[] | null {
  if (!Array.isArray(value) || value.length > MAX_CONVERSATION_MESSAGES || value.length % 2 !== 0) {
    return null;
  }

  let totalChars = 0;
  const history: ConversationMessage[] = [];

  for (const [index, item] of value.entries()) {
    if (
      !isRecord(item) ||
      Object.keys(item).length !== 2 ||
      !("role" in item) ||
      !("content" in item)
    ) {
      return null;
    }

    const expectedRole = index % 2 === 0 ? "user" : "assistant";
    if (
      item.role !== expectedRole ||
      typeof item.content !== "string" ||
      !item.content.trim() ||
      item.content.length > MAX_CONVERSATION_MESSAGE_CHARS
    ) {
      return null;
    }

    totalChars += item.content.trim().length;
    if (totalChars > MAX_CONVERSATION_CONTEXT_CHARS) return null;

    history.push({ role: expectedRole, content: item.content.trim() });
  }

  return history;
}

export async function POST(request: NextRequest) {
  try {
    const contentLength = Number(request.headers.get("content-length"));
    if (Number.isFinite(contentLength) && contentLength > MAX_BODY_BYTES) {
      return NextResponse.json(
        { error: "The investigation request is too large.", code: "invalid_conversation_history" },
        { status: 413 }
      );
    }

    const bodyText = await request.text();
    if (new TextEncoder().encode(bodyText).byteLength > MAX_BODY_BYTES) {
      return NextResponse.json(
        { error: "The investigation request is too large.", code: "invalid_conversation_history" },
        { status: 413 }
      );
    }

    let parsed: unknown;
    try {
      parsed = JSON.parse(bodyText);
    } catch {
      return NextResponse.json(
        { error: "Request body must be valid JSON.", code: "invalid_question" },
        { status: 400 }
      );
    }

    const question = isRecord(parsed) && typeof parsed.question === "string"
      ? parsed.question.trim()
      : "";

    if (!question || question.length > 4_000) {
      return NextResponse.json(
        { error: "Question must contain between 1 and 4000 characters.", code: "invalid_question" },
        { status: 400 }
      );
    }

    const historyValue = isRecord(parsed) && "conversation_history" in parsed
      ? parsed.conversation_history
      : [];
    const conversationHistory = parseConversationHistory(historyValue);
    if (!conversationHistory) {
      return NextResponse.json(
        { error: "Conversation history is invalid or exceeds its size limit.", code: "invalid_conversation_history" },
        { status: 400 }
      );
    }

    const backendUrl =
      process.env.BACKEND_URL ||
      process.env.NEXT_PUBLIC_API_URL ||
      "http://127.0.0.1:8000";

    const controller = new AbortController();
    const timeoutId = setTimeout(() => controller.abort(), 120000);

    let upstreamResponse: Response;
    try {
      upstreamResponse = await fetch(`${backendUrl}/api/agent/investigate`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ question, conversation_history: conversationHistory }),
        signal: controller.signal,
      });
    } finally {
      clearTimeout(timeoutId);
    }

    const responseText = await upstreamResponse.text();

    try {
      const data = JSON.parse(responseText);
      return NextResponse.json(data, { status: upstreamResponse.status });
    } catch {
      console.error(
        "[Agent Proxy] Upstream response is not valid JSON:",
        responseText.substring(0, 200)
      );
      return NextResponse.json(
        {
          error: "The investigation service returned an invalid response.",
          code: "agent_failure",
        },
        { status: 502 }
      );
    }
  } catch (error) {
    console.error("[Agent Proxy] Error:", error);
    return NextResponse.json(
      {
        error: "Unable to reach the investigation service. Please try again.",
        code: "agent_failure",
      },
      { status: 502 }
    );
  }
}
