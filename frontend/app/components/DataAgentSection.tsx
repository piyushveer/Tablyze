"use client";

import { useCallback, useEffect, useRef, useState, type FormEvent } from "react";
import SectionCard from "./SectionCard";
import {
  investigateDataset,
  MAX_CONVERSATION_MESSAGES,
  type ConversationMessage,
  type InvestigateResponse,
  InvestigateError,
} from "../lib/agent";

const SUGGESTIONS: { label: string; question: string }[] = [
  {
    label: "Summarize this file",
    question: "Summarize the key findings in the uploaded file and cite relevant evidence.",
  },
  {
    label: "What unusual patterns exist?",
    question: "What unusual patterns exist in this dataset?",
  },
  {
    label: "Which columns have the most missing data?",
    question: "Which columns have the most missing data?",
  },
  {
    label: "Are there strong correlations?",
    question: "Are there strong correlations between numeric variables?",
  },
];

type ChatMessage = {
  id: number;
  role: "user" | "assistant";
  content: string;
  investigation?: InvestigateResponse;
  error?: string;
};

function formatEvidenceValue(value: unknown): string {
  if (value === null || value === undefined) return "";
  if (typeof value === "string") return value;
  if (typeof value === "number" || typeof value === "boolean") return String(value);
  try {
    return JSON.stringify(value);
  } catch {
    return String(value);
  }
}

function InvestigationDetails({
  result,
}: {
  result: InvestigateResponse;
}) {
  return (
    <div className="mt-4 space-y-4 border-t border-gray-100 pt-4">
      <section>
        <h3 className="text-xs font-semibold uppercase tracking-wide text-gray-500">
          Evidence
        </h3>
        {result.evidence.length > 0 ? (
          <ul className="mt-2 list-disc space-y-1 pl-5 text-sm text-gray-700">
            {result.evidence.map((item, index) => {
              const valueText = formatEvidenceValue(item.value);
              return (
                <li key={`${item.source}-${index}`} className="rounded-lg bg-gray-50 px-3 py-2">
                  <p className="font-semibold text-gray-900">Finding {index + 1}:</p>
                  <p className="mt-0.5">{item.finding}</p>
                  <p className="mt-2 font-semibold text-gray-900">Evidence:</p>
                  <p className="mt-0.5">
                    {item.evidence ?? valueText ?? "Supported by the current dataset analysis."}
                  </p>
                </li>
              );
            })}
          </ul>
        ) : (
          <p className="mt-2 text-sm text-gray-500">No evidence items were returned.</p>
        )}
      </section>

      <section>
        <h3 className="text-xs font-semibold uppercase tracking-wide text-gray-500">
          Tools used
        </h3>
        {result.tools_used.length > 0 ? (
          <div className="mt-2 flex flex-wrap gap-2">
            {result.tools_used.map((tool) => (
              <span
                key={tool}
                className="inline-flex items-center rounded-md bg-gray-100 px-2.5 py-1 font-mono text-xs text-gray-800"
              >
                {tool}
              </span>
            ))}
          </div>
        ) : (
          <p className="mt-2 text-sm text-gray-500">No analysis tools were needed.</p>
        )}
      </section>

      {result.investigation?.length ? (
        <section>
          <h3 className="text-xs font-semibold uppercase tracking-wide text-gray-500">
            Investigation steps
          </h3>
          <ol className="mt-2 space-y-2 text-sm text-gray-700">
            {result.investigation.map((step, index) => (
              <li key={`${step.step}-${step.tool}`}>
                <span className="font-medium text-gray-900">
                  {index + 1}. {step.tool}
                </span>
                {step.reason ? <span className="text-gray-600"> — {step.reason}</span> : null}
                {step.error ? (
                  <p className="mt-1 text-xs text-amber-700">This analysis step did not complete.</p>
                ) : null}
              </li>
            ))}
          </ol>
        </section>
      ) : null}
    </div>
  );
}

export default function DataAgentSection({
  hasDataset,
}: {
  hasDataset: boolean;
}) {
  const [question, setQuestion] = useState("");
  const [isInvestigating, setIsInvestigating] = useState(false);
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const inFlightRef = useRef(false);
  const nextMessageIdRef = useRef(0);
  const latestMessageRef = useRef<HTMLDivElement>(null);

  const canSend = hasDataset && question.trim().length > 0 && !isInvestigating;

  useEffect(() => {
    latestMessageRef.current?.scrollIntoView({ behavior: "smooth", block: "end" });
  }, [messages, isInvestigating]);

  const sendQuestion = useCallback(
    async (suggestedQuestion?: string) => {
      const currentQuestion = (suggestedQuestion ?? question).trim();
      if (!hasDataset || !currentQuestion || inFlightRef.current) return;

      inFlightRef.current = true;
      setIsInvestigating(true);
      setQuestion("");

      const userMessageId = ++nextMessageIdRef.current;
      setMessages((current) => [
        ...current,
        { id: userMessageId, role: "user", content: currentQuestion },
      ]);

      const conversationHistory: ConversationMessage[] = messages
        .filter((message) => !message.error)
        .map(({ role, content }) => ({ role, content }))
        .slice(-MAX_CONVERSATION_MESSAGES);

      try {
        const result = await investigateDataset(currentQuestion, conversationHistory);
        const assistantMessageId = ++nextMessageIdRef.current;
        setMessages((current) => [
          ...current,
          {
            id: assistantMessageId,
            role: "assistant",
            content: result.answer,
            investigation: result,
          },
        ]);
      } catch (error) {
        const message =
          error instanceof InvestigateError
            ? error.message
            : "Something went wrong while investigating the dataset. Please try again.";
        setMessages((current) =>
          current.map((item) =>
            item.id === userMessageId ? { ...item, error: message } : item
          )
        );
      } finally {
        setIsInvestigating(false);
        inFlightRef.current = false;
      }
    },
    [hasDataset, messages, question]
  );

  const handleSubmit = (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    void sendQuestion();
  };

  const clearConversation = () => {
    if (inFlightRef.current) return;
    setMessages([]);
    setQuestion("");
  };

  return (
    <div className="mt-6">
      <SectionCard
        title="Data Agent"
        subtitle="Ask follow-up questions about your uploaded data"
      >
        {!hasDataset ? (
          <p className="text-sm text-gray-600">Upload a CSV or PDF to start an investigation.</p>
        ) : (
          <p className="text-sm text-gray-600">
            Ask a question, then continue the conversation. Answers use current dataset
            analysis and extracted PDF text where available.
          </p>
        )}

        <div className="mt-4 flex items-center justify-between gap-3">
          <p className="text-xs text-gray-500" aria-live="polite">
            {messages.filter((message) => message.role === "user" && !message.error).length > 0
              ? "Conversation context is limited to the latest 10 exchanges."
              : ""}
          </p>
          <button
            type="button"
            onClick={clearConversation}
            disabled={messages.length === 0 || isInvestigating}
            className="rounded-lg px-3 py-1.5 text-xs font-medium text-gray-600 transition-colors hover:bg-gray-100 hover:text-gray-900 disabled:cursor-not-allowed disabled:opacity-40"
          >
            Clear conversation
          </button>
        </div>

        <div
          className="mt-3 max-h-[28rem] space-y-4 overflow-y-auto rounded-xl border border-gray-100 bg-gray-50/70 p-3 sm:p-4"
          role="log"
          aria-label="Data Agent conversation"
          aria-live="polite"
          aria-relevant="additions text"
        >
          {messages.length === 0 ? (
            <p className="py-6 text-center text-sm text-gray-500">
              Your questions and answers will appear here.
            </p>
          ) : (
            messages.map((message) => (
              <div
                key={message.id}
                className={`flex ${message.role === "user" ? "justify-end" : "justify-start"}`}
              >
                <div
                  className={`w-full max-w-[90%] rounded-2xl px-4 py-3 shadow-sm sm:max-w-[85%] ${
                    message.role === "user"
                      ? "bg-gray-900 text-white"
                      : "border border-gray-200 bg-white text-gray-800"
                  }`}
                >
                  <p
                    className={`mb-1 text-[11px] font-semibold uppercase tracking-wide ${
                      message.role === "user" ? "text-gray-300" : "text-gray-500"
                    }`}
                  >
                    {message.role === "user" ? "You" : "Tablyze"}
                  </p>
                  <p className="whitespace-pre-wrap text-sm leading-relaxed">
                    {message.content}
                  </p>
                  {message.error ? (
                    <p className="mt-2 text-sm text-red-200" role="alert">
                      {message.error}
                    </p>
                  ) : null}
                  {message.investigation ? (
                    <InvestigationDetails result={message.investigation} />
                  ) : null}
                </div>
              </div>
            ))
          )}

          {isInvestigating ? (
            <div className="flex justify-start" role="status" aria-label="Analyzing dataset">
              <div className="inline-flex items-center gap-2 rounded-2xl border border-gray-200 bg-white px-4 py-3 text-sm text-gray-600 shadow-sm">
                <span className="h-2 w-2 animate-pulse rounded-full bg-gray-500" />
                Analyzing the dataset…
              </div>
            </div>
          ) : null}
          <div ref={latestMessageRef} />
        </div>

        {hasDataset ? (
          <div className="mt-4 flex flex-wrap gap-2">
            {SUGGESTIONS.map((suggestion) => (
              <button
                key={suggestion.question}
                type="button"
                disabled={isInvestigating}
                onClick={() => void sendQuestion(suggestion.question)}
                className="rounded-full border border-gray-200 bg-white px-3 py-1.5 text-xs font-medium text-gray-700 transition-colors hover:border-gray-300 hover:bg-gray-100 disabled:cursor-not-allowed disabled:opacity-50"
              >
                {suggestion.label}
              </button>
            ))}
          </div>
        ) : null}

        <form onSubmit={handleSubmit} className="mt-4 flex gap-2">
          <label className="sr-only" htmlFor="data-agent-question">
            Ask a question about your dataset
          </label>
          <input
            id="data-agent-question"
            type="text"
            maxLength={4000}
            value={question}
            onChange={(event) => setQuestion(event.target.value)}
            disabled={!hasDataset || isInvestigating}
            placeholder="Ask a question or follow up on a finding…"
            className="min-w-0 flex-1 rounded-xl border border-gray-300 bg-white px-4 py-3 text-sm text-gray-900 shadow-sm placeholder:text-gray-400 focus:border-gray-900 focus:outline-none focus:ring-2 focus:ring-gray-900/20 disabled:cursor-not-allowed disabled:bg-gray-50 disabled:text-gray-500"
          />
          <button
            type="submit"
            disabled={!canSend}
            className={`inline-flex shrink-0 items-center justify-center gap-2 rounded-xl px-5 py-3 text-sm font-semibold shadow-sm transition-colors focus:outline-none focus-visible:ring-2 focus-visible:ring-gray-900 focus-visible:ring-offset-2 ${
              !canSend
                ? "cursor-not-allowed bg-gray-300 text-gray-500 shadow-none"
                : "bg-gray-900 text-white hover:bg-gray-800"
            }`}
          >
            Send
          </button>
        </form>
      </SectionCard>
    </div>
  );
}
