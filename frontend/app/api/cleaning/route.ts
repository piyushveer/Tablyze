import { NextRequest, NextResponse } from "next/server";

const backendBaseUrl =
  process.env.BACKEND_URL ||
  process.env.NEXT_PUBLIC_API_URL ||
  "http://127.0.0.1:8000";

function isRecord(value: unknown): value is Record<string, unknown> {
  return value !== null && typeof value === "object" && !Array.isArray(value);
}

async function jsonResponse(response: Response) {
  const text = await response.text();
  try {
    return NextResponse.json(JSON.parse(text), { status: response.status });
  } catch {
    console.error("[Cleaning Proxy] Upstream response is not valid JSON.");
    return NextResponse.json(
      { error: "The cleaning service returned an invalid response." },
      { status: 502 }
    );
  }
}

export async function GET() {
  try {
    const response = await fetch(`${backendBaseUrl}/dataset/cleaning`, {
      cache: "no-store",
    });
    return await jsonResponse(response);
  } catch (error) {
    console.error("[Cleaning Proxy] Error:", error);
    return NextResponse.json(
      { error: "Unable to reach the cleaning service. Please try again." },
      { status: 502 }
    );
  }
}

export async function POST(request: NextRequest) {
  let body: Record<string, unknown>;
  try {
    const parsed: unknown = await request.json();
    if (!isRecord(parsed)) {
      return NextResponse.json({ error: "A cleaning request is required." }, { status: 400 });
    }
    body = parsed;
  } catch {
    return NextResponse.json({ error: "Request body must be valid JSON." }, { status: 400 });
  }

  const action = body.action;
  const paths: Record<string, string> = {
    preview: "preview",
    apply: "apply",
    undo: "undo",
    reset: "reset",
  };
  if (
    typeof action !== "string" ||
    !Object.prototype.hasOwnProperty.call(paths, action)
  ) {
    return NextResponse.json({ error: "Choose a valid cleaning action." }, { status: 400 });
  }
  const payload = { ...body };
  delete payload.action;

  try {
    const response = await fetch(
      `${backendBaseUrl}/dataset/cleaning/${paths[action]}`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
        cache: "no-store",
      }
    );
    return await jsonResponse(response);
  } catch (error) {
    console.error("[Cleaning Proxy] Error:", error);
    return NextResponse.json(
      { error: "Unable to reach the cleaning service. Please try again." },
      { status: 502 }
    );
  }
}
