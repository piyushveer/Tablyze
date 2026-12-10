import { NextRequest, NextResponse } from "next/server";

const backendBaseUrl =
  process.env.BACKEND_URL ||
  process.env.NEXT_PUBLIC_API_URL ||
  "http://127.0.0.1:8000";

export async function POST(request: NextRequest) {
  let body: unknown;
  try {
    body = await request.json();
  } catch {
    return NextResponse.json(
      { error: "Request body must be valid JSON." },
      { status: 400 }
    );
  }

  try {
    const response = await fetch(`${backendBaseUrl}/dataset/analytics`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
      cache: "no-store",
    });
    const text = await response.text();
    try {
      return NextResponse.json(JSON.parse(text), { status: response.status });
    } catch {
      console.error("[Analytics Proxy] Upstream response is not valid JSON.");
      return NextResponse.json(
        { error: "The analytics service returned an invalid response." },
        { status: 502 }
      );
    }
  } catch (error) {
    console.error("[Analytics Proxy] Error:", error);
    return NextResponse.json(
      { error: "Unable to reach the analytics service. Please try again." },
      { status: 502 }
    );
  }
}
