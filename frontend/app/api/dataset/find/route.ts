import { NextRequest, NextResponse } from "next/server";

export async function GET(request: NextRequest) {
  const backendUrl =
    process.env.BACKEND_URL ||
    process.env.NEXT_PUBLIC_API_URL ||
    "http://127.0.0.1:8000";

  try {
    const upstreamResponse = await fetch(
      `${backendUrl}/dataset/find${request.nextUrl.search}`,
      { cache: "no-store" }
    );
    const responseText = await upstreamResponse.text();

    try {
      return NextResponse.json(JSON.parse(responseText), {
        status: upstreamResponse.status,
      });
    } catch {
      console.error("[Dataset Find Proxy] Upstream response is not valid JSON.");
      return NextResponse.json(
        { error: "The dataset service returned an invalid response." },
        { status: 502 }
      );
    }
  } catch (error) {
    console.error("[Dataset Find Proxy] Error:", error);
    return NextResponse.json(
      { error: "Unable to reach the dataset service. Please try again." },
      { status: 502 }
    );
  }
}
