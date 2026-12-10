import { NextResponse } from "next/server";

const backendBaseUrl =
  process.env.BACKEND_URL ||
  process.env.NEXT_PUBLIC_API_URL ||
  "http://127.0.0.1:8000";

export async function GET() {
  try {
    const response = await fetch(`${backendBaseUrl}/dataset/cleaning/export`, {
      cache: "no-store",
    });
    const headers = new Headers();
    const contentType = response.headers.get("content-type");
    const disposition = response.headers.get("content-disposition");
    if (contentType) headers.set("content-type", contentType);
    if (disposition) headers.set("content-disposition", disposition);
    return new Response(response.body, { status: response.status, headers });
  } catch (error) {
    console.error("[Cleaning Export Proxy] Error:", error);
    return NextResponse.json(
      { error: "Unable to download the cleaned dataset." },
      { status: 502 }
    );
  }
}
