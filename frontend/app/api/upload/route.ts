import { NextRequest, NextResponse } from "next/server";

function isRecord(value: unknown): value is Record<string, unknown> {
  return value !== null && typeof value === "object" && !Array.isArray(value);
}

export async function POST(request: NextRequest) {
  try {
    const formData = await request.formData();
    const mode = formData.get("mode");
    const uploadedFile = formData.get("file");
    let path = "/upload";
    let body: BodyInit;
    const headers: Record<string, string> = {};

    if (mode === "image-confirm" || mode === "image-cancel") {
      const previewId = formData.get("preview_id");
      if (typeof previewId !== "string" || !previewId) {
        return NextResponse.json(
          { error: "The image preview is no longer available. Upload it again." },
          { status: 400 }
        );
      }
      path = `/upload/image/${mode === "image-confirm" ? "confirm" : "cancel"}`;
      headers["Content-Type"] = "application/json";
      body = JSON.stringify({ preview_id: previewId });
    } else {
      if (!(uploadedFile instanceof File)) {
        return NextResponse.json(
          { error: "No CSV, PDF, or image file was provided for upload." },
          { status: 400 }
        );
      }
      if (uploadedFile.size > 10 * 1024 * 1024) {
        return NextResponse.json(
          { error: "Files must be 10 MB or smaller." },
          { status: 413 }
        );
      }

      const extension = uploadedFile.name.toLowerCase().split(".").pop();
      if (mode === "image-preview") {
        if (!["png", "jpg", "jpeg"].includes(extension || "")) {
          return NextResponse.json(
            { error: "Please choose a PNG, JPG, or JPEG image." },
            { status: 400 }
          );
        }
        path = "/upload/image/preview";
      } else if (extension !== "csv" && extension !== "pdf") {
        return NextResponse.json(
          { error: "Please choose a valid CSV or PDF file." },
          { status: 400 }
        );
      }

      const backendFormData = new FormData();
      backendFormData.append("file", uploadedFile, uploadedFile.name);
      body = backendFormData;
    }

    // Determine the backend URL.
    // In production (Vercel), set BACKEND_URL or NEXT_PUBLIC_API_URL
    // to the deployed backend URL, e.g. https://tablyze-cssx.vercel.app
    const backendUrl =
      process.env.BACKEND_URL ||
      process.env.NEXT_PUBLIC_API_URL ||
      "http://127.0.0.1:8000";

    console.log(`[Upload Proxy] Forwarding to backend: ${backendUrl}${path}`);

    const controller = new AbortController();
    const timeoutId = setTimeout(() => controller.abort(), 60000); // 60s timeout

    let upstreamResponse: Response;
    try {
      upstreamResponse = await fetch(`${backendUrl}${path}`, {
        method: "POST",
        headers,
        body,
        signal: controller.signal,
      });
    } finally {
      clearTimeout(timeoutId);
    }

    const responseText = await upstreamResponse.text();

    console.log(`[Upload Proxy] Backend responded with status ${upstreamResponse.status}.`);

    let data: unknown;
    try {
      data = JSON.parse(responseText);
    } catch {
      if (upstreamResponse.ok) {
        throw new Error("The analysis service returned an invalid response.");
      }
      console.error("[Upload Proxy] Upstream response is not valid JSON:", responseText);
      return NextResponse.json(
        { error: typeof responseText === "string" ? responseText : String(responseText) },
        { status: upstreamResponse.status }
      );
    }

    if (!upstreamResponse.ok) {
      return NextResponse.json(data, { status: upstreamResponse.status });
    }

    if (!isRecord(data)) {
      console.error("[Upload Proxy] Backend returned an invalid analysis payload.");
      return NextResponse.json(
        { error: "The analysis service returned an invalid response." },
        { status: 502 }
      );
    }

    return NextResponse.json(data);
  } catch (error) {
    console.error("[Upload Proxy] Error:", error);
    const message =
      error instanceof Error
        ? error.message
        : "Unable to proxy the upload request to the backend.";
    return NextResponse.json({ error: message }, { status: 502 });
  }
}
