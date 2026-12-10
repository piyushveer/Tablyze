import os
import io
import sys
import logging
from pathlib import Path

# Ensure the backend directory is in sys.path for serverless and nested imports
BACKEND_DIR = Path(__file__).resolve().parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from dotenv import load_dotenv

load_dotenv(dotenv_path=BACKEND_DIR / ".env", override=False)

from fastapi import FastAPI, UploadFile, File
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from starlette.concurrency import run_in_threadpool
import pandas as pd
from pydantic import BaseModel, Field
from cache import RedisCache
from analysis import analyze_dataframe, normalize_missing_values
from persistence import (
    SupabaseConfigurationError,
    SupabasePersistenceError,
    persist_dataset_analysis,
)
from agent.agent import AgentError, investigate
from agent.state import dataset_store
from pdf_processing import PDFProcessingError, extract_pdf

# Configure structured logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

_groq_key = os.getenv("GROQ_API_KEY", "")
logger.info(
    "LLM configuration: provider=%s model=%s groq_api_key_present=%s groq_api_key_length=%d",
    os.getenv("LLM_PROVIDER", "<unset>"),
    os.getenv("LLM_MODEL", "llama3.2"),
    bool(_groq_key),
    len(_groq_key),
)
del _groq_key

# ---------------------------------------------------------------------------
# Initialise the Redis cache (fails gracefully if Redis is unavailable)
# ---------------------------------------------------------------------------
cache = RedisCache()

# ---------------------------------------------------------------------------
# CORS Configuration
# Dynamically read allowed origins from env var, or use sensible defaults.
# For Vercel, set CORS_ORIGINS in the backend Dashboard to your frontend URL.
# ---------------------------------------------------------------------------
cors_origins_str = os.getenv(
    "CORS_ORIGINS",
    "http://localhost:3000,https://tablyze.vercel.app,https://tablyze-cssx.vercel.app,https://tablyze-3qkp.vercel.app"
)
allowed_origins = [origin.strip() for origin in cors_origins_str.split(",") if origin.strip()]
logger.info("CORS allowed origins: %s", allowed_origins)

app = FastAPI()
MAX_UPLOAD_BYTES = 10 * 1024 * 1024
UPLOAD_CACHE_ENABLED = False

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class InvestigateRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=4000)


@app.get("/")
def home():
    return {"status": "backend running"}


@app.get("/debug/env")
def debug_env():
    """Diagnostic endpoint to check runtime environment (safe, no secrets leaked)."""
    if os.getenv("VERCEL_ENV") == "production" or os.getenv("NODE_ENV") == "production":
        return JSONResponse(content={"error": "Not found"}, status_code=404)

    return {
        "redis_available": cache.available,
        "redis_url_set": bool(os.getenv("REDIS_URL")),
        "cors_origins": allowed_origins,
        "python_version": os.sys.version,
        "dataset_loaded": dataset_store.has_dataset(),
        "llm_provider": os.getenv("LLM_PROVIDER", "<unset>"),
    }


@app.post("/upload")
async def upload(file: UploadFile = File(...)):
    try:
        if not file.filename:
            return JSONResponse(
                content={"error": "Please upload a CSV or PDF file."},
                status_code=400,
            )

        extension = Path(file.filename).suffix.lower()
        if extension not in {".csv", ".pdf"}:
            return JSONResponse(
                content={"error": "Please upload a CSV or PDF file."},
                status_code=400,
            )
        is_pdf = extension == ".pdf"
        file_type = "PDF" if is_pdf else "CSV"

        # Read the upload in bounded chunks so oversized files are rejected early.
        chunks = []
        total_bytes = 0
        while chunk := await file.read(1024 * 1024):
            total_bytes += len(chunk)
            if total_bytes > MAX_UPLOAD_BYTES:
                return JSONResponse(
                    content={"error": f"{file_type} files must be 10 MB or smaller."},
                    status_code=413,
                )
            chunks.append(chunk)

        file_bytes = b"".join(chunks)
        if len(file_bytes) > MAX_UPLOAD_BYTES:
            return JSONResponse(
                content={"error": f"{file_type} files must be 10 MB or smaller."},
                status_code=413,
            )

        # ------------------------------------------------------------------
        # Try fetching cached analysis results for this exact CSV content.
        # ------------------------------------------------------------------
        if UPLOAD_CACHE_ENABLED and not is_pdf:
            try:
                cached = cache.get(file_bytes)
            except Exception as exc:
                logger.warning("Cache lookup failed — proceeding with analysis: %s", exc)
                cached = None

            if cached is not None:
                logger.info("Cache HIT — returning cached analysis")
                dataset_store.set_dataset(
                    normalize_missing_values(pd.read_csv(io.BytesIO(file_bytes))),
                    file.filename,
                )
                report_url = await run_in_threadpool(
                    persist_dataset_analysis,
                    file.filename,
                    file_bytes,
                    cached,
                )
                return {**cached, "report_url": report_url}

            logger.info("Cache MISS — performing fresh analysis")

        document_context = None
        pdf_metadata = None
        if is_pdf:
            try:
                extraction = await run_in_threadpool(extract_pdf, file_bytes)
            except PDFProcessingError as exc:
                return JSONResponse(
                    content={"error": str(exc)},
                    status_code=exc.status_code,
                )
            df = extraction.dataframe
            document_context = extraction.document_text
            pdf_metadata = {
                "pages": extraction.page_count,
                "tables_found": extraction.table_count,
                "ocr_pages": extraction.ocr_pages,
                "dataframe_source": extraction.dataframe_source,
            }
        else:
            try:
                df = pd.read_csv(io.BytesIO(file_bytes))
            except (pd.errors.EmptyDataError, pd.errors.ParserError, UnicodeDecodeError) as exc:
                return JSONResponse(
                    content={"error": f"Invalid CSV file: {exc}"},
                    status_code=400,
                )
            except Exception:
                logger.exception("CSV parsing failed unexpectedly")
                return JSONResponse(
                    content={"error": "The CSV file could not be processed."},
                    status_code=422,
                )

        normalized_dataframe = normalize_missing_values(df)
        result = analyze_dataframe(normalized_dataframe)
        if pdf_metadata is not None:
            result["pdf_metadata"] = pdf_metadata
            dataset_store.set_dataset(
                normalized_dataframe, file.filename, document_context
            )
        else:
            dataset_store.set_dataset(normalized_dataframe, file.filename)

        # ------------------------------------------------------------------
        # Store the analysis result in the cache for future requests
        # ------------------------------------------------------------------
        if UPLOAD_CACHE_ENABLED and not is_pdf:
            try:
                cache.set(file_bytes, result)
            except Exception as exc:
                logger.warning("Failed to cache analysis result: %s", exc)

        if is_pdf:
            report_url = await run_in_threadpool(
                persist_dataset_analysis,
                file.filename,
                file_bytes,
                result,
                content_type="application/pdf",
            )
        else:
            report_url = await run_in_threadpool(
                persist_dataset_analysis,
                file.filename,
                file_bytes,
                result,
            )

        return {**result, "report_url": report_url}

    except SupabaseConfigurationError as exc:
        logger.error("Supabase configuration error: %s", exc)
        return JSONResponse(content={"error": str(exc)}, status_code=503)
    except SupabasePersistenceError as exc:
        logger.exception("Supabase persistence failed")
        return JSONResponse(content={"error": str(exc)}, status_code=502)
    except Exception:
        logger.exception("Unexpected error while processing upload")
        return JSONResponse(
            content={"error": "The upload could not be processed."},
            status_code=500,
        )


@app.post("/api/agent/investigate")
def agent_investigate(body: InvestigateRequest):
    stored = dataset_store.get_dataset()
    if stored is None:
        return JSONResponse(
            content={
                "error": "No dataset uploaded. Upload a CSV or PDF via POST /upload first.",
                "code": "no_dataset",
            },
            status_code=400,
        )

    try:
        payload = investigate(
            body.question,
            stored.dataframe,
            document_context=stored.document_context,
        )
        return {
            "question": payload["question"],
            "answer": payload["answer"],
            "evidence": payload["evidence"],
            "tools_used": payload["tools_used"],
            "investigation": payload["investigation"],
        }
    except AgentError as exc:
        logger.warning("Agent investigation rejected: code=%s", exc.code)
        if exc.code in {
            "invalid_question",
            "missing_dataframe",
            "invalid_dataframe",
            "empty_dataset",
        }:
            status = 400
        elif exc.code.startswith("llm_"):
            status = 502
        else:
            status = 500
        return JSONResponse(
            content={"error": str(exc), "code": exc.code},
            status_code=status,
        )
    except Exception:
        logger.exception("Agent investigation failed")
        return JSONResponse(
            content={"error": "Investigation could not be completed.", "code": "agent_failure"},
            status_code=500,
        )
