import os
import io
import json
import math
import sys
import logging
from pathlib import Path
from typing import Any, Literal
from urllib.parse import quote

# Ensure the backend directory is in sys.path for serverless and nested imports
BACKEND_DIR = Path(__file__).resolve().parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from dotenv import load_dotenv

load_dotenv(dotenv_path=BACKEND_DIR / ".env", override=False)

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
from starlette.concurrency import run_in_threadpool
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field
from cache import RedisCache
from analysis import (
    _classify_column,
    _records,
    analyze_dataframe,
    normalize_missing_values,
    to_jsonable,
)
from advanced_analytics import analyze_advanced_dataframe
from cleaning import cleaning_statistics, preview_cleaning
from persistence import (
    SupabaseConfigurationError,
    SupabasePersistenceError,
    persist_dataset_analysis,
)
from agent.agent import AgentError, investigate
from agent.state import DatasetRevisionConflict, dataset_store
from image_processing import (
    ImagePreviewStore,
    ImageProcessingError,
    extract_image_tables,
)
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


class ConversationMessageRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    role: Literal["user", "assistant"]
    content: str = Field(..., min_length=1, max_length=4000)


class InvestigateRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=4000)
    conversation_history: list[ConversationMessageRequest] = Field(
        default_factory=list,
        max_length=20,
    )


class CleaningOperationRequest(BaseModel):
    revision: int = Field(..., ge=0)
    operation: dict[str, Any]


class CleaningHistoryRequest(BaseModel):
    revision: int = Field(..., ge=0)


class AdvancedAnalyticsRequest(BaseModel):
    source: str = "cleaned"
    group_by: list[str] = Field(default_factory=list)
    group_metric: str | None = None
    group_aggregation: str = "count"
    date_column: str | None = None
    trend_metric: str | None = None
    trend_aggregation: str = "sum"
    granularity: str = "monthly"


class ImagePreviewConfirmRequest(BaseModel):
    preview_id: str = Field(..., min_length=1, max_length=64)


image_preview_store = ImagePreviewStore()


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
                    column_types=cached.get("column_types"),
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
                normalized_dataframe,
                file.filename,
                document_context,
                column_types=result.get("column_types"),
            )
        else:
            dataset_store.set_dataset(
                normalized_dataframe,
                file.filename,
                column_types=result.get("column_types"),
            )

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


@app.post("/upload/image/preview")
async def preview_image_upload(file: UploadFile = File(...)):
    try:
        if not file.filename:
            return JSONResponse(
                content={"error": "Please upload a PNG, JPG, or JPEG image."},
                status_code=400,
            )
        if Path(file.filename).suffix.lower() not in {".png", ".jpg", ".jpeg"}:
            return JSONResponse(
                content={"error": "Please upload a PNG, JPG, or JPEG image."},
                status_code=400,
            )

        chunks = []
        total_bytes = 0
        while chunk := await file.read(1024 * 1024):
            total_bytes += len(chunk)
            if total_bytes > MAX_UPLOAD_BYTES:
                return JSONResponse(
                    content={"error": "Image files must be 10 MB or smaller."},
                    status_code=413,
                )
            chunks.append(chunk)
        image_bytes = b"".join(chunks)
        extraction = await run_in_threadpool(
            extract_image_tables,
            image_bytes,
        )
        preview_id = image_preview_store.add(
            file.filename,
            image_bytes,
            extraction,
        )
        preview_limit = 100
        return {
            "preview_id": preview_id,
            "filename": file.filename,
            "rows": len(extraction.dataframe),
            "columns": len(extraction.dataframe.columns),
            "column_names": [str(column) for column in extraction.dataframe.columns],
            "data_preview": _records(extraction.dataframe.head(preview_limit)),
            "data_preview_truncated": len(extraction.dataframe) > preview_limit,
            "image_metadata": {
                "tables_found": extraction.table_count,
                "low_confidence": extraction.low_confidence,
            },
        }
    except ImageProcessingError as exc:
        return JSONResponse(
            content={"error": str(exc)},
            status_code=exc.status_code,
        )
    except Exception:
        logger.exception("Unexpected error while extracting uploaded image")
        return JSONResponse(
            content={"error": "The image table could not be extracted."},
            status_code=500,
        )


@app.post("/upload/image/confirm")
async def confirm_image_upload(body: ImagePreviewConfirmRequest):
    try:
        preview = image_preview_store.get(body.preview_id)
        normalized_dataframe = normalize_missing_values(preview.dataframe)
        result = analyze_dataframe(normalized_dataframe)
        result["image_metadata"] = {
            "tables_found": preview.table_count,
            "low_confidence": preview.low_confidence,
        }
        dataset_store.set_dataset(
            normalized_dataframe,
            preview.filename,
            column_types=result.get("column_types"),
        )
        report_url = await run_in_threadpool(
            persist_dataset_analysis,
            preview.filename,
            preview.image_bytes,
            result,
            content_type=preview.content_type,
        )
        image_preview_store.remove(body.preview_id)
        return {**result, "report_url": report_url}
    except ImageProcessingError as exc:
        return JSONResponse(
            content={"error": str(exc)},
            status_code=exc.status_code,
        )
    except SupabaseConfigurationError as exc:
        logger.error("Supabase configuration error: %s", exc)
        return JSONResponse(content={"error": str(exc)}, status_code=503)
    except SupabasePersistenceError as exc:
        logger.exception("Supabase persistence failed for image upload")
        return JSONResponse(content={"error": str(exc)}, status_code=502)
    except Exception:
        logger.exception("Unexpected error while confirming image upload")
        return JSONResponse(
            content={"error": "The extracted image table could not be analyzed."},
            status_code=500,
        )


@app.post("/upload/image/cancel")
async def cancel_image_preview(body: ImagePreviewConfirmRequest):
    image_preview_store.remove(body.preview_id)
    return {"cancelled": True}


EXPLORER_CATEGORICAL_VALUE_LIMIT = 500
EXPLORER_CATEGORICAL_THRESHOLD = 100
VALUE_FIND_CHUNK_ROWS = 50_000


def _explorer_column_types(dataframe: pd.DataFrame, known_types: dict | None) -> dict[str, str]:
    result: dict[str, str] = {}
    for column in dataframe.columns:
        name = str(column)
        column_type = (known_types or {}).get(name)
        if column_type is None:
            column_type, _ = _classify_column(dataframe[column], column)
        if column_type == "numeric":
            result[name] = "numeric"
        elif column_type == "date":
            result[name] = "date"
        elif column_type in {"boolean", "categorical"}:
            result[name] = (
                "categorical"
                if dataframe[column].nunique(dropna=True)
                <= EXPLORER_CATEGORICAL_THRESHOLD
                else "text"
            )
        else:
            result[name] = "text"
    return result


def _decode_list_parameter(value: str | None, label: str) -> list:
    if value is None:
        return []
    try:
        decoded = json.loads(value)
    except json.JSONDecodeError as exc:
        raise HTTPException(status_code=400, detail=f"{label} must be valid JSON.") from exc
    if not isinstance(decoded, list):
        raise HTTPException(status_code=400, detail=f"{label} must be a JSON array.")
    return decoded


@app.get("/dataset")
def explore_dataset(
    page: int = 1,
    page_size: int = 10,
    search: str = "",
    sort_by: str | None = None,
    sort_order: str = "asc",
    filters: str | None = None,
    filter_columns: str | None = None,
    columns: str | None = None,
    offset: int | None = None,
    limit: int | None = None,
    match_column: str | None = None,
    match_value: str | None = None,
):
    stored = dataset_store.get_cleaning_state()
    if stored is None:
        raise HTTPException(status_code=400, detail="No dataset is currently loaded.")
    if page < 1:
        raise HTTPException(status_code=400, detail="Page must be at least 1.")
    if page_size not in {10, 25, 50, 100}:
        raise HTTPException(status_code=400, detail="Page size must be 10, 25, 50, or 100.")
    if (offset is None) != (limit is None):
        raise HTTPException(
            status_code=400,
            detail="Offset and limit must be provided together.",
        )
    if offset is not None:
        if page != 1:
            raise HTTPException(
                status_code=400,
                detail="Use either page-based or offset-based row selection, not both.",
            )
        if offset < 0 or limit is None or limit < 1 or limit > 100:
            raise HTTPException(
                status_code=400,
                detail="Row offset must be non-negative and limit must be between 1 and 100.",
            )
    if sort_order not in {"asc", "desc"}:
        raise HTTPException(status_code=400, detail="Sort order must be 'asc' or 'desc'.")

    dataframe = stored.dataframe.reset_index(drop=True)
    column_names = [str(column) for column in dataframe.columns]
    original_row_numbers = pd.Series(
        range(1, len(dataframe) + 1),
        index=dataframe.index,
    )
    column_types = _explorer_column_types(dataframe, stored.column_types)
    valid_columns = set(column_names)
    query_filters = _decode_list_parameter(filters, "Filters")
    requested_filter_columns = _decode_list_parameter(filter_columns, "Filter columns")
    requested_columns = _decode_list_parameter(columns, "Columns")

    if columns is None:
        selected_columns = column_names
    else:
        if not requested_columns:
            raise HTTPException(
                status_code=400,
                detail="Select at least one existing column.",
            )
        for column in requested_columns:
            if not isinstance(column, str):
                raise HTTPException(status_code=400, detail="Column names must be strings.")
            if column not in valid_columns:
                raise HTTPException(
                    status_code=400,
                    detail=f"Column '{column}' does not exist.",
                )
        if len(set(requested_columns)) != len(requested_columns):
            raise HTTPException(status_code=400, detail="Columns must not contain duplicates.")
        selected_columns = requested_columns

    if (match_column is None) != (match_value is None):
        raise HTTPException(
            status_code=400,
            detail="Match column and match value must be provided together.",
        )
    if match_column is not None:
        if match_column not in valid_columns:
            raise HTTPException(status_code=400, detail="Lookup column does not exist.")
        if not match_value or len(match_value) > 1000:
            raise HTTPException(
                status_code=400,
                detail="Lookup value must contain between 1 and 1,000 characters.",
            )

    if sort_by is not None and sort_by not in valid_columns:
        raise HTTPException(status_code=400, detail="Sort column does not exist.")
    if any(not isinstance(column, str) or column not in valid_columns for column in requested_filter_columns):
        raise HTTPException(status_code=400, detail="A filter column does not exist.")
    if len(query_filters) > 50:
        raise HTTPException(status_code=400, detail="A maximum of 50 filters is allowed.")

    mask = pd.Series(True, index=dataframe.index)
    if search:
        search_mask = pd.Series(False, index=dataframe.index)
        for column in dataframe.columns:
            search_mask |= (
                dataframe[column]
                .astype("string")
                .str.contains(search, case=False, regex=False, na=False)
            )
        mask &= search_mask

    prepared_columns: dict[str, pd.Series] = {}
    for item in query_filters:
        if not isinstance(item, dict):
            raise HTTPException(status_code=400, detail="Each filter must be an object.")
        column = item.get("column")
        operator = item.get("operator")
        value = item.get("value")
        if not isinstance(column, str) or column not in valid_columns:
            raise HTTPException(status_code=400, detail="A filter column does not exist.")
        if not isinstance(value, str):
            raise HTTPException(status_code=400, detail="Filter values must be strings.")
        if not isinstance(operator, str):
            raise HTTPException(status_code=400, detail="Filter operator is invalid.")

        column_type = column_types[column]
        allowed_operators = (
            {"equals", "greater_than", "less_than", "between"}
            if column_type == "numeric"
            else {"contains", "equals"}
        )
        if operator not in allowed_operators:
            raise HTTPException(status_code=400, detail="Filter operator is not valid for this column.")
        if column not in prepared_columns:
            if column_types[column] in {"numeric", "date"}:
                _, prepared_columns[column] = _classify_column(
                    dataframe[column], column
                )
            else:
                prepared_columns[column] = dataframe[column]
        series = prepared_columns[column]

        if column_type == "numeric":
            try:
                number = float(value)
                if not math.isfinite(number):
                    raise ValueError
                numeric_series = pd.to_numeric(series, errors="coerce")
                if operator == "equals":
                    condition = numeric_series == number
                elif operator == "greater_than":
                    condition = numeric_series > number
                elif operator == "less_than":
                    condition = numeric_series < number
                else:
                    upper = float(item.get("second_value", ""))
                    if not math.isfinite(upper):
                        raise ValueError
                    condition = (numeric_series >= number) & (numeric_series <= upper)
            except (TypeError, ValueError):
                raise HTTPException(
                    status_code=400,
                    detail="Numeric filters require finite numeric values.",
                ) from None
        else:
            text_series = series.astype("string")
            if column_type == "categorical":
                condition = text_series == value
            elif operator == "contains":
                condition = text_series.str.contains(value, case=False, regex=False, na=False)
            else:
                condition = text_series.str.casefold() == value.casefold()
        mask &= condition.fillna(False)

    if match_column is not None and match_value is not None:
        match_series = dataframe[match_column].astype("string").str.casefold()
        mask &= match_series.eq(match_value.casefold()).fillna(False)

    filtered = dataframe.loc[mask]
    total_records = len(dataframe)
    matching_records = len(filtered)

    if sort_by is not None:
        if sort_by not in prepared_columns:
            if column_types[sort_by] in {"numeric", "date"}:
                _, prepared_columns[sort_by] = _classify_column(
                    dataframe[sort_by], sort_by
                )
            else:
                prepared_columns[sort_by] = dataframe[sort_by]
        sort_values = prepared_columns[sort_by].loc[filtered.index]
        if column_types[sort_by] in {"text", "categorical"}:
            sort_values = sort_values.astype("string").str.casefold()
        order = sort_values.sort_values(
            ascending=sort_order == "asc",
            na_position="last",
            kind="mergesort",
        ).index
        filtered = filtered.loc[order]

    effective_page_size = limit if limit is not None else page_size
    start = offset if offset is not None else (page - 1) * effective_page_size
    if offset is not None and matching_records and start >= matching_records:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Row {start + 1} is outside the {matching_records} matching rows. "
                f"Valid row positions are 1 to {matching_records}."
            ),
        )
    page_count = max(1, math.ceil(matching_records / effective_page_size))
    page = start // effective_page_size + 1
    page_end = start + effective_page_size
    page_rows = filtered.iloc[start:page_end].loc[:, selected_columns]
    row_numbers = (
        original_row_numbers.loc[filtered.index]
        .iloc[start:page_end]
        .astype(int)
        .tolist()
    )

    categorical_options: dict[str, list] = {}
    truncated_options: list[str] = []
    for column in set(requested_filter_columns):
        if column_types[column] != "categorical":
            continue
        values = dataframe[column].dropna().unique().tolist()
        if len(values) > EXPLORER_CATEGORICAL_VALUE_LIMIT:
            truncated_options.append(column)
            values = values[:EXPLORER_CATEGORICAL_VALUE_LIMIT]
        categorical_options[column] = [
            to_jsonable(value) for value in values
        ]

    return {
        "column_names": column_names,
        "selected_columns": selected_columns,
        "column_types": column_types,
        "rows": _records(page_rows),
        "row_numbers": row_numbers,
        "total_records": total_records,
        "total_columns": len(column_names),
        "matching_records": matching_records,
        "row_offset": start,
        "page": page,
        "page_size": effective_page_size,
        "page_count": page_count,
        "categorical_options": categorical_options,
        "categorical_options_truncated": truncated_options,
    }


@app.get("/dataset/find")
def find_dataset_value(
    value: str,
    offset: int = 0,
    limit: int = 100,
):
    stored = dataset_store.get_cleaning_state()
    if stored is None:
        raise HTTPException(status_code=400, detail="No dataset is currently loaded.")
    if not value.strip() or len(value) > 1000:
        raise HTTPException(
            status_code=400,
            detail="Search value must contain between 1 and 1,000 characters.",
        )
    if offset < 0:
        raise HTTPException(status_code=400, detail="Match offset must be non-negative.")
    if limit < 1 or limit > 100:
        raise HTTPException(
            status_code=400,
            detail="Match limit must be between 1 and 100.",
        )

    dataframe = stored.dataframe.reset_index(drop=True)
    search_value = value.casefold()
    page_end = offset + limit
    total_matches = 0
    matches: list[dict[str, Any]] = []

    for column_index in range(dataframe.shape[1]):
        column_values = dataframe.iloc[:, column_index]
        column_name = str(dataframe.columns[column_index])
        for batch_start in range(0, len(dataframe), VALUE_FIND_CHUNK_ROWS):
            batch_end = min(batch_start + VALUE_FIND_CHUNK_ROWS, len(dataframe))
            matching_rows = (
                column_values.iloc[batch_start:batch_end]
                .astype("string")
                .str.casefold()
                .eq(search_value)
                .fillna(False)
                .to_numpy()
                .nonzero()[0]
            )
            page_start = max(0, offset - total_matches)
            page_stop = min(len(matching_rows), page_end - total_matches)
            for row_offset in matching_rows[page_start:page_stop]:
                row_index = batch_start + int(row_offset)
                matches.append(
                    {
                        "row_number": row_index + 1,
                        "column_number": column_index + 1,
                        "column_name": column_name,
                        "value": to_jsonable(column_values.iloc[row_index]),
                    }
                )
            total_matches += len(matching_rows)

    if total_matches and offset >= total_matches:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Match offset is outside the {total_matches} results. "
                f"Valid match positions are 1 to {total_matches}."
            ),
        )

    return {
        "matches": matches,
        "total_matches": total_matches,
        "total_records": len(dataframe),
        "total_columns": len(dataframe.columns),
        "offset": offset,
        "limit": limit,
        "page": offset // limit + 1,
        "page_count": max(1, math.ceil(total_matches / limit)),
    }


@app.post("/dataset/analytics")
def dataset_analytics(body: AdvancedAnalyticsRequest):
    state = dataset_store.get_cleaning_state()
    if state is None:
        raise HTTPException(status_code=400, detail="No dataset is currently loaded.")
    dataframe = (
        state.original_dataframe if body.source == "original" else state.dataframe
    )
    try:
        return analyze_advanced_dataframe(
            dataframe,
            source=body.source,
            group_by=body.group_by,
            group_metric=body.group_metric,
            group_aggregation=body.group_aggregation,
            date_column=body.date_column,
            trend_metric=body.trend_metric,
            trend_aggregation=body.trend_aggregation,
            granularity=body.granularity,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


def _cleaning_status(state) -> dict[str, Any]:
    return {
        **cleaning_statistics(state.dataframe, state.column_types),
        "original_records": len(state.original_dataframe),
        "is_cleaned": bool(state.history),
        "history": state.history,
        "revision": state.revision,
    }


@app.get("/dataset/cleaning")
def get_cleaning_status():
    state = dataset_store.get_cleaning_state()
    if state is None:
        raise HTTPException(status_code=400, detail="No dataset is currently loaded.")
    return _cleaning_status(state)


@app.post("/dataset/cleaning/preview")
def preview_dataset_cleaning(body: CleaningOperationRequest):
    state = dataset_store.get_cleaning_state()
    if state is None:
        raise HTTPException(status_code=400, detail="No dataset is currently loaded.")
    if body.revision != state.revision:
        raise HTTPException(status_code=409, detail="The dataset changed. Refresh and preview again.")
    try:
        preview = preview_cleaning(
            state.dataframe,
            body.operation,
            state.column_types,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {
        "valid": preview["valid"],
        "changed": preview["changed"],
        "affected_rows": preview["affected_rows"],
        "summary": preview["summary"],
        "details": preview["details"],
        "preview_before": preview["preview_before"],
        "preview_after": preview["preview_after"],
        "invalid_values": preview["invalid_values"],
        "revision": state.revision,
    }


@app.post("/dataset/cleaning/apply")
def apply_dataset_cleaning(body: CleaningOperationRequest):
    state = dataset_store.get_cleaning_state()
    if state is None:
        raise HTTPException(status_code=400, detail="No dataset is currently loaded.")
    if body.revision != state.revision:
        raise HTTPException(status_code=409, detail="The dataset changed. Refresh and preview again.")
    try:
        preview = preview_cleaning(
            state.dataframe,
            body.operation,
            state.column_types,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if not preview["valid"]:
        raise HTTPException(
            status_code=422,
            detail=preview["summary"],
        )
    if not preview["changed"]:
        raise HTTPException(status_code=400, detail="This operation would not change the dataset.")

    history_entry = {
        "description": preview["summary"],
        "affected_rows": preview["affected_rows"],
        "details": preview["details"],
    }
    next_column_types = (
        state.column_types.copy()
        if state.column_types
        else cleaning_statistics(state.dataframe)["column_types"]
    )
    if body.operation["kind"] == "convert_type":
        target_type = body.operation["target_type"]
        next_column_types[str(body.operation["column"])] = {
            "number": "numeric",
            "text": "text",
            "date": "date",
            "boolean": "boolean",
        }[target_type]
    elif body.operation["kind"] == "clean_text":
        for column in body.operation["columns"]:
            next_column_types[column] = "text"
    try:
        dataset_store.commit_cleaning(
            preview["dataframe"],
            history_entry,
            body.revision,
            next_column_types,
        )
    except DatasetRevisionConflict as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    updated = dataset_store.get_cleaning_state()
    return {"message": "Cleaning operation applied.", "status": _cleaning_status(updated)}


@app.post("/dataset/cleaning/undo")
def undo_dataset_cleaning(body: CleaningHistoryRequest):
    try:
        dataset_store.undo_cleaning(body.revision)
    except DatasetRevisionConflict as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    updated = dataset_store.get_cleaning_state()
    return {"message": "Last cleaning operation undone.", "status": _cleaning_status(updated)}


@app.post("/dataset/cleaning/reset")
def reset_dataset_cleaning(body: CleaningHistoryRequest):
    try:
        dataset_store.reset_cleaning(body.revision)
    except DatasetRevisionConflict as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    updated = dataset_store.get_cleaning_state()
    return {"message": "Dataset reset to the original upload.", "status": _cleaning_status(updated)}


@app.get("/dataset/cleaning/export")
def export_cleaned_dataset():
    state = dataset_store.get_cleaning_state()
    if state is None:
        raise HTTPException(status_code=400, detail="No dataset is currently loaded.")
    content = state.dataframe.to_csv(index=False)
    filename = f"{Path(state.filename).stem}_cleaned.csv"
    return StreamingResponse(
        iter([content]),
        media_type="text/csv; charset=utf-8",
        headers={
            "Content-Disposition": f"attachment; filename*=UTF-8''{quote(filename)}"
        },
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
            conversation_history=[
                message.model_dump() for message in body.conversation_history
            ],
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
            "invalid_conversation_history",
            "missing_dataframe",
            "invalid_dataframe",
            "empty_dataset",
        }:
            status = 400
        elif exc.code == "llm_rate_limited":
            status = 429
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
