"""Standalone image-to-table extraction for uploaded PNG and JPEG files."""

from __future__ import annotations

import logging
import math
import threading
import time
from bisect import bisect_right
from collections import OrderedDict
from dataclasses import dataclass
from io import BytesIO
from statistics import median
from typing import Any
from uuid import uuid4

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageOps, UnidentifiedImageError

logger = logging.getLogger(__name__)

MAX_IMAGE_PIXELS = 40_000_000
OCR_MAX_IMAGE_DIMENSION = 2400
OCR_MIN_IMAGE_DIMENSION = 1000
OCR_MIN_CONFIDENCE = 0.35
IMAGE_PREVIEW_TTL_SECONDS = 15 * 60
MAX_PENDING_IMAGE_PREVIEWS = 5


class ImageProcessingError(Exception):
    """Raised when an image cannot be converted into a usable table."""

    def __init__(self, message: str, status_code: int = 422) -> None:
        super().__init__(message)
        self.status_code = status_code


@dataclass(frozen=True)
class _TextSpan:
    text: str
    left: float
    top: float
    right: float
    bottom: float
    confidence: float
    slope: float

    @property
    def center_x(self) -> float:
        return (self.left + self.right) / 2

    @property
    def center_y(self) -> float:
        return (self.top + self.bottom) / 2

    @property
    def height(self) -> float:
        return self.bottom - self.top

    def row_position(self, slope: float) -> float:
        return self.center_y - slope * self.center_x


@dataclass
class ImageTableExtraction:
    dataframe: pd.DataFrame
    table_count: int
    content_type: str
    low_confidence: bool


@dataclass(frozen=True)
class PendingImagePreview:
    filename: str
    image_bytes: bytes
    content_type: str
    dataframe: pd.DataFrame
    table_count: int
    low_confidence: bool


class ImagePreviewStore:
    """Short-lived in-memory storage for the existing single-process API."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._entries: OrderedDict[str, tuple[float, PendingImagePreview]] = (
            OrderedDict()
        )

    def _remove_expired(self, now: float) -> None:
        expired = [
            preview_id
            for preview_id, (expires_at, _) in self._entries.items()
            if expires_at <= now
        ]
        for preview_id in expired:
            del self._entries[preview_id]

    def add(
        self,
        filename: str,
        image_bytes: bytes,
        extraction: ImageTableExtraction,
    ) -> str:
        now = time.monotonic()
        preview_id = uuid4().hex
        preview = PendingImagePreview(
            filename=filename,
            image_bytes=image_bytes,
            content_type=extraction.content_type,
            dataframe=extraction.dataframe.copy(),
            table_count=extraction.table_count,
            low_confidence=extraction.low_confidence,
        )
        with self._lock:
            self._remove_expired(now)
            while len(self._entries) >= MAX_PENDING_IMAGE_PREVIEWS:
                self._entries.popitem(last=False)
            self._entries[preview_id] = (
                now + IMAGE_PREVIEW_TTL_SECONDS,
                preview,
            )
        return preview_id

    def get(self, preview_id: str | None) -> PendingImagePreview:
        if not preview_id:
            raise ImageProcessingError(
                "The image preview has expired. Upload the image again.",
                410,
            )

        now = time.monotonic()
        with self._lock:
            self._remove_expired(now)
            entry = self._entries.get(preview_id)
            if entry is None:
                raise ImageProcessingError(
                    "The image preview has expired. Upload the image again.",
                    410,
                )
            preview = entry[1]
            return PendingImagePreview(
                filename=preview.filename,
                image_bytes=preview.image_bytes,
                content_type=preview.content_type,
                dataframe=preview.dataframe.copy(),
                table_count=preview.table_count,
                low_confidence=preview.low_confidence,
            )

    def remove(self, preview_id: str) -> None:
        with self._lock:
            self._entries.pop(preview_id, None)


def _decode_image(image_bytes: bytes) -> tuple[np.ndarray, str]:
    if not image_bytes:
        raise ImageProcessingError("The uploaded image is empty.", 400)

    try:
        with Image.open(BytesIO(image_bytes)) as source:
            image_format = source.format
            if image_format not in {"PNG", "JPEG"}:
                raise ImageProcessingError(
                    "Upload a PNG, JPG, or JPEG image.", 400
                )
            width, height = source.size
            if width <= 0 or height <= 0 or width * height > MAX_IMAGE_PIXELS:
                raise ImageProcessingError(
                    "The image dimensions are too large to process.", 413
                )
            source.verify()

        with Image.open(BytesIO(image_bytes)) as source:
            image = ImageOps.exif_transpose(source).convert("RGB")
            return np.asarray(image), (
                "image/png" if image_format == "PNG" else "image/jpeg"
            )
    except ImageProcessingError:
        raise
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise ImageProcessingError(
            "The uploaded file is not a readable PNG or JPEG image.", 400
        ) from exc
    except Image.DecompressionBombError as exc:
        raise ImageProcessingError(
            "The image dimensions are too large to process.", 413
        ) from exc


def _scale_image(image: np.ndarray) -> np.ndarray:
    height, width = image.shape[:2]
    longest_side = max(width, height)
    if longest_side > OCR_MAX_IMAGE_DIMENSION:
        scale = OCR_MAX_IMAGE_DIMENSION / longest_side
    elif longest_side < OCR_MIN_IMAGE_DIMENSION:
        scale = min(2.0, OCR_MIN_IMAGE_DIMENSION / longest_side)
    else:
        return image

    interpolation = cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
    return cv2.resize(
        image,
        (max(1, round(width * scale)), max(1, round(height * scale))),
        interpolation=interpolation,
    )


def _horizontal_rule_angle(image: np.ndarray) -> float:
    height, width = image.shape[:2]
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    binary = cv2.adaptiveThreshold(
        gray,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        31,
        11,
    )
    kernel_width = max(20, width // 30)
    horizontal = cv2.morphologyEx(
        binary,
        cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_RECT, (kernel_width, 1)),
    )
    lines = cv2.HoughLinesP(
        horizontal,
        1,
        np.pi / 180,
        threshold=max(20, width // 50),
        minLineLength=max(30, round(width * 0.15)),
        maxLineGap=max(5, round(width * 0.02)),
    )
    angles: list[float] = []
    for line in lines if lines is not None else []:
        x1, y1, x2, y2 = (
            int(value) for value in np.asarray(line).reshape(-1)[:4]
        )
        delta_x = x2 - x1
        if abs(delta_x) < width * 0.15:
            continue
        angle = math.degrees(math.atan2(y2 - y1, delta_x))
        if abs(angle) <= 12:
            angles.append(angle)
    return median(angles) if angles else 0.0


def _rotate_image(image: np.ndarray, angle: float) -> np.ndarray:
    height, width = image.shape[:2]
    center = (width / 2, height / 2)
    matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
    radians = math.radians(abs(angle))
    new_width = int(height * math.sin(radians) + width * math.cos(radians))
    new_height = int(height * math.cos(radians) + width * math.sin(radians))
    matrix[0, 2] += new_width / 2 - center[0]
    matrix[1, 2] += new_height / 2 - center[1]
    return cv2.warpAffine(
        image,
        matrix,
        (new_width, new_height),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(255, 255, 255),
    )


def _prepare_image(image: np.ndarray) -> tuple[np.ndarray, bytes]:
    scaled = _scale_image(image)
    angle = _horizontal_rule_angle(scaled)
    prepared = _rotate_image(scaled, angle) if abs(angle) >= 0.25 else scaled
    success, encoded = cv2.imencode(".png", cv2.cvtColor(prepared, cv2.COLOR_RGB2BGR))
    if not success:
        raise ImageProcessingError("The image could not be prepared for OCR.")
    return prepared, encoded.tobytes()


def _span_slope(points: list[Any]) -> float:
    slopes = []
    if len(points) >= 4:
        for start, end in ((points[0], points[1]), (points[3], points[2])):
            delta_x = float(end[0]) - float(start[0])
            if abs(delta_x) > 0.5:
                slopes.append((float(end[1]) - float(start[1])) / delta_x)
    return median(slopes) if slopes else 0.0


def _extract_spans(image_bytes: bytes) -> tuple[list[_TextSpan], bool]:
    try:
        from rapidocr_onnxruntime import RapidOCR
    except ImportError as exc:
        raise ImageProcessingError(
            "Image table extraction is unavailable. Install the backend requirements."
        ) from exc

    engine = _get_ocr_engine(RapidOCR)
    try:
        detections, _ = engine(image_bytes)
    except Exception as exc:
        logger.exception("OCR failed to process an uploaded image")
        raise ImageProcessingError(
            "OCR could not read this image. Try a clearer, better-lit image."
        ) from exc

    spans: list[_TextSpan] = []
    low_confidence = False
    for detection in detections or []:
        if len(detection) < 3:
            continue
        points, raw_text = detection[0], str(detection[1]).strip()
        if not raw_text or len(points) == 0:
            continue
        confidence = float(detection[2])
        low_confidence |= confidence < 0.5
        if confidence < OCR_MIN_CONFIDENCE:
            continue
        spans.append(
            _TextSpan(
                text=raw_text,
                left=min(float(point[0]) for point in points),
                top=min(float(point[1]) for point in points),
                right=max(float(point[0]) for point in points),
                bottom=max(float(point[1]) for point in points),
                confidence=confidence,
                slope=_span_slope(points),
            )
        )
    return spans, low_confidence


def _get_ocr_engine(engine_type: Any) -> Any:
    global _engine
    with _engine_lock:
        if _engine is None:
            _engine = engine_type()
        return _engine


_engine: Any = None
_engine_lock = threading.Lock()


def _group_spans_into_rows(spans: list[_TextSpan]) -> list[list[_TextSpan]]:
    slopes = [span.slope for span in spans if abs(span.slope) <= 0.25]
    slope = median(slopes) if slopes else 0.0
    rows: list[list[_TextSpan]] = []
    for span in sorted(
        spans,
        key=lambda item: (item.row_position(slope), item.left),
    ):
        matching_row = None
        for row in reversed(rows):
            row_position = median(item.row_position(slope) for item in row)
            row_height = median(item.height for item in row)
            tolerance = max(4.0, min(span.height, row_height) * 0.45)
            if abs(span.row_position(slope) - row_position) <= tolerance:
                matching_row = row
                break
            if row_position < span.row_position(slope) - max(
                span.height, row_height
            ):
                break
        if matching_row is None:
            rows.append([span])
        else:
            matching_row.append(span)
    return [
        _merge_adjacent_spans(sorted(row, key=lambda span: span.left))
        for row in rows
    ]


def _merge_adjacent_spans(spans: list[_TextSpan]) -> list[_TextSpan]:
    if len(spans) < 2:
        return spans
    typical_height = median(span.height for span in spans)
    merged: list[_TextSpan] = []
    for span in spans:
        if merged and span.left - merged[-1].right <= max(
            3.0, typical_height * 0.3
        ):
            previous = merged[-1]
            merged[-1] = _TextSpan(
                text=f"{previous.text} {span.text}",
                left=previous.left,
                top=min(previous.top, span.top),
                right=max(previous.right, span.right),
                bottom=max(previous.bottom, span.bottom),
                confidence=min(previous.confidence, span.confidence),
                slope=median([previous.slope, span.slope]),
            )
        else:
            merged.append(span)
    return merged


def _find_grid_masks(
    image: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, list[tuple[int, int, int, int]]]:
    height, width = image.shape[:2]
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    binary = cv2.adaptiveThreshold(
        gray,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        31,
        11,
    )
    horizontal_kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT,
        (max(18, width // 30), 1),
    )
    vertical_kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT,
        (1, max(18, height // 30)),
    )
    horizontal = cv2.morphologyEx(binary, cv2.MORPH_OPEN, horizontal_kernel)
    vertical = cv2.morphologyEx(binary, cv2.MORPH_OPEN, vertical_kernel)
    grid = cv2.dilate(
        cv2.bitwise_or(horizontal, vertical),
        cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)),
        iterations=1,
    )
    contours, _ = cv2.findContours(
        grid,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )
    candidates = []
    for contour in contours:
        x, y, box_width, box_height = cv2.boundingRect(contour)
        if (
            box_width >= max(80, width * 0.08)
            and box_height >= max(45, height * 0.04)
            and box_width / max(1, box_height) >= 0.35
        ):
            candidates.append((x, y, x + box_width, y + box_height))

    boxes: list[tuple[int, int, int, int]] = []
    for candidate in sorted(
        candidates,
        key=lambda box: (box[2] - box[0]) * (box[3] - box[1]),
        reverse=True,
    ):
        if any(_intersection_over_union(candidate, existing) > 0.8 for existing in boxes):
            continue
        boxes.append(candidate)
    return horizontal, vertical, sorted(boxes, key=lambda box: (box[1], box[0]))


def _intersection_over_union(
    left: tuple[int, int, int, int],
    right: tuple[int, int, int, int],
) -> float:
    x1, y1 = max(left[0], right[0]), max(left[1], right[1])
    x2, y2 = min(left[2], right[2]), min(left[3], right[3])
    intersection = max(0, x2 - x1) * max(0, y2 - y1)
    if not intersection:
        return 0.0
    area_left = (left[2] - left[0]) * (left[3] - left[1])
    area_right = (right[2] - right[0]) * (right[3] - right[1])
    return intersection / (area_left + area_right - intersection)


def _projection_boundaries(
    mask: np.ndarray,
    box: tuple[int, int, int, int],
    horizontal: bool,
    expected_count: int | None = None,
) -> list[float]:
    x1, y1, x2, y2 = box
    region = mask[y1:y2, x1:x2]
    if region.size == 0:
        return []
    projection = (
        np.count_nonzero(region, axis=1)
        if horizontal
        else np.count_nonzero(region, axis=0)
    )
    required = max(3, round((x2 - x1 if horizontal else y2 - y1) * 0.2))
    active = projection >= required
    runs: list[list[int]] = []
    for index, is_active in enumerate(active):
        if is_active:
            if not runs or index > runs[-1][-1] + 1:
                runs.append([index])
            else:
                runs[-1].append(index)
    offset = y1 if horizontal else x1
    if expected_count is not None and len(runs) > expected_count > 1:
        interior = sorted(
            range(1, len(runs) - 1),
            key=lambda index: int(projection[runs[index]].sum()),
            reverse=True,
        )[: expected_count - 2]
        runs = [runs[0], *[runs[index] for index in sorted(interior)], runs[-1]]
    return [offset + sum(run) / len(run) for run in runs]


def _table_from_grid(
    box: tuple[int, int, int, int],
    spans: list[_TextSpan],
    horizontal: np.ndarray,
    vertical: np.ndarray,
    image: np.ndarray,
) -> tuple[list[list[str]], bool] | None:
    row_edges = _projection_boundaries(horizontal, box, horizontal=True)
    box_spans = [
        span
        for span in spans
        if box[0] <= span.center_x <= box[2]
        and box[1] <= span.center_y <= box[3]
    ]
    text_rows = _group_spans_into_rows(box_spans)
    if not text_rows:
        return None
    use_text_rows = len(row_edges) - 1 < len(text_rows)
    if use_text_rows:
        row_slopes = [
            span.slope for span in box_spans if abs(span.slope) <= 0.25
        ]
        row_slope = median(row_slopes) if row_slopes else 0.0
        text_row_positions = [
            median(span.row_position(row_slope) for span in row)
            for row in text_rows
        ]
        row_edges = [
            box[1],
            *[
                (text_row_positions[index] + text_row_positions[index + 1]) / 2
                for index in range(len(text_row_positions) - 1)
            ],
            box[3],
        ]
    elif len(row_edges) < 3:
        return None

    header_candidates = text_rows
    if not header_candidates:
        return None
    header = max(header_candidates, key=len)
    if len(header) < 2:
        return None

    anchors = [span.left for span in header]
    column_edges = _projection_boundaries(
        vertical,
        box,
        horizontal=False,
        expected_count=len(anchors) + 1,
    )
    use_grid_columns = len(column_edges) == len(anchors) + 1
    text_boundaries = [
        (anchors[index] + anchors[index + 1]) / 2
        for index in range(len(anchors) - 1)
    ]
    column_count = len(column_edges) - 1 if use_grid_columns else len(anchors)
    table: list[list[list[str]]] = [
        [[] for _ in range(column_count)]
        for _ in range(len(text_rows) if use_text_rows else len(row_edges) - 1)
    ]
    low_confidence = False
    for span in box_spans:
        center_x, center_y = span.center_x, span.center_y
        if use_text_rows:
            row = min(
                range(len(text_row_positions)),
                key=lambda index: abs(
                    span.row_position(row_slope) - text_row_positions[index]
                ),
            )
        else:
            row = bisect_right(row_edges, center_y) - 1
        column = (
            bisect_right(column_edges, center_x) - 1
            if use_grid_columns
            else bisect_right(text_boundaries, span.left)
        )
        if row == len(table):
            row -= 1
        if column == len(table[0]):
            column -= 1
        if not (0 <= row < len(table) and 0 <= column < len(table[row])):
            continue

        if use_grid_columns:
            first_column = max(0, bisect_right(column_edges, span.left) - 1)
            last_column = min(
                column_count - 1,
                bisect_right(column_edges, span.right - 1) - 1,
            )
            if first_column < last_column:
                for cell_column in range(first_column, last_column + 1):
                    left = max(0, round(column_edges[cell_column]) + 2)
                    right = min(
                        image.shape[1],
                        round(column_edges[cell_column + 1]) - 2,
                    )
                    top = max(0, round(row_edges[row]) + 2)
                    bottom = min(
                        image.shape[0],
                        round(row_edges[row + 1]) - 2,
                    )
                    crop = image[top:bottom, left:right]
                    if crop.size == 0:
                        continue
                    encoded, buffer = cv2.imencode(
                        ".png",
                        cv2.cvtColor(crop, cv2.COLOR_RGB2BGR),
                    )
                    if not encoded:
                        raise ImageProcessingError(
                            "A table cell could not be prepared for OCR."
                        )
                    cell_spans, cell_low_confidence = _extract_spans(
                        buffer.tobytes()
                    )
                    low_confidence = low_confidence or cell_low_confidence
                    table[row][cell_column].extend(
                        cell_span.text for cell_span in cell_spans
                    )
                continue

        if 0 <= row < len(table) and 0 <= column < len(table[row]):
            table[row][column].append(span.text)

    return (
        [[" ".join(cell).strip() for cell in row] for row in table],
        low_confidence,
    )


def _tables_from_text(spans: list[_TextSpan]) -> list[list[list[str]]]:
    rows = _group_spans_into_rows(spans)
    if len(rows) < 2:
        return []

    typical_height = median(span.height for row in rows for span in row)
    row_limit = max(3 * typical_height, 70.0)
    regions: list[list[list[_TextSpan]]] = []
    for row in rows:
        if len(row) < 2:
            continue
        position = median(span.center_y for span in row)
        if not regions:
            regions.append([row])
            continue
        previous_position = median(span.center_y for span in regions[-1][-1])
        if position - previous_position > row_limit:
            regions.append([row])
        else:
            regions[-1].append(row)

    tables = []
    for region in regions:
        if len(region) < 2:
            continue
        header_index = max(range(len(region)), key=lambda index: len(region[index]))
        header = region[header_index]
        if len(header) < 2:
            continue
        anchors = [span.left for span in header]
        tolerance = max(
            12.0,
            median(span.height for row in region for span in row) * 1.2,
        )
        aligned_rows = sum(
            sum(abs(span.left - anchor) <= tolerance for span in row) >= 2
            for row in region[header_index + 1 :]
        )
        if not aligned_rows:
            continue

        boundaries = [
            (anchors[index] + anchors[index + 1]) / 2
            for index in range(len(anchors) - 1)
        ]
        table: list[list[str]] = []
        for row in region[header_index:]:
            cells = [""] * len(anchors)
            for span in row:
                column = bisect_right(boundaries, span.left)
                cells[column] = " ".join(
                    value for value in (cells[column], span.text) if value
                )
            table.append(cells)
        if len(table) >= 2:
            tables.append(table)
    return tables


def _unique_headers(values: list[str | None]) -> list[str]:
    result = []
    seen: dict[str, int] = {}
    for index, value in enumerate(values):
        base = (value or "").strip() or f"Column {index + 1}"
        count = seen.get(base.casefold(), 0) + 1
        seen[base.casefold()] = count
        result.append(base if count == 1 else f"{base}_{count}")
    return result


def _table_to_dataframe(rows: list[list[str]]) -> pd.DataFrame | None:
    nonempty_rows = [
        [value.strip() or None for value in row]
        for row in rows
        if any(value.strip() for value in row)
    ]
    if len(nonempty_rows) < 2:
        return None

    width = max(len(row) for row in nonempty_rows)
    if width < 2:
        return None
    normalized_rows = [
        (row + [None] * width)[:width]
        for row in nonempty_rows
    ]
    headers = _unique_headers(normalized_rows[0])
    body = []
    for row in normalized_rows[1:]:
        if all(
            (value or "").casefold() == (header or "").casefold()
            for value, header in zip(row, normalized_rows[0])
        ):
            continue
        body.append(row)
    dataframe = pd.DataFrame(body, columns=headers).dropna(how="all")
    return None if dataframe.empty else dataframe


def extract_image_tables(image_bytes: bytes) -> ImageTableExtraction:
    """Recognize standalone image tables and return their combined DataFrame."""
    image, content_type = _decode_image(image_bytes)
    prepared_image, prepared_bytes = _prepare_image(image)
    spans, low_confidence = _extract_spans(prepared_bytes)
    if not spans:
        raise ImageProcessingError(
            "No readable text was found in the image. Upload a clearer image."
        )

    logger.debug(
        "Image OCR text: %r",
        "\n".join(span.text for span in sorted(spans, key=lambda item: (item.top, item.left))),
    )
    horizontal, vertical, grid_boxes = _find_grid_masks(prepared_image)
    logger.debug("Detected image table boundaries: %s", grid_boxes)
    tables: list[list[list[str]]] = []
    used_spans: set[_TextSpan] = set()
    for box in grid_boxes:
        grid_result = _table_from_grid(
            box,
            spans,
            horizontal,
            vertical,
            prepared_image,
        )
        if grid_result is not None:
            table, grid_low_confidence = grid_result
            low_confidence = low_confidence or grid_low_confidence
            tables.append(table)
            used_spans.update(
                span
                for span in spans
                if box[0] <= span.center_x <= box[2]
                and box[1] <= span.center_y <= box[3]
            )

    tables.extend(_tables_from_text([span for span in spans if span not in used_spans]))
    for index, table in enumerate(tables, start=1):
        logger.debug(
            "Reconstructed image table %d rows=%d columns=%d",
            index,
            len(table),
            max((len(row) for row in table), default=0),
        )
        logger.debug("Reconstructed image table %d contents: %r", index, table)
    dataframes = [
        dataframe
        for table in tables
        if (dataframe := _table_to_dataframe(table)) is not None
    ]
    if not dataframes:
        raise ImageProcessingError(
            "No table structure was detected. Upload a clearer image containing "
            "at least two columns and a header row."
        )

    header_key = tuple(str(column).casefold() for column in dataframes[0].columns)
    if any(
        tuple(str(column).casefold() for column in dataframe.columns) != header_key
        for dataframe in dataframes[1:]
    ):
        raise ImageProcessingError(
            "Multiple tables with different column layouts were found. "
            "Upload one table at a time or use tables with matching headers."
        )

    dataframe = pd.concat(dataframes, ignore_index=True)
    logger.debug(
        "Image table reconstruction: tables=%d rows=%d columns=%d table=%r",
        len(dataframes),
        len(dataframe),
        dataframe.shape[1],
        dataframe.head(30).where(pd.notna(dataframe.head(30)), None).values.tolist(),
    )
    return ImageTableExtraction(
        dataframe=dataframe,
        table_count=len(dataframes),
        content_type=content_type,
        low_confidence=low_confidence,
    )
