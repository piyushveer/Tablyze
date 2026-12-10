"""In-memory store for the most recently uploaded dataset (single-process)."""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from typing import Any

import pandas as pd


@dataclass
class StoredDataset:
    filename: str
    dataframe: pd.DataFrame
    document_context: str | None = None
    column_types: dict[str, str] | None = None
    cleaned_column_types: dict[str, str] | None = None
    cleaned_dataframe: pd.DataFrame | None = None
    cleaning_history: list[dict[str, Any]] = field(default_factory=list)
    undo_stack: list[tuple[pd.DataFrame, dict[str, str] | None]] = field(default_factory=list)
    revision: int = 0


@dataclass
class CleaningSnapshot:
    filename: str
    original_dataframe: pd.DataFrame
    dataframe: pd.DataFrame
    column_types: dict[str, str] | None
    history: list[dict[str, Any]]
    revision: int


class DatasetRevisionConflict(Exception):
    """Raised when a cleaning action was based on a stale dataset revision."""


class DatasetStore:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._current: StoredDataset | None = None

    def set_dataset(
        self,
        dataframe: pd.DataFrame,
        filename: str,
        document_context: str | None = None,
        column_types: dict[str, str] | None = None,
    ) -> None:
        with self._lock:
            self._current = StoredDataset(
                filename=filename or "upload.csv",
                dataframe=dataframe.copy(),
                document_context=document_context,
                column_types=column_types.copy() if column_types else None,
                cleaned_column_types=column_types.copy() if column_types else None,
                cleaned_dataframe=dataframe.copy(),
            )

    def get_dataset(self) -> StoredDataset | None:
        with self._lock:
            if self._current is None:
                return None
            return StoredDataset(
                filename=self._current.filename,
                dataframe=self._current.dataframe.copy(),
                document_context=self._current.document_context,
                column_types=(
                    self._current.column_types.copy()
                    if self._current.column_types
                    else None
                ),
            )

    def get_cleaning_state(self) -> CleaningSnapshot | None:
        with self._lock:
            if self._current is None:
                return None
            current = self._current
            return CleaningSnapshot(
                filename=current.filename,
                original_dataframe=current.dataframe.copy(),
                dataframe=(
                    current.cleaned_dataframe.copy()
                    if current.cleaned_dataframe is not None
                    else current.dataframe.copy()
                ),
                column_types=(
                    current.cleaned_column_types.copy()
                    if current.cleaned_column_types
                    else None
                ),
                history=[entry.copy() for entry in current.cleaning_history],
                revision=current.revision,
            )

    def commit_cleaning(
        self,
        dataframe: pd.DataFrame,
        operation: dict[str, Any],
        expected_revision: int,
        column_types: dict[str, str] | None = None,
    ) -> int:
        with self._lock:
            current = self._current
            if current is None:
                raise ValueError("No dataset is currently loaded.")
            if current.revision != expected_revision:
                raise DatasetRevisionConflict("The dataset changed. Refresh and preview again.")
            if current.cleaned_dataframe is None:
                current.cleaned_dataframe = current.dataframe.copy()
            current.undo_stack.append(
                (
                    current.cleaned_dataframe.copy(),
                    current.cleaned_column_types.copy()
                    if current.cleaned_column_types
                    else None,
                )
            )
            current.cleaned_dataframe = dataframe.copy()
            current.cleaned_column_types = (
                column_types.copy() if column_types else None
            )
            current.cleaning_history.append(operation.copy())
            current.revision += 1
            return current.revision

    def undo_cleaning(self, expected_revision: int) -> int:
        with self._lock:
            current = self._current
            if current is None:
                raise ValueError("No dataset is currently loaded.")
            if current.revision != expected_revision:
                raise DatasetRevisionConflict("The dataset changed. Refresh before undoing.")
            if not current.undo_stack or not current.cleaning_history:
                raise ValueError("There is no cleaning operation to undo.")
            (
                current.cleaned_dataframe,
                current.cleaned_column_types,
            ) = current.undo_stack.pop()
            current.cleaning_history.pop()
            current.revision += 1
            return current.revision

    def reset_cleaning(self, expected_revision: int) -> int:
        with self._lock:
            current = self._current
            if current is None:
                raise ValueError("No dataset is currently loaded.")
            if current.revision != expected_revision:
                raise DatasetRevisionConflict("The dataset changed. Refresh before resetting.")
            current.cleaned_dataframe = current.dataframe.copy()
            current.cleaned_column_types = (
                current.column_types.copy() if current.column_types else None
            )
            current.undo_stack.clear()
            current.cleaning_history.clear()
            current.revision += 1
            return current.revision

    def has_dataset(self) -> bool:
        with self._lock:
            return self._current is not None


dataset_store = DatasetStore()
