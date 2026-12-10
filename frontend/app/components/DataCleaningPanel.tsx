"use client";

import { useCallback, useEffect, useState } from "react";

type CleaningOperationKind =
  | "remove_missing"
  | "fill_missing"
  | "remove_duplicates"
  | "remove_outliers"
  | "convert_type"
  | "clean_text";

type CleaningOperation = Record<string, unknown> & { kind: CleaningOperationKind };

type PreviewRow = {
  row_number: number;
  values: Record<string, unknown>;
};

type CleaningPreview = {
  valid: boolean;
  changed: boolean;
  affected_rows: number;
  summary: string;
  details: Record<string, unknown>;
  preview_before: PreviewRow[];
  preview_after: PreviewRow[];
  invalid_values: { row_number: number; column: string; value: unknown }[];
  revision: number;
};

export type CleaningStatus = {
  column_names: string[];
  column_types: Record<string, string>;
  text_columns: string[];
  total_records: number;
  original_records: number;
  missing_values: Record<string, number>;
  duplicate_count: number;
  duplicate_rows_count: number;
  outliers_by_column: Record<string, number>;
  outlier_rows_count: number;
  is_cleaned: boolean;
  history: {
    description: string;
    affected_rows: number;
    details: Record<string, unknown>;
  }[];
  revision: number;
};

function isRecord(value: unknown): value is Record<string, unknown> {
  return value !== null && typeof value === "object" && !Array.isArray(value);
}

function isCleaningStatus(value: unknown): value is CleaningStatus {
  return (
    isRecord(value) &&
    Array.isArray(value.column_names) &&
    isRecord(value.column_types) &&
    isRecord(value.missing_values) &&
    isRecord(value.outliers_by_column) &&
    Array.isArray(value.text_columns) &&
    Array.isArray(value.history) &&
    typeof value.is_cleaned === "boolean" &&
    typeof value.revision === "number"
  );
}

function isCleaningPreview(value: unknown): value is CleaningPreview {
  return (
    isRecord(value) &&
    typeof value.valid === "boolean" &&
    typeof value.changed === "boolean" &&
    typeof value.affected_rows === "number" &&
    typeof value.summary === "string" &&
    isRecord(value.details) &&
    Array.isArray(value.preview_before) &&
    Array.isArray(value.preview_after) &&
    Array.isArray(value.invalid_values) &&
    typeof value.revision === "number"
  );
}

function errorMessage(payload: Record<string, unknown>): string {
  if (typeof payload.detail === "string") return payload.detail;
  if (Array.isArray(payload.detail)) {
    return payload.detail
      .map((item) => isRecord(item) && typeof item.msg === "string" ? item.msg : "")
      .filter(Boolean)
      .join(" ");
  }
  if (typeof payload.error === "string") return payload.error;
  return "The cleaning request could not be completed.";
}

function displayValue(value: unknown): string {
  if (value === null || value === undefined) return "—";
  if (typeof value === "object") return JSON.stringify(value);
  return String(value);
}

function PreviewTable({ rows }: { rows: PreviewRow[] }) {
  if (!rows.length) {
    return <p className="text-xs text-gray-500">No affected records to preview.</p>;
  }
  const columns = Object.keys(rows[0].values);
  return (
    <div className="max-h-52 overflow-auto rounded-lg border border-gray-200">
      <table className="min-w-max text-left text-xs">
        <thead className="sticky top-0 bg-gray-50 text-gray-600">
          <tr>
            <th className="px-2.5 py-2 font-semibold">Row</th>
            {columns.map((column) => (
              <th key={column} className="px-2.5 py-2 font-semibold">{column}</th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.map((row, index) => (
            <tr key={`${row.row_number}-${index}`} className="border-t border-gray-100">
              <td className="px-2.5 py-1.5 text-gray-500">{row.row_number}</td>
              {columns.map((column) => (
                <td key={column} className="max-w-56 truncate px-2.5 py-1.5 text-gray-700">
                  {displayValue(row.values[column])}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

export default function DataCleaningPanel({
  datasetVersion,
  onDatasetChanged,
  onStatusChange,
}: {
  datasetVersion: number;
  onDatasetChanged: () => void;
  onStatusChange: (status: CleaningStatus) => void;
}) {
  const [isOpen, setIsOpen] = useState(false);
  const [status, setStatus] = useState<CleaningStatus | null>(null);
  const [kind, setKind] = useState<CleaningOperationKind>("remove_missing");
  const [missingColumn, setMissingColumn] = useState("");
  const [fillStrategy, setFillStrategy] = useState("mean");
  const [customValue, setCustomValue] = useState("");
  const [duplicateMode, setDuplicateMode] = useState<"first" | "none">("first");
  const [outlierColumns, setOutlierColumns] = useState<string[] | null>(null);
  const [conversionColumn, setConversionColumn] = useState("");
  const [targetType, setTargetType] = useState("number");
  const [textColumns, setTextColumns] = useState<string[] | null>(null);
  const [textOperation, setTextOperation] = useState("trim");
  const [preview, setPreview] = useState<CleaningPreview | null>(null);
  const [pendingOperation, setPendingOperation] = useState<CleaningOperation | null>(null);
  const [isLoading, setIsLoading] = useState(true);
  const [isWorking, setIsWorking] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [message, setMessage] = useState<string | null>(null);

  const loadStatus = useCallback(async (signal?: AbortSignal) => {
    const response = await fetch("/api/cleaning", { cache: "no-store", signal });
    const payload: unknown = await response.json();
    if (!isRecord(payload)) throw new Error("The cleaning service returned an invalid status.");
    if (!response.ok) throw new Error(errorMessage(payload));
    if (!isCleaningStatus(payload)) throw new Error("The cleaning service returned an invalid status.");
    const nextStatus = payload;
    setStatus(nextStatus);
    onStatusChange(nextStatus);
    return nextStatus;
  }, [onStatusChange]);

  useEffect(() => {
    let active = true;
    const controller = new AbortController();
    const timer = setTimeout(() => {
      void loadStatus(controller.signal)
        .catch((loadError: unknown) => {
          if (active && !(loadError instanceof Error && loadError.name === "AbortError")) {
            setError(loadError instanceof Error ? loadError.message : "Unable to load cleaning status.");
          }
        })
        .finally(() => {
          if (active) setIsLoading(false);
        });
    }, 0);
    return () => {
      active = false;
      clearTimeout(timer);
      controller.abort();
    };
  }, [datasetVersion, loadStatus]);

  const missingColumns = status
    ? Object.keys(status.missing_values).filter((column) => status.missing_values[column] > 0)
    : [];
  const effectiveMissingColumn = missingColumns.includes(missingColumn)
    ? missingColumn
    : missingColumns[0] ?? "";
  const numericColumns = status
    ? Object.keys(status.column_types).filter((column) => status.column_types[column] === "numeric")
    : [];
  const effectiveOutlierColumns = outlierColumns === null
    ? numericColumns
    : outlierColumns.filter((column) => numericColumns.includes(column));
  const effectiveTextColumns = textColumns === null
    ? status?.text_columns ?? []
    : textColumns.filter((column) => status?.text_columns.includes(column));
  const effectiveConversionColumn = status?.column_names.includes(conversionColumn)
    ? conversionColumn
    : status?.column_names[0] ?? "";
  const fillStrategies = status?.column_types[effectiveMissingColumn] === "numeric"
    ? ["mean", "median", "custom"]
    : ["mode", "custom"];
  const effectiveFillStrategy = fillStrategies.includes(fillStrategy)
    ? fillStrategy
    : fillStrategies[0];

  const buildOperation = (): CleaningOperation | null => {
    if (kind === "remove_missing") return { kind };
    if (kind === "fill_missing") {
      if (!effectiveMissingColumn) return null;
      return {
        kind,
        column: effectiveMissingColumn,
        strategy: effectiveFillStrategy,
        ...(effectiveFillStrategy === "custom" ? { custom_value: customValue } : {}),
      };
    }
    if (kind === "remove_duplicates") return { kind, keep: duplicateMode };
    if (kind === "remove_outliers") {
      return effectiveOutlierColumns.length
        ? { kind, columns: effectiveOutlierColumns }
        : null;
    }
    if (kind === "convert_type") {
      return effectiveConversionColumn
        ? { kind, column: effectiveConversionColumn, target_type: targetType }
        : null;
    }
    return effectiveTextColumns.length
      ? { kind, columns: effectiveTextColumns, text_operation: textOperation }
      : null;
  };

  const postAction = async (
    action: "preview" | "apply" | "undo" | "reset",
    revision: number,
    operation?: CleaningOperation
  ): Promise<Record<string, unknown>> => {
    const response = await fetch("/api/cleaning", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ action, revision, ...(operation ? { operation } : {}) }),
    });
    const payload: unknown = await response.json();
    if (!isRecord(payload)) throw new Error("The cleaning service returned an invalid response.");
    if (!response.ok) throw new Error(errorMessage(payload));
    return payload;
  };

  const runPreview = async () => {
    if (!status) return;
    const operation = buildOperation();
    if (!operation) {
      setError("Complete the operation settings before previewing.");
      return;
    }
    setIsWorking(true);
    setError(null);
    setMessage(null);
    setPreview(null);
    setPendingOperation(operation);
    try {
      const payload = await postAction("preview", status.revision, operation);
      if (!isCleaningPreview(payload)) throw new Error("The cleaning service returned an invalid preview.");
      setPreview(payload);
    } catch (previewError) {
      setError(previewError instanceof Error ? previewError.message : "Unable to preview this operation.");
    } finally {
      setIsWorking(false);
    }
  };

  const applyPreview = async () => {
    if (!preview || !pendingOperation) return;
    setIsWorking(true);
    setError(null);
    setMessage(null);
    try {
      const payload = await postAction("apply", preview.revision, pendingOperation);
      if (isCleaningStatus(payload.status)) {
        const nextStatus = payload.status;
        setStatus(nextStatus);
        onStatusChange(nextStatus);
      } else {
        await loadStatus();
      }
      setMessage(typeof payload.message === "string" ? payload.message : "Cleaning operation applied.");
      setPreview(null);
      setPendingOperation(null);
      onDatasetChanged();
    } catch (applyError) {
      setError(applyError instanceof Error ? applyError.message : "Unable to apply this operation.");
    } finally {
      setIsWorking(false);
    }
  };

  const runHistoryAction = async (action: "undo" | "reset") => {
    if (!status) return;
    setIsWorking(true);
    setError(null);
    setMessage(null);
    try {
      const payload = await postAction(action, status.revision);
      const nextStatus = isCleaningStatus(payload.status)
        ? payload.status
        : await loadStatus();
      setStatus(nextStatus);
      onStatusChange(nextStatus);
      setPreview(null);
      setPendingOperation(null);
      setMessage(typeof payload.message === "string" ? payload.message : "Dataset updated.");
      onDatasetChanged();
    } catch (historyError) {
      setError(historyError instanceof Error ? historyError.message : "Unable to update cleaning history.");
    } finally {
      setIsWorking(false);
    }
  };

  const exportCsv = async () => {
    setIsWorking(true);
    setError(null);
    try {
      const response = await fetch("/api/cleaning/export", { cache: "no-store" });
      if (!response.ok) {
        const payload: unknown = await response.json();
        throw new Error(isRecord(payload) ? errorMessage(payload) : "Unable to export the cleaned dataset.");
      }
      const blob = await response.blob();
      const disposition = response.headers.get("content-disposition") ?? "";
      const fileName = disposition.match(/filename\*=UTF-8''([^;]+)/i)?.[1];
      const link = document.createElement("a");
      link.href = URL.createObjectURL(blob);
      link.download = fileName ? decodeURIComponent(fileName) : "cleaned_dataset.csv";
      link.click();
      URL.revokeObjectURL(link.href);
      setMessage("Cleaned CSV downloaded.");
    } catch (exportError) {
      setError(exportError instanceof Error ? exportError.message : "Unable to export the cleaned dataset.");
    } finally {
      setIsWorking(false);
    }
  };

  const toggleSelection = (
    selected: string[],
    value: string,
    update: (next: string[]) => void
  ) => {
    update(selected.includes(value)
      ? selected.filter((item) => item !== value)
      : [...selected, value]);
    setPreview(null);
  };

  return (
    <section className="mt-4 rounded-xl border border-gray-200 bg-white">
      <div className="flex flex-wrap items-center justify-between gap-3 px-4 py-3">
        <div>
          <p className="text-sm font-semibold text-gray-900">Data cleaning</p>
          <p className="text-xs text-gray-500">
            {status
              ? `${status.is_cleaned ? "Cleaned working copy" : "Original upload"} · ${status.duplicate_count} duplicate rows · ${status.outlier_rows_count} outlier rows`
              : "Review and apply reversible changes"}
          </p>
        </div>
        <div className="flex flex-wrap gap-2">
          <button
            type="button"
            disabled={isLoading || isWorking || !status}
            onClick={() => void exportCsv()}
            className="rounded-lg border border-gray-300 px-3 py-1.5 text-xs font-medium text-gray-700 hover:bg-gray-50 disabled:opacity-50"
          >
            Export cleaned CSV
          </button>
          <button
            type="button"
            disabled={isLoading || isWorking || !status?.history.length}
            onClick={() => void runHistoryAction("undo")}
            className="rounded-lg border border-gray-300 px-3 py-1.5 text-xs font-medium text-gray-700 hover:bg-gray-50 disabled:opacity-50"
          >
            Undo
          </button>
          <button
            type="button"
            disabled={isLoading || isWorking || !status?.history.length}
            onClick={() => void runHistoryAction("reset")}
            className="rounded-lg border border-gray-300 px-3 py-1.5 text-xs font-medium text-gray-700 hover:bg-gray-50 disabled:opacity-50"
          >
            Reset
          </button>
          <button
            type="button"
            onClick={() => setIsOpen((open) => !open)}
            aria-expanded={isOpen}
            className="rounded-lg bg-gray-900 px-3 py-1.5 text-xs font-semibold text-white hover:bg-gray-800"
          >
            {isOpen ? "Close" : "Clean dataset"}
          </button>
        </div>
      </div>

      {status?.is_cleaned ? (
        <p className="border-t border-gray-100 px-4 py-2 text-xs text-gray-500">
          This is a separate working copy. Original upload and analytics remain unchanged.
        </p>
      ) : null}
      {isOpen ? (
        <div className="border-t border-gray-100 px-4 py-4">
          {status ? (
            <>
              <div className="flex flex-wrap items-end gap-3">
                <label className="min-w-52 flex-1 text-xs font-medium text-gray-600">
                  Operation
                  <select
                    value={kind}
                    onChange={(event) => {
                      setKind(event.target.value as CleaningOperationKind);
                      setPreview(null);
                      setError(null);
                    }}
                    className="mt-1 block w-full rounded-lg border border-gray-300 bg-white px-3 py-2 text-sm text-gray-900"
                  >
                    <option value="remove_missing">Remove rows with missing values</option>
                    <option value="fill_missing">Fill missing values</option>
                    <option value="remove_duplicates">Remove duplicates</option>
                    <option value="remove_outliers">Remove numerical outliers (IQR)</option>
                    <option value="convert_type">Convert data type</option>
                    <option value="clean_text">Clean text</option>
                  </select>
                </label>

                {kind === "fill_missing" ? (
                  <>
                    <label className="min-w-36 text-xs font-medium text-gray-600">
                      Column
                      <select
                        value={effectiveMissingColumn}
                        onChange={(event) => {
                          setMissingColumn(event.target.value);
                          setPreview(null);
                        }}
                        disabled={!missingColumns.length}
                        className="mt-1 block w-full rounded-lg border border-gray-300 bg-white px-3 py-2 text-sm"
                      >
                        {missingColumns.map((column) => <option key={column} value={column}>{column}</option>)}
                      </select>
                    </label>
                    <label className="min-w-36 text-xs font-medium text-gray-600">
                      Fill method
                      <select
                        value={effectiveFillStrategy}
                        onChange={(event) => {
                          setFillStrategy(event.target.value);
                          setPreview(null);
                        }}
                        className="mt-1 block w-full rounded-lg border border-gray-300 bg-white px-3 py-2 text-sm"
                      >
                        {status.column_types[effectiveMissingColumn] === "numeric" ? (
                          <>
                            <option value="mean">Mean</option>
                            <option value="median">Median</option>
                          </>
                        ) : <option value="mode">Mode</option>}
                        <option value="custom">Custom value</option>
                      </select>
                    </label>
                    {fillStrategy === "custom" ? (
                      <label className="min-w-36 text-xs font-medium text-gray-600">
                        Custom value
                        <input
                          type={status.column_types[effectiveMissingColumn] === "numeric" ? "number" : "text"}
                          value={customValue}
                          onChange={(event) => {
                            setCustomValue(event.target.value);
                            setPreview(null);
                          }}
                          className="mt-1 block w-full rounded-lg border border-gray-300 px-3 py-2 text-sm"
                        />
                      </label>
                    ) : null}
                  </>
                ) : null}

                {kind === "remove_duplicates" ? (
                  <label className="min-w-48 text-xs font-medium text-gray-600">
                    Duplicate handling
                    <select
                      value={duplicateMode}
                      onChange={(event) => {
                        setDuplicateMode(event.target.value as "first" | "none");
                        setPreview(null);
                      }}
                      className="mt-1 block w-full rounded-lg border border-gray-300 bg-white px-3 py-2 text-sm"
                    >
                      <option value="first">Keep first occurrence</option>
                      <option value="none">Remove all duplicate copies</option>
                    </select>
                  </label>
                ) : null}

                {kind === "remove_outliers" ? (
                  <fieldset className="min-w-full">
                    <legend className="text-xs font-medium text-gray-600">
                      Numerical columns · {status.outlier_rows_count} affected row(s) across dataset
                    </legend>
                    {numericColumns.length ? (
                      <div className="mt-2 flex flex-wrap gap-x-4 gap-y-2">
                        {numericColumns.map((column) => (
                          <label key={column} className="inline-flex items-center gap-1.5 text-sm text-gray-700">
                            <input
                              type="checkbox"
                              checked={effectiveOutlierColumns.includes(column)}
                              onChange={() => toggleSelection(effectiveOutlierColumns, column, (next) => setOutlierColumns(next))}
                              className="rounded border-gray-300"
                            />
                            {column} ({status.outliers_by_column[column] ?? 0})
                          </label>
                        ))}
                      </div>
                    ) : <p className="mt-1 text-xs text-gray-500">No numerical columns available.</p>}
                  </fieldset>
                ) : null}

                {kind === "convert_type" ? (
                  <>
                    <label className="min-w-36 text-xs font-medium text-gray-600">
                      Column
                      <select
                        value={conversionColumn}
                        onChange={(event) => {
                          setConversionColumn(event.target.value);
                          setPreview(null);
                        }}
                        className="mt-1 block w-full rounded-lg border border-gray-300 bg-white px-3 py-2 text-sm"
                      >
                        {status.column_names.map((column) => <option key={column} value={column}>{column}</option>)}
                      </select>
                    </label>
                    <label className="min-w-36 text-xs font-medium text-gray-600">
                      Convert to
                      <select
                        value={targetType}
                        onChange={(event) => {
                          setTargetType(event.target.value);
                          setPreview(null);
                        }}
                        className="mt-1 block w-full rounded-lg border border-gray-300 bg-white px-3 py-2 text-sm"
                      >
                        <option value="number">Number</option>
                        <option value="text">Text</option>
                        <option value="date">Date</option>
                        <option value="boolean">Boolean</option>
                      </select>
                    </label>
                  </>
                ) : null}

                {kind === "clean_text" ? (
                  <>
                    <label className="min-w-40 text-xs font-medium text-gray-600">
                      Text operation
                      <select
                        value={textOperation}
                        onChange={(event) => {
                          setTextOperation(event.target.value);
                          setPreview(null);
                        }}
                        className="mt-1 block w-full rounded-lg border border-gray-300 bg-white px-3 py-2 text-sm"
                      >
                        <option value="trim">Trim whitespace</option>
                        <option value="collapse_spaces">Remove extra spaces</option>
                        <option value="lowercase">Lowercase</option>
                        <option value="uppercase">Uppercase</option>
                        <option value="title_case">Title case</option>
                      </select>
                    </label>
                    <fieldset className="min-w-full">
                      <legend className="text-xs font-medium text-gray-600">Apply to selected text columns</legend>
                      {status.text_columns.length ? (
                        <div className="mt-2 flex flex-wrap gap-x-4 gap-y-2">
                          {status.text_columns.map((column) => (
                            <label key={column} className="inline-flex items-center gap-1.5 text-sm text-gray-700">
                              <input
                                type="checkbox"
                                checked={effectiveTextColumns.includes(column)}
                                onChange={() => toggleSelection(effectiveTextColumns, column, (next) => setTextColumns(next))}
                                className="rounded border-gray-300"
                              />
                              {column}
                            </label>
                          ))}
                        </div>
                      ) : <p className="mt-1 text-xs text-gray-500">No text columns available.</p>}
                    </fieldset>
                  </>
                ) : null}

                <button
                  type="button"
                  disabled={isWorking || (kind === "fill_missing" && !effectiveMissingColumn)}
                  onClick={() => void runPreview()}
                  className="rounded-lg bg-gray-900 px-4 py-2 text-sm font-semibold text-white hover:bg-gray-800 disabled:opacity-50"
                >
                  {isWorking ? "Working…" : "Preview changes"}
                </button>
              </div>

              {kind === "fill_missing" ? (
                <div className="mt-3 flex flex-wrap gap-x-4 gap-y-1 text-xs text-gray-500">
                  {Object.entries(status.missing_values)
                    .filter(([, count]) => count > 0)
                    .map(([column, count]) => <span key={column}>{column}: {count} missing</span>)}
                  {!missingColumns.length ? <span>No missing values detected.</span> : null}
                </div>
              ) : null}

              {preview ? (
                <div className="mt-4 space-y-3 rounded-lg bg-gray-50 p-3">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div>
                      <p className="text-sm font-semibold text-gray-800">{preview.summary}</p>
                      <p className="text-xs text-gray-600">
                        {preview.affected_rows} affected row(s)
                        {typeof preview.details.invalid_count === "number"
                          ? ` · ${preview.details.invalid_count} conversion failure(s)`
                          : ""}
                      </p>
                    </div>
                    <button
                      type="button"
                      disabled={isWorking || !preview.valid || !preview.changed}
                      onClick={() => void applyPreview()}
                      className="rounded-lg bg-emerald-700 px-3 py-2 text-xs font-semibold text-white hover:bg-emerald-800 disabled:opacity-50"
                    >
                      Apply changes
                    </button>
                  </div>
                  {preview.invalid_values.length ? (
                    <div className="rounded-lg border border-amber-200 bg-amber-50 p-3 text-xs text-amber-900">
                      <p className="font-semibold">Values that cannot be converted:</p>
                      {preview.invalid_values.map((item, index) => (
                        <p key={`${item.row_number}-${index}`}>
                          Row {item.row_number}, {item.column}: {displayValue(item.value)}
                        </p>
                      ))}
                    </div>
                  ) : null}
                  {isRecord(preview.details.outliers_by_column) ? (
                    <p className="text-xs text-gray-600">
                      Outliers by column: {Object.entries(preview.details.outliers_by_column)
                        .map(([column, count]) => `${column} (${String(count)})`).join(", ")}
                    </p>
                  ) : null}
                  <div className="grid gap-3 lg:grid-cols-2">
                    <div>
                      <p className="mb-1 text-xs font-semibold text-gray-600">
                        {["remove_missing", "remove_duplicates", "remove_outliers"].includes(kind)
                          ? "Records to remove"
                          : "Before"}
                      </p>
                      <PreviewTable rows={preview.preview_before} />
                    </div>
                    {!["remove_missing", "remove_duplicates", "remove_outliers"].includes(kind) ? (
                      <div>
                        <p className="mb-1 text-xs font-semibold text-gray-600">After</p>
                        <PreviewTable rows={preview.preview_after} />
                      </div>
                    ) : null}
                  </div>
                </div>
              ) : null}

              {status.history.length ? (
                <div className="mt-4 border-t border-gray-200 pt-3">
                  <p className="mb-2 text-xs font-semibold uppercase tracking-wide text-gray-500">Cleaning history</p>
                  <ol className="space-y-1">
                    {status.history.map((entry, index) => (
                      <li key={`${entry.description}-${index}`} className="text-xs text-gray-600">
                        {entry.description} <span className="text-gray-400">· {entry.affected_rows} row(s)</span>
                      </li>
                    ))}
                  </ol>
                </div>
              ) : null}
              <p className="mt-3 text-xs text-gray-500">
                Original upload remains unchanged. Analytics above describe the original dataset.
              </p>
            </>
          ) : isLoading ? (
            <p className="text-sm text-gray-500">Loading cleaning options…</p>
          ) : null}
        </div>
      ) : null}

      {error ? <p className="border-t border-red-100 bg-red-50 px-4 py-2 text-sm text-red-800" role="alert">{error}</p> : null}
      {message ? <p className="border-t border-emerald-100 bg-emerald-50 px-4 py-2 text-sm text-emerald-800" role="status">{message}</p> : null}
    </section>
  );
}

