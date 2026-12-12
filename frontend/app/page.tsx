"use client";

import { useMemo, useState, useRef, useEffect, useCallback } from "react";
import DashboardShell from "./components/DashboardShell";
import KeyValueTable from "./components/KeyValueTable";
import SectionCard from "./components/SectionCard";
import StatCard from "./components/StatCard";
import MissingValuesBarChart from "./components/MissingValuesBarChart";
import DataTypesPieChart from "./components/DataTypesPieChart";
import CorrelationHeatmap from "./components/CorrelationHeatmap";
import StatCardSkeleton from "./components/StatCardSkeleton";
import ChartSkeleton from "./components/ChartSkeleton";
import TableSkeleton from "./components/TableSkeleton";
import UploadProgress, {
  type UploadStage,
  type UploadStatus,
} from "./components/UploadProgress";
import FileCard from "./components/FileCard";
import OnboardingSection from "./components/OnboardingSection";
import { StaggerContainer } from "./components/AnimatedContainer";
import ExportReportButton from "./components/ExportReportButton";
import DataAgentSection from "./components/DataAgentSection";
import DataExplorer from "./components/DataExplorer";

type ImagePreview = {
  previewId: string;
  filename: string;
  rows: number;
  columns: number;
  dataPreview: Record<string, unknown>[];
  dataPreviewTruncated: boolean;
  tablesFound: number;
  lowConfidence: boolean;
};

function isImageFile(file: File): boolean {
  return /\.(png|jpe?g)$/i.test(file.name);
}

function asRecord(value: unknown): Record<string, unknown> | null {
  return value !== null && typeof value === "object" && !Array.isArray(value)
    ? (value as Record<string, unknown>)
    : null;
}

export default function Home() {
  const MAX_FILE_SIZE = 10 * 1024 * 1024;
  const [file, setFile] = useState<File | null>(null);
  const [result, setResult] = useState<Record<string, unknown> | null>(null);
  const [imagePreview, setImagePreview] = useState<ImagePreview | null>(null);
  const [isUploading, setIsUploading] = useState(false);
  const [uploadError, setUploadError] = useState<string | null>(null);
  const [dragActive, setDragActive] = useState(false);
  const [selectedFileName, setSelectedFileName] = useState<string | null>(null);
  const [currentStage, setCurrentStage] = useState<UploadStage>("uploading");
  const [uploadStatus, setUploadStatus] = useState<UploadStatus>("idle");
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const processingRef = useRef(false);
  const stageTimerRef = useRef<ReturnType<typeof setInterval> | null>(null);
  const dashboardRef = useRef<HTMLDivElement | null>(null);
  const [isExporting, setIsExporting] = useState(false);
  const [uploadSession, setUploadSession] = useState(0);
  const [showMissingRecords, setShowMissingRecords] = useState(false);

  const formatFileLabel = (file: File) => `${file.name} • ${(file.size / 1024).toFixed(1)} KB`;
  const isSupportedFile = (candidate: File | null) => {
    if (!candidate) return false;
    const fileName = candidate.name.toLowerCase();
    return (
      candidate.type === "text/csv" ||
      fileName.endsWith(".csv") ||
      fileName.endsWith(".pdf") ||
      /\.(png|jpe?g)$/.test(fileName)
    );
  };

  const selectFile = useCallback((selected: File | null) => {
    if (!selected) {
      setFile(null);
      setSelectedFileName(null);
      setImagePreview(null);
      return;
    }

    if (!isSupportedFile(selected)) {
      setUploadError("Please choose a valid CSV or PDF file.");
      setFile(null);
      setSelectedFileName(null);
      setResult(null);
      setImagePreview(null);
      return;
    }

    if (selected.size > MAX_FILE_SIZE) {
      setUploadError("Files must be 10 MB or smaller.");
      setFile(null);
      setSelectedFileName(null);
      setResult(null);
      setImagePreview(null);
      return;
    }

    setUploadError(null);
    setShowMissingRecords(false);
    setImagePreview(null);
    setFile(selected);
    setSelectedFileName(formatFileLabel(selected));
    setResult(null);
  }, [MAX_FILE_SIZE]);

  const handleInputChange = (event: React.ChangeEvent<HTMLInputElement>) => {
    selectFile(event.target.files?.[0] ?? null);
    event.target.value = "";
  };

  const handleDrop = (event: React.DragEvent<HTMLDivElement>) => {
    event.preventDefault();
    setDragActive(false);
    selectFile(event.dataTransfer.files?.[0] ?? null);
  };

  const handleDragOver = (event: React.DragEvent<HTMLDivElement>) => {
    event.preventDefault();
    setDragActive(true);
  };

  const handleDragLeave = (event: React.DragEvent<HTMLDivElement>) => {
    event.preventDefault();
    setDragActive(false);
  };

  const handleDropZoneKeyDown = (event: React.KeyboardEvent<HTMLDivElement>) => {
    if (event.key === "Enter" || event.key === " ") {
      event.preventDefault();
      fileInputRef.current?.click();
    }
  };

  const handleLoadSample = useCallback(async () => {
    if (processingRef.current) return;
    try {
      const res = await fetch("/sample.csv");
      if (!res.ok) {
        throw new Error("Sample CSV request failed.");
      }
      const blob = await res.blob();
      const sampleFile = new File([blob], "sample.csv", { type: "text/csv" });
      selectFile(sampleFile);
    } catch {
      setUploadError("Could not load the sample CSV. Please try uploading a file manually.");
    }
  }, [selectFile]);

  // Stage progression based on elapsed time
  useEffect(() => {
    if (!isUploading) {
      if (stageTimerRef.current) {
        clearInterval(stageTimerRef.current);
        stageTimerRef.current = null;
      }
      return;
    }

    const STAGE_MILESTONES: { stage: UploadStage; ms: number }[] = [
      { stage: "uploading", ms: 0 },
      { stage: "parsing", ms: 1500 },
      { stage: "computing", ms: 4000 },
      { stage: "finalizing", ms: 7000 },
    ];

    const startTime = Date.now();

    stageTimerRef.current = setInterval(() => {
      const elapsed = Date.now() - startTime;
      // Find the last milestone that we've passed
      let newStage: UploadStage = "finalizing";
      for (const m of STAGE_MILESTONES) {
        if (elapsed >= m.ms) {
          newStage = m.stage;
        }
      }
      setCurrentStage(newStage);
    }, 300);

    return () => {
      if (stageTimerRef.current) {
        clearInterval(stageTimerRef.current);
        stageTimerRef.current = null;
      }
    };
  }, [isUploading]);

  const uploadFile = useCallback(async () => {
    if (!file) return;

    if (processingRef.current) return;

    let uploadSucceeded = false;
    let uploadFailed = false;

    processingRef.current = true;
    setUploadError(null);
    setCurrentStage("uploading");
    setUploadStatus("processing");
    try {
      setIsUploading(true);

      const formData = new FormData();
      formData.append("file", file);
      if (isImageFile(file)) {
        formData.append("mode", "image-preview");
      }

      const res = await fetch("/api/upload", {
        method: "POST",
        body: formData,
      });

      const data = await res.json();

      if (!res.ok) {
        const message =
          typeof data?.error === "string"
            ? data.error
            : "Unable to upload the file at this time. Please try again.";
        setUploadError(message);
        setResult(null);
        uploadFailed = true;
      } else {
        if (isImageFile(file)) {
          const previewData = asRecord(data);
          const previewRows = Array.isArray(previewData?.data_preview)
            ? previewData.data_preview.filter(
                (row): row is Record<string, unknown> =>
                  row !== null && typeof row === "object" && !Array.isArray(row)
              )
            : [];
          if (
            typeof previewData?.preview_id !== "string" ||
            typeof previewData.filename !== "string" ||
            typeof previewData.rows !== "number" ||
            typeof previewData.columns !== "number"
          ) {
            throw new Error("The image extraction service returned an invalid preview.");
          }
          const imageMetadata = asRecord(previewData.image_metadata);
          setImagePreview({
            previewId: previewData.preview_id,
            filename: previewData.filename,
            rows: previewData.rows,
            columns: previewData.columns,
            dataPreview: previewRows,
            dataPreviewTruncated: previewData.data_preview_truncated === true,
            tablesFound:
              typeof imageMetadata?.tables_found === "number"
                ? imageMetadata.tables_found
                : 1,
            lowConfidence: imageMetadata?.low_confidence === true,
          });
        } else {
          setResult(asRecord(data));
          setShowMissingRecords(false);
          setUploadSession((session) => session + 1);
        }
        uploadSucceeded = true;
      }
    } catch {
      setUploadError(
        "Unable to upload the file right now. Please check your network and try again."
      );
      setResult(null);
      uploadFailed = true;
    } finally {
      setIsUploading(false);
      if (uploadFailed) {
        setUploadStatus("error");
      } else if (uploadSucceeded) {
        setUploadStatus("done");
      }
      processingRef.current = false;
    }
  }, [file]);

  const confirmImageUpload = useCallback(async () => {
    if (!imagePreview || processingRef.current) return;

    processingRef.current = true;
    setUploadError(null);
    setUploadStatus("processing");
    setCurrentStage("uploading");
    setIsUploading(true);
    try {
      const formData = new FormData();
      formData.append("mode", "image-confirm");
      formData.append("preview_id", imagePreview.previewId);
      const response = await fetch("/api/upload", {
        method: "POST",
        body: formData,
      });
      const data: unknown = await response.json();
      const record = asRecord(data);
      if (!response.ok) {
        throw new Error(
          typeof record?.error === "string"
            ? record.error
            : "The extracted table could not be analyzed."
        );
      }
      if (!record) {
        throw new Error("The analysis service returned an invalid response.");
      }
      setResult(record);
      setImagePreview(null);
      setShowMissingRecords(false);
      setUploadSession((session) => session + 1);
      setUploadStatus("done");
    } catch (error) {
      setUploadError(
        error instanceof Error
          ? error.message
          : "The extracted table could not be analyzed."
      );
      setUploadStatus("error");
    } finally {
      setIsUploading(false);
      processingRef.current = false;
    }
  }, [imagePreview]);

  const cancelImagePreview = useCallback(async () => {
    if (!imagePreview) return;
    const formData = new FormData();
    formData.append("mode", "image-cancel");
    formData.append("preview_id", imagePreview.previewId);
    try {
      const response = await fetch("/api/upload", {
        method: "POST",
        body: formData,
      });
      if (!response.ok) {
        const data = asRecord(await response.json());
        setUploadError(
          typeof data?.error === "string"
            ? data.error
            : "The image preview could not be cleared."
        );
      }
    } catch {
      setUploadError("The image preview could not be cleared.");
    } finally {
      setImagePreview(null);
      setFile(null);
      setSelectedFileName(null);
    }
  }, [imagePreview]);

  const derived = useMemo(() => {
    if (!result || typeof result !== "object") return null;

    if (result.error) {
      return { error: String(result.error), pdfMetadata: null };
    }

    const rows = typeof result.rows === "number" ? result.rows : undefined;
    const columns = typeof result.columns === "number" ? result.columns : undefined;
    const duplicateRows =
      typeof result.duplicate_rows === "number" ? result.duplicate_rows : 0;
    const columnNames: string[] = Array.isArray(result.column_names)
      ? result.column_names
      : [];
    const dtypes = asRecord(result.dtypes) || {};
    const explicitColumnTypes = asRecord(result.column_types);
    const columnTypes: Record<string, string> = explicitColumnTypes
      ? Object.fromEntries(
          Object.entries(explicitColumnTypes).map(([column, type]) => [
            column,
            String(type),
          ])
        )
      : Object.fromEntries(
          columnNames.map((column) => {
            const dtype = String(dtypes[column] ?? "").toLowerCase();
            const type = dtype.includes("bool")
              ? "boolean"
              : dtype.includes("datetime") || dtype.includes("date")
                ? "date"
                : /int|float|number/.test(dtype)
                  ? "numeric"
                  : "categorical";
            return [column, type];
          })
        );
    const numericColumns = Object.values(columnTypes).filter(
      (type) => type === "numeric"
    ).length;

    const missingValues = asRecord(result.missing_values) || {};
    const missingTotal = Object.values(missingValues).reduce<number>(
      (acc, v) => acc + (Number(v) || 0),
      0
    );
    const missingPercentages = asRecord(result.missing_percentages) || {};
    const missingValuesEntries = Object.entries(missingValues).map(
      ([column, count]) => {
        const missing = Number(count) || 0;
        const suppliedPercentage = missingPercentages[column];
        const percentage =
          typeof suppliedPercentage === "number"
            ? suppliedPercentage
            : rows
              ? (missing / rows) * 100
              : null;
        return { column, missing, percentage };
      }
    );

    const numericSummary = asRecord(result.numeric_summary) || {};
    const numericSummaryRows = Object.entries(numericSummary).map(
      ([column, stats]) => {
        const summary = asRecord(stats) || {};
        return {
          Column: column,
          Count: summary.count ?? null,
          Mean: summary.mean ?? null,
          "Std. Dev.": summary.std ?? null,
          Minimum: summary.min ?? null,
          "25th Percentile": summary["25%"] ?? null,
          Median: summary["50%"] ?? null,
          "75th Percentile": summary["75%"] ?? null,
          Maximum: summary.max ?? null,
        };
      }
    );

    const categoricalSummary = asRecord(result.categorical_summary) || {};
    const categoricalSummaryRows = Object.entries(categoricalSummary).map(
      ([column, stats]) => {
        const summary = asRecord(stats) || {};
        const type = columnTypes[column] ?? "categorical";
        return {
          Column: column,
          Type: type.charAt(0).toUpperCase() + type.slice(1),
          Count: summary.count ?? null,
          Unique: summary.unique ?? null,
          "Most Frequent": summary.most_frequent ?? null,
          Frequency: summary.frequency ?? null,
          ...(type === "date"
            ? {
                Earliest: summary.min ?? null,
                Latest: summary.max ?? null,
              }
            : {}),
        };
      }
    );
    const dataPreview = Array.isArray(result.data_preview)
      ? result.data_preview.filter((row): row is Record<string, unknown> =>
          asRecord(row) !== null
        )
      : [];
    const missingRecords = Array.isArray(result.missing_records_preview)
      ? result.missing_records_preview.flatMap((entry) => {
          const record = asRecord(entry);
          const values = asRecord(record?.values);
          if (!record || !values) return [];
          return [{ "Record #": record.row_number ?? "", ...values }];
        })
      : [];
    const missingRecordsCount =
      typeof result.missing_records_count === "number"
        ? result.missing_records_count
        : 0;
    const missingRecordsTruncated =
      result.missing_records_preview_truncated === true;
    const pdfMetadata =
      result.pdf_metadata && typeof result.pdf_metadata === "object"
        ? (result.pdf_metadata as Record<string, unknown>)
        : null;

    return {
      rows,
      columns,
      columnTypes,
      numericColumns,
      missingTotal,
      duplicateRows,
      numericSummaryRows,
      categoricalSummaryRows,
      missingValuesEntries,
      dataPreview,
      dataPreviewTruncated: result.data_preview_truncated === true,
      missingRecords,
      missingRecordsCount,
      missingRecordsTruncated,
      correlationMatrix: result.correlation_matrix || {},
      categoricalTopFrequencies: result.categorical_top_frequencies || {},
      pdfMetadata,
    };
  }, [result]);

  const hasAnalysis = Boolean(result) && !derived?.error;
  const errorMessage = uploadError ||
    (derived?.error
      ? `Something went wrong while analyzing your dataset: ${derived.error}`
      : null);
  const missingRecordRows = derived?.missingRecords ?? [];
  const missingRecordCount = derived?.missingRecordsCount ?? 0;
  const missingRecordPreviewTruncated =
    derived?.missingRecordsTruncated ?? false;
  const categoricalSummaryRows = derived?.categoricalSummaryRows ?? [];
  return (
    <main className="min-h-screen bg-gray-50 text-black p-4 sm:p-6">
      <div className="w-full max-w-5xl mx-auto">
        <div className="bg-white shadow-sm border border-gray-200 rounded-2xl p-4 sm:p-6">
          <DashboardShell
            title="Tablyze"
            subtitle="Upload a CSV, PDF, or table image and explore dataset profiling results."
          >
            <div className="flex flex-col gap-4">
              <div className="flex flex-col gap-4">
                <div
                  role="button"
                  tabIndex={0}
                  aria-label="Upload CSV, PDF, or image file"
                  onClick={() => fileInputRef.current?.click()}
                  onKeyDown={handleDropZoneKeyDown}
                  onDrop={handleDrop}
                  onDragOver={handleDragOver}
                  onDragLeave={handleDragLeave}
                  className={`group relative rounded-2xl border-2 border-dashed px-6 py-12 sm:py-16 transition-all duration-200 ease-in-out focus:outline-none focus:ring-2 focus:ring-gray-900 focus:ring-offset-2 focus:ring-offset-white ${
                    dragActive
                      ? "border-gray-900 bg-gray-50 shadow-inner scale-[1.015]"
                      : "border-gray-300 bg-gradient-to-b from-white to-gray-50/50 hover:border-gray-400 hover:shadow-sm hover:scale-[1.005]"
                  }`}
                >
                  <input
                    ref={fileInputRef}
                    type="file"
                    accept=".csv,.pdf,.png,.jpg,.jpeg,application/pdf,text/csv,image/png,image/jpeg"
                    disabled={isUploading}
                    onChange={handleInputChange}
                    className="hidden"
                  />
                  <div className="flex flex-col items-center justify-center gap-3 text-center">
                    {/* Upload icon */}
                    <div className={`mb-1 flex h-14 w-14 items-center justify-center rounded-full transition-all duration-300 ${
                      dragActive
                        ? "bg-gray-900 text-white scale-110 shadow-lg"
                        : "bg-gray-100 text-gray-500 group-hover:bg-gray-200 group-hover:text-gray-700"
                    }`}>
                      <svg className="h-6 w-6" fill="none" viewBox="0 0 24 24" strokeWidth={1.5} stroke="currentColor" aria-hidden="true">
                        <path strokeLinecap="round" strokeLinejoin="round" d="M3 16.5v2.25A2.25 2.25 0 005.25 21h13.5A2.25 2.25 0 0021 18.75V16.5m-13.5-9L12 3m0 0l4.5 4.5M12 3v13.5" />
                      </svg>
                    </div>
                    <span className="text-base font-semibold text-gray-900">
                      Drag and drop a CSV, PDF, or table image here, or{" "}
                      <span className="text-gray-900 underline underline-offset-2 decoration-gray-300 hover:decoration-gray-900 transition-all duration-200">
                        browse files
                      </span>
                    </span>
                    <span className="text-sm text-gray-500">
                      CSV, selectable-table PDFs, or PNG/JPG/JPEG table images, up to 10 MB.
                      Scanned PDFs aren’t supported.
                    </span>
                    <span className={`mt-3 inline-flex items-center gap-1.5 rounded-full px-4 py-1.5 text-sm font-medium transition-all duration-200 ${
                      selectedFileName
                        ? "bg-gray-900 text-white shadow-sm"
                        : "bg-gray-100 text-gray-500"
                    }`}>
                      {selectedFileName ? (
                        <>
                          <svg className="h-3.5 w-3.5" fill="none" viewBox="0 0 24 24" strokeWidth={2} stroke="currentColor" aria-hidden="true">
                            <path strokeLinecap="round" strokeLinejoin="round" d="M19.5 14.25v-2.625a3.375 3.375 0 00-3.375-3.375h-1.5A1.125 1.125 0 0113.5 7.125v-1.5a3.375 3.375 0 00-3.375-3.375H8.25m2.25 0H5.625c-.621 0-1.125.504-1.125 1.125v17.25c0 .621.504 1.125 1.125 1.125h12.75c.621 0 1.125-.504 1.125-1.125V11.25a9 9 0 00-9-9z" />
                          </svg>
                          {selectedFileName}
                        </>
                      ) : (
                        <>
                          <svg className="h-3.5 w-3.5" fill="none" viewBox="0 0 24 24" strokeWidth={1.5} stroke="currentColor" aria-hidden="true">
                            <path strokeLinecap="round" strokeLinejoin="round" d="M12 9.75v6.75m0 0l-3-3m3 3l3-3m-8.25 6a4.5 4.5 0 01-1.41-8.775 5.25 5.25 0 0110.233-2.33 3 3 0 013.758 3.848A3.752 3.752 0 0118 19.5H6.75z" />
                          </svg>
                          No file selected
                        </>
                      )}
                    </span>
                  </div>
                </div>

                <div className="flex flex-col gap-3">
                  <div className="flex flex-wrap items-center gap-3">
                    <button
                      onClick={uploadFile}
                      disabled={!file || isUploading || Boolean(imagePreview)}
                      className={`
                        inline-flex items-center justify-center gap-2
                        px-6 py-3 rounded-xl text-base font-semibold
                        shadow-md hover:shadow-lg active:shadow-sm
                        transition-all duration-200 ease-in-out
                        focus:outline-none focus-visible:ring-2 focus-visible:ring-gray-900 focus-visible:ring-offset-2
                        ${
                          !file || isUploading || Boolean(imagePreview)
                            ? "bg-gray-300 text-gray-500 cursor-not-allowed shadow-none"
                            : "bg-gray-900 text-white hover:bg-gray-800 active:bg-gray-900 active:scale-[0.98]"
                        }
                      `}
                    >
                      {isUploading ? (
                        <>
                          <svg
                            className="h-4 w-4 animate-spin"
                            fill="none"
                            viewBox="0 0 24 24"
                            aria-hidden="true"
                          >
                            <circle
                              className="opacity-25"
                              cx="12"
                              cy="12"
                              r="10"
                              stroke="currentColor"
                              strokeWidth="4"
                            />
                            <path
                              className="opacity-75"
                              fill="currentColor"
                              d="M4 12a8 8 0 018-8V0C5.373 0 0 5.373 0 12h4z"
                            />
                          </svg>
                          {imagePreview
                            ? "Analyzing…"
                            : file && isImageFile(file)
                              ? "Extracting…"
                              : "Analyzing…"}
                        </>
                      ) : (
                        <>
                          <svg
                            className="h-4 w-4"
                            fill="none"
                            viewBox="0 0 24 24"
                            strokeWidth={2}
                            stroke="currentColor"
                            aria-hidden="true"
                          >
                            <path
                              strokeLinecap="round"
                              strokeLinejoin="round"
                              d="M3 16.5v2.25A2.25 2.25 0 005.25 21h13.5A2.25 2.25 0 0021 18.75V16.5m-13.5-9L12 3m0 0l4.5 4.5M12 3v13.5"
                            />
                          </svg>
                          {file && isImageFile(file) ? "Extract table" : "Upload"}
                        </>
                      )}
                    </button>

                    <ExportReportButton
                      dashboardRef={dashboardRef}
                      fileName={selectedFileName?.split(" • ")[0] || file?.name || "dataset"}
                      hasAnalysis={hasAnalysis}
                      reportUrl={
                        typeof result?.report_url === "string"
                          ? result.report_url
                          : null
                      }
                      isExporting={isExporting}
                      onExportStart={() => setIsExporting(true)}
                      onExportEnd={() => setIsExporting(false)}
                    />
                  </div>

                  {file ? (
                    <FileCard
                      file={file}
                      isUploading={isUploading}
                      uploadStatus={uploadStatus}
                      onRemove={() => {
                        setFile(null);
                        setSelectedFileName(null);
                        setUploadError(null);
                        setResult(null);
                        setImagePreview(null);
                        setUploadStatus("idle");
                      }}
                    />
                  ) : null}
                </div>
              </div>

              {isUploading ? (
                <UploadProgress currentStage={currentStage} status={uploadStatus} />
              ) : null}

              {imagePreview ? (
                <section
                  className="rounded-xl border border-gray-200 bg-white p-4 sm:p-5"
                  aria-label="Extracted image table preview"
                >
                  <div className="mb-4 flex flex-wrap items-start justify-between gap-3">
                    <div>
                      <h2 className="text-base font-semibold text-gray-900">
                        Review extracted table
                      </h2>
                      <p className="mt-1 text-sm text-gray-600">
                        {imagePreview.rows} data rows and {imagePreview.columns} columns detected
                        from {imagePreview.tablesFound} table
                        {imagePreview.tablesFound === 1 ? "" : "s"}.
                      </p>
                    </div>
                    <div className="flex flex-wrap gap-2">
                      <button
                        type="button"
                        onClick={confirmImageUpload}
                        disabled={isUploading}
                        className="rounded-lg bg-gray-900 px-4 py-2 text-sm font-semibold text-white hover:bg-gray-800 disabled:cursor-not-allowed disabled:bg-gray-400"
                      >
                        Continue to analysis
                      </button>
                      <button
                        type="button"
                        onClick={cancelImagePreview}
                        disabled={isUploading}
                        className="rounded-lg border border-gray-300 px-4 py-2 text-sm font-medium text-gray-700 hover:bg-gray-50 disabled:cursor-not-allowed disabled:text-gray-400"
                      >
                        Cancel
                      </button>
                    </div>
                  </div>
                  {imagePreview.lowConfidence ? (
                    <p className="mb-3 rounded-lg border border-amber-200 bg-amber-50 p-3 text-sm text-amber-900">
                      Some text may be unclear. Review the extracted values before continuing.
                    </p>
                  ) : null}
                  {imagePreview.dataPreviewTruncated ? (
                    <p className="mb-2 text-xs text-gray-500">
                      Showing the first {imagePreview.dataPreview.length} rows of{" "}
                      {imagePreview.rows}.
                    </p>
                  ) : null}
                  <KeyValueTable rows={imagePreview.dataPreview} />
                </section>
              ) : null}

              {errorMessage ? (
                <div className="rounded-lg border border-red-200 bg-red-50 p-3 text-sm text-red-800" role="alert">
                  <div className="flex items-start gap-2">
                    <svg className="h-4 w-4 mt-0.5 shrink-0 text-red-500" fill="none" viewBox="0 0 24 24" strokeWidth={2} stroke="currentColor" aria-hidden="true">
                      <path strokeLinecap="round" strokeLinejoin="round" d="M12 9v3.75m-9.303 3.376c-.866 1.5.217 3.374 1.948 3.374h14.71c1.73 0 2.813-1.874 1.948-3.374L13.949 3.378c-.866-1.5-3.032-1.5-3.898 0L2.697 16.126ZM12 15.75h.007v.008H12v-.008Z" />
                    </svg>
                    <span>{errorMessage}</span>
                  </div>
                </div>
              ) : null}
            </div>

            {isUploading && !hasAnalysis ? (
              <div className="mt-6">
                {/* Stat card skeletons — same grid as real StatCards */}
                <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
                  <StatCardSkeleton />
                  <StatCardSkeleton />
                  <StatCardSkeleton />
                  <StatCardSkeleton />
                </div>

                {/* Missing Values + Data Types skeletons — same lg:grid-cols-3 layout */}
                <div className="mt-6 grid grid-cols-1 lg:grid-cols-3 gap-4">
                  <div className="lg:col-span-2">
                    <SectionCard
                      title={<div className="animate-pulse rounded-md bg-gray-200 h-4 w-28" />}
                      subtitle="Missing counts per column"
                    >
                      <div className="animate-pulse rounded-md bg-gray-200 h-3 w-48" />
                      <div className="mt-3">
                        <ChartSkeleton />
                      </div>
                      <div className="mt-3">
                        <TableSkeleton rows={5} columns={2} />
                      </div>
                    </SectionCard>
                  </div>

                  <div>
                    <SectionCard
                      title={<div className="animate-pulse rounded-md bg-gray-200 h-4 w-20" />}
                      subtitle="Data type distribution (grouped by dtype)"
                    >
                      <div className="mt-1 animate-pulse rounded-md bg-gray-200 h-3 w-40" />
                      <div className="mt-3">
                        <ChartSkeleton />
                      </div>
                    </SectionCard>
                  </div>
                </div>

                {/* Correlation Heatmap + Summary Statistics skeletons — same lg:grid-cols-2 layout */}
                <div className="mt-4 grid grid-cols-1 lg:grid-cols-2 gap-4">
                  <SectionCard
                    title={<div className="animate-pulse rounded-md bg-gray-200 h-4 w-36" />}
                    subtitle="Correlation matrix for numeric columns"
                  >
                    <ChartSkeleton />
                  </SectionCard>

                  <SectionCard
                    title={<div className="animate-pulse rounded-md bg-gray-200 h-4 w-32" />}
                    subtitle="Numeric columns summary"
                  >
                    <div className="animate-pulse rounded-md bg-gray-200 h-3 w-56" />
                    <div className="mt-3">
                      <TableSkeleton rows={4} columns={9} />
                    </div>
                  </SectionCard>
                </div>

              </div>
            ) : null}

            {!hasAnalysis && !isUploading && !file ? (
              <OnboardingSection onLoadSample={handleLoadSample} />
            ) : null}

{hasAnalysis ? (
              <StaggerContainer>
                <div ref={dashboardRef} className="mt-6">
                  <div data-export-section="stat-cards" className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
                    <StatCard
                      label="Total Rows"
                      value={derived?.rows ?? "—"}
                      hint="Total records"
                    />
                    <StatCard
                      label="Total Columns"
                      value={derived?.columns ?? "—"}
                      hint="Total features"
                    />
                    <StatCard
                      label="Missing Values"
                      value={derived?.missingTotal ?? "—"}
                      hint="Total null/NaN count"
                    />
                    <StatCard
                      label="Duplicate Rows"
                      value={derived?.duplicateRows ?? "—"}
                      hint="Rows duplicated across all columns"
                    />
                  </div>

                  <DataExplorer
                    key={uploadSession}
                    datasetVersion={uploadSession}
                    initialColumns={derived?.dataPreview?.length
                      ? Object.keys(derived.dataPreview[0])
                      : []}
                  />

                  {derived?.pdfMetadata ? (
                    <div className="mt-4 rounded-xl border border-gray-200 bg-white px-4 py-3 text-sm text-gray-600">
                      PDF analyzed: {String(derived.pdfMetadata.pages ?? 0)} pages,{" "}
                      {String(derived.pdfMetadata.tables_found ?? 0)} compatible tables analyzed.
                    </div>
                  ) : null}

                  {derived?.pdfMetadata ? (
                    <div className="mt-4">
                      <SectionCard
                        title="Extracted table preview"
                        subtitle={`First ${derived.dataPreview.length} records extracted from the PDF${
                          derived.dataPreviewTruncated ? " (preview only)" : ""
                        }`}
                      >
                        <KeyValueTable rows={derived.dataPreview} />
                      </SectionCard>
                    </div>
                  ) : null}

                  <div className="mt-6 grid grid-cols-1 lg:grid-cols-3 gap-4">
                    <div className="lg:col-span-2" data-export-section="missing-values">
                      <SectionCard title="Missing Values" subtitle="Missing count and percentage for every column">
                        <div className="text-sm text-gray-600">
                          Blank cells and null values are counted consistently.
                        </div>
                        <div className="mt-3">
                          <MissingValuesBarChart
                            missingValues={
                              (result?.missing_values as Record<string, number> | undefined) || {}
                            }
                          />
                        </div>
                        <div className="mt-3">
                          <KeyValueTable
                            rows={(derived?.missingValuesEntries || []).map((entry) => ({
                              Column: entry.column,
                              Missing: entry.missing,
                              "Missing (%)":
                                entry.percentage === null
                                  ? "—"
                                  : `${entry.percentage.toFixed(2)}%`,
                            }))}
                          />
                        </div>
                        {missingRecordCount > 0 ? (
                          <div className="mt-4">
                            <button
                              type="button"
                              className="rounded-lg border border-gray-300 px-3 py-2 text-sm font-medium text-gray-700 transition-colors hover:bg-gray-50"
                              onClick={() =>
                                setShowMissingRecords((showing) => !showing)
                              }
                              aria-expanded={showMissingRecords}
                            >
                              {showMissingRecords ? "Hide" : "Inspect"} records with missing values
                              {" "}({missingRecordCount})
                            </button>
                            {derived && showMissingRecords ? (
                              <div className="mt-3">
                                <p className="mb-2 text-xs text-gray-500">
                                  Showing {missingRecordRows.length} of{" "}
                                  {missingRecordCount} records.
                                  {missingRecordPreviewTruncated
                                    ? " The preview is limited to the first 25 records."
                                    : ""}
                                </p>
                                <KeyValueTable rows={missingRecordRows} />
                              </div>
                            ) : null}
                          </div>
                        ) : null}
                      </SectionCard>
                    </div>

                    <div data-export-section="data-types">
                      <SectionCard title="Data Types" subtitle="Columns grouped by how their values should be analyzed">
                        <div className="mt-1 text-sm text-gray-600">
                          Numeric, categorical, date, boolean, and identifier columns.
                        </div>
                        <div className="mt-3">
                          <DataTypesPieChart
                            columnTypes={derived?.columnTypes || {}}
                          />
                        </div>
                      </SectionCard>
                    </div>
                  </div>

                  <div className="mt-6 grid grid-cols-1 lg:grid-cols-2 gap-4">
                    <div data-export-section="correlation">
                      <SectionCard title="Correlation Heatmap" subtitle="Correlation matrix for numeric columns">
                        <CorrelationHeatmap
                          correlationMatrix={
                            (derived?.correlationMatrix as Record<string, Record<string, number | null>>)
                          }
                        />
                      </SectionCard>
                    </div>

                    <div data-export-section="summary-stats">
                      <SectionCard title="Summary Statistics" subtitle="Statistics appropriate to each column type">
                        <div>
                          <h3 className="text-sm font-semibold text-gray-800">
                            Numerical columns
                          </h3>
                          <div className="mt-2">
                            <KeyValueTable
                              rows={derived?.numericSummaryRows || []}
                            />
                          </div>
                        </div>
                        {categoricalSummaryRows.length ? (
                          <div className="mt-5">
                            <h3 className="text-sm font-semibold text-gray-800">
                              Categorical, date, boolean, and identifier columns
                            </h3>
                            <div className="mt-2">
                              <KeyValueTable
                                rows={categoricalSummaryRows}
                              />
                            </div>
                          </div>
                        ) : null}
                      </SectionCard>
                    </div>
                  </div>

                </div>
              </StaggerContainer>
            ) : null}

            <DataAgentSection
              key={`${uploadSession}-${hasAnalysis}`}
              hasDataset={hasAnalysis}
            />
          </DashboardShell>
        </div>
      </div>
    </main>
  );
}


