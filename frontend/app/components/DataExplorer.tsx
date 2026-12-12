"use client";

import { useCallback, useEffect, useMemo, useState } from "react";
import DataCleaningPanel, { type CleaningStatus } from "./DataCleaningPanel";
import AdvancedAnalytics from "./AdvancedAnalytics";

type DataRow = Record<string, unknown>;
type ColumnType = "numeric" | "date" | "categorical" | "text";
type FilterOperator =
  | "equals"
  | "greater_than"
  | "less_than"
  | "between"
  | "contains";

type DataFilter = {
  id: number;
  column: string;
  operator: FilterOperator;
  value: string;
  secondValue: string;
};

type DatasetResponse = {
  column_names: string[];
  selected_columns: string[];
  column_types: Record<string, ColumnType>;
  rows: DataRow[];
  row_numbers: number[];
  total_records: number;
  total_columns: number;
  matching_records: number;
  row_offset: number;
  page: number;
  page_size: number;
  page_count: number;
  categorical_options: Record<string, unknown[]>;
  categorical_options_truncated: string[];
};

type RowSelection =
  | { direction: "all" }
  | { direction: "first"; count: number }
  | { direction: "last"; count: number }
  | { direction: "range"; start: number; end: number };

type RetrievedRow = {
  rowNumber: number;
  values: DataRow;
};

type RetrievalResult = {
  rows: RetrievedRow[];
  columns: string[];
  start: number;
  end: number;
  selectionStart: number;
  selectionEnd: number;
  selectionOffset: number;
  totalRecords: number;
  totalColumns: number;
  matchingRecords: number;
};

type ValueLocation = {
  row_number: number;
  column_number: number;
  column_name: string;
  value: unknown;
};

type ValueFindResult = {
  matches: ValueLocation[];
  total_matches: number;
  total_records: number;
  total_columns: number;
  offset: number;
  limit: number;
};

const RETRIEVAL_PAGE_SIZE = 100;

function parseRowSelection(query: string): RowSelection | null {
  const normalized = query.trim().toLowerCase();
  if (/\b(?:all|entire|full)\s+(?:rows?|records?|table|dataset)\b/.test(normalized)) {
    return { direction: "all" };
  }

  const rangeMatch = normalized.match(
    /\brows?\s+(\d+)\s*(?:to|through|[-–—])\s*(\d+)\b/
  );
  if (rangeMatch) {
    const start = Number(rangeMatch[1]);
    const end = Number(rangeMatch[2]);
    return Number.isSafeInteger(start) &&
      Number.isSafeInteger(end) &&
      start > 0 &&
      end >= start
      ? { direction: "range", start, end }
      : null;
  }

  const firstMatch = normalized.match(
    /\b(?:first|top|beginning|initial)\s+(\d+)?\s*(?:rows?|records?)\b/
  );
  if (firstMatch) {
    const count = Number(firstMatch[1] || 1);
    return Number.isSafeInteger(count) && count > 0
      ? { direction: "first", count }
      : null;
  }

  const lastMatch = normalized.match(
    /\b(?:last|bottom|final)\s+(\d+)?\s*(?:rows?|records?)\b/
  );
  if (lastMatch) {
    const count = Number(lastMatch[1] || 1);
    return Number.isSafeInteger(count) && count > 0
      ? { direction: "last", count }
      : null;
  }

  const rowMatch = normalized.match(/\brow\s+(\d+)\b/);
  if (rowMatch) {
    const row = Number(rowMatch[1]);
    return row > 0 ? { direction: "range", start: row, end: row } : null;
  }

  const countMatch = normalized.match(/\b(\d+)\s+rows?\b/);
  if (countMatch) {
    const count = Number(countMatch[1]);
    return Number.isSafeInteger(count) && count > 0
      ? { direction: "first", count }
      : null;
  }

  return null;
}

function parseColumnSelection(
  query: string,
  availableColumns: string[]
): { columns: string[] | null; error: string | null } {
  const normalized = query
    .trim()
    .replace(/^(?:show|display|retrieve|select)\s+(?:the\s+)?/i, "");
  if (!normalized || /^(?:all|all columns)$/i.test(normalized)) {
    return { columns: null, error: null };
  }

  const firstMatch = normalized.match(/^(?:first|top)\s+(\d+)\s+columns?$/i);
  if (firstMatch) {
    const count = Number(firstMatch[1]);
    if (!Number.isSafeInteger(count) || count < 1 || count > availableColumns.length) {
      return {
        columns: null,
        error: `Choose between 1 and ${availableColumns.length} columns.`,
      };
    }
    return { columns: availableColumns.slice(0, count), error: null };
  }

  const rangeMatch = normalized.match(
    /^(?:columns?\s+)?(\d+)\s*(?:to|through|[-–—])\s*(\d+)\s*(?:columns?)?$/i
  );
  if (rangeMatch) {
    const start = Number(rangeMatch[1]);
    const end = Number(rangeMatch[2]);
    if (
      !Number.isSafeInteger(start) ||
      !Number.isSafeInteger(end) ||
      start < 1 ||
      end < start ||
      end > availableColumns.length
    ) {
      return {
        columns: null,
        error: `Column positions must be between 1 and ${availableColumns.length}.`,
      };
    }
    return { columns: availableColumns.slice(start - 1, end), error: null };
  }

  const columnNameList = normalized
    .replace(/\s+columns?$/i, "")
    .trim();
  const exactColumn = availableColumns.find(
    (column) => column.toLowerCase() === columnNameList.toLowerCase()
  );
  const names = (columnNameList.includes(",")
    ? columnNameList.split(",")
    : exactColumn
      ? [columnNameList]
      : columnNameList.split(/\s+and\s+/i)
  )
    .map((name) => name.trim())
    .filter(Boolean);
  if (!names.length) {
    return {
      columns: null,
      error: "Enter column names, “first 3 columns”, or a position range such as “columns 5-8”.",
    };
  }

  const selected: string[] = [];
  for (const name of names) {
    const exact = availableColumns.find((column) => column === name);
    const match =
      exact ?? availableColumns.find((column) => column.toLowerCase() === name.toLowerCase());
    if (!match) {
      return { columns: null, error: `Column “${name}” was not found.` };
    }
    if (!selected.includes(match)) selected.push(match);
  }
  return { columns: selected, error: null };
}

function defaultOperator(type: ColumnType | undefined): FilterOperator {
  return type === "numeric" ? "equals" : type === "categorical" ? "equals" : "contains";
}

function displayValue(value: unknown): string {
  if (value === null || value === undefined) return "—";
  if (typeof value === "object") return JSON.stringify(value);
  return String(value);
}

function formatNumber(value: number): string {
  return new Intl.NumberFormat().format(value);
}

export default function DataExplorer({
  datasetVersion,
  initialColumns,
}: {
  datasetVersion: number;
  initialColumns: string[];
}) {
  const [page, setPage] = useState(1);
  const [pageSize, setPageSize] = useState(10);
  const [search, setSearch] = useState("");
  const [filters, setFilters] = useState<DataFilter[]>([]);
  const [sort, setSort] = useState<{ column: string; order: "asc" | "desc" } | null>(null);
  const [hiddenColumns, setHiddenColumns] = useState<Set<string>>(new Set());
  const [showColumnControls, setShowColumnControls] = useState(false);
  const [response, setResponse] = useState<DatasetResponse | null>(null);
  const [columnTypes, setColumnTypes] = useState<Record<string, ColumnType>>({});
  const [isLoading, setIsLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [requestVersion, setRequestVersion] = useState(0);
  const [cleaningStatus, setCleaningStatus] = useState<CleaningStatus | null>(null);
  const [retrievalQuery, setRetrievalQuery] = useState("");
  const [retrievalResult, setRetrievalResult] = useState<RetrievalResult | null>(null);
  const [retrievalError, setRetrievalError] = useState<string | null>(null);
  const [isRetrieving, setIsRetrieving] = useState(false);
  const [columnSelection, setColumnSelection] = useState<string[] | null>(null);
  const [columnSelectionQuery, setColumnSelectionQuery] = useState("");
  const [findValue, setFindValue] = useState("");
  const [findResult, setFindResult] = useState<ValueFindResult | null>(null);
  const [findError, setFindError] = useState<string | null>(null);
  const [isFindingValue, setIsFindingValue] = useState(false);
  const refreshAfterCleaning = useCallback(
    () => setRequestVersion((version) => version + 1),
    []
  );

  const columns = response?.column_names ?? initialColumns;
  const activeFilters = useMemo(
    () =>
      filters.filter((filter) => {
        if (!filter.value.trim()) return false;
        return filter.operator !== "between" || filter.secondValue.trim().length > 0;
      }),
    [filters]
  );
  const requestUrl = useMemo(() => {
    const params = new URLSearchParams({
      page: String(page),
      page_size: String(pageSize),
      search,
      filter_columns: JSON.stringify(
        filters
          .filter((filter) => columnTypes[filter.column] === "categorical")
          .map((filter) => filter.column)
      ),
      filters: JSON.stringify(
        activeFilters.map((filter) => ({
          column: filter.column,
          operator: filter.operator,
          value: filter.value,
          ...(filter.operator === "between"
            ? { second_value: filter.secondValue }
            : {}),
        }))
      ),
    });
    if (sort) {
      params.set("sort_by", sort.column);
      params.set("sort_order", sort.order);
    }
    return `/api/dataset?${params.toString()}`;
  }, [activeFilters, columnTypes, filters, page, pageSize, search, sort]);

  useEffect(() => {
    const controller = new AbortController();
    const timer = setTimeout(async () => {
      setIsLoading(true);
      setError(null);
      try {
        const result = await fetch(requestUrl, {
          signal: controller.signal,
          cache: "no-store",
        });
        const data = (await result.json()) as DatasetResponse & { error?: string; detail?: string };
        if (!result.ok) {
          throw new Error(data.detail ?? data.error ?? "Unable to load dataset records.");
        }
        if (!Array.isArray(data.rows) || !Array.isArray(data.column_names)) {
          throw new Error("The dataset service returned an invalid table.");
        }
        setResponse(data);
        setColumnTypes(data.column_types);
      } catch (fetchError) {
        if (fetchError instanceof Error && fetchError.name === "AbortError") return;
        setError(
          fetchError instanceof Error
            ? fetchError.message
            : "Unable to load dataset records."
        );
      } finally {
        if (!controller.signal.aborted) setIsLoading(false);
      }
    }, 200);

    return () => {
      clearTimeout(timer);
      controller.abort();
    };
  }, [datasetVersion, requestUrl, requestVersion]);

  const updateFilter = (id: number, patch: Partial<DataFilter>) => {
    setPage(1);
    setFilters((current) =>
      current.map((filter) =>
        filter.id === id ? { ...filter, ...patch } : filter
      )
    );
  };

  const addFilter = () => {
    const column = columns[0];
    if (!response || !column) return;
    setPage(1);
    setFilters((current) => [
      ...current,
      {
        id: Date.now() + current.length,
        column,
        operator: defaultOperator(columnTypes[column]),
        value: "",
        secondValue: "",
      },
    ]);
  };

  const changeFilterColumn = (id: number, column: string) => {
    updateFilter(id, {
      column,
      operator: defaultOperator(columnTypes[column]),
      value: "",
      secondValue: "",
    });
  };

  const toggleSort = (column: string) => {
    setPage(1);
    setSort((current) =>
      current?.column === column
        ? { column, order: current.order === "asc" ? "desc" : "asc" }
        : { column, order: "asc" }
    );
  };

  const toggleColumn = (column: string) => {
    setHiddenColumns((current) => {
      const next = new Set(current);
      if (next.has(column)) next.delete(column);
      else next.add(column);
      return next;
    });
  };

  const visibleColumns = columns.filter((column) => !hiddenColumns.has(column));
  const checkedRetrievedColumns = columnSelection ?? columns;
  const firstRecord = response?.matching_records
    ? (page - 1) * pageSize + 1
    : 0;
  const lastRecord = Math.min(page * pageSize, response?.matching_records ?? 0);

  const applyColumnSelection = () => {
    const result = parseColumnSelection(columnSelectionQuery, columns);
    if (result.error) {
      setRetrievalError(result.error);
      return;
    }
    setColumnSelection(result.columns);
    setRetrievalError(null);
  };

  const findValueLocations = useCallback(async (value: string, offset = 0) => {
    if (!value.trim()) {
      setFindError("Enter a value to search for.");
      setFindResult(null);
      return;
    }

    setIsFindingValue(true);
    setFindError(null);
    setFindResult(null);
    try {
      const params = new URLSearchParams({
        value,
        offset: String(offset),
        limit: String(RETRIEVAL_PAGE_SIZE),
      });
      const response = await fetch(`/api/dataset/find?${params.toString()}`, {
        cache: "no-store",
      });
      const data = (await response.json()) as ValueFindResult & {
        error?: string;
        detail?: string;
      };
      if (!response.ok) {
        throw new Error(
          data.detail ?? data.error ?? "Unable to search the dataset."
        );
      }
      if (
        !Array.isArray(data.matches) ||
        typeof data.total_matches !== "number" ||
        typeof data.total_records !== "number" ||
        typeof data.total_columns !== "number" ||
        data.matches.some(
          (match) =>
            typeof match.row_number !== "number" ||
            typeof match.column_number !== "number" ||
            typeof match.column_name !== "string"
        )
      ) {
        throw new Error("The dataset service returned invalid value locations.");
      }
      setFindResult(data);
    } catch (error) {
      setFindError(
        error instanceof Error ? error.message : "Unable to search the dataset."
      );
    } finally {
      setIsFindingValue(false);
    }
  }, []);

  const toggleRetrievedColumn = (column: string, checked: boolean) => {
    const current = columnSelection ?? columns;
    const next = checked
      ? [...current, column]
      : current.filter((selected) => selected !== column);
    setColumnSelection(Array.from(new Set(next)));
    setColumnSelectionQuery("");
  };

  const retrieveRows = useCallback(async (query: string, selectionOffset = 0) => {
    const explicitRange = query.match(
      /\brows?\s+(\d+)\s*(?:to|through|[-–—])\s*(\d+)\b/i
    );
    if (explicitRange) {
      const start = Number(explicitRange[1]);
      const end = Number(explicitRange[2]);
      if (
        !Number.isSafeInteger(start) ||
        !Number.isSafeInteger(end) ||
        start < 1 ||
        end < start
      ) {
        setRetrievalError(
          "Invalid row range. Row positions start at 1, and the ending row must be greater than or equal to the starting row."
        );
        setRetrievalResult(null);
        return;
      }
    }

    const explicitRow = query.match(/\brow\s+(\d+)\b/i);
    if (
      explicitRow &&
      (!Number.isSafeInteger(Number(explicitRow[1])) ||
        Number(explicitRow[1]) < 1)
    ) {
      setRetrievalError("Row positions start at 1. Enter a positive row number.");
      setRetrievalResult(null);
      return;
    }

    const inlinePositionColumns = query.match(
      /\b(?:first|top)\s+\d+\s+columns?\b|\bcolumns?\s+\d+\s*(?:to|through|[-–—])\s*\d+\b/i
    );
    const inlineNamedColumns = query.match(
      /\bcolumns?\s+(.+?)(?=\s+for\s+rows?\b|$)/i
    );
    const inlineTrailingColumns =
      query.match(/\bof\s+(?:the\s+)?(.+?)\s+columns?\b/i) ??
      query.match(
        /\b(?:show|display|retrieve|select)\s+(?:the\s+)?(.+?)\s+columns?\s*$/i
      );
    const inlineColumnQuery =
      inlinePositionColumns?.[0] ??
      inlineNamedColumns?.[1] ??
      inlineTrailingColumns?.[1] ??
      null;
    const hasColumnRequest =
      Boolean(columnSelectionQuery.trim()) ||
      columnSelection !== null ||
      Boolean(inlineColumnQuery);
    const selection =
      parseRowSelection(query) ??
      (hasColumnRequest ? { direction: "all" as const } : null);
    if (!selection) {
      setRetrievalError(
        "Try a row range such as “rows 10 to 20”, enter column names, or choose columns below."
      );
      setRetrievalResult(null);
      return;
    }

    const parsedColumns = columnSelectionQuery.trim()
      ? parseColumnSelection(columnSelectionQuery, columns)
      : columnSelection !== null
        ? { columns: columnSelection, error: null }
        : inlineColumnQuery
          ? parseColumnSelection(inlineColumnQuery, columns)
          : { columns: null, error: null };
    if (parsedColumns.error) {
      setRetrievalError(parsedColumns.error);
      setRetrievalResult(null);
      return;
    }
    const selectedColumns = parsedColumns.columns?.filter((column) =>
      columns.includes(column)
    ) ?? null;
    if (selectedColumns && !selectedColumns.length) {
      setRetrievalError("Select at least one column, or choose All columns.");
      setRetrievalResult(null);
      return;
    }
    setIsRetrieving(true);
    setRetrievalError(null);
    setRetrievalResult(null);

    const fetchSlice = async (
      offset: number,
      limit: number
    ): Promise<DatasetResponse> => {
      const params = new URLSearchParams(requestUrl.split("?")[1] ?? "");
      params.set("page", "1");
      params.set("offset", String(offset));
      params.set("limit", String(limit));
      if (selectedColumns) {
        params.set("columns", JSON.stringify(selectedColumns));
      } else {
        params.delete("columns");
      }
      const result = await fetch(`/api/dataset?${params.toString()}`, {
        cache: "no-store",
      });
      const data = (await result.json()) as DatasetResponse & {
        error?: string;
        detail?: string;
      };
      if (!result.ok) {
        throw new Error(data.detail ?? data.error ?? "Unable to retrieve table rows.");
      }
      if (
        !Array.isArray(data.rows) ||
        !Array.isArray(data.column_names) ||
        !Array.isArray(data.selected_columns) ||
        !Array.isArray(data.row_numbers)
      ) {
        throw new Error("The dataset service returned an invalid table.");
      }
      return data;
    };

    try {
      let metadata: DatasetResponse | null = null;
      if (selection.direction === "last") {
        metadata = await fetchSlice(0, 1);
      }

      const matchingRecords = metadata?.matching_records;
      const selectionStart =
        selection.direction === "range"
          ? selection.start
          : selection.direction === "last" && matchingRecords !== undefined
            ? Math.max(1, matchingRecords - selection.count + 1)
            : 1;
      const requestedEnd =
        selection.direction === "range"
          ? selection.end
          : selection.direction === "last" && matchingRecords !== undefined
            ? matchingRecords
            : selection.direction === "first"
              ? selection.count
              : Number.MAX_SAFE_INTEGER;

      if (metadata?.matching_records === 0) {
        setRetrievalResult({
          rows: [],
          columns: metadata.selected_columns,
          start: 0,
          end: 0,
          selectionStart: 0,
          selectionEnd: 0,
          selectionOffset: 0,
          totalRecords: metadata.total_records,
          totalColumns: metadata.total_columns,
          matchingRecords: metadata.matching_records,
        });
        return;
      }

      const start = selectionStart + selectionOffset;
      if (!Number.isSafeInteger(selectionOffset) || selectionOffset < 0) {
        throw new Error("The requested row page is outside the selected range.");
      }
      if (
        selection.direction !== "all" &&
        selection.direction !== "last" &&
        start > requestedEnd
      ) {
        throw new Error("The requested row page is outside the selected range.");
      }

      const requestLimit =
        selection.direction === "all"
          ? RETRIEVAL_PAGE_SIZE
          : Math.min(RETRIEVAL_PAGE_SIZE, requestedEnd - start + 1);
      const page =
        metadata ?? (await fetchSlice(start - 1, requestLimit));
      const pageData =
        metadata && selection.direction === "last"
          ? await fetchSlice(start - 1, requestLimit)
          : page;

      if (pageData.matching_records === 0) {
        setRetrievalResult({
          rows: [],
          columns: pageData.selected_columns,
          start: 0,
          end: 0,
          selectionStart: 0,
          selectionEnd: 0,
          selectionOffset: 0,
          totalRecords: pageData.total_records,
          totalColumns: pageData.total_columns,
          matchingRecords: pageData.matching_records,
        });
        return;
      }

      if (start > pageData.matching_records) {
        throw new Error(
          `Row ${start} is outside the ${formatNumber(pageData.matching_records)} matching rows. Valid positions are 1 to ${formatNumber(pageData.matching_records)}.`
        );
      }
      if (
        selection.direction === "range" &&
        requestedEnd > pageData.matching_records
      ) {
        throw new Error(
          `Rows ${selection.start}–${selection.end} exceed the ${formatNumber(pageData.matching_records)} matching rows. Valid positions are 1 to ${formatNumber(pageData.matching_records)}.`
        );
      }

      const selectionEnd =
        selection.direction === "all"
          ? pageData.matching_records
          : Math.min(requestedEnd, pageData.matching_records);
      if (start > selectionEnd) {
        throw new Error("The requested row page is outside the selected range.");
      }
      const end = Math.min(selectionEnd, start + RETRIEVAL_PAGE_SIZE - 1);
      const expectedRowCount = end - start + 1;
      if (pageData.rows.length !== expectedRowCount) {
        throw new Error(
          `The dataset service returned ${pageData.rows.length} rows; expected ${expectedRowCount}. Please retry the request.`
        );
      }

      setRetrievalResult({
        rows: pageData.rows.map((values, index) => ({
          rowNumber: pageData.row_numbers[index],
          values,
        })),
        columns: pageData.selected_columns,
        start,
        end,
        selectionStart,
        selectionEnd,
        selectionOffset,
        totalRecords: pageData.total_records,
        totalColumns: pageData.total_columns,
        matchingRecords: pageData.matching_records,
      });
    } catch (error) {
      setRetrievalError(
        error instanceof Error ? error.message : "Unable to retrieve table rows."
      );
    } finally {
      setIsRetrieving(false);
    }
  }, [columnSelection, columnSelectionQuery, columns, requestUrl]);

  return (
    <>
    <section className="mt-6 overflow-hidden rounded-xl border border-gray-200 bg-white">
      <div className="border-b border-gray-100 px-4 py-4 sm:px-5">
        <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
          <div>
            <div className="flex flex-wrap items-center gap-2">
              <h2 className="text-base font-semibold text-gray-900">Data explorer</h2>
              {cleaningStatus ? (
                <span className="rounded-full bg-gray-100 px-2.5 py-1 text-[11px] font-medium text-gray-600">
                  {cleaningStatus.is_cleaned ? "Cleaned working copy" : "Original upload"}
                </span>
              ) : null}
            </div>
            <p className="mt-0.5 text-sm text-gray-500">
              Search, filter, sort, and inspect extracted records.
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            <label className="sr-only" htmlFor="dataset-search">Search all columns</label>
            <div className="relative min-w-0 flex-1 sm:w-64 sm:flex-none">
              <input
                id="dataset-search"
                type="search"
                value={search}
                onChange={(event) => {
                  setPage(1);
                  setSearch(event.target.value);
                }}
                placeholder="Search all columns"
                className="w-full rounded-lg border border-gray-300 px-3 py-2 pr-9 text-sm text-gray-900 placeholder:text-gray-400 focus:border-gray-900 focus:outline-none focus:ring-2 focus:ring-gray-900/20"
              />
              {search ? (
                <button
                  type="button"
                  aria-label="Clear search"
                  onClick={() => {
                    setPage(1);
                    setSearch("");
                  }}
                  className="absolute right-2 top-1/2 -translate-y-1/2 rounded p-1 text-gray-500 hover:bg-gray-100"
                >
                  ×
                </button>
              ) : null}
            </div>
            <button
              type="button"
              onClick={() => setShowColumnControls((visible) => !visible)}
              aria-expanded={showColumnControls}
              className="rounded-lg border border-gray-300 px-3 py-2 text-sm font-medium text-gray-700 hover:bg-gray-50"
            >
              Columns
            </button>
          </div>
        </div>

        <section
          aria-labelledby="quick-row-lookup-heading"
          className="mt-4 rounded-lg border border-gray-200 bg-gray-50/70 p-3 sm:p-4"
        >
          <div className="flex flex-col gap-3 sm:flex-row sm:items-end">
            <div className="min-w-0 flex-1">
              <h3
                id="quick-row-lookup-heading"
                className="text-sm font-semibold text-gray-900"
              >
                Table lookup
              </h3>
              <p className="mt-0.5 text-xs text-gray-500">
                Read-only results use the search, filters, and sorting active at retrieval time.
              </p>
              <label className="sr-only" htmlFor="quick-row-lookup">
                Describe which rows to retrieve
              </label>
              <input
                id="quick-row-lookup"
                type="text"
                value={retrievalQuery}
                onChange={(event) => setRetrievalQuery(event.target.value)}
                onKeyDown={(event) => {
                  if (event.key === "Enter") {
                    event.preventDefault();
                    void retrieveRows(retrievalQuery);
                  }
                }}
                maxLength={200}
                placeholder="e.g. first 3 rows and columns 1-3"
                disabled={isRetrieving}
                className="mt-2 w-full rounded-lg border border-gray-300 bg-white px-3 py-2 text-sm text-gray-900 placeholder:text-gray-400 focus:border-gray-900 focus:outline-none focus:ring-2 focus:ring-gray-900/20 disabled:bg-gray-100"
              />
            </div>
            <button
              type="button"
              onClick={() => void retrieveRows(retrievalQuery)}
              disabled={
                isRetrieving ||
                (!retrievalQuery.trim() &&
                  !columnSelectionQuery.trim() &&
                  !(columnSelection && columnSelection.length > 0))
              }
              className="rounded-lg bg-gray-900 px-4 py-2 text-sm font-semibold text-white hover:bg-gray-800 disabled:cursor-not-allowed disabled:bg-gray-300"
            >
              {isRetrieving ? "Retrieving…" : "Retrieve rows"}
            </button>
          </div>

          <div className="mt-2 flex flex-wrap gap-2">
            {["first 3 rows", "last 5 rows"].map((example) => (
              <button
                key={example}
                type="button"
                disabled={isRetrieving}
                onClick={() => {
                  setRetrievalQuery(example);
                  void retrieveRows(example);
                }}
                className="rounded-full border border-gray-200 bg-white px-2.5 py-1 text-xs text-gray-600 hover:bg-gray-100 disabled:opacity-50"
              >
                {example}
              </button>
            ))}
            <span className="self-center text-xs text-gray-500">
              Results are paged in batches of 100; use the controls below to traverse longer ranges.
            </span>
          </div>

          <div className="mt-3 grid gap-3 lg:grid-cols-2">
            <div className="rounded-lg border border-gray-200 bg-white p-3">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <label
                  htmlFor="column-selection-query"
                  className="text-xs font-semibold text-gray-700"
                >
                  Choose columns
                </label>
                <span className="text-xs text-gray-500">
                  {columnSelection === null
                    ? `All ${formatNumber(columns.length)} selected`
                    : `${formatNumber(columnSelection.length)} of ${formatNumber(columns.length)} selected`}
                </span>
              </div>
              <p className="mt-1 text-xs text-gray-500">
                Click a box or its name to select columns. Names entered above take precedence over checked boxes; either overrides column names in the row request.
              </p>
              <div className="mt-2 flex gap-2">
                <input
                  id="column-selection-query"
                  type="text"
                  value={columnSelectionQuery}
                  onChange={(event) => setColumnSelectionQuery(event.target.value)}
                  onKeyDown={(event) => {
                    if (event.key === "Enter") {
                      event.preventDefault();
                      applyColumnSelection();
                    }
                  }}
                  placeholder="Name, Age, Salary or columns 5-8"
                  disabled={isRetrieving}
                  className="min-w-0 flex-1 rounded-lg border border-gray-300 px-3 py-2 text-sm text-gray-900 placeholder:text-gray-400 focus:border-gray-900 focus:outline-none focus:ring-2 focus:ring-gray-900/20 disabled:bg-gray-100"
                />
                <button
                  type="button"
                  onClick={applyColumnSelection}
                  disabled={isRetrieving || !columns.length}
                  className="rounded-lg border border-gray-300 px-3 py-2 text-xs font-semibold text-gray-700 hover:bg-gray-50 disabled:opacity-50"
                >
                  Apply
                </button>
              </div>
              <div className="mt-2">
                <p className="text-[11px] font-medium text-gray-600">
                  Checked column names
                </p>
                <div
                  aria-label="Checked column names"
                  className="mt-1 flex max-h-16 flex-wrap gap-1 overflow-y-auto rounded-md bg-gray-50 p-1.5"
                >
                  {checkedRetrievedColumns.length ? (
                    checkedRetrievedColumns.map((column, index) => (
                      <span
                        key={`${column}-${index}`}
                        className="max-w-full truncate rounded bg-white px-1.5 py-0.5 text-[11px] text-gray-700"
                      >
                        {column}
                      </span>
                    ))
                  ) : (
                    <span className="text-[11px] text-gray-500">
                      No columns selected
                    </span>
                  )}
                </div>
              </div>
              <div className="mt-2 flex flex-wrap gap-3 text-xs">
                <button
                  type="button"
                  onClick={() => {
                    setColumnSelection(null);
                    setColumnSelectionQuery("");
                  }}
                  disabled={isRetrieving}
                  className="font-medium text-gray-700 underline underline-offset-2 disabled:opacity-50"
                >
                  All columns
                </button>
                <button
                  type="button"
                  onClick={() => {
                    setColumnSelection([]);
                    setColumnSelectionQuery("");
                  }}
                  disabled={isRetrieving}
                  className="font-medium text-gray-700 underline underline-offset-2 disabled:opacity-50"
                >
                  Clear selection
                </button>
              </div>
              <div className="mt-3 max-h-48 overflow-auto rounded-md border border-gray-100 p-2">
                {columns.length ? (
                  <div className="flex flex-wrap gap-x-4 gap-y-2">
                    {columns.map((column) => (
                      <label
                        key={column}
                        className="inline-flex max-w-full cursor-pointer items-center gap-2 text-xs text-gray-700 hover:text-gray-900"
                      >
                        <input
                          type="checkbox"
                          checked={
                            columnSelection === null ||
                            columnSelection.includes(column)
                          }
                          onChange={(event) =>
                            toggleRetrievedColumn(column, event.target.checked)
                          }
                          disabled={isRetrieving}
                          className="rounded border-gray-300 text-gray-900 focus:ring-gray-900"
                        />
                        <span className="truncate">{column}</span>
                      </label>
                    ))}
                  </div>
                ) : (
                  <p className="text-xs text-gray-500">No columns available.</p>
                )}
              </div>
            </div>

            <div className="rounded-lg border border-gray-200 bg-white p-3">
              <p className="text-xs font-semibold text-gray-700">
                Find a value and its location
              </p>
              <p className="mt-1 text-xs text-gray-500">
                Search every cell for an exact, case-insensitive value. Positions are 1-based and ordered by column, then row.
              </p>
              <label className="sr-only" htmlFor="find-cell-value">
                Value to find in the table
              </label>
              <div className="mt-2 flex gap-2">
                <input
                  id="find-cell-value"
                  type="text"
                  value={findValue}
                  onChange={(event) => {
                    setFindValue(event.target.value);
                    setFindResult(null);
                    setFindError(null);
                  }}
                  onKeyDown={(event) => {
                    if (event.key === "Enter") {
                      event.preventDefault();
                      void findValueLocations(findValue);
                    }
                  }}
                  maxLength={1000}
                  placeholder="Enter a value, e.g. ID-204"
                  disabled={isFindingValue}
                  className="min-w-0 flex-1 rounded-lg border border-gray-300 px-3 py-2 text-sm text-gray-900 placeholder:text-gray-400 focus:border-gray-900 focus:outline-none focus:ring-2 focus:ring-gray-900/20 disabled:bg-gray-100"
                />
                <button
                  type="button"
                  onClick={() => void findValueLocations(findValue)}
                  disabled={isFindingValue || !findValue.trim()}
                  className="rounded-lg border border-gray-300 px-3 py-2 text-xs font-semibold text-gray-700 hover:bg-gray-50 disabled:cursor-not-allowed disabled:opacity-50"
                >
                  {isFindingValue ? "Searching…" : "Find"}
                </button>
              </div>
              {findError ? (
                <p
                  className="mt-2 rounded-md border border-red-200 bg-red-50 px-3 py-2 text-xs text-red-800"
                  role="alert"
                >
                  {findError}
                </p>
              ) : null}
              {findResult ? (
                <div className="mt-2 overflow-hidden rounded-md border border-gray-100">
                  <p className="border-b border-gray-100 px-2.5 py-2 text-xs text-gray-600">
                    {findResult.total_matches
                      ? `Matches ${formatNumber(findResult.offset + 1)}–${formatNumber(findResult.offset + findResult.matches.length)} of ${formatNumber(findResult.total_matches)} · ${formatNumber(findResult.total_records)} rows × ${formatNumber(findResult.total_columns)} columns`
                      : `No exact matches · ${formatNumber(findResult.total_records)} rows × ${formatNumber(findResult.total_columns)} columns`}
                  </p>
                  {findResult.matches.length ? (
                    <>
                      <div className="max-h-36 overflow-auto">
                        <table className="w-full border-collapse text-left text-xs">
                          <thead className="sticky top-0 bg-gray-50">
                            <tr>
                              <th className="px-2.5 py-2 font-semibold text-gray-700">
                                Row #
                              </th>
                              <th className="px-2.5 py-2 font-semibold text-gray-700">
                                Column #
                              </th>
                              <th className="px-2.5 py-2 font-semibold text-gray-700">
                                Column name
                              </th>
                              <th className="px-2.5 py-2 font-semibold text-gray-700">
                                Value
                              </th>
                            </tr>
                          </thead>
                          <tbody>
                            {findResult.matches.map((match) => (
                              <tr
                                key={`${match.row_number}-${match.column_number}`}
                                className="border-t border-gray-100"
                              >
                                <td className="px-2.5 py-2 text-gray-700">
                                  {formatNumber(match.row_number)}
                                </td>
                                <td className="px-2.5 py-2 text-gray-700">
                                  {formatNumber(match.column_number)}
                                </td>
                                <td className="px-2.5 py-2 text-gray-700">
                                  {match.column_name}
                                </td>
                                <td className="max-w-32 truncate px-2.5 py-2 text-gray-700">
                                  {displayValue(match.value)}
                                </td>
                              </tr>
                            ))}
                          </tbody>
                        </table>
                      </div>
                      {findResult.total_matches > findResult.limit ? (
                        <div className="flex items-center justify-between border-t border-gray-100 px-2.5 py-2">
                          <button
                            type="button"
                            onClick={() =>
                              void findValueLocations(
                                findValue,
                                Math.max(0, findResult.offset - findResult.limit)
                              )
                            }
                            disabled={isFindingValue || findResult.offset === 0}
                            className="text-xs font-medium text-gray-700 underline underline-offset-2 disabled:opacity-40"
                          >
                            Previous matches
                          </button>
                          <button
                            type="button"
                            onClick={() =>
                              void findValueLocations(
                                findValue,
                                findResult.offset + findResult.limit
                              )
                            }
                            disabled={
                              isFindingValue ||
                              findResult.offset + findResult.matches.length >=
                                findResult.total_matches
                            }
                            className="text-xs font-medium text-gray-700 underline underline-offset-2 disabled:opacity-40"
                          >
                            Next matches
                          </button>
                        </div>
                      ) : null}
                    </>
                  ) : null}
                </div>
              ) : null}
            </div>
          </div>

          {retrievalError ? (
            <p
              className="mt-3 rounded-md border border-red-200 bg-red-50 px-3 py-2 text-sm text-red-800"
              role="alert"
            >
              {retrievalError}
            </p>
          ) : null}

          {retrievalResult ? (
            <div className="mt-3 overflow-hidden rounded-lg border border-gray-200 bg-white">
              <div className="flex flex-wrap items-center justify-between gap-2 border-b border-gray-100 px-3 py-2">
                <p className="text-xs text-gray-600" aria-live="polite">
                  {retrievalResult.rows.length
                    ? `Rows ${formatNumber(retrievalResult.start)}–${formatNumber(retrievalResult.end)} of selected rows ${formatNumber(retrievalResult.selectionStart)}–${formatNumber(retrievalResult.selectionEnd)} · ${formatNumber(retrievalResult.matchingRecords)} matching / ${formatNumber(retrievalResult.totalRecords)} total rows · ${formatNumber(retrievalResult.columns.length)} / ${formatNumber(retrievalResult.totalColumns)} columns`
                    : `No matching rows · ${formatNumber(retrievalResult.totalRecords)} total rows · ${formatNumber(retrievalResult.totalColumns)} columns`}
                </p>
                {retrievalResult.rows.length ? (
                  <div className="flex items-center gap-2">
                    <button
                      type="button"
                      disabled={isRetrieving || retrievalResult.selectionOffset === 0}
                      onClick={() =>
                        void retrieveRows(
                          retrievalQuery,
                          Math.max(
                            0,
                            retrievalResult.selectionOffset - RETRIEVAL_PAGE_SIZE
                          )
                        )
                      }
                      className="rounded-md border border-gray-300 px-2.5 py-1 text-xs font-medium text-gray-700 hover:bg-gray-50 disabled:cursor-not-allowed disabled:opacity-40"
                    >
                      Previous
                    </button>
                    <button
                      type="button"
                      disabled={
                        isRetrieving ||
                        retrievalResult.end >= retrievalResult.selectionEnd
                      }
                      onClick={() =>
                        void retrieveRows(
                          retrievalQuery,
                          retrievalResult.selectionOffset + RETRIEVAL_PAGE_SIZE
                        )
                      }
                      className="rounded-md border border-gray-300 px-2.5 py-1 text-xs font-medium text-gray-700 hover:bg-gray-50 disabled:cursor-not-allowed disabled:opacity-40"
                    >
                      Next
                    </button>
                  </div>
                ) : null}
              </div>
              {retrievalResult.rows.length ? (
                <div className="max-h-64 overflow-auto">
                  <table className="w-full min-w-max border-collapse text-left text-xs sm:text-sm">
                    <thead className="sticky top-0 z-10 bg-gray-50">
                      <tr>
                        <th className="border-b border-gray-200 px-3 py-2 font-semibold text-gray-700">
                          Row
                        </th>
                        {retrievalResult.columns.map((column) => (
                          <th
                            key={column}
                            scope="col"
                            className="max-w-56 border-b border-gray-200 px-3 py-2 font-semibold text-gray-700"
                          >
                            {column}
                          </th>
                        ))}
                      </tr>
                    </thead>
                    <tbody>
                      {retrievalResult.rows.map((row) => (
                        <tr
                          key={row.rowNumber}
                          className="border-b border-gray-100 last:border-0"
                        >
                          <th
                            scope="row"
                            className="px-3 py-2 font-medium text-gray-500"
                          >
                            {row.rowNumber}
                          </th>
                          {retrievalResult.columns.map((column) => (
                            <td
                              key={column}
                              className="max-w-56 whitespace-normal break-words px-3 py-2 text-gray-800"
                            >
                              {displayValue(row.values[column])}
                            </td>
                          ))}
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              ) : null}
            </div>
          ) : null}
        </section>

        {showColumnControls ? (
          <div className="mt-3 rounded-lg bg-gray-50 p-3">
            <div className="mb-2 flex items-center justify-between gap-3">
              <p className="text-xs font-semibold uppercase tracking-wide text-gray-500">Visible columns</p>
              <button
                type="button"
                onClick={() => setHiddenColumns(new Set())}
                className="text-xs font-medium text-gray-700 underline underline-offset-2"
              >
                Reset visibility
              </button>
            </div>
            <div className="flex flex-wrap gap-x-4 gap-y-2">
              {columns.map((column) => (
                <label key={column} className="inline-flex items-center gap-2 text-sm text-gray-700">
                  <input
                    type="checkbox"
                    checked={!hiddenColumns.has(column)}
                    onChange={() => toggleColumn(column)}
                    className="rounded border-gray-300 text-gray-900 focus:ring-gray-900"
                  />
                  <span>{column}</span>
                </label>
              ))}
            </div>
          </div>
        ) : null}

        <div className="mt-3">
          <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
            <span className="text-sm font-medium text-gray-700">Filters</span>
            <div className="flex gap-3">
              {filters.length ? (
                <button
                  type="button"
                  onClick={() => {
                    setPage(1);
                    setFilters([]);
                  }}
                  className="text-xs font-medium text-gray-600 underline underline-offset-2"
                >
                  Clear all
                </button>
              ) : null}
              <button
                type="button"
                onClick={addFilter}
                disabled={!response || !columns.length}
                className="text-xs font-semibold text-gray-900 underline underline-offset-2 disabled:text-gray-400"
              >
                Add filter
              </button>
            </div>
          </div>
          {filters.length ? (
            <div className="space-y-2">
              {filters.map((filter) => {
                const type = columnTypes[filter.column];
                const operators: FilterOperator[] =
                  type === "numeric"
                    ? ["equals", "greater_than", "less_than", "between"]
                    : type === "categorical"
                      ? ["equals"]
                      : ["contains", "equals"];
                const options = response?.categorical_options?.[filter.column] ?? [];
                return (
                  <div key={filter.id} className="flex flex-wrap items-center gap-2">
                    <label className="sr-only" htmlFor={`filter-column-${filter.id}`}>Filter column</label>
                    <select
                      id={`filter-column-${filter.id}`}
                      value={filter.column}
                      onChange={(event) => changeFilterColumn(filter.id, event.target.value)}
                      className="min-w-32 rounded-lg border border-gray-300 bg-white px-2.5 py-2 text-sm"
                    >
                      {columns.map((column) => <option key={column} value={column}>{column}</option>)}
                    </select>
                    <label className="sr-only" htmlFor={`filter-operator-${filter.id}`}>Filter operator</label>
                    <select
                      id={`filter-operator-${filter.id}`}
                      value={filter.operator}
                      onChange={(event) => updateFilter(filter.id, {
                        operator: event.target.value as FilterOperator,
                        value: "",
                        secondValue: "",
                      })}
                      className="rounded-lg border border-gray-300 bg-white px-2.5 py-2 text-sm"
                    >
                      {operators.map((operator) => (
                        <option key={operator} value={operator}>
                          {operator.replaceAll("_", " ")}
                        </option>
                      ))}
                    </select>
                    {type === "categorical" ? (
                      <>
                        <label className="sr-only" htmlFor={`filter-value-${filter.id}`}>Filter value</label>
                        <select
                          id={`filter-value-${filter.id}`}
                          value={filter.value}
                          onChange={(event) => updateFilter(filter.id, { value: event.target.value })}
                          className="min-w-36 rounded-lg border border-gray-300 bg-white px-2.5 py-2 text-sm"
                        >
                          <option value="">Select a value</option>
                          {options.map((option, index) => (
                            <option key={`${String(option)}-${index}`} value={String(option)}>
                              {displayValue(option)}
                            </option>
                          ))}
                        </select>
                        {response?.categorical_options_truncated.includes(filter.column) ? (
                          <span className="text-xs text-gray-500">Showing first 500 values</span>
                        ) : null}
                      </>
                    ) : (
                      <>
                        <label className="sr-only" htmlFor={`filter-value-${filter.id}`}>Filter value</label>
                        <input
                          id={`filter-value-${filter.id}`}
                          type={type === "numeric" ? "number" : "text"}
                          value={filter.value}
                          onChange={(event) => updateFilter(filter.id, { value: event.target.value })}
                          placeholder={type === "numeric" ? "Value" : "Text"}
                          className="w-36 rounded-lg border border-gray-300 px-2.5 py-2 text-sm"
                        />
                        {filter.operator === "between" ? (
                          <>
                            <span className="text-sm text-gray-500">and</span>
                            <label className="sr-only" htmlFor={`filter-end-${filter.id}`}>Upper value</label>
                            <input
                              id={`filter-end-${filter.id}`}
                              type="number"
                              value={filter.secondValue}
                              onChange={(event) => updateFilter(filter.id, { secondValue: event.target.value })}
                              placeholder="Upper value"
                              className="w-36 rounded-lg border border-gray-300 px-2.5 py-2 text-sm"
                            />
                          </>
                        ) : null}
                      </>
                    )}
                    <button
                      type="button"
                      aria-label={`Remove ${filter.column} filter`}
                      onClick={() => {
                        setPage(1);
                        setFilters((current) => current.filter((item) => item.id !== filter.id));
                      }}
                      className="rounded p-1.5 text-gray-500 hover:bg-gray-100 hover:text-gray-900"
                    >
                      ×
                    </button>
                  </div>
                );
              })}
            </div>
          ) : (
            <p className="text-xs text-gray-500">No filters applied.</p>
          )}
        </div>
      </div>

      <div className="flex flex-wrap items-center justify-between gap-3 px-4 py-3 sm:px-5">
        <p className="text-sm text-gray-600" aria-live="polite">
          {response
            ? `${formatNumber(response.total_records)} total rows · ${formatNumber(response.total_columns)} total columns · ${formatNumber(response.matching_records)} matching rows`
            : "Loading dataset…"}
        </p>
        <label className="flex items-center gap-2 text-sm text-gray-600">
          Rows per page
          <select
            value={pageSize}
            onChange={(event) => {
              setPage(1);
              setPageSize(Number(event.target.value));
            }}
            className="rounded-lg border border-gray-300 bg-white px-2 py-1.5 text-sm text-gray-900"
          >
            {[10, 25, 50, 100].map((size) => <option key={size} value={size}>{size}</option>)}
          </select>
        </label>
      </div>

      {error ? (
        <div className="mx-4 mb-4 rounded-lg border border-red-200 bg-red-50 p-4 text-sm text-red-800 sm:mx-5" role="alert">
          <p>{error}</p>
          <button
            type="button"
            onClick={() => setRequestVersion((version) => version + 1)}
            className="mt-2 font-semibold underline underline-offset-2"
          >
            Retry
          </button>
        </div>
      ) : (
        <div className="max-h-[560px] overflow-auto border-y border-gray-100" role="region" aria-label="Dataset records" tabIndex={0}>
          <table className="min-w-max w-full border-collapse text-left text-sm">
            <thead className="sticky top-0 z-10 bg-gray-50">
              <tr>
                {visibleColumns.map((column) => (
                  <th key={column} scope="col" className="border-b border-gray-200 px-4 py-3 font-semibold text-gray-700">
                    <button
                      type="button"
                      onClick={() => toggleSort(column)}
                      className="inline-flex items-center gap-1.5 text-left hover:text-gray-950"
                      aria-label={`Sort by ${column}${sort?.column === column ? `, currently ${sort.order}ending` : ""}`}
                    >
                      {column}
                      <span className="text-xs text-gray-400" aria-hidden="true">
                        {sort?.column === column ? (sort.order === "asc" ? "↑" : "↓") : "↕"}
                      </span>
                    </button>
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {isLoading ? (
                <tr><td colSpan={Math.max(visibleColumns.length, 1)} className="px-4 py-12 text-center text-gray-500">Loading records…</td></tr>
              ) : response?.rows.length ? (
                response.rows.map((row, rowIndex) => (
                  <tr key={rowIndex} className="border-b border-gray-100 even:bg-gray-50/60 hover:bg-gray-100/70">
                    {visibleColumns.map((column) => (
                      <td key={column} className="max-w-[360px] whitespace-nowrap px-4 py-2.5 text-gray-800">
                        <span className="block truncate">{displayValue(row[column])}</span>
                      </td>
                    ))}
                  </tr>
                ))
              ) : (
                <tr>
                  <td colSpan={Math.max(visibleColumns.length, 1)} className="px-4 py-14 text-center">
                    <p className="text-sm font-medium text-gray-700">
                      {response?.total_records === 0 ? "This dataset has no records." : "No records match your search and filters."}
                    </p>
                    {response?.total_records !== 0 ? (
                      <button
                        type="button"
                        onClick={() => {
                          setSearch("");
                          setFilters([]);
                          setPage(1);
                        }}
                        className="mt-2 text-sm font-medium text-gray-700 underline underline-offset-2"
                      >
                        Clear search and filters
                      </button>
                    ) : null}
                  </td>
                </tr>
              )}
            </tbody>
          </table>
        </div>
      )}

      <div className="flex flex-wrap items-center justify-between gap-3 px-4 py-3 sm:px-5">
        <p className="text-sm text-gray-500">
          {response ? `Showing ${formatNumber(firstRecord)}–${formatNumber(lastRecord)} of ${formatNumber(response.matching_records)}` : " "}
        </p>
        <div className="flex items-center gap-2">
          <button
            type="button"
            disabled={page <= 1 || isLoading}
            onClick={() => setPage((current) => Math.max(1, current - 1))}
            className="rounded-lg border border-gray-300 px-3 py-1.5 text-sm font-medium text-gray-700 hover:bg-gray-50 disabled:cursor-not-allowed disabled:opacity-40"
          >
            Previous
          </button>
          <span className="min-w-20 text-center text-sm text-gray-600">
            Page {page} of {response?.page_count ?? 1}
          </span>
          <button
            type="button"
            disabled={!response || page >= response.page_count || isLoading}
            onClick={() => setPage((current) => current + 1)}
            className="rounded-lg border border-gray-300 px-3 py-1.5 text-sm font-medium text-gray-700 hover:bg-gray-50 disabled:cursor-not-allowed disabled:opacity-40"
          >
            Next
          </button>
        </div>
      </div>

      <div className="px-4 pb-4 sm:px-5">
        <DataCleaningPanel
          key={datasetVersion}
          datasetVersion={datasetVersion}
          onDatasetChanged={refreshAfterCleaning}
          onStatusChange={setCleaningStatus}
        />
      </div>
    </section>
    {response && !error ? (
      <AdvancedAnalytics
        key={datasetVersion}
        datasetVersion={datasetVersion}
        dataRevision={requestVersion}
        columnTypes={columnTypes}
      />
    ) : null}
    </>
  );
}
