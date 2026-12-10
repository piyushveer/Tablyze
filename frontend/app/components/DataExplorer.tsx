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
  column_types: Record<string, ColumnType>;
  rows: DataRow[];
  total_records: number;
  matching_records: number;
  page: number;
  page_size: number;
  page_count: number;
  categorical_options: Record<string, unknown[]>;
  categorical_options_truncated: string[];
};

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
  const firstRecord = response?.matching_records
    ? (page - 1) * pageSize + 1
    : 0;
  const lastRecord = Math.min(page * pageSize, response?.matching_records ?? 0);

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
            ? `${formatNumber(response.total_records)} total records · ${formatNumber(response.matching_records)} matching`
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
