"use client";

import { useEffect, useMemo, useState } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { FadeInUp } from "./AnimatedContainer";
import KeyValueTable from "./KeyValueTable";
import SectionCard from "./SectionCard";

type AnalyticsPayload = {
  source: "original" | "cleaned";
  rows: number;
  column_types: Record<string, string>;
  numeric_distributions: Record<
    string,
    {
      count: number;
      mean: number | null;
      median: number | null;
      mode: number | null;
      mode_count: number;
      skewness: number | null;
      skew_label: string | null;
      histogram: { start: number; end: number; count: number }[];
    }
  >;
  categorical_distributions: Record<
    string,
    {
      count: number;
      unique: number;
      dominant: { value: unknown; count: number; percent: number } | null;
      rare: { value: unknown; count: number; percent: number }[];
      rare_category_count: number;
      rare_truncated: boolean;
      frequencies: { value: unknown; count: number; percent: number }[];
      frequencies_truncated: boolean;
      omitted_categories: number;
    }
  >;
  outlier_analysis: Record<
    string,
    {
      count: number;
      iqr_count: number;
      z_score_count: number;
      q1: number | null;
      median: number | null;
      q3: number | null;
      whisker_min: number | null;
      whisker_max: number | null;
      iqr_points: number[];
      iqr_points_truncated: boolean;
    }
  >;
  group_by: {
    columns: string[];
    metric: string | null;
    aggregation: string;
    rows: { groups: Record<string, unknown>; value: number | null; records: number }[];
  };
  trend: {
    date_column: string | null;
    metric: string | null;
    aggregation: string;
    granularity: string;
    rows: { date: string; value: number | null; records: number }[];
  };
  insights: string[];
};

const tabs = [
  "Distributions",
  "Outliers",
  "Group-by",
  "Trends",
  "Categories",
  "Insights",
] as const;
type Tab = (typeof tabs)[number];
type Aggregation = "sum" | "average" | "count" | "minimum" | "maximum";

const selectClass =
  "min-w-0 rounded-lg border border-gray-300 bg-white px-3 py-2 text-sm text-gray-800 focus:border-gray-900 focus:outline-none focus:ring-2 focus:ring-gray-900/20";
const labelClass = "block text-xs font-medium text-gray-600";
const chartColors = { primary: "#2563eb", secondary: "#0f766e" };

function formatValue(value: unknown): string {
  if (value === null || value === undefined) return "—";
  if (typeof value === "number") {
    return new Intl.NumberFormat(undefined, { maximumFractionDigits: 3 }).format(value);
  }
  if (typeof value === "object") return JSON.stringify(value);
  return String(value);
}

function SelectField({
  label,
  value,
  options,
  onChange,
  disabled = false,
}: {
  label: string;
  value: string;
  options: string[];
  onChange: (value: string) => void;
  disabled?: boolean;
}) {
  return (
    <label className={labelClass}>
      {label}
      <select
        className={`${selectClass} mt-1 w-full`}
        value={value}
        disabled={disabled}
        onChange={(event) => onChange(event.target.value)}
      >
        {options.map((option) => (
          <option key={option} value={option}>
            {option || "Select a column"}
          </option>
        ))}
      </select>
    </label>
  );
}

function BoxPlot({ summary, column }: {
  summary: AnalyticsPayload["outlier_analysis"][string];
  column: string;
}) {
  const values = [
    summary.whisker_min,
    summary.whisker_max,
    summary.q1,
    summary.median,
    summary.q3,
    ...summary.iqr_points,
  ].filter((value): value is number => value !== null);
  if (!values.length) {
    return <p className="py-8 text-center text-sm text-gray-500">No numeric values to plot.</p>;
  }
  const minimum = Math.min(...values);
  const maximum = Math.max(...values);
  const span = maximum - minimum || 1;
  const x = (value: number) => 38 + ((value - minimum) / span) * 724;
  const q1 = summary.q1 ?? minimum;
  const q3 = summary.q3 ?? maximum;

  return (
    <div className="w-full overflow-hidden">
      <svg
        className="h-20 w-full"
        viewBox="0 0 800 80"
        preserveAspectRatio="none"
        role="img"
        aria-label={`Box plot for ${column}`}
      >
        <title>{`Box plot for ${column}; points beyond the whiskers are IQR outliers`}</title>
        <line x1={x(summary.whisker_min ?? minimum)} x2={x(summary.whisker_max ?? maximum)} y1="40" y2="40" stroke="#64748b" strokeWidth="2" />
        <line x1={x(summary.whisker_min ?? minimum)} x2={x(summary.whisker_min ?? minimum)} y1="29" y2="51" stroke="#64748b" strokeWidth="2" />
        <line x1={x(summary.whisker_max ?? maximum)} x2={x(summary.whisker_max ?? maximum)} y1="29" y2="51" stroke="#64748b" strokeWidth="2" />
        <rect x={x(q1)} y="23" width={Math.max(1, x(q3) - x(q1))} height="34" rx="3" fill="#dbeafe" stroke={chartColors.primary} strokeWidth="2" />
        {summary.median !== null ? (
          <line x1={x(summary.median)} x2={x(summary.median)} y1="22" y2="58" stroke="#1d4ed8" strokeWidth="3" />
        ) : null}
        {summary.iqr_points.map((value, index) => (
          <circle key={`${value}-${index}`} cx={x(value)} cy={40 + (index % 2 ? 8 : -8)} r="4" fill="#dc2626">
            <title>{`IQR outlier: ${formatValue(value)}`}</title>
          </circle>
        ))}
      </svg>
      <div className="flex justify-between text-xs text-gray-500">
        <span>Whiskers: {formatValue(summary.whisker_min)} to {formatValue(summary.whisker_max)}</span>
        <span>Red points: IQR outliers{summary.iqr_points_truncated ? " (first 250 shown)" : ""}</span>
      </div>
    </div>
  );
}

export default function AdvancedAnalytics({
  datasetVersion,
  dataRevision,
  columnTypes,
}: {
  datasetVersion: number;
  dataRevision: number;
  columnTypes: Record<string, string>;
}) {
  const [source, setSource] = useState<"cleaned" | "original">("cleaned");
  const [tab, setTab] = useState<Tab>("Distributions");
  const [distributionSelection, setDistributionSelection] = useState("");
  const [outlierSelection, setOutlierSelection] = useState("");
  const [categorySelection, setCategorySelection] = useState("");
  const [groupBy, setGroupBy] = useState<string[]>([]);
  const [groupMetricSelection, setGroupMetricSelection] = useState("");
  const [groupAggregation, setGroupAggregation] = useState<Aggregation>("count");
  const [dateColumnSelection, setDateColumnSelection] = useState("");
  const [trendMetricSelection, setTrendMetricSelection] = useState("");
  const [trendAggregation, setTrendAggregation] = useState<Aggregation>("sum");
  const [granularity, setGranularity] = useState("monthly");
  const [payload, setPayload] = useState<AnalyticsPayload | null>(null);
  const [isLoading, setIsLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const numericColumns = useMemo(
    () => Object.entries(columnTypes).filter(([, type]) => type === "numeric").map(([name]) => name),
    [columnTypes]
  );
  const categoryColumns = useMemo(
    () => Object.entries(columnTypes)
      .filter(([, type]) => type === "categorical" || type === "boolean")
      .map(([name]) => name),
    [columnTypes]
  );
  const dateColumns = useMemo(
    () => Object.entries(columnTypes).filter(([, type]) => type === "date").map(([name]) => name),
    [columnTypes]
  );
  const selectedDistribution = numericColumns.includes(distributionSelection)
    ? distributionSelection
    : numericColumns[0] ?? "";
  const selectedOutlier = numericColumns.includes(outlierSelection)
    ? outlierSelection
    : numericColumns[0] ?? "";
  const selectedCategory = categoryColumns.includes(categorySelection)
    ? categorySelection
    : categoryColumns[0] ?? "";
  const activeGroupBy = useMemo(
    () => groupBy.filter((column) => categoryColumns.includes(column)),
    [categoryColumns, groupBy]
  );
  const groupMetric = numericColumns.includes(groupMetricSelection)
    ? groupMetricSelection
    : numericColumns[0] ?? "";
  const dateColumn = dateColumns.includes(dateColumnSelection)
    ? dateColumnSelection
    : dateColumns[0] ?? "";
  const trendMetric = numericColumns.includes(trendMetricSelection)
    ? trendMetricSelection
    : numericColumns[0] ?? "";

  useEffect(() => {
    const controller = new AbortController();
    const timer = setTimeout(async () => {
      setIsLoading(true);
      setError(null);
      try {
        const response = await fetch("/api/dataset/analytics", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            source,
            group_by: activeGroupBy,
            group_metric: groupMetric || null,
            group_aggregation: groupAggregation,
            date_column: dateColumn || null,
            trend_metric: trendMetric || null,
            trend_aggregation: trendMetric ? trendAggregation : "count",
            granularity,
          }),
          cache: "no-store",
          signal: controller.signal,
        });
        const data = (await response.json()) as AnalyticsPayload & { detail?: string; error?: string };
        if (!response.ok) {
          throw new Error(data.detail ?? data.error ?? "Unable to calculate advanced analytics.");
        }
        setPayload(data);
      } catch (requestError) {
        if (requestError instanceof Error && requestError.name === "AbortError") return;
        setError(requestError instanceof Error ? requestError.message : "Unable to calculate advanced analytics.");
      } finally {
        if (!controller.signal.aborted) setIsLoading(false);
      }
    }, 120);

    return () => {
      clearTimeout(timer);
      controller.abort();
    };
  }, [
    datasetVersion,
    dataRevision,
    source,
    activeGroupBy,
    groupMetric,
    groupAggregation,
    dateColumn,
    trendMetric,
    trendAggregation,
    granularity,
  ]);

  const selectedSummary = payload?.numeric_distributions[selectedDistribution];
  const selectedOutliers = payload?.outlier_analysis[selectedOutlier];
  const selectedCategories = payload?.categorical_distributions[selectedCategory];
  const groupRows = (payload?.group_by.rows ?? []).map((row) => ({
    ...row,
    label: Object.values(row.groups).map(formatValue).join(" · "),
  }));
  const categoryRows = selectedCategories?.frequencies ?? [];
  const categoryChartRows = categoryRows.map((row) => ({
    ...row,
    label: formatValue(row.value),
  }));

  return (
    <FadeInUp className="mt-6">
      <SectionCard
        title="Advanced analytics"
        subtitle="Explore distributions, outliers, grouped summaries, and time-based changes."
      >
        <div className="flex flex-col gap-4">
          <div className="flex flex-wrap items-end justify-between gap-3">
            <p className="text-xs text-gray-500">
              {isLoading ? "Updating analysis…" : `${formatValue(payload?.rows ?? 0)} records analyzed`}
              {payload?.source === "cleaned" ? " · Cleaned data" : payload?.source === "original" ? " · Original data" : ""}
            </p>
            <label className={labelClass}>
              Dataset
              <select
                className={`${selectClass} mt-1`}
                value={source}
                onChange={(event) => setSource(event.target.value as "cleaned" | "original")}
              >
                <option value="cleaned">Cleaned working copy</option>
                <option value="original">Original upload</option>
              </select>
            </label>
          </div>

          <div className="flex flex-wrap gap-2 border-b border-gray-200 pb-2" role="tablist" aria-label="Advanced analysis">
            {tabs.map((item) => (
              <button
                key={item}
                type="button"
                role="tab"
                aria-selected={tab === item}
                onClick={() => setTab(item)}
                className={`rounded-lg px-3 py-2 text-sm font-medium ${tab === item ? "bg-gray-900 text-white" : "text-gray-600 hover:bg-gray-100"}`}
              >
                {item}
              </button>
            ))}
          </div>

          {error ? <p role="alert" className="rounded-lg bg-red-50 px-3 py-2 text-sm text-red-700">{error}</p> : null}

          {tab === "Distributions" ? (
            <div className="grid gap-4 lg:grid-cols-[minmax(0,2fr)_minmax(220px,1fr)]">
              <div>
                <SelectField label="Numerical column" value={selectedDistribution} options={numericColumns} onChange={setDistributionSelection} disabled={!numericColumns.length} />
                {selectedSummary?.histogram.length ? (
                  <div className="mt-3 h-64 min-w-0">
                    <ResponsiveContainer width="100%" height="100%">
                      <BarChart data={selectedSummary.histogram}>
                        <CartesianGrid strokeDasharray="3 3" />
                        <XAxis dataKey="start" tickFormatter={(value: number) => formatValue(value)} />
                        <YAxis allowDecimals={false} />
                        <Tooltip labelFormatter={(value) => `From ${formatValue(value)}`} formatter={(value) => [formatValue(value), "Records"]} />
                        <Bar dataKey="count" fill={chartColors.primary} radius={[3, 3, 0, 0]} />
                      </BarChart>
                    </ResponsiveContainer>
                  </div>
                ) : <p className="py-10 text-center text-sm text-gray-500">No numerical values available for a histogram.</p>}
              </div>
              {selectedSummary ? (
                <div className="space-y-3">
                  <KeyValueTable rows={[
                    { Statistic: "Valid values", Value: selectedSummary.count },
                    { Statistic: "Mean", Value: formatValue(selectedSummary.mean) },
                    { Statistic: "Median", Value: formatValue(selectedSummary.median) },
                    { Statistic: "Mode", Value: `${formatValue(selectedSummary.mode)} (${selectedSummary.mode_count})` },
                    { Statistic: "Skewness", Value: formatValue(selectedSummary.skewness) },
                    { Statistic: "Shape", Value: selectedSummary.skew_label ?? "Insufficient values" },
                  ]} />
                  <p className="text-xs text-gray-500">Skewness is reported when at least three valid numeric values are available.</p>
                </div>
              ) : null}
            </div>
          ) : null}

          {tab === "Outliers" ? (
            <div>
              <div className="max-w-sm">
                <SelectField label="Numerical column" value={selectedOutlier} options={numericColumns} onChange={setOutlierSelection} disabled={!numericColumns.length} />
              </div>
              {selectedOutliers ? (
                <>
                  <div className="mt-4 grid grid-cols-2 gap-3 sm:max-w-md">
                    <div className="rounded-lg bg-gray-50 p-3">
                      <p className="text-xs text-gray-500">IQR outliers</p>
                      <p className="mt-1 text-xl font-semibold text-gray-900">{selectedOutliers.iqr_count}</p>
                    </div>
                    <div className="rounded-lg bg-gray-50 p-3">
                      <p className="text-xs text-gray-500">Z-score &gt; 3</p>
                      <p className="mt-1 text-xl font-semibold text-gray-900">{selectedOutliers.z_score_count}</p>
                    </div>
                  </div>
                  <div className="mt-4 rounded-lg border border-gray-100 p-3">
                    <BoxPlot summary={selectedOutliers} column={selectedOutlier} />
                  </div>
                  {selectedOutliers.count === 0 ? <p className="mt-2 text-sm text-gray-500">No valid numeric values in this column.</p> : null}
                </>
              ) : <p className="py-10 text-center text-sm text-gray-500">No numerical columns available for outlier analysis.</p>}
            </div>
          ) : null}

          {tab === "Group-by" ? (
            <div>
              <div className="grid gap-3 sm:grid-cols-3">
                <label className={labelClass}>
                  Group by (select multiple)
                  <select
                    className={`${selectClass} mt-1 h-24 w-full`}
                    multiple
                    value={activeGroupBy}
                    onChange={(event) => setGroupBy(Array.from(event.target.selectedOptions, (option) => option.value))}
                  >
                    {categoryColumns.map((column) => <option key={column} value={column}>{column}</option>)}
                  </select>
                </label>
                <SelectField label="Aggregation" value={groupAggregation} options={["count", "sum", "average", "minimum", "maximum"]} onChange={(value) => setGroupAggregation(value as Aggregation)} />
                <SelectField label="Numerical metric" value={groupMetric} options={numericColumns} onChange={setGroupMetricSelection} disabled={groupAggregation === "count" || !numericColumns.length} />
              </div>
              {!groupBy.length ? <p className="mt-4 text-sm text-gray-500">Select one or more categorical columns to group records.</p> : null}
              {groupBy.length && groupRows.length ? (
                <div className="mt-4 grid gap-4 lg:grid-cols-2">
                  <div className="h-72 min-w-0">
                    <ResponsiveContainer width="100%" height="100%">
                      <BarChart data={groupRows.slice(0, 30)} layout="vertical" margin={{ left: 8, right: 12 }}>
                        <CartesianGrid strokeDasharray="3 3" />
                        <XAxis type="number" />
                        <YAxis type="category" dataKey="label" width={110} tick={{ fontSize: 10 }} />
                        <Tooltip formatter={(value) => [formatValue(value), groupAggregation]} />
                        <Bar dataKey="value" fill={chartColors.secondary} />
                      </BarChart>
                    </ResponsiveContainer>
                  </div>
                  <div className="max-h-72 overflow-auto">
                    <KeyValueTable rows={groupRows.map((row) => ({
                      ...row.groups,
                      [groupAggregation === "count" ? "Records" : groupAggregation]: formatValue(row.value),
                      "Row count": row.records,
                    }))} />
                  </div>
                </div>
              ) : groupBy.length ? <p className="mt-4 text-sm text-gray-500">No grouped results are available.</p> : null}
              {groupRows.length > 30 ? <p className="mt-2 text-xs text-gray-500">Chart shows the first 30 groups; the table includes all {groupRows.length} groups.</p> : null}
            </div>
          ) : null}

          {tab === "Trends" ? (
            <div>
              <div className="grid gap-3 sm:grid-cols-4">
                <SelectField label="Date column" value={dateColumn} options={dateColumns} onChange={setDateColumnSelection} disabled={!dateColumns.length} />
                <SelectField label="Numerical metric" value={trendMetric} options={numericColumns} onChange={setTrendMetricSelection} disabled={!numericColumns.length} />
                <SelectField label="Aggregation" value={trendAggregation} options={["sum", "average", "count", "minimum", "maximum"]} onChange={(value) => setTrendAggregation(value as Aggregation)} />
                <SelectField label="Time interval" value={granularity} options={["daily", "monthly", "yearly"]} onChange={setGranularity} />
              </div>
              {payload?.trend.rows.length ? (
                <>
                  <div className="mt-4 h-72 min-w-0">
                    <ResponsiveContainer width="100%" height="100%">
                      <LineChart data={payload.trend.rows}>
                        <CartesianGrid strokeDasharray="3 3" />
                        <XAxis dataKey="date" tickFormatter={(value: string) => value.slice(0, 10)} minTickGap={24} />
                        <YAxis />
                        <Tooltip labelFormatter={(value) => String(value).slice(0, 10)} formatter={(value) => [formatValue(value), trendAggregation]} />
                        <Line type="monotone" dataKey="value" stroke={chartColors.primary} strokeWidth={2} dot={false} connectNulls={false} />
                      </LineChart>
                    </ResponsiveContainer>
                  </div>
                  <p className="text-xs text-gray-500">Intervals with no dated records remain blank; missing periods are not interpolated.</p>
                </>
              ) : <p className="py-10 text-center text-sm text-gray-500">Choose a detected date column and metric to view a trend. Missing or invalid dates are excluded.</p>}
            </div>
          ) : null}

          {tab === "Categories" ? (
            <div>
              <div className="max-w-sm">
                <SelectField label="Categorical column" value={selectedCategory} options={categoryColumns} onChange={setCategorySelection} disabled={!categoryColumns.length} />
              </div>
              {selectedCategories ? (
                <>
                  <p className="mt-3 text-xs text-gray-500">
                    {selectedCategories.count} non-missing values · {selectedCategories.unique} categories
                    {selectedCategories.dominant ? ` · Dominant: ${formatValue(selectedCategories.dominant.value)} (${selectedCategories.dominant.percent}%)` : ""}
                    {selectedCategories.rare.length ? ` · ${selectedCategories.rare.length} rare (≤5%)` : ""}
                  </p>
                  <div className="mt-2 grid gap-4 lg:grid-cols-2">
                    <div className="h-72 min-w-0">
                      <ResponsiveContainer width="100%" height="100%">
                        <BarChart data={categoryChartRows} layout="vertical" margin={{ left: 8, right: 12 }}>
                          <CartesianGrid strokeDasharray="3 3" />
                          <XAxis type="number" allowDecimals={false} />
                          <YAxis type="category" dataKey="label" width={115} tick={{ fontSize: 10 }} />
                          <Tooltip formatter={(value, name) => [name === "percent" ? `${formatValue(value)}%` : formatValue(value), name === "percent" ? "Share" : "Frequency"]} />
                          <Bar dataKey="count" fill={chartColors.primary} />
                        </BarChart>
                      </ResponsiveContainer>
                    </div>
                    <div className="max-h-72 overflow-auto">
                      <KeyValueTable rows={categoryRows.map((row) => ({
                        Category: formatValue(row.value),
                        Frequency: row.count,
                        "Percent (%)": row.percent,
                        "Rare (<=5%)": row.percent <= 5 ? "Yes" : "No",
                      }))} />
                    </div>
                  </div>
                  {selectedCategories.frequencies_truncated ? <p className="mt-2 text-xs text-gray-500">Showing the 50 most frequent categories; {selectedCategories.omitted_categories} additional categories omitted.</p> : null}
                  {selectedCategories.rare.length ? (
                    <div className="mt-4">
                      <h3 className="mb-2 text-sm font-medium text-gray-700">Rare categories (at most 5% each)</h3>
                      <KeyValueTable rows={selectedCategories.rare.map((row) => ({
                        Category: formatValue(row.value),
                        Frequency: row.count,
                        "Percent (%)": row.percent,
                      }))} />
                      {selectedCategories.rare_truncated ? <p className="mt-2 text-xs text-gray-500">Showing 50 of {selectedCategories.rare_category_count} rare categories.</p> : null}
                    </div>
                  ) : null}
                </>
              ) : <p className="py-10 text-center text-sm text-gray-500">No categorical columns are available.</p>}
            </div>
          ) : null}

          {tab === "Insights" ? (
            payload?.insights.length ? (
              <ul className="space-y-2">
                {payload.insights.map((insight, index) => (
                  <li key={`${insight}-${index}`} className="rounded-lg border border-gray-100 bg-gray-50 px-4 py-3 text-sm text-gray-700">
                    {insight}
                  </li>
                ))}
              </ul>
            ) : <p className="py-10 text-center text-sm text-gray-500">No notable patterns met the current insight criteria.</p>
          ) : null}
        </div>
      </SectionCard>
    </FadeInUp>
  );
}
