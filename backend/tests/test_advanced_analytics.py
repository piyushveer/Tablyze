import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi import HTTPException

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import main  # noqa: E402
from advanced_analytics import analyze_advanced_dataframe  # noqa: E402


class AdvancedAnalyticsTests(unittest.TestCase):
    def test_numeric_distribution_skew_and_empty_values(self):
        result = analyze_advanced_dataframe(
            pd.DataFrame(
                {
                    "amount": [1, 2, 2, 3, 10],
                    "empty": pd.Series([np.nan] * 5, dtype="float64"),
                }
            )
        )

        amount = result["numeric_distributions"]["amount"]
        self.assertEqual(amount["count"], 5)
        self.assertEqual(amount["mean"], 3.6)
        self.assertEqual(amount["median"], 2.0)
        self.assertEqual(amount["mode"], 2.0)
        self.assertEqual(sum(bin_["count"] for bin_ in amount["histogram"]), 5)
        self.assertEqual(
            result["numeric_distributions"]["empty"]["histogram"], []
        )
        self.assertIsNone(result["numeric_distributions"]["empty"]["mean"])

    def test_detects_iqr_and_z_score_outliers_without_modifying_input(self):
        values = [0.0] * 30 + [100.0]
        dataframe = pd.DataFrame({"measure": values})

        result = analyze_advanced_dataframe(dataframe)

        self.assertEqual(result["outlier_analysis"]["measure"]["iqr_count"], 1)
        self.assertEqual(
            result["outlier_analysis"]["measure"]["z_score_count"], 1
        )
        self.assertEqual(
            result["outlier_analysis"]["measure"]["iqr_points"], [100.0]
        )
        self.assertEqual(dataframe["measure"].tolist(), values)
        self.assertTrue(
            any("3.2% of 31 valid values" in text for text in result["insights"])
        )

    def test_categorical_percentages_rare_values_and_grouping(self):
        result = analyze_advanced_dataframe(
            pd.DataFrame(
                {
                    "region": ["North", "North", "South", "South", "South"],
                    "channel": ["Web", "Store", "Web", "Web", "Store"],
                    "sales": [10, 20, 30, 40, 50],
                }
            ),
            group_by=["region", "channel"],
            group_metric="sales",
            group_aggregation="average",
        )

        category = result["categorical_distributions"]["region"]
        self.assertEqual(category["dominant"]["value"], "South")
        self.assertEqual(category["dominant"]["percent"], 60.0)
        self.assertEqual(category["rare"], [])
        rare_result = analyze_advanced_dataframe(
            pd.DataFrame({"label": ["common"] * 99 + ["rare"]})
        )
        rare_category = rare_result["categorical_distributions"]["label"]
        self.assertEqual(rare_category["rare_category_count"], 1)
        self.assertEqual(rare_category["rare"][0]["value"], "rare")
        groups = {
            (row["groups"]["region"], row["groups"]["channel"]): row["value"]
            for row in result["group_by"]["rows"]
        }
        self.assertEqual(groups[("North", "Web")], 10.0)
        self.assertEqual(groups[("South", "Web")], 35.0)

    def test_group_by_supports_each_aggregation_and_row_count(self):
        dataframe = pd.DataFrame(
            {
                "team": ["North", "North", "South", "South"],
                "sales": [1, 3, 10, None],
            }
        )
        expected = {
            "sum": 4.0,
            "average": 2.0,
            "minimum": 1.0,
            "maximum": 3.0,
            "count": 2,
        }

        for aggregation, north_value in expected.items():
            result = analyze_advanced_dataframe(
                dataframe,
                group_by=["team"],
                group_metric="sales" if aggregation != "count" else None,
                group_aggregation=aggregation,
            )
            north = next(
                row for row in result["group_by"]["rows"]
                if row["groups"]["team"] == "North"
            )
            self.assertEqual(north["value"], north_value)

    def test_trend_fills_missing_periods_without_inventing_values(self):
        result = analyze_advanced_dataframe(
            pd.DataFrame(
                {
                    "event_date": [
                        "2025-01-01",
                        "2025-01-03",
                        None,
                    ],
                    "sales": [10, 30, 100],
                }
            ),
            date_column="event_date",
            trend_metric="sales",
            trend_aggregation="sum",
            granularity="daily",
        )

        points = result["trend"]["rows"]
        self.assertEqual([point["value"] for point in points], [10, None, 30])
        self.assertEqual([point["records"] for point in points], [1, 0, 1])
        self.assertTrue(any("200.0%" in insight for insight in result["insights"]))

    def test_monthly_and_yearly_trends_aggregate_by_calendar_period(self):
        dataframe = pd.DataFrame(
            {
                "event_date": ["2024-12-31", "2025-01-02"],
                "sales": [10, 20],
            }
        )

        monthly = analyze_advanced_dataframe(
            dataframe,
            date_column="event_date",
            trend_metric="sales",
            trend_aggregation="sum",
            granularity="monthly",
        )
        yearly = analyze_advanced_dataframe(
            dataframe,
            date_column="event_date",
            trend_metric="sales",
            trend_aggregation="sum",
            granularity="yearly",
        )

        self.assertEqual(
            [row["value"] for row in monthly["trend"]["rows"]], [10, 20]
        )
        self.assertEqual(
            [row["value"] for row in yearly["trend"]["rows"]], [10, 20]
        )

    def test_invalid_selection_and_empty_dataframe_are_safe(self):
        empty = analyze_advanced_dataframe(
            pd.DataFrame({"amount": pd.Series(dtype="float64")})
        )
        self.assertEqual(empty["numeric_distributions"]["amount"]["count"], 0)
        self.assertEqual(empty["outlier_analysis"]["amount"]["iqr_count"], 0)

        with self.assertRaises(ValueError):
            analyze_advanced_dataframe(
                pd.DataFrame({"amount": [1, 2]}),
                group_by=["amount"],
            )

    def test_endpoint_respects_original_and_cleaned_source(self):
        main.dataset_store.set_dataset(
            pd.DataFrame({"amount": [1, 2, 3]}), "data.pdf"
        )
        main.dataset_store.commit_cleaning(
            pd.DataFrame({"amount": [10, 20]}),
            {"kind": "test"},
            expected_revision=0,
            column_types={"amount": "numeric"},
        )

        original = main.dataset_analytics(
            main.AdvancedAnalyticsRequest(source="original")
        )
        cleaned = main.dataset_analytics(
            main.AdvancedAnalyticsRequest(source="cleaned")
        )

        self.assertEqual(original["numeric_distributions"]["amount"]["count"], 3)
        self.assertEqual(cleaned["numeric_distributions"]["amount"]["count"], 2)
        with self.assertRaises(HTTPException):
            main.dataset_analytics(
                main.AdvancedAnalyticsRequest(source="missing")
            )


if __name__ == "__main__":
    unittest.main()
