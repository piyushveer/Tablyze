import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from analysis import analyze_dataframe  # noqa: E402


class AnalysisTests(unittest.TestCase):
    def test_classifies_numeric_text_dates_booleans_and_identifiers(self):
        dataframe = pd.DataFrame(
            {
                "revenue": ["1,200.5", "850", "725.25"],
                "phone_number": [12025550101, 12025550102, 12025550103],
                "roll_no": [1, 2, 3],
                "joined_on": ["2025-01-01", "2025-01-02", "2025-01-03"],
                "is_active": ["yes", "no", "true"],
                "department": ["sales", "sales", "finance"],
            }
        )

        result = analyze_dataframe(dataframe)

        self.assertEqual(
            result["column_types"],
            {
                "revenue": "numeric",
                "phone_number": "identifier",
                "roll_no": "identifier",
                "joined_on": "date",
                "is_active": "boolean",
                "department": "categorical",
            },
        )
        self.assertEqual(result["numeric_summary"]["revenue"]["mean"], 925.25)
        self.assertNotIn("phone_number", result["numeric_summary"])
        self.assertNotIn("roll_no", result["numeric_summary"])
        self.assertEqual(result["categorical_summary"]["department"]["unique"], 2)
        self.assertEqual(result["categorical_summary"]["is_active"]["unique"], 2)
        self.assertEqual(result["categorical_summary"]["joined_on"]["count"], 3)

    def test_normalizes_null_nan_and_blank_cells_and_reports_missing_rows(self):
        dataframe = pd.DataFrame(
            {
                "name": ["A", " ", "null", "D", "E"],
                "amount": [1, 2, "NaN", 4, np.nan],
            }
        )

        result = analyze_dataframe(dataframe)

        self.assertEqual(result["missing_values"], {"name": 2, "amount": 2})
        self.assertEqual(result["missing_percentages"], {"name": 40.0, "amount": 40.0})
        self.assertEqual(result["missing_records_count"], 3)
        self.assertEqual(
            [row["row_number"] for row in result["missing_records_preview"]],
            [2, 3, 5],
        )
        self.assertEqual(len(result["data_preview"]), 5)
        self.assertTrue(dataframe["name"].iloc[1] == " ")

    def test_correlations_exclude_identifiers_and_constant_columns(self):
        dataframe = pd.DataFrame(
            {
                "record_id": [1, 2, 3, 4],
                "sales": [1, 2, 3, 4],
                "cost": [4, 3, 2, 1],
                "constant": [7, 7, 7, 7],
            }
        )

        result = analyze_dataframe(dataframe)

        self.assertEqual(set(result["correlation_matrix"]), {"sales", "cost"})
        self.assertEqual(result["correlation_matrix"]["sales"]["cost"], -1.0)

    def test_date_detection_handles_compact_dates_without_misclassifying_versions(self):
        result = analyze_dataframe(
            pd.DataFrame(
                {
                    "event_date": ["20250101", "20250102"],
                    "version": ["1-2-3", "1-2-4"],
                }
            )
        )

        self.assertEqual(result["column_types"]["event_date"], "date")
        self.assertEqual(result["column_types"]["version"], "categorical")

    def test_missing_record_preview_reports_when_it_is_truncated(self):
        result = analyze_dataframe(
            pd.DataFrame({"value": [None] * 30, "other": range(30)})
        )

        self.assertEqual(result["missing_records_count"], 30)
        self.assertEqual(len(result["missing_records_preview"]), 25)
        self.assertTrue(result["missing_records_preview_truncated"])

    def test_correlations_without_enough_pairwise_values_are_omitted(self):
        dataframe = pd.DataFrame(
            {
                "first": [1, 2, 3, np.nan, np.nan],
                "second": [np.nan, np.nan, 5, 6, 7],
            }
        )

        result = analyze_dataframe(dataframe)

        self.assertEqual(result["correlation_matrix"], {})

    def test_constant_and_empty_numeric_columns_have_safe_statistics(self):
        result = analyze_dataframe(
            pd.DataFrame(
                {
                    "constant": [5, 5, 5],
                    "empty": pd.Series([pd.NA, pd.NA, pd.NA], dtype="Int64"),
                }
            )
        )

        self.assertEqual(result["correlation_matrix"], {})
        self.assertEqual(result["numeric_summary"]["constant"]["mean"], 5.0)
        self.assertIsNone(result["numeric_summary"]["empty"]["mean"])
        self.assertEqual(result["iqr_outliers"]["constant"]["outlier_count"], 0)


if __name__ == "__main__":
    unittest.main()
