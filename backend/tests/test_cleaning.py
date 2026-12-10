import sys
import unittest
from pathlib import Path

import pandas as pd
from fastapi import HTTPException
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import main  # noqa: E402
from cleaning import cleaning_statistics, preview_cleaning  # noqa: E402


class CleaningTests(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(main.app)

    def test_missing_value_preview_apply_and_original_preservation(self):
        dataframe = pd.DataFrame(
            {"amount": [10.0, None, 30.0], "group": ["A", "B", None]}
        )
        main.dataset_store.set_dataset(dataframe, "source.csv")
        initial = main.dataset_store.get_cleaning_state()
        operation = {"kind": "fill_missing", "column": "amount", "strategy": "mean"}
        preview = preview_cleaning(initial.dataframe, operation)

        self.assertEqual(preview["affected_rows"], 1)
        self.assertEqual(preview["dataframe"]["amount"].iloc[1], 20.0)
        pd.testing.assert_frame_equal(
            main.dataset_store.get_dataset().dataframe,
            dataframe,
        )

        response = main.apply_dataset_cleaning(
            main.CleaningOperationRequest(revision=0, operation=operation)
        )
        self.assertTrue(response["status"]["is_cleaned"])
        self.assertTrue(main.dataset_store.get_cleaning_state().dataframe["amount"].notna().all())
        self.assertEqual(len(main.dataset_store.get_dataset().dataframe), 3)

        main.dataset_store.undo_cleaning(response["status"]["revision"])
        restored = main.dataset_store.get_cleaning_state()
        pd.testing.assert_frame_equal(restored.dataframe, dataframe)
        self.assertEqual(restored.history, [])

    def test_remove_missing_and_reset_restore_original_upload(self):
        dataframe = pd.DataFrame({"first": [1, None, 3], "second": ["a", "b", None]})
        main.dataset_store.set_dataset(dataframe, "missing.pdf")
        operation = {"kind": "remove_missing"}
        preview = preview_cleaning(dataframe, operation)
        self.assertEqual(preview["affected_rows"], 2)

        result = main.apply_dataset_cleaning(
            main.CleaningOperationRequest(revision=0, operation=operation)
        )
        self.assertEqual(len(main.dataset_store.get_cleaning_state().dataframe), 1)
        main.dataset_store.reset_cleaning(result["status"]["revision"])
        state = main.dataset_store.get_cleaning_state()
        pd.testing.assert_frame_equal(state.dataframe, dataframe)
        self.assertFalse(state.history)

    def test_duplicate_removal_and_iqr_outlier_detection(self):
        duplicates = pd.DataFrame({"name": ["a", "a", "b"], "count": [1, 1, 2]})
        preview = preview_cleaning(
            duplicates, {"kind": "remove_duplicates", "keep": "none"}
        )
        self.assertEqual(preview["affected_rows"], 2)
        self.assertEqual(len(preview["dataframe"]), 1)

        outliers = pd.DataFrame({"measure": [1, 2, 2, 3, 100]})
        stats = cleaning_statistics(outliers)
        self.assertEqual(stats["outliers_by_column"], {"measure": 1})
        preview = preview_cleaning(
            outliers, {"kind": "remove_outliers", "columns": ["measure"]}
        )
        self.assertEqual(preview["affected_rows"], 1)
        self.assertEqual(preview["preview_before"][0]["values"]["measure"], 100)
        self.assertEqual(len(preview["dataframe"]), 4)

    def test_type_conversion_reports_invalid_values_and_blocks_apply(self):
        dataframe = pd.DataFrame({"amount": ["12", "not-a-number", None]})
        main.dataset_store.set_dataset(dataframe, "types.csv")
        operation = {
            "kind": "convert_type",
            "column": "amount",
            "target_type": "number",
        }
        preview = preview_cleaning(dataframe, operation)
        self.assertFalse(preview["valid"])
        self.assertEqual(preview["details"]["invalid_count"], 1)
        self.assertEqual(preview["invalid_values"][0]["value"], "not-a-number")
        with self.assertRaises(HTTPException) as error:
            main.apply_dataset_cleaning(
                main.CleaningOperationRequest(revision=0, operation=operation)
            )
        self.assertEqual(error.exception.status_code, 422)

    def test_text_cleaning_and_successful_type_conversion(self):
        dataframe = pd.DataFrame(
            {"label": ["  hello   world ", "READY"], "score": ["1.5", "2"]}
        )
        cleaned = preview_cleaning(
            dataframe,
            {
                "kind": "clean_text",
                "columns": ["label"],
                "text_operation": "collapse_spaces",
            },
        )
        self.assertEqual(
            cleaned["dataframe"]["label"].tolist(),
            ["hello world", "READY"],
        )
        converted = preview_cleaning(
            dataframe,
            {"kind": "convert_type", "column": "score", "target_type": "number"},
        )
        self.assertTrue(converted["valid"])
        self.assertEqual(converted["dataframe"]["score"].tolist(), [1.5, 2.0])

    def test_numeric_and_categorical_fill_strategies(self):
        dataframe = pd.DataFrame(
            {
                "amount": [0.0, 10.0, None],
                "category": ["red", "red", None],
            }
        )
        median = preview_cleaning(
            dataframe,
            {"kind": "fill_missing", "column": "amount", "strategy": "median"},
        )
        self.assertEqual(median["details"]["fill_value"], 5.0)
        custom = preview_cleaning(
            dataframe,
            {
                "kind": "fill_missing",
                "column": "amount",
                "strategy": "custom",
                "custom_value": "7.5",
            },
        )
        self.assertEqual(custom["dataframe"]["amount"].iloc[2], 7.5)
        mode = preview_cleaning(
            dataframe,
            {"kind": "fill_missing", "column": "category", "strategy": "mode"},
        )
        self.assertEqual(mode["dataframe"]["category"].iloc[2], "red")
        categorical_custom = preview_cleaning(
            dataframe,
            {
                "kind": "fill_missing",
                "column": "category",
                "strategy": "custom",
                "custom_value": "other",
            },
        )
        self.assertEqual(categorical_custom["dataframe"]["category"].iloc[2], "other")

    def test_text_type_conversion_is_preserved_in_working_copy(self):
        dataframe = pd.DataFrame({"code": ["001", "002"]})
        main.dataset_store.set_dataset(
            dataframe,
            "codes.csv",
            column_types={"code": "numeric"},
        )
        result = main.apply_dataset_cleaning(
            main.CleaningOperationRequest(
                revision=0,
                operation={
                    "kind": "convert_type",
                    "column": "code",
                    "target_type": "text",
                },
            )
        )
        state = main.dataset_store.get_cleaning_state()
        self.assertEqual(state.column_types["code"], "text")
        self.assertEqual(state.dataframe["code"].tolist(), ["001", "002"])
        self.assertEqual(len(state.original_dataframe), 2)
        self.assertEqual(result["status"]["column_types"]["code"], "text")

    def test_export_contains_cleaned_values_and_original_headers(self):
        dataframe = pd.DataFrame({"First Name": ["A", "A", "B"], "amount": [1, 1, 2]})
        main.dataset_store.set_dataset(dataframe, "original.pdf")
        operation = {"kind": "remove_duplicates", "keep": "first"}
        main.apply_dataset_cleaning(
            main.CleaningOperationRequest(revision=0, operation=operation)
        )

        response = self.client.get("/dataset/cleaning/export")
        self.assertEqual(response.status_code, 200)
        self.assertIn("First Name,amount", response.text)
        self.assertIn("A,1", response.text)
        self.assertIn("filename*=UTF-8''original_cleaned.csv", response.headers["content-disposition"])

    def test_cleaning_routes_preview_apply_and_reject_stale_revisions(self):
        main.dataset_store.set_dataset(
            pd.DataFrame({"value": [1.0, None]}),
            "values.csv",
            column_types={"value": "numeric"},
        )
        status_response = self.client.get("/dataset/cleaning")
        self.assertEqual(status_response.status_code, 200)
        operation = {"kind": "remove_missing"}
        request = {"revision": status_response.json()["revision"], "operation": operation}

        preview_response = self.client.post("/dataset/cleaning/preview", json=request)
        self.assertEqual(preview_response.status_code, 200)
        self.assertEqual(preview_response.json()["affected_rows"], 1)

        apply_response = self.client.post("/dataset/cleaning/apply", json=request)
        self.assertEqual(apply_response.status_code, 200)
        self.assertEqual(
            self.client.get("/dataset?page=1&page_size=10").json()["total_records"],
            1,
        )
        stale_response = self.client.post("/dataset/cleaning/apply", json=request)
        self.assertEqual(stale_response.status_code, 409)


if __name__ == "__main__":
    unittest.main()
