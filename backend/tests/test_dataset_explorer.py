import json
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd
from fastapi import HTTPException
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import main  # noqa: E402


class DatasetExplorerRouteTests(unittest.TestCase):
    def test_dataset_http_route_supports_combined_read_only_retrieval(self):
        dataframe = pd.DataFrame(
            {
                "Employee ID": ["e-1", "e-2", "e-3"],
                "Department": ["Sales", "Finance", "Sales"],
                "Salary ($)": [100, 200, 300],
            }
        )
        main.dataset_store.set_dataset(dataframe, "employees.csv")
        client = TestClient(main.app)

        response = client.get(
            "/dataset",
            params={
                "offset": "0",
                "limit": "10",
                "columns": json.dumps(["Employee ID", "Salary ($)"]),
                "match_column": "Employee ID",
                "match_value": "E-2",
            },
        )

        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertEqual(payload["rows"], [{"Employee ID": "e-2", "Salary ($)": 200}])
        self.assertEqual(payload["selected_columns"], ["Employee ID", "Salary ($)"])
        self.assertEqual(payload["matching_records"], 1)
        self.assertEqual(payload["row_numbers"], [2])
        pd.testing.assert_frame_equal(
            main.dataset_store.get_cleaning_state().dataframe,
            dataframe,
        )

    def test_find_value_returns_paged_cell_coordinates_without_mutating_data(self):
        dataframe = pd.DataFrame(
            {
                "Name": ["Alpha", "Beta", "Alpha"],
                "Department": ["Sales", "Alpha", "Sales"],
                "Count": [1, 2, 1],
            }
        )
        main.dataset_store.set_dataset(dataframe, "employees.csv")
        client = TestClient(main.app)

        first_page = client.get(
            "/dataset/find",
            params={"value": "ALPHA", "offset": 0, "limit": 2},
        )
        second_page = client.get(
            "/dataset/find",
            params={"value": "ALPHA", "offset": 2, "limit": 2},
        )

        self.assertEqual(first_page.status_code, 200)
        first_payload = first_page.json()
        self.assertEqual(first_payload["total_matches"], 3)
        self.assertEqual(
            first_payload["matches"],
            [
                {
                    "row_number": 1,
                    "column_number": 1,
                    "column_name": "Name",
                    "value": "Alpha",
                },
                {
                    "row_number": 3,
                    "column_number": 1,
                    "column_name": "Name",
                    "value": "Alpha",
                },
            ],
        )
        self.assertEqual(
            second_page.json()["matches"],
            [
                {
                    "row_number": 2,
                    "column_number": 2,
                    "column_name": "Department",
                    "value": "Alpha",
                }
            ],
        )
        pd.testing.assert_frame_equal(
            main.dataset_store.get_cleaning_state().dataframe,
            dataframe,
        )

    def test_find_value_validates_input_and_returns_empty_matches(self):
        main.dataset_store.set_dataset(
            pd.DataFrame({"Name": ["Alpha", "Beta"]}),
            "people.csv",
        )
        client = TestClient(main.app)

        empty_result = client.get(
            "/dataset/find",
            params={"value": "missing", "offset": 0, "limit": 10},
        )
        blank_value = client.get("/dataset/find", params={"value": " "})
        invalid_offset = client.get(
            "/dataset/find",
            params={"value": "Alpha", "offset": -1},
        )
        invalid_limit = client.get(
            "/dataset/find",
            params={"value": "Alpha", "limit": 101},
        )
        out_of_bounds = client.get(
            "/dataset/find",
            params={"value": "Alpha", "offset": 2},
        )

        self.assertEqual(empty_result.status_code, 200)
        self.assertEqual(empty_result.json()["matches"], [])
        self.assertEqual(empty_result.json()["total_matches"], 0)
        self.assertEqual(blank_value.status_code, 400)
        self.assertEqual(invalid_offset.status_code, 400)
        self.assertEqual(invalid_limit.status_code, 400)
        self.assertEqual(out_of_bounds.status_code, 400)
        with patch.object(main.dataset_store, "get_cleaning_state", return_value=None):
            missing_dataset = client.get(
                "/dataset/find",
                params={"value": "Alpha"},
            )
        self.assertEqual(missing_dataset.status_code, 400)

    def test_find_value_pages_across_scan_chunks_in_column_order(self):
        main.dataset_store.set_dataset(
            pd.DataFrame(
                {
                    "First": ["match", "other", "match"],
                    "Second": ["match", "match", "other"],
                }
            ),
            "values.csv",
        )
        client = TestClient(main.app)

        with patch.object(main, "VALUE_FIND_CHUNK_ROWS", 2):
            response = client.get(
                "/dataset/find",
                params={"value": "MATCH", "offset": 1, "limit": 3},
            )

        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertEqual(payload["total_matches"], 4)
        self.assertEqual(
            [
                (match["row_number"], match["column_number"])
                for match in payload["matches"]
            ],
            [(3, 1), (1, 2), (2, 2)],
        )

    def test_range_and_column_projection_are_combined_without_mutating_dataset(self):
        dataframe = pd.DataFrame(
            {
                "Employee Name": [f"Person {index}" for index in range(1, 201)],
                "Salary ($)": list(range(1000, 1200)),
                "Record#": [f"ID-{index}" for index in range(1, 201)],
            }
        )
        main.dataset_store.set_dataset(dataframe, "employees.csv")
        original = main.dataset_store.get_cleaning_state().dataframe

        result = main.explore_dataset(
            offset=9,
            limit=11,
            columns=json.dumps(["Employee Name", "Salary ($)"]),
        )

        self.assertEqual(result["row_offset"], 9)
        self.assertEqual(result["selected_columns"], ["Employee Name", "Salary ($)"])
        self.assertEqual(result["total_records"], 200)
        self.assertEqual(result["total_columns"], 3)
        self.assertEqual(len(result["rows"]), 11)
        self.assertEqual(result["row_numbers"], list(range(10, 21)))
        self.assertEqual(result["rows"][0], {"Employee Name": "Person 10", "Salary ($)": 1009})
        self.assertEqual(result["rows"][-1], {"Employee Name": "Person 20", "Salary ($)": 1019})
        pd.testing.assert_frame_equal(
            main.dataset_store.get_cleaning_state().dataframe,
            original,
        )

    def test_offsets_cover_first_specific_last_and_later_dataset_pages(self):
        main.dataset_store.set_dataset(
            pd.DataFrame({"row_id": list(range(1, 301))}),
            "large.csv",
        )

        first = main.explore_dataset(offset=0, limit=3)
        specific = main.explore_dataset(offset=149, limit=1)
        later_page = main.explore_dataset(offset=100, limit=100)
        last = main.explore_dataset(offset=295, limit=5)

        self.assertEqual([row["row_id"] for row in first["rows"]], [1, 2, 3])
        self.assertEqual(specific["rows"], [{"row_id": 150}])
        self.assertEqual(specific["row_numbers"], [150])
        self.assertEqual(later_page["row_offset"], 100)
        self.assertEqual(later_page["rows"][0]["row_id"], 101)
        self.assertEqual([row["row_id"] for row in last["rows"]], [296, 297, 298, 299, 300])
        self.assertEqual(last["row_numbers"], [296, 297, 298, 299, 300])

    def test_exact_value_lookup_returns_matching_projected_rows(self):
        main.dataset_store.set_dataset(
            pd.DataFrame(
                {
                    "Employee ID": ["e-1", "e-2", "e-3"],
                    "Department": ["Sales", "Finance", "Sales"],
                }
            ),
            "employees.csv",
        )

        result = main.explore_dataset(
            offset=0,
            limit=10,
            columns=json.dumps(["Department"]),
            match_column="Employee ID",
            match_value="E-2",
        )

        self.assertEqual(result["matching_records"], 1)
        self.assertEqual(result["rows"], [{"Department": "Finance"}])
        self.assertEqual(result["row_numbers"], [2])

    def test_retrieval_rejects_out_of_bounds_rows_and_unknown_columns(self):
        main.dataset_store.set_dataset(
            pd.DataFrame({"Name": ["A", "B"], "Age": [20, 30]}),
            "people.csv",
        )

        with self.assertRaises(HTTPException) as out_of_bounds:
            main.explore_dataset(offset=2, limit=1)
        self.assertEqual(out_of_bounds.exception.status_code, 400)
        self.assertIn("Valid row positions are 1 to 2", out_of_bounds.exception.detail)

        with self.assertRaises(HTTPException) as missing_column:
            main.explore_dataset(offset=0, limit=1, columns=json.dumps(["Unknown"]))
        self.assertEqual(missing_column.exception.status_code, 400)
        self.assertIn("Column 'Unknown' does not exist", missing_column.exception.detail)

    def test_empty_dataset_accepts_first_page_and_invalid_retrieval_bounds_fail(self):
        main.dataset_store.set_dataset(
            pd.DataFrame({"Name": pd.Series(dtype="object")}),
            "empty.csv",
        )

        result = main.explore_dataset(offset=0, limit=10)
        self.assertEqual(result["rows"], [])
        self.assertEqual(result["total_records"], 0)
        self.assertEqual(result["total_columns"], 1)

        with self.assertRaises(HTTPException):
            main.explore_dataset(offset=-1, limit=10)
        with self.assertRaises(HTTPException):
            main.explore_dataset(offset=0, limit=101)

    def test_search_filters_sorting_and_pagination_combine(self):
        dataframe = pd.DataFrame(
            {
                "amount": [12, 20, 30, 18],
                "region": ["North", "North", "South", "North"],
                "created_date": [
                    "2024-01-01",
                    "2023-02-01",
                    "2022-01-01",
                    "2023-01-01",
                ],
            }
        )
        main.dataset_store.set_dataset(
            dataframe,
            "sales.csv",
            column_types={
                "amount": "numeric",
                "region": "categorical",
                "created_date": "date",
            },
        )
        result = main.explore_dataset(
            page=1,
            page_size=10,
            search="north",
            sort_by="created_date",
            sort_order="asc",
            filters=json.dumps(
                [
                    {
                        "column": "region",
                        "operator": "equals",
                        "value": "North",
                    },
                    {
                        "column": "amount",
                        "operator": "between",
                        "value": "10",
                        "second_value": "20",
                    },
                ]
            ),
            filter_columns=json.dumps(["region"]),
        )

        self.assertEqual(result["total_records"], 4)
        self.assertEqual(result["matching_records"], 3)
        self.assertEqual([row["amount"] for row in result["rows"]], [18, 20, 12])
        self.assertEqual(result["categorical_options"]["region"], ["North", "South"])

    def test_pdf_dataset_uses_same_paged_explorer(self):
        dataframe = pd.DataFrame(
            {"product": ["B", "A", "C"], "revenue": [20, 10, 30]}
        )
        main.dataset_store.set_dataset(
            dataframe,
            "report.pdf",
            column_types={"product": "categorical", "revenue": "numeric"},
        )

        result = main.explore_dataset(
            page=1,
            page_size=10,
            search="",
            sort_by="revenue",
            sort_order="desc",
            filters=None,
            filter_columns=json.dumps(["product"]),
        )

        self.assertEqual(result["total_records"], 3)
        self.assertEqual([row["revenue"] for row in result["rows"]], [30, 20, 10])
        self.assertEqual(result["categorical_options"]["product"], ["B", "A", "C"])

    def test_pagination_and_case_insensitive_text_sort(self):
        main.dataset_store.set_dataset(
            pd.DataFrame(
                {
                    "label": ["zulu", "Alpha", "bravo"] + [f"item-{n:02}" for n in range(24)],
                    "amount": list(range(27)),
                }
            ),
            "labels.csv",
            column_types={"label": "categorical", "amount": "numeric"},
        )

        result = main.explore_dataset(
            page=2,
            page_size=25,
            search="",
            sort_by="label",
            sort_order="asc",
            filters=None,
        )

        self.assertEqual(result["total_records"], 27)
        self.assertEqual(result["page_count"], 2)
        self.assertEqual(len(result["rows"]), 2)
        self.assertEqual([row["label"] for row in result["rows"]], ["item-23", "zulu"])

    def test_empty_dataset_returns_empty_page_and_invalid_numeric_filter_is_rejected(self):
        main.dataset_store.set_dataset(
            pd.DataFrame({"amount": pd.Series(dtype="float64")}),
            "empty.csv",
            column_types={"amount": "numeric"},
        )

        result = main.explore_dataset(
            page=1,
            page_size=25,
            search="",
            filters=None,
        )
        self.assertEqual(result["rows"], [])
        self.assertEqual(result["matching_records"], 0)
        self.assertEqual(result["page_count"], 1)

        with self.assertRaises(HTTPException) as error:
            main.explore_dataset(
                page=1,
                page_size=10,
                search="",
                filters=json.dumps(
                    [{"column": "amount", "operator": "equals", "value": "NaN"}]
                ),
            )
        self.assertEqual(error.exception.status_code, 400)


if __name__ == "__main__":
    unittest.main()
