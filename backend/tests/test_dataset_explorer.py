import json
import sys
import unittest
from pathlib import Path

import pandas as pd
from fastapi import HTTPException

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import main  # noqa: E402


class DatasetExplorerRouteTests(unittest.TestCase):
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
