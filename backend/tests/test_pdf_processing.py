import io
import sys
import unittest
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import (
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Table,
    TableStyle,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from analysis import analyze_dataframe  # noqa: E402
from pdf_processing import (  # noqa: E402
    PDFProcessingError,
    _table_to_dataframe,
    extract_pdf,
)


def make_table_pdf() -> bytes:
    buffer = io.BytesIO()
    document = SimpleDocTemplate(buffer, pagesize=letter)
    table = Table(
        [
            ["Product", "Revenue", "Units"],
            ["Alpha", "1,200", "12"],
            ["Beta", "850", "9"],
        ]
    )
    table.setStyle(
        TableStyle(
            [
                ("GRID", (0, 0), (-1, -1), 0.5, colors.black),
                ("BACKGROUND", (0, 0), (-1, 0), colors.lightgrey),
            ]
        )
    )
    document.build([table])
    return buffer.getvalue()


def make_multiple_tables_pdf() -> bytes:
    buffer = io.BytesIO()
    document = SimpleDocTemplate(buffer, pagesize=letter)

    def table(rows):
        result = Table(rows)
        result.setStyle(
            TableStyle(
                [
                    ("GRID", (0, 0), (-1, -1), 0.5, colors.black),
                    ("BACKGROUND", (0, 0), (-1, 0), colors.lightgrey),
                ]
            )
        )
        return result

    document.build(
        [
            table([["Product", "Revenue"], ["Alpha", "120"]]),
            PageBreak(),
            table([["Product", "Revenue"], ["Beta", "250"]]),
        ]
    )
    return buffer.getvalue()


def make_incompatible_tables_pdf() -> bytes:
    buffer = io.BytesIO()
    document = SimpleDocTemplate(buffer, pagesize=letter)
    tables = []
    for rows in (
        [["Product", "Revenue"], ["Alpha", "120"]],
        [["Region", "Units"], ["North", "3"]],
    ):
        table = Table(rows)
        table.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.5, colors.black)]))
        tables.append(table)
    document.build(tables)
    return buffer.getvalue()


def make_text_only_pdf() -> bytes:
    buffer = io.BytesIO()
    document = SimpleDocTemplate(buffer, pagesize=letter)
    document.build(
        [Paragraph("A searchable document without a table.", getSampleStyleSheet()["BodyText"])]
    )
    return buffer.getvalue()


class PDFProcessingTests(unittest.TestCase):
    def test_extracts_table_cells_without_coercing_source_values(self):
        extraction = extract_pdf(make_table_pdf())

        self.assertEqual(extraction.dataframe_source, "tables")
        self.assertEqual(extraction.table_count, 1)
        self.assertEqual(extraction.dataframe.columns.tolist(), ["Product", "Revenue", "Units"])
        self.assertEqual(extraction.dataframe["Revenue"].tolist(), ["1,200", "850"])
        self.assertIn("Alpha", extraction.document_text)
        analysis = analyze_dataframe(extraction.dataframe)
        self.assertEqual(analysis["numeric_summary"]["Revenue"]["mean"], 1025)

    def test_combines_compatible_tables_across_pages_without_duplicate_headers(self):
        extraction = extract_pdf(make_multiple_tables_pdf())

        self.assertEqual(extraction.page_count, 2)
        self.assertEqual(extraction.table_count, 2)
        self.assertEqual(extraction.dataframe.columns.tolist(), ["Product", "Revenue"])
        self.assertEqual(extraction.dataframe["Product"].tolist(), ["Alpha", "Beta"])
        self.assertEqual(extraction.ocr_pages, [])

    def test_rejects_tables_with_incompatible_column_layouts(self):
        with self.assertRaisesRegex(PDFProcessingError, "different column layouts"):
            extract_pdf(make_incompatible_tables_pdf())

    def test_rejects_searchable_pdf_without_tabular_data(self):
        with self.assertRaisesRegex(PDFProcessingError, "No usable tabular data"):
            extract_pdf(make_text_only_pdf())

    def test_removes_repeated_headers_from_table_body(self):
        dataframe = _table_to_dataframe(
            [
                ["Name", "Value"],
                ["Alpha", "1"],
                ["Name", "Value"],
                ["Beta", "2"],
            ]
        )

        self.assertEqual(dataframe["Name"].tolist(), ["Alpha", "Beta"])

    def test_rejects_rows_with_additional_unheaded_cells(self):
        with self.assertRaisesRegex(PDFProcessingError, "inconsistent column counts"):
            _table_to_dataframe(
                [
                    ["Name", "Value"],
                    ["Alpha", "1", "unexpected"],
                ]
            )

    def test_rejects_non_pdf_data(self):
        with self.assertRaises(PDFProcessingError) as raised:
            extract_pdf(b"not a PDF")

        self.assertEqual(raised.exception.status_code, 400)


if __name__ == "__main__":
    unittest.main()
