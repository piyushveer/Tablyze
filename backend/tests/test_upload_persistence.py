import io
import sys
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import main  # noqa: E402
from pdf_processing import PDFExtraction, PDFProcessingError  # noqa: E402
from image_processing import (  # noqa: E402
    ImageTableExtraction,
    PendingImagePreview,
)
from persistence import SupabasePersistenceError  # noqa: E402


class UploadPersistenceRouteTests(unittest.IsolatedAsyncioTestCase):
    async def make_upload(self):
        return main.UploadFile(
            filename="dataset.csv",
            file=io.BytesIO(b"measure\n1\n"),
        )

    async def test_upload_persists_analysis_in_backend(self):
        upload = await self.make_upload()
        analysis = {"rows": 1}

        with (
            patch.object(main, "analyze_dataframe", return_value=analysis),
            patch.object(main.dataset_store, "set_dataset"),
            patch.object(main, "run_in_threadpool", new_callable=AsyncMock) as persist,
        ):
            persist.return_value = "https://example.supabase.co/report.pdf"
            result = await main.upload(upload)

        self.assertEqual(
            result,
            {**analysis, "report_url": "https://example.supabase.co/report.pdf"},
        )
        persist.assert_awaited_once_with(
            main.persist_dataset_analysis,
            "dataset.csv",
            b"measure\n1\n",
            analysis,
        )

    async def test_csv_upload_returns_semantic_analysis_and_preview(self):
        csv_bytes = b"customer_id,amount,is_active\n101,12.5,true\n102,,false\n"
        upload = main.UploadFile(
            filename="customers.csv",
            file=io.BytesIO(csv_bytes),
        )

        with (
            patch.object(main.dataset_store, "set_dataset"),
            patch.object(
                main,
                "run_in_threadpool",
                new_callable=AsyncMock,
                return_value="https://example.supabase.co/report.pdf",
            ),
        ):
            result = await main.upload(upload)

        self.assertEqual(
            result["column_types"],
            {
                "customer_id": "identifier",
                "amount": "numeric",
                "is_active": "boolean",
            },
        )
        self.assertEqual(result["missing_values"]["amount"], 1)
        self.assertEqual(result["missing_percentages"]["amount"], 50.0)
        self.assertEqual(result["data_preview"][0]["amount"], 12.5)
        self.assertEqual(result["missing_records_preview"][0]["row_number"], 2)

    async def test_persistence_errors_are_returned_to_the_client(self):
        upload = await self.make_upload()
        error = SupabasePersistenceError("Storage unavailable")

        with (
            patch.object(main, "analyze_dataframe", return_value={"rows": 1}),
            patch.object(main.dataset_store, "set_dataset"),
            patch.object(
                main,
                "run_in_threadpool",
                new_callable=AsyncMock,
                side_effect=error,
            ),
        ):
            response = await main.upload(upload)

        self.assertEqual(response.status_code, 502)
        self.assertIn("Storage unavailable", response.body.decode())

    async def test_pdf_upload_uses_extracted_data_and_pdf_content_type(self):
        upload = main.UploadFile(
            filename="report.pdf",
            file=io.BytesIO(b"%PDF-1.7"),
        )
        dataframe = pd.DataFrame({"revenue": [120, 250]})
        extraction = PDFExtraction(
            dataframe=dataframe,
            document_text="Annual report narrative.",
            page_count=2,
            table_count=1,
            ocr_pages=[],
            dataframe_source="tables",
        )
        analysis = {"rows": 2, "columns": 1}

        with (
            patch.object(main, "extract_pdf", return_value=extraction),
            patch.object(main, "analyze_dataframe", return_value=analysis),
            patch.object(main.dataset_store, "set_dataset") as set_dataset,
            patch.object(
                main,
                "persist_dataset_analysis",
                return_value="https://example.supabase.co/report.pdf",
            ) as persist,
        ):
            result = await main.upload(upload)

        self.assertEqual(result["pdf_metadata"]["tables_found"], 1)
        self.assertEqual(result["pdf_metadata"]["ocr_pages"], [])
        stored_dataframe, stored_filename, stored_context = (
            set_dataset.call_args.args
        )
        pd.testing.assert_frame_equal(stored_dataframe, dataframe)
        self.assertEqual(stored_filename, "report.pdf")
        self.assertEqual(stored_context, "Annual report narrative.")
        persist.assert_called_once_with(
            "report.pdf",
            b"%PDF-1.7",
            {**analysis, "pdf_metadata": result["pdf_metadata"]},
            content_type="application/pdf",
        )

    async def test_invalid_pdf_tables_return_a_clear_client_error(self):
        upload = main.UploadFile(
            filename="report.pdf",
            file=io.BytesIO(b"%PDF-1.7"),
        )

        with patch.object(
            main,
            "extract_pdf",
            side_effect=PDFProcessingError("No usable tabular data was found."),
        ):
            response = await main.upload(upload)

        self.assertEqual(response.status_code, 422)
        self.assertIn("No usable tabular data", response.body.decode())

    async def test_image_preview_extracts_without_running_analytics(self):
        upload = main.UploadFile(
            filename="students.png",
            file=io.BytesIO(b"image bytes"),
        )
        extraction = ImageTableExtraction(
            dataframe=pd.DataFrame({"Name": ["Asha"], "Score": [91]}),
            table_count=1,
            content_type="image/png",
            low_confidence=False,
        )

        with (
            patch.object(main, "run_in_threadpool", new_callable=AsyncMock) as worker,
            patch.object(main.image_preview_store, "add", return_value="preview-123"),
            patch.object(main, "analyze_dataframe") as analyze,
        ):
            worker.return_value = extraction
            result = await main.preview_image_upload(upload)

        self.assertEqual(result["preview_id"], "preview-123")
        self.assertEqual(result["rows"], 1)
        self.assertEqual(result["columns"], 2)
        self.assertEqual(result["data_preview"], [{"Name": "Asha", "Score": 91}])
        analyze.assert_not_called()

    async def test_confirmed_image_uses_existing_analysis_and_persistence(self):
        dataframe = pd.DataFrame({"Name": ["Asha"], "Score": [91]})
        preview = PendingImagePreview(
            filename="students.jpg",
            image_bytes=b"image bytes",
            content_type="image/jpeg",
            dataframe=dataframe,
            table_count=1,
            low_confidence=False,
        )
        analysis = {"rows": 1, "columns": 2}

        with (
            patch.object(main.image_preview_store, "get", return_value=preview),
            patch.object(main.image_preview_store, "remove") as remove,
            patch.object(main, "analyze_dataframe", return_value=analysis),
            patch.object(main.dataset_store, "set_dataset") as set_dataset,
            patch.object(
                main,
                "run_in_threadpool",
                new_callable=AsyncMock,
                return_value="https://example.supabase.co/report.pdf",
            ) as persist,
        ):
            result = await main.confirm_image_upload(
                main.ImagePreviewConfirmRequest(preview_id="preview-123")
            )

        self.assertEqual(result["rows"], 1)
        self.assertEqual(result["report_url"], "https://example.supabase.co/report.pdf")
        set_dataset.assert_called_once()
        persist.assert_awaited_once_with(
            main.persist_dataset_analysis,
            "students.jpg",
            b"image bytes",
            {**analysis, "image_metadata": {"tables_found": 1, "low_confidence": False}},
            content_type="image/jpeg",
        )
        remove.assert_called_once_with("preview-123")

    async def test_image_preview_rejects_unsupported_file_extensions(self):
        upload = main.UploadFile(
            filename="students.pdf",
            file=io.BytesIO(b"not an image"),
        )

        response = await main.preview_image_upload(upload)

        self.assertEqual(response.status_code, 400)
        self.assertIn("PNG, JPG, or JPEG", response.body.decode())


if __name__ == "__main__":
    unittest.main()
