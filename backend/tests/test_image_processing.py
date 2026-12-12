import io
import sys
import unittest
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont
from reportlab import __file__ as reportlab_path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from image_processing import ImageProcessingError, extract_image_tables  # noqa: E402


STUDENT_ROWS = [
    ["SID", "Name", "Reg_Id", "Branch", "Email", "Date of Birth"],
    ["S001", "Asha Patel", "REG-1001", "CSE", "asha.patel@example.edu", "2004-01-12"],
    ["S002", "Rohan Mehta", "", "ECE", "rohan.mehta@example.edu", "2003-11-03"],
    ["S003", "Mira Shah", "REG-1003", "IT", "", "2004-05-21"],
    ["S004", "Dev Kumar", "REG-1004", "", "dev.kumar@example.edu", "2003-09-14"],
    ["S005", "Isha Rao", "REG-1005", "ME", "isha.rao@example.edu", ""],
]


def make_table_image(
    rows: list[list[str]],
    widths: list[int],
    row_height: int = 54,
) -> Image.Image:
    font_path = Path(reportlab_path).parent / "fonts" / "Vera.ttf"
    font = ImageFont.truetype(str(font_path), 23 if len(widths) == 6 else 24)
    image = Image.new(
        "RGB",
        (sum(widths) + 2, len(rows) * row_height + 2),
        "white",
    )
    draw = ImageDraw.Draw(image)
    x_edges = [1]
    for width in widths:
        x_edges.append(x_edges[-1] + width)
    y_edges = [1 + index * row_height for index in range(len(rows) + 1)]

    for x_edge in x_edges:
        draw.line((x_edge, y_edges[0], x_edge, y_edges[-1]), fill="black", width=2)
    for y_edge in y_edges:
        draw.line((x_edges[0], y_edge, x_edges[-1], y_edge), fill="black", width=2)
    for row_index, row in enumerate(rows):
        for column_index, value in enumerate(row):
            draw.text(
                (x_edges[column_index] + 8, y_edges[row_index] + 14),
                value,
                fill="black",
                font=font,
            )
    return image


def as_png(image: Image.Image) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def as_jpeg(image: Image.Image) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=90)
    return buffer.getvalue()


def make_photo_like(image: Image.Image) -> Image.Image:
    source = np.asarray(image)
    height, width = source.shape[:2]
    source_corners = np.float32(
        [[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]]
    )
    target_corners = np.float32(
        [[28, 10], [width + 5, 0], [width - 20, height + 18], [5, height - 10]]
    )
    transform = cv2.getPerspectiveTransform(source_corners, target_corners)
    warped = cv2.warpPerspective(
        source,
        transform,
        (width + 40, height + 25),
        borderValue=(225, 225, 225),
    )
    y_positions, x_positions = np.mgrid[0 : warped.shape[0], 0 : warped.shape[1]]
    shading = np.clip(
        1
        - 0.18 * x_positions / warped.shape[1]
        - 0.08 * y_positions / warped.shape[0],
        0.7,
        1,
    )
    shaded = np.clip(warped.astype(float) * shading[:, :, None], 0, 255)
    return Image.fromarray(shaded.astype(np.uint8))


class ImageProcessingTests(unittest.TestCase):
    def test_skewed_student_table_reconstructs_five_rows_and_six_columns(self):
        image = make_table_image(
            STUDENT_ROWS,
            [110, 180, 180, 130, 320, 180],
        ).rotate(2, resample=Image.Resampling.BICUBIC, fillcolor="white")

        extraction = extract_image_tables(as_png(image))
        dataframe = extraction.dataframe

        self.assertEqual(dataframe.shape, (5, 6))
        self.assertEqual(dataframe.iloc[:, 0].tolist(), [f"S00{i}" for i in range(1, 6)])
        self.assertTrue(pd.isna(dataframe.iloc[1, 2]))
        self.assertTrue(pd.isna(dataframe.iloc[2, 4]))
        self.assertTrue(pd.isna(dataframe.iloc[3, 3]))
        self.assertTrue(pd.isna(dataframe.iloc[4, 5]))
        self.assertIn("2003-11-03", str(dataframe.iloc[1, 5]))
        self.assertNotIn("2003-11-03", str(dataframe.iloc[1, 4]))

    def test_low_resolution_photo_like_and_rotated_images_keep_table_shape(self):
        rows = [
            ["Name", "Score", "Dept"],
            ["Asha", "91", "CS"],
            ["Ben", "84", "Math"],
            ["Cia", "77", "IT"],
        ]
        image = make_table_image(rows, [150, 200, 200], row_height=54)
        low_resolution = image.resize((230, 90), Image.Resampling.BICUBIC)
        photo_like = make_photo_like(image)

        for label, sample, encoder in (
            ("low-resolution", low_resolution, as_png),
            ("photo", photo_like, as_jpeg),
        ):
            with self.subTest(input_type=label):
                extraction = extract_image_tables(encoder(sample))
                self.assertEqual(extraction.dataframe.shape, (3, 3))
                if label == "photo":
                    self.assertEqual(
                        extraction.dataframe["Name"].tolist(),
                        ["Asha", "Ben", "Cia"],
                    )

    def test_combines_multiple_compatible_tables(self):
        rows = [
            ["Name", "Score", "Dept"],
            ["Asha", "91", "CS"],
            ["Ben", "84", "Math"],
            ["Cia", "77", "IT"],
        ]
        table = make_table_image(rows, [150, 200, 200], row_height=54)
        combined = Image.new(
            "RGB",
            (table.width, table.height * 2 + 30),
            "white",
        )
        combined.paste(table, (0, 0))
        combined.paste(table, (0, table.height + 30))

        extraction = extract_image_tables(as_png(combined))

        self.assertEqual(extraction.table_count, 2)
        self.assertEqual(extraction.dataframe.shape, (6, 3))

    def test_rejects_an_image_without_a_table(self):
        image = Image.new("RGB", (500, 200), "white")
        draw = ImageDraw.Draw(image)
        draw.text((20, 20), "Name Score Dept", fill="black")
        draw.text((20, 60), "Asha 91 CS", fill="black")
        draw.text((20, 100), "Ben 84 Math", fill="black")

        with self.assertRaisesRegex(ImageProcessingError, "No table structure"):
            extract_image_tables(as_png(image))


if __name__ == "__main__":
    unittest.main()
