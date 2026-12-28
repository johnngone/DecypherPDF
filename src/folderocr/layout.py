"""Spatial evidence for document review. Operates locally on rendered pages."""

import io
import math

import pymupdf as fitz
from PIL import Image, ImageDraw


def first_cover_is_preferred(open_page, last):
    """Check matching cover images locally before proposing removal of the last page."""
    import cv2
    import numpy as np

    scans = []
    for number in (1, last):
        doc, page = open_page(number)
        with doc:
            zoom = 400 / page.rect.width
            pix = page.get_pixmap(matrix=fitz.Matrix(zoom, zoom), colorspace=fitz.csGRAY, alpha=False)
            scans.append(np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width))
    first, end = scans
    if abs(first.shape[0] - end.shape[0]) > 8 or min(first.shape[0], end.shape[0]) < 150:
        return False
    for source, target in ((first, end), (end, first)):
        template = source[12:-12, 12:-12]
        if template.std() < 12 or cv2.matchTemplate(target, template, cv2.TM_CCOEFF_NORMED).max() < 0.80:
            return False
    sharpness = [cv2.Laplacian(scan[35:-35, 35:-35], cv2.CV_64F).var() for scan in scans]
    return sharpness[0] >= 0.99 * sharpness[1]


def contact_sheet(open_page, numbers, small=False):
    """Render actual draft pages at a consistent scale, with their PDF page numbers."""
    columns = 4
    width, height = (236, 198) if small else (260, 222)
    sheet = Image.new(
        "RGB", (columns * width, math.ceil(len(numbers) / columns) * height), "#eeebef"
    )
    draw = ImageDraw.Draw(sheet)
    for index, number in enumerate(numbers):
        doc, page = open_page(number)
        with doc:
            zoom = min((width - 16) / page.rect.width, (height - 32) / page.rect.height)
            pix = page.get_pixmap(matrix=fitz.Matrix(zoom, zoom), alpha=False)
        x = index % columns * width
        y = index // columns * height
        sheet.paste(
            Image.frombytes("RGB", (pix.width, pix.height), pix.samples),
            (x + (width - pix.width) // 2, y + 4),
        )
        draw.text(
            (x + 9, y + height - 22), f"PDF {number}", fill="#301630", font_size=15
        )
    data = io.BytesIO()
    sheet.save(data, "PNG")
    return data.getvalue()


def evidence(pages, headings_limit=2):
    """Compact page map with physical geometry, folios and positional OCR evidence."""
    result = []
    for number, page in pages:
        feature = page.get("info") or {}
        width, height = page.get("size") or feature.get("size") or (0, 0)
        result.append(
            {
                "pdf": number,
                "size_pt": [round(width), round(height)],
                "kind": feature.get("kind"),
                "printed": feature.get("folio"),
                "ink_box_pct": feature.get("ink_box"),
                "headings": feature.get("title_regions", feature.get("headings", []))[
                    :headings_limit
                ],
                "stitched": bool(page.get("right")),
            }
        )
    return result
