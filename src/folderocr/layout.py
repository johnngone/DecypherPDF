"""Spatial evidence for document review. Operates locally on rendered pages."""

import io
import math

import pymupdf as fitz
from PIL import Image, ImageDraw, ImageOps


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


def bookmark_crops(doc, targets):
    """Show the visible destination heading and printed footer for each candidate."""
    width, height = 600, 260
    sheet = Image.new("RGB", (width, height * len(targets)), "#eeebef")
    draw = ImageDraw.Draw(sheet)
    for i, (number, y) in enumerate(sorted(targets.items())):
        page = doc[number - 1]
        box = page.rect
        y = min(1, max(0, y))
        draw.text((8, i * height + 6), f"PDF page {number}", fill="#301630", font_size=16)
        for at, start, end in [(28, max(0, y - 0.07), min(1, y + 0.09)), (185, 0.89, 1)]:
            clip = fitz.Rect(box.x0, box.y0 + start * box.height, box.x1, box.y0 + end * box.height)
            scale = min((width - 16) / clip.width, (150 if at == 28 else 69) / clip.height)
            pix = page.get_pixmap(matrix=fitz.Matrix(scale, scale), clip=clip, alpha=False)
            image = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
            sheet.paste(image, ((width - pix.width) // 2, i * height + at))
    data = io.BytesIO()
    sheet.save(data, "PNG")
    return data.getvalue()


def bookmark_overview(doc, pages):
    """Show full scanned pages at a readable size, with explicit PDF page labels."""
    turns = pages if isinstance(pages, dict) else {}
    if len(pages) == 1:
        columns, width, height = 1, 820, 1050
    elif turns:
        columns, width, height = 2, 525, 720
    else:
        columns, width, height = (2, 500, 680) if len(pages) <= 4 else (3, 390, 545)
    sheet = Image.new(
        "RGB", (columns * width, math.ceil(len(pages) / columns) * height), "#f3f2f4"
    )
    draw = ImageDraw.Draw(sheet)
    for i, number in enumerate(pages):
        page = doc[number - 1]
        turn = turns.get(number, 0)
        w, h = page.rect.width, page.rect.height
        if turn % 2:
            w, h = h, w
        zoom = min((width - 16) / w, (height - 34) / h)
        pix = page.get_pixmap(
            matrix=fitz.Matrix(zoom, zoom).prerotate(-90 * turn), alpha=False
        )
        x, y = i % columns * width, i // columns * height
        draw.text((x + 8, y + 4), f"PDF {number}", fill="#26182a", font_size=19)
        sheet.paste(
            Image.frombytes("RGB", (pix.width, pix.height), pix.samples),
            (x + (width - pix.width) // 2, y + 28),
        )
    data = io.BytesIO()
    sheet.save(data, "PNG")
    return data.getvalue()


def bookmark_region(doc, number, box, clockwise):
    """Render a labeled detail from normalized coordinates on the displayed page."""
    page = doc[number - 1]
    rect = page.rect
    x0, y0, x1, y1 = box
    clip = fitz.Rect(rect.x0 + x0 * rect.width, rect.y0 + y0 * rect.height,
                     rect.x0 + x1 * rect.width, rect.y0 + y1 * rect.height)
    scale = 1450 / max(clip.width, clip.height)
    pix = page.get_pixmap(matrix=fitz.Matrix(scale, scale).prerotate(clockwise), clip=clip, alpha=False)
    detail = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
    sheet = Image.new("RGB", (detail.width, detail.height + 28), "white")
    ImageDraw.Draw(sheet).text((6, 4), f"PDF {number} · selected detail", fill="#301630", font_size=16)
    sheet.paste(detail, (0, 28))
    data = io.BytesIO()
    sheet.save(data, "PNG")
    return data.getvalue()


def drawing_title_crops(doc, rotations):
    """Render the lower title blocks after correcting their reading direction."""
    width, height = 860, 255
    sheet = Image.new("RGB", (width, height * len(rotations)), "white")
    draw = ImageDraw.Draw(sheet)
    for i, (number, turns) in enumerate(sorted(rotations.items())):
        page = doc[number - 1]
        box = page.rect
        # The lower-right title box in reading coordinates can be on any of
        # the four edges of a scan. Crop before rendering to limit memory.
        edge = .76 if len(rotations) == 1 else .80
        relative = ((.53, edge, 1, 1), (0, .53, 1 - edge, 1), (0, 0, .47, 1 - edge), (edge, 0, 1, .47))[turns]
        x0, y0, x1, y1 = relative
        clip = fitz.Rect(
            box.x0 + x0 * box.width, box.y0 + y0 * box.height,
            box.x0 + x1 * box.width, box.y0 + y1 * box.height,
        )
        scale = 1550 / max(clip.width, clip.height)
        pix = page.get_pixmap(matrix=fitz.Matrix(scale, scale), clip=clip, alpha=False)
        image = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
        image = image.rotate(turns * 90, expand=True)
        if len(rotations) == 1:
            image = ImageOps.autocontrast(image.convert("L"), cutoff=1).convert("RGB")
        image.thumbnail((width - 16, height - 28))
        y = i * height
        draw.text((9, y + 3), f"PDF {number}", fill="#26182a", font_size=19)
        sheet.paste(image, (8, y + 25))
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
