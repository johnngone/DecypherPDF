import cv2
import numpy as np
import pymupdf as fitz
import pytest

from folderocr.config import Profile, Resources
from folderocr.pdf import affine, raster_for_ocr
from folderocr.sparse_ocr import heading_region, retry_sparse_page


def test_heading_region_rejects_blank_and_margin_marks():
    image = np.full((900, 700, 3), 252, np.uint8)
    cv2.circle(image, (25, 440), 12, (10, 10, 10), -1)
    assert heading_region(image, 150) is None
    cv2.putText(
        image, "GLOSSARY", (270, 430), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (155, 155, 155), 1
    )
    assert heading_region(image, 150) is not None
    for y in (230, 680):
        cv2.putText(
            image, "OTHER CONTENT", (230, y), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (30, 30, 30), 1
        )
    assert heading_region(image, 150) is None


@pytest.mark.parametrize("source_dpi, recover", [(300, False), (600, True)])
def test_retry_only_rerenders_a_crop_when_scan_has_more_detail(source_dpi, recover):
    profile = Profile(name="retry test", ocr_dpi=300)
    scan = np.full((4 * source_dpi, 3 * source_dpi, 3), 255, np.uint8)
    cv2.putText(
        scan, "REFERENCES", (source_dpi, 2 * source_dpi), cv2.FONT_HERSHEY_SIMPLEX,
        source_dpi / 150, (10, 10, 10), source_dpi // 120,
    )
    _, encoded = cv2.imencode(".png", scan)

    class Engine:
        inputs = []

        def recognize(self, image):
            self.inputs.append(image.shape)
            if len(self.inputs) == 1:
                return []
            # Locate the real pixels in the high-resolution clip to check its transform.
            x, y, w, h = cv2.boundingRect(np.uint8(image[:, :, 0] < 128))
            return [
                dict(
                    text="REFERENCES", confidence=0.98,
                    quad=[[x, y], [x + w, y], [x + w, y + h], [x, y + h]],
                )
            ]

    with fitz.open() as doc:
        page = doc.new_page(width=216, height=288)
        page.insert_image(page.rect, stream=encoded.tobytes())
        page.set_rotation(180)
        image, inverse, _ = raster_for_ocr(page, profile)
        engine = Engine()
        lines, transform = retry_sparse_page(page, image, inverse, profile, Resources(), engine)
        assert len(engine.inputs) == (2 if recover else 1)
        assert all(
            shape[0] * shape[1] < image.shape[0] * image.shape[1]
            for shape in engine.inputs
        )
        assert bool(lines) == recover
        if recover:
            points = affine(lines[0]["quad"], transform)
            source = fitz.Point(points[2]) * page.derotation_matrix
            x, y, _, _ = cv2.boundingRect(np.uint8(scan[:, :, 0] < 128))
            assert source.x == pytest.approx(x * 72 / source_dpi, abs=0.8)
            assert source.y == pytest.approx(y * 72 / source_dpi, abs=0.8)
