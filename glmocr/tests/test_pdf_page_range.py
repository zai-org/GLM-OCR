"""Local PDF page selection for eager and streaming page loading."""

from io import BytesIO

import fitz
import pytest
from PIL import Image
from pydantic import ValidationError

from glmocr.config import PageLoaderConfig
from glmocr.dataloader import PageLoader


@pytest.fixture
def pdf_bytes():
    # At 72 DPI the rendered width identifies the page.
    with fitz.open() as document:
        for width in (100, 110, 120, 130):
            document.new_page(width=width, height=100)
        return document.tobytes()


@pytest.mark.parametrize(
    "options, widths",
    [
        ({}, [100, 110, 120, 130]),
        ({"pdf_max_pages": 2}, [100, 110]),
        ({"pdf_start_page": 2, "pdf_max_pages": 2}, [110, 120]),
        ({"pdf_start_page": 3}, [120, 130]),
        ({"pdf_start_page": 3, "pdf_max_pages": 0}, [120, 130]),
        ({"pdf_start_page": 4, "pdf_max_pages": 9}, [130]),
        ({"pdf_start_page": 5}, []),
    ],
)
def test_pdf_range_per_source(pdf_bytes, tmp_path, options, widths):
    path = tmp_path / "document.pdf"
    path.write_bytes(pdf_bytes)
    picture = BytesIO()
    Image.new("RGB", (32, 32)).save(picture, format="PNG")
    sources = [str(path), picture.getvalue(), pdf_bytes]
    loader = PageLoader(PageLoaderConfig(pdf_dpi=72, **options))

    expected = [(width, 0) for width in widths] + [(32, 1)]
    expected.extend((width, 2) for width in widths)
    pages, units = loader.load_pages_with_unit_indices(sources)
    assert [(page.width, unit) for page, unit in zip(pages, units)] == expected
    streamed = loader.iter_pages_with_unit_indices(sources)
    assert [(page.width, unit) for page, unit in streamed] == expected


@pytest.mark.parametrize("start", [0, -1, 1.5])
def test_invalid_pdf_start_page(start):
    with pytest.raises(ValidationError, match="pdf_start_page"):
        PageLoaderConfig(pdf_start_page=start)
