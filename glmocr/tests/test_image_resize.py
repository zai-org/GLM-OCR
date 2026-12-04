import base64
from io import BytesIO

import pytest
from PIL import Image

from glmocr.utils.image_utils import load_image_to_base64, smart_resize


@pytest.mark.parametrize(
    ("input_size", "expected_size"),
    [((5000, 16), (1764, 28)), ((16, 5000), (28, 1764))],
)
def test_downscaling_thin_image_keeps_one_patch(input_size, expected_size):
    max_pixels = 100_000
    t_patch_size = 2
    image = Image.new("RGB", input_size)

    encoded = load_image_to_base64(
        image,
        t_patch_size=t_patch_size,
        max_pixels=max_pixels,
        image_format="PNG",
    )

    with Image.open(BytesIO(base64.b64decode(encoded))) as output:
        assert output.size == expected_size
        assert t_patch_size * output.width * output.height <= max_pixels


def test_downscaling_requires_a_budget_for_one_patch():
    with pytest.raises(ValueError, match="at least one image patch"):
        smart_resize(2, 100, 100, t_factor=2, max_pixels=2 * 28 * 28 - 1)
