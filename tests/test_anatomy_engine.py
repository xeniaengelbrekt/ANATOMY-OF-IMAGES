from io import BytesIO

import numpy as np
import pytest
from PIL import Image

from anatomy_images.engine import analyze_image_bytes, analyze_pil_image, diagnostic_maps, transform_image


def make_png(mode="RGB", size=(96, 64)):
    image = Image.new(mode, size)
    if mode == "RGBA":
        image.putdata([(220, 30, 60, 120)] * (size[0] * size[1]))
    else:
        image.putdata([((x * 3) % 256, (y * 4) % 256, (x + y) % 256) for y in range(size[1]) for x in range(size[0])])
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def test_image_bytes_return_features_and_dimensions():
    result = analyze_image_bytes(make_png())
    assert result["original_size"] == (96, 64)
    assert result["processed_size"] == (96, 64)
    assert result["features"]["width_original"] == 96
    assert "glcm_contrast" in result["features"]
    assert "edge_density_canny" in result["features"]
    assert len(result["sha256"]) == 64


def test_transparent_image_is_composited_and_decoded():
    result = analyze_image_bytes(make_png("RGBA"))
    assert result["rgb"].shape == (64, 96, 3)
    assert result["rgb"].dtype == np.float32
    assert np.all((result["rgb"] >= 0) & (result["rgb"] <= 1))


def test_diagnostic_maps_match_image_dimensions():
    result = analyze_image_bytes(make_png())
    maps = diagnostic_maps(result["rgb"])
    assert set(maps) == {"Яркость", "Границы Canny", "Локальный контраст"}
    assert all(v.shape == (64, 96) for v in maps.values())


def test_transform_does_not_mutate_original_and_changes_features():
    result = analyze_image_bytes(make_png())
    original = result["preview"]
    before = analyze_pil_image(original)
    changed = transform_image(original, brightness=1.3, contrast=1.2, saturation=0.7, blur_radius=1.0)
    after = analyze_pil_image(changed)
    assert original.size == (96, 64)
    assert before["v_mean"] != pytest.approx(after["v_mean"])
    assert changed is not original


def test_corrupt_file_returns_clear_error():
    with pytest.raises(ValueError, match="Не удалось безопасно прочитать"):
        analyze_image_bytes(b"not an image")
