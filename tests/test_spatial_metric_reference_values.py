from PIL import Image
import numpy as np
import pytest

from anatomy_images.engine import analyze_pil_image


def test_center_periphery_difference_matches_constructed_elliptical_mask():
    height = width = 128
    yy, xx = np.ogrid[:height, :width]
    center_mask = (
        ((xx - (width - 1) / 2) / max(width * 0.25, 1)) ** 2
        + ((yy - (height - 1) / 2) / max(height * 0.25, 1)) ** 2
    ) <= 1
    gray = np.where(center_mask, 255, 0).astype(np.uint8)
    rgb = np.repeat(gray[:, :, None], 3, axis=2)

    features = analyze_pil_image(Image.fromarray(rgb))

    assert features["center_luminance_mean"] == pytest.approx(1.0)
    assert features["periphery_luminance_mean"] == pytest.approx(0.0)
    assert features["center_periphery_luminance_difference"] == pytest.approx(1.0)


def test_two_by_two_spatial_luminance_summary_matches_independent_quadrant_values():
    image = Image.new("RGB", (64, 64))
    quadrant_levels = np.array([0.0, 1 / 3, 2 / 3, 1.0])
    pixels = []
    for y in range(64):
        for x in range(64):
            quadrant = (y // 32) * 2 + (x // 32)
            level = int(round(quadrant_levels[quadrant] * 255))
            pixels.append((level, level, level))
    image.putdata(pixels)

    features = analyze_pil_image(image)
    expected_values = np.array([0.0, 1 / 3, 2 / 3, 1.0])
    expected_mean = float(expected_values.mean())
    expected_std = float(expected_values.std())
    expected_cv = expected_std / (expected_mean + 1e-8)

    assert features["spatial_mean_luminance_mean_2x2"] == pytest.approx(expected_mean, abs=1 / 255)
    assert features["spatial_mean_luminance_std_2x2"] == pytest.approx(expected_std, abs=1 / 255)
    assert features["spatial_mean_luminance_cv_2x2"] == pytest.approx(expected_cv, abs=1 / 255)


def test_spatial_luminance_grid_has_zero_between_cell_variation_for_uniform_image():
    image = Image.new("RGB", (64, 64), (128, 128, 128))
    features = analyze_pil_image(image)

    for grid in ("2x2", "4x4"):
        assert features[f"spatial_mean_luminance_std_{grid}"] == pytest.approx(0.0, abs=1e-8)
        assert features[f"spatial_mean_luminance_cv_{grid}"] == pytest.approx(0.0, abs=1e-8)
