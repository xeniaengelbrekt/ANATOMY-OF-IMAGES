"""Independent reference checks for edge and spatial feature families."""

import numpy as np
import pytest
from PIL import Image
from skimage.color import rgb2gray
from skimage.feature import canny
from skimage.filters import laplace

from anatomy_images.engine import analyze_pil_image


def _rgb_image(gray: np.ndarray) -> Image.Image:
    gray_u8 = np.uint8(np.rint(np.clip(gray, 0, 1) * 255))
    return Image.fromarray(np.repeat(gray_u8[:, :, None], 3, axis=2))


def test_canny_edge_density_matches_direct_reference_on_vertical_step():
    gray = np.zeros((96, 128), dtype=np.float32)
    gray[:, 64:] = 1.0
    image = _rgb_image(gray)

    features = analyze_pil_image(image)
    processed_gray = rgb2gray(np.asarray(image, dtype=np.float32) / 255.0)
    expected_edges = canny(processed_gray, sigma=1.0)

    assert features["edge_density_canny"] == pytest.approx(
        float(expected_edges.mean()), abs=1e-12
    )
    assert features["edge_density_canny"] > 0


def test_laplacian_variance_matches_direct_reference_for_step_image():
    gray = np.zeros((80, 120), dtype=np.float32)
    gray[:, 60:] = 1.0
    image = _rgb_image(gray)

    features = analyze_pil_image(image)
    processed_gray = rgb2gray(np.asarray(image, dtype=np.float32) / 255.0)
    expected = float(laplace(processed_gray).var())

    assert features["laplacian_variance"] == pytest.approx(expected, abs=1e-12)


def test_constant_field_has_zero_canny_density_and_laplacian_variance():
    image = Image.new("RGB", (96, 96), (127, 127, 127))
    features = analyze_pil_image(image)

    assert features["edge_density_canny"] == pytest.approx(0.0, abs=1e-12)
    assert features["laplacian_variance"] == pytest.approx(0.0, abs=1e-12)


def test_spatial_edge_grid_summary_matches_direct_cell_means():
    height, width = 96, 128
    gray = np.zeros((height, width), dtype=np.float32)
    gray[:, 32:64] = 1.0
    gray[:, 96:] = 0.5
    image = _rgb_image(gray)

    features = analyze_pil_image(image)
    processed_gray = rgb2gray(np.asarray(image, dtype=np.float32) / 255.0)
    edge_map = canny(processed_gray, sigma=1.0)
    expected_cells = []
    for gy in range(2):
        for gx in range(2):
            ys = slice(gy * height // 2, (gy + 1) * height // 2)
            xs = slice(gx * width // 2, (gx + 1) * width // 2)
            expected_cells.append(float(edge_map[ys, xs].mean()))

    expected = np.asarray(expected_cells, dtype=float)
    assert features["spatial_edge_density_mean_2x2"] == pytest.approx(
        float(expected.mean()), abs=1e-12
    )
    assert features["spatial_edge_density_std_2x2"] == pytest.approx(
        float(expected.std()), abs=1e-12
    )


def test_uniform_image_has_zero_spatial_local_contrast_summary():
    image = Image.new("RGB", (96, 96), (180, 180, 180))
    features = analyze_pil_image(image)

    for grid in ("2x2", "4x4"):
        assert features[f"spatial_local_contrast_mean_{grid}"] == pytest.approx(
            0.0, abs=1e-7
        )
        assert features[f"spatial_local_contrast_std_{grid}"] == pytest.approx(
            0.0, abs=1e-7
        )
