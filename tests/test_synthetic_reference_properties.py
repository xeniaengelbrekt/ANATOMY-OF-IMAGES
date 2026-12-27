from PIL import Image
import numpy as np
import pytest

from anatomy_images.engine import analyze_pil_image


def test_constant_gray_field_has_expected_zero_variability_and_entropy():
    value = 127
    features = analyze_pil_image(Image.new("RGB", (64, 64), (value, value, value)))

    expected = value / 255.0
    assert features["r_mean"] == pytest.approx(expected)
    assert features["g_mean"] == pytest.approx(expected)
    assert features["b_mean"] == pytest.approx(expected)
    assert features["r_std"] == pytest.approx(0.0)
    assert features["g_std"] == pytest.approx(0.0)
    assert features["b_std"] == pytest.approx(0.0)
    assert features["r_entropy"] == pytest.approx(0.0)
    assert features["gray_entropy"] == pytest.approx(0.0)
    assert features["glcm_contrast"] == pytest.approx(0.0)
    assert features["glcm_dissimilarity"] == pytest.approx(0.0)
    assert features["glcm_homogeneity"] == pytest.approx(1.0)
    assert features["glcm_energy"] == pytest.approx(1.0)
    assert features["edge_density_canny"] == pytest.approx(0.0)
    assert features["laplacian_variance"] == pytest.approx(0.0)
    assert features["grid_luminance_entropy_4x4"] == pytest.approx(0.0)
    assert features["horizontal_mirror_difference"] == pytest.approx(0.0)
    assert features["vertical_mirror_difference"] == pytest.approx(0.0)
    assert features["center_periphery_luminance_difference"] == pytest.approx(0.0)


def test_pure_red_field_has_defined_hue_and_zero_hue_dispersion():
    features = analyze_pil_image(Image.new("RGB", (64, 64), (255, 0, 0)))
    assert features["hue_circular_mean"] == pytest.approx(0.0, abs=1 / 255)
    assert features["hue_circular_concentration"] == pytest.approx(1.0)
    assert features["s_mean"] == pytest.approx(1.0)
    assert features["v_mean"] == pytest.approx(1.0)


def test_spatial_grid_summaries_are_zero_for_constant_field():
    features = analyze_pil_image(Image.new("RGB", (64, 64), (100, 100, 100)))
    for key in features:
        if key.startswith(("spatial_edge_density_", "spatial_local_contrast_")) and key.endswith(("_std_2x2", "_std_4x4", "_cv_2x2", "_cv_4x4")):
            assert features[key] == pytest.approx(0.0)
