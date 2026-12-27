from PIL import Image
import numpy as np
import pytest

from anatomy_images.engine import analyze_pil_image


def test_equal_four_level_histogram_has_two_bit_entropy():
    values = [0, 85, 170, 255]
    pixels = [(value, value, value) for value in values for _ in range(16 * 16)]
    image = Image.new("RGB", (32, 32))
    image.putdata(pixels)

    features = analyze_pil_image(image)
    assert features["r_entropy"] == pytest.approx(2.0)
    assert features["g_entropy"] == pytest.approx(2.0)
    assert features["b_entropy"] == pytest.approx(2.0)
    assert features["gray_entropy"] == pytest.approx(2.0)


def test_hasler_colorfulness_matches_direct_opponent_channel_calculation():
    image = Image.new("RGB", (32, 32))
    pixels = (
        [(255, 0, 0)] * (32 * 16)
        + [(0, 255, 0)] * (32 * 16)
    )
    image.putdata(pixels)

    red = np.array([255.0] * (32 * 16) + [0.0] * (32 * 16))
    green = np.array([0.0] * (32 * 16) + [255.0] * (32 * 16))
    blue = np.zeros(32 * 32)
    rg = red - green
    yb = 0.5 * (red + green) - blue
    expected = np.sqrt(rg.std() ** 2 + yb.std() ** 2) + 0.3 * np.sqrt(rg.mean() ** 2 + yb.mean() ** 2)

    features = analyze_pil_image(image)
    assert expected == pytest.approx(293.25)
    assert features["colorfulness_hasler"] == pytest.approx(expected)


def test_glcm_checkerboard_matches_known_average_over_two_distances_and_four_angles():
    image = Image.new("RGB", (64, 64))
    pixels = [
        ((255, 255, 255) if (x + y) % 2 else (0, 0, 0))
        for y in range(64)
        for x in range(64)
    ]
    image.putdata(pixels)

    features = analyze_pil_image(image)
    expected_contrast = (63 ** 2) / 2
    expected_dissimilarity = 63 / 2
    expected_homogeneity = (1.0 + 1.0 / (1.0 + 63 ** 2)) / 2

    assert features["glcm_contrast"] == pytest.approx(expected_contrast)
    assert features["glcm_dissimilarity"] == pytest.approx(expected_dissimilarity)
    assert features["glcm_homogeneity"] == pytest.approx(expected_homogeneity)
    assert features["glcm_energy"] == pytest.approx(np.sqrt(0.5))
    assert features["glcm_correlation"] == pytest.approx(0.0, abs=1e-12)


def test_horizontal_step_pattern_has_expected_mirror_differences():
    image = Image.new("RGB", (64, 64))
    pixels = [
        ((0, 0, 0) if x < 32 else (255, 255, 255))
        for y in range(64)
        for x in range(64)
    ]
    image.putdata(pixels)

    features = analyze_pil_image(image)
    assert features["horizontal_mirror_difference"] == pytest.approx(1.0)
    assert features["vertical_mirror_difference"] == pytest.approx(0.0)
