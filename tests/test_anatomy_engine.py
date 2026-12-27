from io import BytesIO

import numpy as np
import pytest
from PIL import Image, ImageCms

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


def make_profiled_png(profile_bytes=None):
    image = Image.new("RGB", (96, 64), (30, 100, 200))
    buffer = BytesIO()
    image.save(buffer, format="PNG", icc_profile=profile_bytes)
    return buffer.getvalue()


def test_untagged_rgb_image_records_explicit_srgb_assumption():
    result = analyze_image_bytes(make_png())
    assert result["color_profile"]["status"] == "assumed_srgb_no_embedded_profile"
    assert result["color_profile"]["source_profile_name"] == ""
    assert result["color_profile"]["rendering_intent"] == "assumed_srgb"


def test_embedded_srgb_profile_is_converted_and_fingerprinted():
    profile_bytes = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
    result = analyze_image_bytes(make_profiled_png(profile_bytes))

    assert result["color_profile"]["status"] == "converted_embedded_icc_to_srgb"
    assert result["color_profile"]["source_color_space"] == "RGB"
    assert "sRGB" in result["color_profile"]["source_profile_name"]
    assert result["color_profile"]["profile_sha256"]
    assert len(result["color_profile"]["profile_sha256"]) == 64
    expected = np.array([30, 100, 200], dtype=np.float32) / 255.0
    assert np.allclose(result["rgb"][0, 0], expected, atol=1 / 255)


def test_invalid_embedded_icc_profile_returns_clear_error():
    with pytest.raises(ValueError, match="встроенный ICC-профиль"):
        analyze_image_bytes(make_profiled_png(b"not-a-valid-icc-profile"))


def test_unprofiled_cmyk_is_rejected_instead_of_guessing_conversion():
    image = Image.new("CMYK", (96, 64), (0, 100, 150, 20))
    buffer = BytesIO()
    image.save(buffer, format="TIFF")
    with pytest.raises(ValueError, match="CMYK"):
        analyze_image_bytes(buffer.getvalue())


def test_alpha_is_composited_on_white_in_linear_light_srgb():
    image = Image.new("RGBA", (32, 32), (255, 0, 0, 128))
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    result = analyze_image_bytes(buffer.getvalue())

    pixel = np.rint(result["rgb"][0, 0] * 255).astype(int)
    assert pixel[0] == 255
    assert 180 <= pixel[1] <= 195
    assert pixel[1] == pixel[2]


def test_profiled_transparent_png_keeps_alpha_through_srgb_conversion():
    profile_bytes = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
    image = Image.new("RGBA", (32, 32), (255, 0, 0, 128))
    buffer = BytesIO()
    image.save(buffer, format="PNG", icc_profile=profile_bytes)

    result = analyze_image_bytes(buffer.getvalue())
    pixel = np.rint(result["rgb"][0, 0] * 255).astype(int)

    assert result["color_profile"]["status"] == "converted_embedded_icc_to_srgb"
    assert pixel[0] == 255
    assert 180 <= pixel[1] <= 195
    assert pixel[1] == pixel[2]


def test_rgb_icc_profile_rejects_cmyk_image_mode_mismatch():
    profile_bytes = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
    image = Image.new("CMYK", (96, 64), (0, 100, 150, 20))
    buffer = BytesIO()
    image.save(buffer, format="TIFF", icc_profile=profile_bytes)

    with pytest.raises(ValueError, match="CMYK"):
        analyze_image_bytes(buffer.getvalue())


def test_rgb_icc_profile_rejects_grayscale_image_mode_mismatch():
    profile_bytes = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
    image = Image.new("L", (96, 64), 128)
    buffer = BytesIO()
    image.save(buffer, format="TIFF", icc_profile=profile_bytes)

    with pytest.raises(ValueError, match="Режим L несовместим"):
        analyze_image_bytes(buffer.getvalue())
