from io import BytesIO

import numpy as np
from PIL import Image

from anatomy_images.engine import analyze_image_bytes, resize_preserving_aspect
from anatomy_images.metric_passports import (
    FEATURE_PIPELINE_VERSION,
    PASSPORT_VERSION,
    METRIC_PASSPORTS,
    PASSPORT_BY_FEATURE,
)


def make_png(size=(128, 80)):
    width, height = size
    image = Image.new("RGB", size)
    image.putdata([
        ((x * 3) % 256, (y * 5) % 256, ((x + y) * 2) % 256)
        for y in range(height)
        for x in range(width)
    ])
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def test_metric_passport_registry_has_unique_feature_mappings():
    keys = [key for passport in METRIC_PASSPORTS for key in passport["feature_keys"]]
    assert len(keys) == len(set(keys))
    assert set(keys) == set(PASSPORT_BY_FEATURE)
    assert PASSPORT_VERSION == "1.0.0"
    assert FEATURE_PIPELINE_VERSION == "0.2.0"


def test_every_engine_output_has_a_metric_or_technical_passport():
    features = analyze_image_bytes(make_png())["features"]
    missing = sorted(set(features) - set(PASSPORT_BY_FEATURE))
    assert not missing, f"Feature outputs without passports: {missing}"


def test_each_passport_has_operational_definition_and_caveats():
    required = {
        "passport_id", "passport_version", "title", "family", "feature_keys",
        "property", "definition", "formula", "parameters", "preprocessing",
        "units", "expected_range", "sensitivities", "interpretation_limits",
        "references", "validation_status",
    }
    for passport in METRIC_PASSPORTS:
        assert required.issubset(passport)
        assert passport["definition"]
        assert passport["formula"]
        assert passport["sensitivities"]
        assert passport["interpretation_limits"]
        assert passport["validation_status"]


def test_aspect_preserving_resize_for_landscape_portrait_and_square():
    landscape = resize_preserving_aspect(np.zeros((80, 160), dtype=np.float32), 64)
    portrait = resize_preserving_aspect(np.zeros((160, 80), dtype=np.float32), 64)
    square = resize_preserving_aspect(np.zeros((80, 80), dtype=np.float32), 64)

    assert landscape.shape == (32, 64)
    assert portrait.shape == (64, 32)
    assert square.shape == (64, 64)
