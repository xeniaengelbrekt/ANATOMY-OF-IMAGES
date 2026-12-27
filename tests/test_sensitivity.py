import json

import numpy as np
from PIL import Image

from anatomy_images.sensitivity import (
    SENSITIVITY_FEATURES,
    build_sensitivity_reference,
    build_sensitivity_reference_set,
    build_sensitivity_variants,
    run_sensitivity_analysis,
)


def test_sensitivity_analysis_has_expected_reproducible_design():
    result = run_sensitivity_analysis()
    assert result["summary"] == {
        "n_variants": 11,
        "n_features": len(SENSITIVITY_FEATURES),
        "n_measurements": 11 * len(SENSITIVITY_FEATURES),
    }
    assert len(result["variants"]) == 11
    assert len(result["results"]) == 11 * len(SENSITIVITY_FEATURES)
    assert set(result["results"]["feature"]) == set(SENSITIVITY_FEATURES)
    assert result["results"]["observed"].map(np.isfinite).all()


def test_sensitivity_variants_are_deterministic_for_same_reference():
    reference = build_sensitivity_reference()
    first = build_sensitivity_variants(reference)
    second = build_sensitivity_variants(reference)

    assert [item["variant_id"] for item in first] == [item["variant_id"] for item in second]
    for left, right in zip(first, second):
        assert left["image"].size == right["image"].size
        assert np.array_equal(
            np.asarray(left["image"]),
            np.asarray(right["image"]),
        )


def test_noise_levels_use_a_shared_seed_and_increasing_declared_sigma():
    variants = build_sensitivity_variants(build_sensitivity_reference())
    noise = [item for item in variants if item["transformation"] == "Аддитивный гауссов шум"]

    assert [item["parameters"]["sigma_fraction"] for item in noise] == [0.01, 0.03, 0.06]
    assert len({item["parameters"]["seed"] for item in noise}) == 1
    assert len({item["image"].size for item in noise}) == 1


def test_resize_and_crop_variants_expose_geometric_changes():
    source = build_sensitivity_reference()
    variants = build_sensitivity_variants(source)
    resized = [item for item in variants if item["transformation"] == "Уменьшение разрешения"]
    cropped = [item for item in variants if item["transformation"] == "Центральное кадрирование"]

    assert [item["image"].size for item in resized] == [(144, 144), (96, 96), (48, 48)]
    assert all(item["image"].size == source.size for item in cropped)
    assert all(not np.array_equal(np.asarray(item["image"]), np.asarray(source)) for item in cropped)


def test_sensitivity_analysis_reports_pixel_difference_and_interpretation_limit():
    result = run_sensitivity_analysis()
    pixel_mae = result["results"].groupby("variant_id")["pixel_mae_srgb"].first()

    assert len(pixel_mae) == 11
    assert (pixel_mae > 0).all()
    assert "не являются универсальными порогами" in result["method_note"]


def test_sensitivity_analysis_accepts_supplied_source_without_mutating_it():
    source = Image.new("RGB", (96, 96), (110, 125, 140))
    original = np.asarray(source).copy()
    result = run_sensitivity_analysis(source)

    assert result["reference_image"].size == source.size
    assert np.array_equal(np.asarray(source), original)
    assert result["summary"]["n_variants"] == 11


def test_multiple_reference_patterns_are_distinct_and_repeatable():
    first = build_sensitivity_reference_set()
    second = build_sensitivity_reference_set()

    expected_ids = {
        "mixed_geometry",
        "smooth_gradient",
        "high_frequency_texture",
        "step_edges",
    }
    assert set(first) == expected_ids
    assert set(second) == expected_ids

    fingerprints = set()
    for reference_id in sorted(expected_ids):
        image_a = first[reference_id]["image"]
        image_b = second[reference_id]["image"]
        assert image_a.size == (192, 192)
        assert np.array_equal(np.asarray(image_a), np.asarray(image_b))
        fingerprints.add(np.asarray(image_a).tobytes())

    assert len(fingerprints) == len(expected_ids)


def test_each_sensitivity_reference_has_the_expected_structure_metadata():
    references = build_sensitivity_reference_set()
    for reference_id, reference in references.items():
        assert reference["title"]
        assert reference["description"]
        assert reference["image"].mode == "RGB"
        assert reference["image"].width >= 64
        assert reference["image"].height >= 64


def test_sensitivity_rows_retain_machine_readable_transformation_parameters():
    result = run_sensitivity_analysis()
    data = result["results"]

    assert data["parameters_json"].notna().all()
    parameters = {
        row["variant_id"]: json.loads(row["parameters_json"])
        for _, row in data.drop_duplicates("variant_id").iterrows()
    }
    assert parameters["resize_0.75"]["scale_fraction"] == 0.75
    assert parameters["jpeg_q40"]["quality"] == 40
    assert parameters["noise_0.03"]["sigma_fraction"] == 0.03
    assert parameters["noise_0.03"]["seed"] == 20261227
    assert parameters["crop_0.90"]["retained_width_fraction"] == 0.9


def test_all_reference_patterns_support_the_complete_sensitivity_profile():
    references = build_sensitivity_reference_set()
    for reference_id, reference in references.items():
        result = run_sensitivity_analysis(reference["image"])
        assert result["summary"]["n_variants"] == 11, reference_id
        assert result["summary"]["n_measurements"] == 121, reference_id
        assert result["results"]["observed"].map(np.isfinite).all(), reference_id
