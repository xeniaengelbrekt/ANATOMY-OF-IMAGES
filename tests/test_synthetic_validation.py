from anatomy_images.validation import build_synthetic_examples, run_synthetic_reference_checks


def test_synthetic_reference_checks_pass_for_all_documented_invariants():
    result = run_synthetic_reference_checks()
    assert result["summary"] == {"total": 10, "passed": 10, "failed": 0}
    assert all(item["passed"] for item in result["checks"])


def test_synthetic_examples_are_deterministic_and_do_not_mutate_shared_sources():
    first = build_synthetic_examples()
    second = build_synthetic_examples()
    assert [item["id"] for item in first] == [item["id"] for item in second]
    assert [item["image"].size for item in first] == [item["image"].size for item in second]
    assert [item["id"] for item in first] == [
        "uniform_gray",
        "horizontal_gradient",
        "vertical_step",
        "checkerboard",
        "pure_red",
    ]


def test_synthetic_validation_is_explicitly_limited_to_selected_artificial_properties():
    result = run_synthetic_reference_checks()
    assert "не заменяют внешнюю валидацию" in result["scope_note"]
