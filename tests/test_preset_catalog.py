import numpy as np

from anatomy_images.engine import extract_features
from anatomy_images.presets import CORPUS_AUDIT, PRESETS


def test_catalog_contains_four_distinct_research_question_presets():
    assert len(PRESETS) == 4
    assert list(PRESETS) == [
        "Общий профиль",
        "Цвет и тон",
        "Текстура и детализация",
        "Пространственная организация",
    ]
    assert len({preset["id"] for preset in PRESETS.values()}) == 4
    assert all(preset["purpose"] and preset["tasks"] for preset in PRESETS.values())


def test_all_preset_metric_keys_exist_in_feature_pipeline():
    y, x = np.mgrid[0:64, 0:64]
    rgb = np.stack(
        [x / 63.0, y / 63.0, ((x + y) % 64) / 63.0],
        axis=-1,
    ).astype(np.float32)
    features = extract_features(rgb, (64, 64))

    for preset in PRESETS.values():
        assert preset["metric_keys"]
        assert set(preset["metric_keys"]).issubset(features.keys())


def test_corpus_audit_is_a_separate_workflow_not_a_fifth_preset():
    assert len(PRESETS) == 4
    assert CORPUS_AUDIT["id"] == "corpus_audit"
    assert CORPUS_AUDIT["checks"]
    assert "не подтверждает" in CORPUS_AUDIT["note"]
