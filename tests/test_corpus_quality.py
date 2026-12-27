import pytest

from anatomy_images.quality import audit_corpus, hamming_distance_hex


def make_record(image_id, *, size=(800, 600), dhash="0000000000000000", sha=None,
                duplicate_of="", max_side=1200, processed_size=None):
    return {
        "image_id": image_id,
        "filename": f"{image_id}.png",
        "group": "test",
        "sha256": sha or image_id,
        "duplicate_of": duplicate_of,
        "original_size": size,
        "processed_size": processed_size or size,
        "max_side": max_side,
        "features": {
            "difference_hash": dhash,
            "width_original": size[0],
            "height_original": size[1],
        },
    }


def test_hamming_distance_for_hex_hashes():
    assert hamming_distance_hex("0000", "0001") == 1
    assert hamming_distance_hex("0000", "000f") == 4
    assert hamming_distance_hex("00", "0000") is None
    assert hamming_distance_hex("invalid", "0000") is None


def test_audit_marks_low_resolution_and_unusual_aspect_ratio():
    records = [
        make_record("small", size=(160, 90)),
        make_record("wide", size=(1600, 400)),
    ]
    result = audit_corpus(records)
    assert result["summary"]["low_resolution_candidates"] == 1
    assert result["summary"]["aspect_ratio_candidates"] == 1
    assert "Короткая сторона" in result["items"][0]["review_notes"]
    assert "Соотношение сторон" in result["items"][1]["review_notes"]


def test_audit_reports_exact_and_near_duplicate_candidates_separately():
    records = [
        make_record("one", dhash="0000000000000000", sha="same"),
        make_record("exact", dhash="0000000000000000", sha="same", duplicate_of="one"),
        make_record("similar", dhash="0000000000000001", sha="other"),
    ]
    result = audit_corpus(records, dhash_max_distance=1)
    assert result["summary"]["exact_duplicate_images"] == 1
    assert result["summary"]["near_duplicate_candidates"] == 1
    assert result["near_duplicate_candidates"][0]["image_id_1"] == "one"
    assert result["near_duplicate_candidates"][0]["image_id_2"] == "similar"


def test_audit_reports_mixed_resize_settings_and_resized_images():
    records = [
        make_record("one", max_side=800, size=(1600, 1200), processed_size=(800, 600)),
        make_record("two", max_side=1200, size=(600, 400), processed_size=(600, 400)),
    ]
    summary = audit_corpus(records)["summary"]
    assert summary["max_side_settings"] == [800, 1200]
    assert summary["resized_images"] == 1


def test_audit_does_not_modify_records_and_validates_thresholds():
    records = [make_record("one")]
    before = records[0].copy()
    audit_corpus(records)
    assert records[0] == before
    with pytest.raises(ValueError):
        audit_corpus(records, aspect_ratio_min=2.0, aspect_ratio_max=1.0)
