"""Technical corpus screening helpers for ANATOMY OF IMAGES.

The checks in this module are review prompts, not exclusion rules or validity
judgements. Thresholds are user-configurable and must be justified per corpus.
"""
from __future__ import annotations

from itertools import combinations
from typing import Any


def hamming_distance_hex(left: str, right: str) -> int | None:
    """Return bitwise Hamming distance between equal-length hexadecimal hashes."""
    try:
        if not left or not right or len(left) != len(right):
            return None
        return (int(left, 16) ^ int(right, 16)).bit_count()
    except (TypeError, ValueError):
        return None


def audit_corpus(
    records: list[dict[str, Any]],
    *,
    min_short_side: int = 256,
    aspect_ratio_min: float = 0.5,
    aspect_ratio_max: float = 2.0,
    dhash_max_distance: int = 4,
    max_pairwise_images: int = 500,
) -> dict[str, Any]:
    """Screen a corpus for technical properties that may merit manual review.

    No records are modified or removed. Difference-hash matches are reported
    only as candidate pairs, never as confirmed duplicates.
    """
    if min_short_side < 1:
        raise ValueError("min_short_side должен быть положительным.")
    if aspect_ratio_min <= 0 or aspect_ratio_max < aspect_ratio_min:
        raise ValueError("Проверьте границы соотношения сторон.")
    if not 0 <= dhash_max_distance <= 64:
        raise ValueError("Порог dHash должен находиться в диапазоне 0–64.")
    if max_pairwise_images < 2:
        raise ValueError("max_pairwise_images должен быть не меньше 2.")

    items: list[dict[str, Any]] = []
    hashes: list[tuple[int, str, str, str]] = []
    exact_duplicate_count = 0
    low_resolution_count = 0
    aspect_ratio_count = 0
    resized_count = 0
    resize_settings: set[int] = set()

    for record in records:
        features = record.get("features") or {}
        size = record.get("original_size") or (
            features.get("width_original", 0),
            features.get("height_original", 0),
        )
        width, height = int(size[0]), int(size[1])
        short_side = min(width, height) if width and height else 0
        ratio = float(width / height) if width and height else float("nan")
        duplicate_of = str(record.get("duplicate_of") or "")
        max_side = record.get("max_side")
        if max_side is not None:
            resize_settings.add(int(max_side))
        processed_size = record.get("processed_size")
        if processed_size and (width, height) != tuple(processed_size):
            resized_count += 1

        flags: list[str] = []
        if duplicate_of:
            exact_duplicate_count += 1
            flags.append(f"Точный дубликат изображения {duplicate_of}")
        if short_side and short_side < min_short_side:
            low_resolution_count += 1
            flags.append(f"Короткая сторона меньше {min_short_side} px")
        if ratio == ratio and not (aspect_ratio_min <= ratio <= aspect_ratio_max):
            aspect_ratio_count += 1
            flags.append(
                f"Соотношение сторон вне диапазона {aspect_ratio_min:g}–{aspect_ratio_max:g}"
            )

        items.append(
            {
                "image_id": record.get("image_id", ""),
                "filename": record.get("filename", ""),
                "group": record.get("group", ""),
                "width_original": width,
                "height_original": height,
                "short_side_px": short_side,
                "aspect_ratio": ratio,
                "max_side_setting": max_side,
                "duplicate_of": duplicate_of,
                "review_notes": "; ".join(flags),
            }
        )

        dhash = str(features.get("difference_hash") or "")
        sha = str(record.get("sha256") or "")
        if dhash and not duplicate_of:
            hashes.append((len(items) - 1, dhash, sha, str(record.get("image_id", ""))))

    near_pairs: list[dict[str, Any]] = []
    scan_skipped = len(hashes) > max_pairwise_images
    if not scan_skipped:
        for (left_idx, left_hash, left_sha, left_id), (right_idx, right_hash, right_sha, right_id) in combinations(hashes, 2):
            if left_sha and right_sha and left_sha == right_sha:
                continue
            distance = hamming_distance_hex(left_hash, right_hash)
            if distance is not None and distance <= dhash_max_distance:
                near_pairs.append(
                    {
                        "image_id_1": left_id,
                        "image_id_2": right_id,
                        "different_bits_out_of_64": distance,
                    }
                )

    return {
        "items": items,
        "near_duplicate_candidates": near_pairs,
        "summary": {
            "n_images": len(records),
            "exact_duplicate_images": exact_duplicate_count,
            "low_resolution_candidates": low_resolution_count,
            "aspect_ratio_candidates": aspect_ratio_count,
            "near_duplicate_candidates": len(near_pairs),
            "resized_images": resized_count,
            "max_side_settings": sorted(resize_settings),
            "near_duplicate_scan_skipped": scan_skipped,
        },
    }
