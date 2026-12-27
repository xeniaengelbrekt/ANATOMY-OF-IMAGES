"""Synthetic reference images for transparent, repeatable engine smoke checks.

These checks validate selected numeric invariants and expected responses on
artificial patterns. They are not empirical validation on natural-image data.
"""
from __future__ import annotations

from typing import Any

import numpy as np
from PIL import Image

from .engine import analyze_pil_image


def build_synthetic_examples() -> list[dict[str, Any]]:
    """Create deterministic images with simple, documented pixel structure."""
    examples: list[dict[str, Any]] = []

    examples.append(
        {
            "id": "uniform_gray",
            "title": "Равномерное серое поле",
            "description": "Все пиксели имеют одно и то же значение. Гистограммная энтропия, границы и локальные различия должны быть близки к нулю.",
            "image": Image.new("RGB", (128, 128), (127, 127, 127)),
        }
    )

    gradient = np.tile(np.arange(256, dtype=np.uint8), (128, 1))
    gradient_rgb = np.repeat(gradient[:, :, None], 3, axis=2)
    examples.append(
        {
            "id": "horizontal_gradient",
            "title": "Горизонтальный градиент",
            "description": "Каждый уровень серого от 0 до 255 встречается одинаковое число раз. Энтропия гистограммы должна быть близка к 8 битам.",
            "image": Image.fromarray(gradient_rgb),
        }
    )

    step = np.zeros((128, 128), dtype=np.uint8)
    step[:, 64:] = 255
    step_rgb = np.repeat(step[:, :, None], 3, axis=2)
    examples.append(
        {
            "id": "vertical_step",
            "title": "Вертикальная ступень яркости",
            "description": "Левая половина чёрная, правая белая. Отражение по горизонтали максимально различается, по вертикали — совпадает.",
            "image": Image.fromarray(step_rgb),
        }
    )

    checker = np.indices((64, 64)).sum(axis=0) % 2
    checker_u8 = (checker * 255).astype(np.uint8)
    checker_rgb = np.repeat(checker_u8[:, :, None], 3, axis=2)
    examples.append(
        {
            "id": "checkerboard",
            "title": "Шахматная текстура",
            "description": "Два уровня серого встречаются с одинаковой частотой. GLCM показывает сильный контраст соседних пикселей при заданных смещениях.",
            "image": Image.fromarray(checker_rgb),
        }
    )

    examples.append(
        {
            "id": "pure_red",
            "title": "Однородный насыщенный красный",
            "description": "Цветовое поле с максимальной насыщенностью и Value в HSV; круговое среднее оттенка должно быть около нулевого направления.",
            "image": Image.new("RGB", (128, 128), (255, 0, 0)),
        }
    )
    return examples


def run_synthetic_reference_checks() -> dict[str, Any]:
    """Run a small set of deterministic numeric checks on generated images."""
    examples = build_synthetic_examples()
    features_by_id = {
        example["id"]: analyze_pil_image(example["image"])
        for example in examples
    }

    checks = [
        {
            "case_id": "uniform_gray",
            "case": "Равномерное серое поле",
            "feature": "gray_entropy",
            "expected": "0 bit",
            "observed": features_by_id["uniform_gray"]["gray_entropy"],
            "passed": abs(features_by_id["uniform_gray"]["gray_entropy"]) <= 1e-12,
        },
        {
            "case_id": "uniform_gray",
            "case": "Равномерное серое поле",
            "feature": "edge_density_canny",
            "expected": "0",
            "observed": features_by_id["uniform_gray"]["edge_density_canny"],
            "passed": abs(features_by_id["uniform_gray"]["edge_density_canny"]) <= 1e-12,
        },
        {
            "case_id": "uniform_gray",
            "case": "Равномерное серое поле",
            "feature": "glcm_contrast",
            "expected": "0",
            "observed": features_by_id["uniform_gray"]["glcm_contrast"],
            "passed": abs(features_by_id["uniform_gray"]["glcm_contrast"]) <= 1e-12,
        },
        {
            "case_id": "horizontal_gradient",
            "case": "Горизонтальный градиент",
            "feature": "gray_entropy",
            "expected": "не менее 7.9 bit",
            "observed": features_by_id["horizontal_gradient"]["gray_entropy"],
            "passed": features_by_id["horizontal_gradient"]["gray_entropy"] >= 7.9,
        },
        {
            "case_id": "vertical_step",
            "case": "Вертикальная ступень яркости",
            "feature": "horizontal_mirror_difference",
            "expected": "не менее 0.99",
            "observed": features_by_id["vertical_step"]["horizontal_mirror_difference"],
            "passed": features_by_id["vertical_step"]["horizontal_mirror_difference"] >= 0.99,
        },
        {
            "case_id": "vertical_step",
            "case": "Вертикальная ступень яркости",
            "feature": "vertical_mirror_difference",
            "expected": "0",
            "observed": features_by_id["vertical_step"]["vertical_mirror_difference"],
            "passed": abs(features_by_id["vertical_step"]["vertical_mirror_difference"]) <= 1e-8,
        },
        {
            "case_id": "checkerboard",
            "case": "Шахматная текстура",
            "feature": "gray_entropy",
            "expected": "1 bit",
            "observed": features_by_id["checkerboard"]["gray_entropy"],
            "passed": abs(features_by_id["checkerboard"]["gray_entropy"] - 1.0) <= 1e-8,
        },
        {
            "case_id": "checkerboard",
            "case": "Шахматная текстура",
            "feature": "glcm_contrast",
            "expected": "1984.5",
            "observed": features_by_id["checkerboard"]["glcm_contrast"],
            "passed": abs(features_by_id["checkerboard"]["glcm_contrast"] - 1984.5) <= 1e-6,
        },
        {
            "case_id": "pure_red",
            "case": "Однородный насыщенный красный",
            "feature": "s_mean",
            "expected": "1",
            "observed": features_by_id["pure_red"]["s_mean"],
            "passed": abs(features_by_id["pure_red"]["s_mean"] - 1.0) <= 1e-8,
        },
        {
            "case_id": "pure_red",
            "case": "Однородный насыщенный красный",
            "feature": "hue_circular_concentration",
            "expected": "1",
            "observed": features_by_id["pure_red"]["hue_circular_concentration"],
            "passed": abs(features_by_id["pure_red"]["hue_circular_concentration"] - 1.0) <= 1e-8,
        },
    ]

    return {
        "examples": examples,
        "features_by_id": features_by_id,
        "checks": checks,
        "summary": {
            "total": len(checks),
            "passed": sum(bool(item["passed"]) for item in checks),
            "failed": sum(not bool(item["passed"]) for item in checks),
        },
        "scope_note": (
            "Проверки покрывают только выбранные математические свойства "
            "синтетических изображений. Они не подтверждают валидность метрик "
            "на естественных изображениях и не заменяют внешнюю валидацию."
        ),
    }
