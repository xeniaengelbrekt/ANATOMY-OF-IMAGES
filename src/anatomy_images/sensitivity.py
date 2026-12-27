"""Controlled sensitivity analysis on a deterministic synthetic reference image.

The module measures how selected descriptors change under explicit file/image
transformations. It does not estimate measurement error on natural-image data
and does not prescribe universal acceptable-change thresholds.
"""
from __future__ import annotations

from io import BytesIO
import json
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFilter

from .engine import analyze_pil_image


SENSITIVITY_FEATURES = [
    "r_mean",
    "g_mean",
    "b_mean",
    "gray_entropy",
    "colorfulness_hasler",
    "glcm_contrast",
    "glcm_homogeneity",
    "edge_density_canny",
    "laplacian_variance",
    "horizontal_mirror_difference",
    "vertical_mirror_difference",
]


def build_sensitivity_reference(size: int = 192) -> Image.Image:
    """Create a deterministic, non-semantic image with gradients and patterns."""
    if size < 64:
        raise ValueError("Размер контрольного изображения должен быть не меньше 64 px.")
    yy, xx = np.mgrid[0:size, 0:size]
    x = xx / max(size - 1, 1)
    y = yy / max(size - 1, 1)

    base = np.empty((size, size, 3), dtype=np.float32)
    base[:, :, 0] = 82 + 72 * x + 12 * np.sin(2 * np.pi * 4 * y)
    base[:, :, 1] = 88 + 65 * y + 10 * np.cos(2 * np.pi * 3 * x)
    base[:, :, 2] = 92 + 52 * (1 - x) + 14 * np.sin(2 * np.pi * 3 * (x + y))

    checker = ((xx // max(size // 24, 1) + yy // max(size // 24, 1)) % 2).astype(bool)
    base[checker, 2] += 13
    base[~checker, 0] += 8

    image = Image.fromarray(np.uint8(np.rint(np.clip(base, 0, 255))), mode="RGB")
    draw = ImageDraw.Draw(image)
    draw.rectangle(
        (size // 8, size // 5, size // 3, size // 2),
        outline=(170, 170, 170),
        width=max(1, size // 96),
    )
    draw.ellipse(
        (size // 2, size // 3, size * 7 // 8, size * 5 // 6),
        outline=(65, 110, 150),
        width=max(1, size // 64),
    )
    return image



def build_sensitivity_reference_set(size: int = 192) -> dict[str, dict[str, Any]]:
    """Return several deterministic patterns spanning distinct spatial structures."""
    if size < 64:
        raise ValueError("Размер контрольного изображения должен быть не меньше 64 px.")
    yy, xx = np.mgrid[0:size, 0:size]
    x = xx / max(size - 1, 1)
    y = yy / max(size - 1, 1)

    gradient = np.empty((size, size, 3), dtype=np.float32)
    gradient[:, :, 0] = 62 + 118 * x
    gradient[:, :, 1] = 66 + 112 * y
    gradient[:, :, 2] = 70 + 102 * (1 - 0.65 * x - 0.35 * y)
    gradient_image = Image.fromarray(
        np.uint8(np.rint(np.clip(gradient, 0, 255))), mode="RGB"
    )

    block = max(2, size // 32)
    checker = ((xx // block + yy // block) % 2).astype(bool)
    texture = np.empty((size, size, 3), dtype=np.uint8)
    texture[checker] = (148, 112, 82)
    texture[~checker] = (78, 118, 158)
    texture_image = Image.fromarray(texture, mode="RGB")

    edges = np.empty((size, size, 3), dtype=np.uint8)
    edges[:, :size // 2] = (48, 48, 48)
    edges[:, size // 2:] = (205, 205, 205)
    edges[:size // 3, :] = (110, 110, 110)
    edges[size // 3:2 * size // 3, :] = (180, 180, 180)
    edges[2 * size // 3:, :] = (72, 72, 72)
    edge_image = Image.fromarray(edges, mode="RGB")
    draw = ImageDraw.Draw(edge_image)
    draw.rectangle(
        (size // 8, size // 8, size // 3, size // 3),
        outline=(235, 165, 75),
        width=max(1, size // 48),
    )
    draw.ellipse(
        (size // 2, size // 2, size * 7 // 8, size * 7 // 8),
        outline=(45, 115, 190),
        width=max(1, size // 48),
    )

    return {
        "mixed_geometry": {
            "title": "Смешанная структура",
            "description": "Сочетание плавных градиентов, регулярного рисунка и геометрических контуров.",
            "image": build_sensitivity_reference(size),
        },
        "smooth_gradient": {
            "title": "Плавные градиенты",
            "description": "Три цветовых канала изменяются плавно и в разных направлениях; крупных резких контуров нет.",
            "image": gradient_image,
        },
        "high_frequency_texture": {
            "title": "Частая регулярная текстура",
            "description": "Чередование небольших цветных ячеек создаёт частую периодическую структуру.",
            "image": texture_image,
        },
        "step_edges": {
            "title": "Ступени и геометрические границы",
            "description": "Несколько областей с резкими перепадами интенсивности и контурными фигурами.",
            "image": edge_image,
        },
    }

def _resize_to_fraction(image: Image.Image, fraction: float) -> Image.Image:
    if not 0 < fraction < 1:
        raise ValueError("Доля масштаба должна быть между 0 и 1.")
    width, height = image.size
    target = (max(16, round(width * fraction)), max(16, round(height * fraction)))
    return image.resize(target, Image.Resampling.LANCZOS)


def _jpeg_roundtrip(image: Image.Image, quality: int) -> Image.Image:
    if not 1 <= quality <= 100:
        raise ValueError("Качество JPEG должно находиться в диапазоне 1–100.")
    buffer = BytesIO()
    image.convert("RGB").save(
        buffer,
        format="JPEG",
        quality=quality,
        subsampling=0,
        optimize=False,
    )
    buffer.seek(0)
    with Image.open(buffer) as decoded:
        return decoded.convert("RGB").copy()


def _add_noise(image: Image.Image, sigma_fraction: float, seed: int = 20261227) -> Image.Image:
    if sigma_fraction < 0:
        raise ValueError("Уровень шума не может быть отрицательным.")
    pixels = np.asarray(image.convert("RGB"), dtype=np.float32)
    rng = np.random.default_rng(seed)
    standard_noise = rng.standard_normal(pixels.shape, dtype=np.float32)
    noisy = pixels + standard_noise * (sigma_fraction * 255.0)
    return Image.fromarray(np.uint8(np.rint(np.clip(noisy, 0, 255))), mode="RGB")


def _center_crop_and_restore(image: Image.Image, fraction: float) -> Image.Image:
    if not 0 < fraction < 1:
        raise ValueError("Доля центрального кадрирования должна быть между 0 и 1.")
    width, height = image.size
    crop_width = max(16, round(width * fraction))
    crop_height = max(16, round(height * fraction))
    left = (width - crop_width) // 2
    top = (height - crop_height) // 2
    cropped = image.crop((left, top, left + crop_width, top + crop_height))
    return cropped.resize(image.size, Image.Resampling.LANCZOS)


def build_sensitivity_variants(
    image: Image.Image | None = None,
) -> list[dict[str, Any]]:
    """Build the same controlled transformation family on every run."""
    source = (image or build_sensitivity_reference()).convert("RGB")
    variants: list[dict[str, Any]] = []

    for fraction in (0.75, 0.5, 0.25):
        variants.append({
            "variant_id": f"resize_{fraction:.2f}",
            "transformation": "Уменьшение разрешения",
            "level": f"{fraction:.0%} исходного размера",
            "parameters": {"scale_fraction": fraction, "resampling": "LANCZOS"},
            "image": _resize_to_fraction(source, fraction),
        })

    for quality in (95, 75, 40):
        variants.append({
            "variant_id": f"jpeg_q{quality}",
            "transformation": "JPEG-сжатие",
            "level": f"quality={quality}",
            "parameters": {"quality": quality, "subsampling": 0},
            "image": _jpeg_roundtrip(source, quality),
        })

    for sigma in (0.01, 0.03, 0.06):
        variants.append({
            "variant_id": f"noise_{sigma:.2f}",
            "transformation": "Аддитивный гауссов шум",
            "level": f"σ={sigma:.0%} диапазона 8-bit",
            "parameters": {"sigma_fraction": sigma, "seed": 20261227},
            "image": _add_noise(source, sigma),
        })

    for fraction in (0.9, 0.75):
        variants.append({
            "variant_id": f"crop_{fraction:.2f}",
            "transformation": "Центральное кадрирование",
            "level": f"оставлено {fraction:.0%} площади по каждой стороне",
            "parameters": {"retained_width_fraction": fraction, "retained_height_fraction": fraction},
            "image": _center_crop_and_restore(source, fraction),
        })

    return variants


def _pixel_mae(reference: Image.Image, variant: Image.Image) -> float:
    """Mean absolute RGB-code difference after aligning sizes for comparison."""
    aligned = variant.convert("RGB")
    if aligned.size != reference.size:
        aligned = aligned.resize(reference.size, Image.Resampling.LANCZOS)
    ref_arr = np.asarray(reference.convert("RGB"), dtype=np.float32) / 255.0
    var_arr = np.asarray(aligned, dtype=np.float32) / 255.0
    return float(np.abs(ref_arr - var_arr).mean())


def run_sensitivity_analysis(
    image: Image.Image | None = None,
) -> dict[str, Any]:
    """Compute feature deltas for a reproducible transformation set on one selected pattern."""
    source = (image or build_sensitivity_reference()).convert("RGB")
    baseline = analyze_pil_image(source, original_size=source.size)
    variants = build_sensitivity_variants(source)
    rows: list[dict[str, Any]] = []

    for variant in variants:
        observed = analyze_pil_image(variant["image"], original_size=variant["image"].size)
        mae = _pixel_mae(source, variant["image"])
        for feature in SENSITIVITY_FEATURES:
            base_value = float(baseline[feature])
            observed_value = float(observed[feature])
            delta = observed_value - base_value
            relative = (
                (delta / abs(base_value)) * 100.0
                if abs(base_value) > 1e-12
                else float("nan")
            )
            rows.append({
                "variant_id": variant["variant_id"],
                "transformation": variant["transformation"],
                "level": variant["level"],
                "parameters_json": json.dumps(variant["parameters"], ensure_ascii=False, sort_keys=True),
                "feature": feature,
                "baseline": base_value,
                "observed": observed_value,
                "absolute_change": delta,
                "relative_change_percent": relative,
                "pixel_mae_srgb": mae,
                "width": variant["image"].width,
                "height": variant["image"].height,
            })

    frame = pd.DataFrame(rows)
    baseline_frame = pd.DataFrame([
        {"feature": feature, "baseline": float(baseline[feature])}
        for feature in SENSITIVITY_FEATURES
    ])
    return {
        "reference_image": source,
        "baseline_features": baseline,
        "variants": variants,
        "results": frame,
        "baseline": baseline_frame,
        "summary": {
            "n_variants": len(variants),
            "n_features": len(SENSITIVITY_FEATURES),
            "n_measurements": len(frame),
        },
        "method_note": (
            "Это профиль реакции выбранных дескрипторов на конкретные контролируемые "
            "преобразования одного выбранного синтетического образца. Pixel MAE рассчитывается "
            "после приведения варианта к размеру исходника и служит только описанием "
            "изменения пикселей. Результаты не являются универсальными порогами "
            "допустимости и не заменяют анализ чувствительности на реальных корпусах."
        ),
    }
