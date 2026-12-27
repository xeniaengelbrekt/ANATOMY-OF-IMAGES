from __future__ import annotations

from pathlib import Path
import json
import numpy as np
import pandas as pd
from PIL import Image, ImageEnhance, ImageOps

from .features import extract_features, load_rgb

# Perturbations are deliberately modest and explicit. They are diagnostic stress tests,
# not claims about the range of transformations in any particular platform.
PERTURBATIONS = ("resize_75", "jpeg_q85", "brightness_105", "contrast_105", "saturation_105")


def _variants(path: Path) -> dict[str, Image.Image]:
    with Image.open(path) as source:
        base = ImageOps.exif_transpose(source).convert("RGB")
    w, h = base.size
    variants = {"baseline": base.copy()}
    variants["resize_75"] = base.resize((max(1, round(w * .75)), max(1, round(h * .75))), Image.Resampling.LANCZOS)
    # JPEG is round-tripped in memory to avoid writing temporary files.
    import io
    buffer = io.BytesIO()
    base.save(buffer, format="JPEG", quality=85, optimize=False)
    buffer.seek(0)
    variants["jpeg_q85"] = Image.open(buffer).convert("RGB").copy()
    variants["brightness_105"] = ImageEnhance.Brightness(base).enhance(1.05)
    variants["contrast_105"] = ImageEnhance.Contrast(base).enhance(1.05)
    variants["saturation_105"] = ImageEnhance.Color(base).enhance(1.05)
    return variants


def run_stability(image_dir: str, out_dir: str, max_side: int = 1600) -> tuple[pd.DataFrame, pd.DataFrame]:
    root, out = Path(image_dir), Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    files = sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp", ".tif", ".tiff", ".bmp"})
    records: list[dict] = []
    errors: list[dict] = []
    for path in files:
        rel = str(path.relative_to(root))
        try:
            variants = _variants(path)
            for name, image in variants.items():
                # Apply the same maximum-side policy as the main extraction pipeline.
                import tempfile
                # Resize in memory, matching load_rgb's LANCZOS policy.
                if max(image.size) > max_side:
                    scale = max_side / max(image.size)
                    image = image.resize((max(1, round(image.width * scale)), max(1, round(image.height * scale))), Image.Resampling.LANCZOS)
                arr = np.asarray(image, dtype=np.float32) / 255.0
                feats = extract_features(arr, image.size)
                for feature, value in feats.items():
                    if isinstance(value, (int, float, np.integer, np.floating)) and feature not in {"width_original", "height_original", "width_processed", "height_processed", "pixel_count_original"}:
                        records.append({"file_path": rel, "variant": name, "feature": feature, "value": float(value)})
        except Exception as exc:
            errors.append({"file_path": rel, "error": f"{type(exc).__name__}: {exc}"})
    long = pd.DataFrame(records)
    if long.empty:
        summary = pd.DataFrame(columns=["variant", "feature", "n", "median_abs_delta", "p95_abs_delta"])
    else:
        wide = long.pivot_table(index=["file_path", "feature"], columns="variant", values="value", aggfunc="first").reset_index()
        rows = []
        for variant in PERTURBATIONS:
            if variant not in wide:
                continue
            for feature, group in wide.groupby("feature"):
                valid = group[["baseline", variant]].dropna()
                if valid.empty:
                    continue
                delta = (valid[variant] - valid["baseline"]).abs().to_numpy()
                rows.append({"variant": variant, "feature": feature, "n": int(len(delta)),
                             "median_abs_delta": float(np.median(delta)), "p95_abs_delta": float(np.quantile(delta, .95))})
        summary = pd.DataFrame(rows)
    long.to_csv(out / "stability_values.csv", index=False)
    summary.to_csv(out / "stability_summary.csv", index=False)
    pd.DataFrame(errors, columns=["file_path", "error"]).to_csv(out / "stability_errors.csv", index=False)
    (out / "stability_manifest.json").write_text(json.dumps({
        "analysis": "within-image sensitivity to controlled perturbations",
        "perturbations": {"resize_75": "resized to 75% of each dimension using LANCZOS", "jpeg_q85": "JPEG round-trip at quality 85",
                          "brightness_105": "Pillow brightness factor 1.05", "contrast_105": "Pillow contrast factor 1.05",
                          "saturation_105": "Pillow colour/saturation factor 1.05"},
        "n_images": len(files), "n_errors": len(errors), "interpretation": "Absolute feature deltas are diagnostics on the feature's native scale; do not compare magnitudes across different features without standardization. This is not a psychometric reliability estimate."
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    return long, summary
