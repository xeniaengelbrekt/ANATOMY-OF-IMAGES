from __future__ import annotations

import hashlib, json, platform
from pathlib import Path
from datetime import datetime, timezone
import numpy as np
import pandas as pd
import PIL, scipy, skimage
from . import __version__
from .features import load_rgb, extract_features
from .diagnostics import save_diagnostic_map

SUPPORTED = {".jpg", ".jpeg", ".png", ".webp", ".tif", ".tiff", ".bmp"}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def discover_images(root: Path) -> list[Path]:
    return sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in SUPPORTED)


def run_pipeline(images_dir: str, out_dir: str, metadata_path: str | None = None, max_side: int = 1600) -> tuple[pd.DataFrame, pd.DataFrame]:
    root, out = Path(images_dir), Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    files = discover_images(root)
    metadata = pd.read_csv(metadata_path).fillna("") if metadata_path else pd.DataFrame()
    by_path = {}
    if not metadata.empty and "file_path" in metadata.columns:
        for _, row in metadata.iterrows():
            by_path[str(row["file_path"])] = row.to_dict()
            by_path[Path(str(row["file_path"])).name] = row.to_dict()
    feature_rows, qc_rows = [], []
    seen_sha: dict[str, str] = {}
    seen_dhash: list[tuple[str, str]] = []
    for path in files:
        rel = str(path.relative_to(root))
        meta = by_path.get(rel, by_path.get(path.name, {}))
        image_id = meta.get("image_id") or path.stem
        aesthetic = meta.get("aesthetic") or (path.parent.name if path.parent != root else "")
        try:
            sha = sha256_file(path)
            rgb, original_size = load_rgb(str(path), max_side=max_side)
            feats = extract_features(rgb, original_size)
            map_dir = out / "diagnostic_maps"
            map_dir.mkdir(exist_ok=True)
            safe_id = "".join(c if c.isalnum() or c in "-_" else "_" for c in str(image_id))
            save_diagnostic_map(rgb, map_dir / f"{safe_id}.png")
            dhash = str(feats["difference_hash"])
            near = [(other_id, __import__('aesthetic_lab.features', fromlist=['hamming_hex']).hamming_hex(dhash, other_hash)) for other_id, other_hash in seen_dhash]
            nearest = min(near, key=lambda x: x[1]) if near else ("", -1)
            feature_rows.append({"image_id": image_id, "aesthetic": aesthetic, "file_path": rel, **feats})
            qc_rows.append({"image_id": image_id, "file_path": rel, "status": "ok", "sha256": sha,
                            "exact_duplicate_of": seen_sha.get(sha, ""), "nearest_dhash_id": nearest[0],
                            "nearest_dhash_distance": nearest[1], "note": "Review near-duplicate candidates manually; dHash is not a definitive duplicate test."})
            seen_sha.setdefault(sha, image_id)
            seen_dhash.append((image_id, dhash))
        except Exception as exc:
            qc_rows.append({"image_id": image_id, "file_path": rel, "status": "error", "sha256": "",
                            "exact_duplicate_of": "", "nearest_dhash_id": "", "nearest_dhash_distance": "", "note": f"{type(exc).__name__}: {exc}"})
    features_df, qc_df = pd.DataFrame(feature_rows), pd.DataFrame(qc_rows)
    features_df.to_csv(out / "image_features.csv", index=False)
    qc_df.to_csv(out / "quality_control.csv", index=False)
    manifest = {
        "tool": "aesthetic-lab", "tool_version": __version__,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "images_dir": str(root.resolve()), "metadata_path": str(Path(metadata_path).resolve()) if metadata_path else None,
        "max_side": max_side, "resize": "proportional LANCZOS if longest side exceeds max_side",
        "orientation": "EXIF transpose", "alpha_policy": "composite transparency on white",
        "color_space": "sRGB-like RGB from Pillow conversion; HSV derived from 8-bit RGB",
        "python": platform.python_version(), "pillow": PIL.__version__, "numpy": np.__version__,
        "pandas": pd.__version__, "scipy": scipy.__version__, "scikit_image": skimage.__version__,
        "diagnostic_maps": "diagnostic_maps/*.png; luminance, Canny edges, local contrast; descriptive only",
        "n_discovered": len(files), "n_success": len(features_df), "n_errors": int((qc_df.status == "error").sum()) if not qc_df.empty else 0,
        "warning": "Features describe image data, not subjective psychological experience. Inspect corpus provenance and duplicates before inferential analysis."
    }
    (out / "run_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return features_df, qc_df
