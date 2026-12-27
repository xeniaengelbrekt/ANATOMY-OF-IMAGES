from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr


def run_crossmodal_analysis(features_path: str, semantic_index_path: str,
                            embeddings_path: str, out_dir: str,
                            max_pairs: int = 200000, seed: int = 20261227) -> dict:
    """Compare low-level feature geometry with CLIP geometry.

    Uses the intersection of image_id values. Numeric image features are z-scored
    column-wise; pairwise low-level distance is Euclidean distance in that
    standardized feature space. CLIP vectors are assumed L2-normalized.
    """
    if max_pairs < 1:
        raise ValueError("max_pairs must be >= 1")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    feat = pd.read_csv(features_path)
    index = pd.read_csv(semantic_index_path, dtype=str).fillna("")
    emb = np.load(embeddings_path)
    if len(index) != len(emb):
        raise ValueError("semantic_index rows must match embedding rows")
    if "image_id" not in feat or "image_id" not in index:
        raise ValueError("Both input tables must contain image_id")
    if feat.image_id.duplicated().any() or index.image_id.duplicated().any():
        raise ValueError("image_id must be unique in both input tables")

    numeric = feat.select_dtypes(include=[np.number]).copy()
    numeric = numeric.replace([np.inf, -np.inf], np.nan)
    usable = [c for c in numeric if numeric[c].notna().sum() >= 3 and numeric[c].std(skipna=True) > 0]
    if not usable:
        raise ValueError("No variable numeric image features with at least three observations")
    numeric = numeric[usable].fillna(numeric[usable].median())
    sd = numeric.std(ddof=0).replace(0, np.nan)
    z = ((numeric - numeric.mean()) / sd).fillna(0).to_numpy(dtype=float)

    feat_ids = feat.image_id.astype(str).tolist()
    sem_ids = index.image_id.astype(str).tolist()
    fpos = {v: i for i, v in enumerate(feat_ids)}
    spos = {v: i for i, v in enumerate(sem_ids)}
    common = [v for v in sem_ids if v in fpos]
    if len(common) < 3:
        raise ValueError("At least three images must be shared between feature and semantic outputs")
    zi = np.vstack([z[fpos[v]] for v in common])
    ei = emb[[spos[v] for v in common]].astype(float)
    ei_norm = np.linalg.norm(ei, axis=1, keepdims=True)
    ei = ei / np.where(ei_norm == 0, 1, ei_norm)
    labels = [str(index.iloc[spos[v]].get("aesthetic", "UNLABELLED")) for v in common]

    n = len(common)
    total = n * (n - 1) // 2
    rng = np.random.default_rng(seed)
    if total <= max_pairs:
        pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
    else:
        chosen = set()
        while len(chosen) < max_pairs:
            i = int(rng.integers(0, n))
            j = int(rng.integers(0, n - 1))
            if j >= i:
                j += 1
            chosen.add((min(i, j), max(i, j)))
        pairs = sorted(chosen)

    rows = []
    for i, j in pairs:
        semantic_sim = float(np.dot(ei[i], ei[j]))
        visual_dist = float(np.linalg.norm(zi[i] - zi[j]))
        rows.append({
            "image_id_1": common[i], "aesthetic_1": labels[i],
            "image_id_2": common[j], "aesthetic_2": labels[j],
            "semantic_cosine_similarity": semantic_sim,
            "low_level_z_euclidean_distance": visual_dist,
            "same_aesthetic": labels[i] == labels[j],
        })
    pair_df = pd.DataFrame(rows)
    pair_df.to_csv(out / "crossmodal_pair_distances.csv", index=False)

    rho, p = spearmanr(pair_df.semantic_cosine_similarity,
                       -pair_df.low_level_z_euclidean_distance)
    summary = {
        "n_images_common": n, "n_features_used": len(usable),
        "features_used": usable, "n_pairs_possible": total,
        "n_pairs_analyzed": len(pair_df), "pairs_sampled": len(pair_df) < total,
        "spearman_rho_semantic_vs_visual_similarity": float(rho) if np.isfinite(rho) else None,
        "spearman_p_value_descriptive": float(p) if np.isfinite(p) else None,
        "seed": seed,
        "interpretation": (
            "Association between CLIP cosine similarity and inverse standardized "
            "low-level feature distance in this corpus. Pair observations are "
            "dependent because images recur across pairs; the p-value is descriptive "
            "and must not be treated as an independent-pairs inferential test."
        ),
    }
    (out / "crossmodal_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # For each image, compare its nearest neighbor in each representation.
    # This is a descriptive disagreement diagnostic, not a category assignment.
    nearest_rows = []
    for i, image_id in enumerate(common):
        sem_sims = ei @ ei[i]
        sem_sims[i] = -np.inf
        sem_j = int(np.argmax(sem_sims))
        vis_dists = np.linalg.norm(zi - zi[i], axis=1)
        vis_dists[i] = np.inf
        vis_j = int(np.argmin(vis_dists))
        nearest_rows.append({
            "image_id": image_id, "aesthetic": labels[i],
            "semantic_nearest_id": common[sem_j],
            "semantic_nearest_aesthetic": labels[sem_j],
            "semantic_nearest_similarity": float(sem_sims[sem_j]),
            "visual_nearest_id": common[vis_j],
            "visual_nearest_aesthetic": labels[vis_j],
            "visual_nearest_distance": float(vis_dists[vis_j]),
            "neighbor_identity_disagreement": common[sem_j] != common[vis_j],
            "semantic_neighbor_cross_category": labels[sem_j] != labels[i],
            "visual_neighbor_cross_category": labels[vis_j] != labels[i],
        })
    pd.DataFrame(nearest_rows).to_csv(out / "crossmodal_nearest_neighbors.csv", index=False)

    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "features_path": str(Path(features_path).resolve()),
        "semantic_index_path": str(Path(semantic_index_path).resolve()),
        "embeddings_path": str(Path(embeddings_path).resolve()),
        "metric_visual": "Euclidean distance after column-wise z-scoring numeric image features",
        "metric_semantic": "cosine similarity of L2-normalized CLIP image embeddings",
        "seed": seed, "max_pairs": max_pairs,
        "warning": summary["interpretation"],
    }
    (out / "crossmodal_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return summary
