from __future__ import annotations
import json, platform, hashlib
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from .pipeline import discover_images


def _norm_path(value: str) -> str:
    return str(value).replace("\\\\", "/").lstrip("./")


def run_semantic_analysis(images_dir: str, out_dir: str, model_name: str = "openai/clip-vit-base-patch32",
                          metadata_path: str | None = None, batch_size: int = 8, device: str | None = None,
                          max_pair_rows: int = 200000, seed: int = 20261227) -> dict:
    """Extract normalized CLIP embeddings and scalable image/category similarity summaries.

    Pairwise image-level output is capped to avoid quadratic disk/memory growth.
    Category summaries use all available image pairs and are saved separately.
    """
    try:
        import torch
        from transformers import CLIPModel, CLIPProcessor
    except ImportError as exc:
        raise RuntimeError("Semantic analysis requires optional dependencies. Install with: pip install 'anatomy-of-images[legacy-semantic]'") from exc
    if batch_size < 1 or max_pair_rows < 0:
        raise ValueError("batch_size must be >=1 and max_pair_rows must be >=0")
    root, out = Path(images_dir), Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths = discover_images(root)
    if not paths:
        raise ValueError(f"No supported images found in {root}")
    meta = pd.read_csv(metadata_path, dtype=str).fillna("") if metadata_path else pd.DataFrame()
    by_path = {}
    if not meta.empty and "file_path" in meta.columns:
        for _, row in meta.iterrows():
            rec = row.to_dict()
            for key in (str(row.get("file_path", "")), Path(str(row.get("file_path", ""))).name):
                if key:
                    by_path[_norm_path(key)] = rec
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    processor = CLIPProcessor.from_pretrained(model_name)
    model = CLIPModel.from_pretrained(model_name).to(dev)
    model.eval()
    ids, aesthetics, relpaths, vectors, errors = [], [], [], [], []
    batch_imgs, batch_meta = [], []

    def flush():
        if not batch_imgs:
            return
        inputs = processor(images=batch_imgs, return_tensors="pt", padding=True)
        inputs = {k: v.to(dev) for k, v in inputs.items()}
        with torch.no_grad():
            emb = torch.nn.functional.normalize(model.get_image_features(**inputs), p=2, dim=-1)
        vectors.extend(emb.cpu().numpy().astype("float32"))
        for item in batch_meta:
            ids.append(item["image_id"])
            aesthetics.append(item["aesthetic"])
            relpaths.append(item["file_path"])
        batch_imgs.clear()
        batch_meta.clear()

    for path in paths:
        rel = path.relative_to(root).as_posix()
        m = by_path.get(_norm_path(rel), by_path.get(_norm_path(path.name), {}))
        iid = str(m.get("image_id") or path.stem)
        aesthetic = str(m.get("aesthetic") or (path.parent.name if path.parent != root else "UNLABELLED"))
        try:
            with Image.open(path) as im:
                im = ImageOps.exif_transpose(im).convert("RGB")
                im.thumbnail((1600, 1600), Image.Resampling.LANCZOS)
                batch_imgs.append(im.copy())
                batch_meta.append({"image_id": iid, "aesthetic": aesthetic, "file_path": rel})
            if len(batch_imgs) >= batch_size:
                flush()
        except Exception as exc:
            errors.append({"image_id": iid, "file_path": rel, "error": f"{type(exc).__name__}: {exc}"})
    flush()
    if not vectors:
        raise RuntimeError("No images could be embedded; inspect semantic_errors.csv")

    matrix = np.vstack(vectors)
    index = pd.DataFrame({"image_id": ids, "aesthetic": aesthetics, "file_path": relpaths})
    if index.image_id.duplicated().any():
        dup = index.loc[index.image_id.duplicated(keep=False), "image_id"].tolist()
        raise ValueError(f"image_id values must be unique; duplicates include: {dup[:10]}")
    np.save(out / "semantic_embeddings.npy", matrix)
    index.to_csv(out / "semantic_index.csv", index=False)

    # Exact category centroid similarity; centroids are re-normalized after averaging.
    labels = sorted(set(aesthetics))
    centroids, counts = {}, {}
    for label in labels:
        vec = matrix[np.array(aesthetics) == label]
        centroid = vec.mean(axis=0)
        norm = np.linalg.norm(centroid)
        centroids[label] = centroid / norm if norm else centroid
        counts[label] = len(vec)
    centroid_rows = []
    for a in labels:
        for b in labels:
            centroid_rows.append({"aesthetic_a": a, "aesthetic_b": b,
                                  "n_images_a": counts[a], "n_images_b": counts[b],
                                  "centroid_cosine_similarity": float(np.dot(centroids[a], centroids[b]))})
    centroid_df = pd.DataFrame(centroid_rows)
    centroid_df.to_csv(out / "semantic_category_centroid_similarity.csv", index=False)
    centroid_matrix = centroid_df.pivot(index="aesthetic_a", columns="aesthetic_b", values="centroid_cosine_similarity")
    centroid_matrix.to_csv(out / "semantic_category_centroid_matrix.csv")

    # All within- and between-category pair means without materializing the full N x N matrix.
    summary_rows = []
    for ai, a in enumerate(labels):
        ia = np.flatnonzero(np.asarray(aesthetics) == a)
        for b in labels[ai:]:
            ib = np.flatnonzero(np.asarray(aesthetics) == b)
            vals = matrix[ia] @ matrix[ib].T
            if a == b:
                vals = vals[np.triu_indices(len(ia), k=1)]
            flat = vals.reshape(-1)
            summary_rows.append({"aesthetic_a": a, "aesthetic_b": b, "same_aesthetic": a == b,
                                 "n_pairs": int(flat.size),
                                 "mean_cosine_similarity": float(np.mean(flat)) if flat.size else np.nan,
                                 "sd_cosine_similarity": float(np.std(flat, ddof=1)) if flat.size > 1 else np.nan})
    pd.DataFrame(summary_rows).to_csv(out / "semantic_category_pair_summary.csv", index=False)

    # Nearest cross-image neighbors; bounded memory by processing query rows in chunks.
    nn_rows = []
    chunk = 256
    for start in range(0, len(ids), chunk):
        sims = matrix[start:start+chunk] @ matrix.T
        for local, row in enumerate(sims):
            i = start + local
            row[i] = -np.inf
            j = int(np.argmax(row))
            nn_rows.append({"image_id": ids[i], "aesthetic": aesthetics[i],
                            "nearest_image_id": ids[j], "nearest_aesthetic": aesthetics[j],
                            "nearest_cosine_similarity": float(row[j]),
                            "same_aesthetic": aesthetics[i] == aesthetics[j]})
    pd.DataFrame(nn_rows).to_csv(out / "semantic_nearest_neighbors.csv", index=False)

    # Optional detailed pair table, deterministic sample when the complete table is too large.
    n_total_pairs = len(ids) * (len(ids) - 1) // 2
    pair_rows = []
    if max_pair_rows:
        rng = np.random.default_rng(seed)
        if n_total_pairs <= max_pair_rows:
            all_pairs = [(i, j) for i in range(len(ids)) for j in range(i+1, len(ids))]
        else:
            # Sample unique unordered pairs without constructing the O(N^2) pair list.
            chosen = set()
            while len(chosen) < max_pair_rows:
                i = int(rng.integers(0, len(ids)))
                j = int(rng.integers(0, len(ids)-1))
                if j >= i:
                    j += 1
                chosen.add((min(i, j), max(i, j)))
            all_pairs = sorted(chosen)
        for i, j in all_pairs:
            pair_rows.append({"image_id_1": ids[i], "aesthetic_1": aesthetics[i],
                              "image_id_2": ids[j], "aesthetic_2": aesthetics[j],
                              "cosine_similarity": float(np.dot(matrix[i], matrix[j])),
                              "same_aesthetic": aesthetics[i] == aesthetics[j]})
    pd.DataFrame(pair_rows, columns=["image_id_1","aesthetic_1","image_id_2","aesthetic_2","cosine_similarity","same_aesthetic"]).to_csv(out / "semantic_pairwise_similarity.csv", index=False)
    pd.DataFrame(errors, columns=["image_id","file_path","error"]).to_csv(out / "semantic_errors.csv", index=False)

    groups = []
    for a in labels:
        ix = np.flatnonzero(np.asarray(aesthetics) == a)
        vals = matrix[ix] @ matrix[ix].T
        vals = vals[np.triu_indices(len(ix), k=1)]
        groups.append({"aesthetic": a, "n_images": len(ix),
                       "mean_within_aesthetic_cosine": float(np.mean(vals)) if vals.size else np.nan,
                       "sd_within_aesthetic_cosine": float(np.std(vals, ddof=1)) if vals.size > 1 else np.nan,
                       "n_pairs": int(vals.size)})
    pd.DataFrame(groups).to_csv(out / "semantic_within_group_summary.csv", index=False)

    manifest = {"tool":"aesthetic-lab", "module":"semantic", "version":"1.1.0",
                "created_utc":datetime.now(timezone.utc).isoformat(), "model":model_name, "device":dev,
                "n_images_embedded":len(ids), "n_errors":len(errors), "embedding_dimension":int(matrix.shape[1]),
                "normalization":"L2; dot product equals cosine similarity",
                "pairwise_total_possible":n_total_pairs, "pairwise_rows_written":len(pair_rows),
                "pairwise_sampling_seed":seed, "pairwise_is_sampled":len(pair_rows)<n_total_pairs,
                "preprocessing":"EXIF transpose, RGB, max side 1600; model processor transforms",
                "python":platform.python_version(), "torch":torch.__version__,
                "warning":"CLIP geometry is model-dependent, not a validated measure of human semantic similarity or aesthetic identity."}
    (out/"semantic_manifest.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding="utf-8")
    return manifest
