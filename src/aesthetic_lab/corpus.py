from __future__ import annotations

import json, platform
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

NON_FEATURES = {
    'image_id', 'aesthetic', 'file_path', 'difference_hash',
    'width_original', 'height_original', 'width_processed', 'height_processed',
    'pixel_count_original'
}


def _numeric_features(df: pd.DataFrame) -> list[str]:
    cols = []
    for c in df.columns:
        if c in NON_FEATURES:
            continue
        if pd.api.types.is_numeric_dtype(df[c]):
            vals = pd.to_numeric(df[c], errors='coerce')
            if vals.notna().sum() >= 2 and vals.nunique(dropna=True) > 1:
                cols.append(c)
    return cols


def _save_heatmap(matrix: pd.DataFrame, path: Path, title: str, figsize=(12, 10)) -> None:
    fig, ax = plt.subplots(figsize=figsize)
    im = ax.imshow(matrix.to_numpy(), aspect='auto', interpolation='nearest', vmin=-1, vmax=1, cmap='coolwarm')
    ax.set_xticks(range(len(matrix.columns))); ax.set_xticklabels(matrix.columns, rotation=90, fontsize=6)
    ax.set_yticks(range(len(matrix.index))); ax.set_yticklabels(matrix.index, fontsize=6)
    ax.set_title(title); fig.colorbar(im, ax=ax, shrink=.75, label='Correlation')
    fig.tight_layout(); fig.savefig(path, dpi=160); plt.close(fig)


def run_corpus_analysis(features_path: str, out_dir: str, min_group_n: int = 2) -> dict:
    src, out = Path(features_path), Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(src)
    if df.empty:
        raise ValueError('Feature file is empty')
    if 'aesthetic' not in df.columns:
        raise ValueError("Input CSV must contain an 'aesthetic' column")
    cols = _numeric_features(df)
    if len(cols) < 2:
        raise ValueError('At least two non-constant numeric feature columns are required')
    x = df[cols].apply(pd.to_numeric, errors='coerce')
    missing = x.isna().mean().rename('missing_fraction').to_frame()
    missing.to_csv(out / 'feature_missingness.csv')
    # Median imputation is used only for exploratory multivariate summaries; raw CSV remains unchanged.
    medians = x.median()
    x_imp = x.fillna(medians)
    sd = x_imp.std(ddof=0).replace(0, np.nan)
    z = ((x_imp - x_imp.mean()) / sd).fillna(0.0)

    corr = x.corr(method='spearman', min_periods=3)
    corr.to_csv(out / 'feature_spearman_correlations.csv')
    _save_heatmap(corr.fillna(0), out / 'feature_correlation_heatmap.png', 'Spearman correlations between image features')

    labels_present = ('aesthetic' in df.columns) and df['aesthetic'].fillna('').astype(str).str.strip().ne('').any()
    if labels_present:
        labeled = df.assign(**{c: x[c] for c in cols})
        grouped = labeled.groupby('aesthetic')[cols]
        agg = grouped.agg(['count', 'mean', 'std', 'median']).reset_index()
        agg.columns = ['_'.join(str(v) for v in tup if str(v) != '') if isinstance(tup, tuple) else str(tup) for tup in agg.columns]
        agg.to_csv(out / 'aesthetic_feature_profiles.csv', index=False)
        counts = df.groupby('aesthetic').size().rename('n_images').reset_index()
        counts.to_csv(out / 'aesthetic_sample_sizes.csv', index=False)
        means = labeled.groupby('aesthetic')[cols].mean()
        # z-score each feature across all images for a readable relative profile.
        prof_sd = means.std(axis=0, ddof=0).replace(0, np.nan)
        prof = ((means - means.mean(axis=0)) / prof_sd).fillna(0)
        prof.to_csv(out / 'aesthetic_profiles_z.csv')
        fig, ax = plt.subplots(figsize=(max(9, len(cols)*.35), max(4, len(prof)*.65)))
        im = ax.imshow(prof.to_numpy(), aspect='auto', cmap='coolwarm', vmin=-2, vmax=2)
        ax.set_yticks(range(len(prof.index))); ax.set_yticklabels([str(v) for v in prof.index])
        ax.set_xticks(range(len(cols))); ax.set_xticklabels(cols, rotation=90, fontsize=6)
        ax.set_title('Exploratory aesthetic profiles (feature-wise z scores of group means)')
        fig.colorbar(im, ax=ax, label='Relative z score'); fig.tight_layout()
        fig.savefig(out / 'aesthetic_profiles_heatmap.png', dpi=160); plt.close(fig)
    else:
        (out / 'group_analysis_skipped.txt').write_text(
            "No non-empty aesthetic labels were found. Add an 'aesthetic' value for each image in the metadata CSV to generate category profiles.\n",
            encoding='utf-8')

    # PCA via SVD avoids an additional dependency. It is descriptive, not a significance test.
    arr = z.to_numpy(dtype=float)
    u, s, vt = np.linalg.svd(arr, full_matrices=False)
    k = min(5, len(s))
    scores = u[:, :k] * s[:k]
    variance = (s**2) / max((len(arr)-1), 1)
    explained = variance / variance.sum() if variance.sum() else np.zeros_like(variance)
    score_df = pd.DataFrame(scores, columns=[f'PC{i+1}' for i in range(k)])
    for key in ('image_id', 'aesthetic', 'file_path'):
        if key in df.columns:
            score_df.insert(0, key, df[key])
    score_df.to_csv(out / 'pca_scores.csv', index=False)
    loadings = pd.DataFrame(vt[:k].T, index=cols, columns=[f'PC{i+1}' for i in range(k)])
    loadings.to_csv(out / 'pca_loadings.csv')
    pd.DataFrame({'component': [f'PC{i+1}' for i in range(len(explained))], 'explained_variance_ratio': explained}).to_csv(out / 'pca_explained_variance.csv', index=False)
    if k >= 2:
        fig, ax = plt.subplots(figsize=(8, 6))
        labels = df['aesthetic'].fillna('unspecified').astype(str) if 'aesthetic' in df else pd.Series(['']*len(df))
        for label in sorted(labels.unique()):
            mask = labels.eq(label).to_numpy()
            ax.scatter(scores[mask, 0], scores[mask, 1], label=label, alpha=.75, s=24)
        ax.set_xlabel(f"PC1 ({explained[0]*100:.1f}%)"); ax.set_ylabel(f"PC2 ({explained[1]*100:.1f}%)")
        ax.set_title('PCA of standardized image features (exploratory)')
        if len(labels.unique()) <= 15: ax.legend(fontsize=7, frameon=False)
        fig.tight_layout(); fig.savefig(out / 'pca_scatter.png', dpi=160); plt.close(fig)

    report = {
        'created_utc': datetime.now(timezone.utc).isoformat(), 'input': str(src.resolve()),
        'n_images': int(len(df)), 'n_features': int(len(cols)), 'features': cols,
        'n_aesthetics': int(df['aesthetic'].fillna('').astype(str).str.strip().replace('', np.nan).nunique()) if 'aesthetic' in df else 0,
        'missing_values': {k: float(v) for k, v in x.isna().mean().items()},
        'pca_explained_variance_first_5': [float(v) for v in explained[:5]],
        'imputation': 'Median imputation for exploratory PCA only; raw feature data are not overwritten.',
        'standardization': 'Column-wise z scores before SVD PCA.',
        'interpretation_warning': 'Exploratory descriptive analysis only. PCA separation is not evidence of statistically significant category differences or construct validity. Sample composition, platform, source, duplicates and image content must be audited.'
    }
    (out / 'analysis_manifest.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    _write_html_report(out, report)
    return report


def _write_html_report(out: Path, report: dict) -> None:
    assets = ['aesthetic_profiles_heatmap.png', 'feature_correlation_heatmap.png', 'pca_scatter.png']
    imgs = ''.join(f'<h2>{name.replace("_", " ")}</h2><img src="{name}" style="max-width:100%;height:auto">' for name in assets if (out/name).exists())
    warnings = report['interpretation_warning']
    html = f'''<!doctype html><html lang="en"><meta charset="utf-8"><title>Aesthetic Lab corpus report</title>
    <style>body{{font:16px/1.5 system-ui,sans-serif;max-width:1100px;margin:40px auto;padding:0 20px;color:#222}}code{{background:#eee;padding:2px 5px}}img{{border:1px solid #ddd}}.note{{padding:14px;background:#f3f3f3}}</style>
    <h1>Aesthetic Lab — exploratory corpus report</h1><p>Images: <b>{report['n_images']}</b> · Numeric features: <b>{report['n_features']}</b> · Aesthetics: <b>{report['n_aesthetics']}</b></p>
    <p class="note">{warnings}</p><h2>Explained variance</h2><p>{', '.join(f"PC{i+1}: {v*100:.1f}%" for i,v in enumerate(report['pca_explained_variance_first_5']))}</p>{imgs}
    <h2>Generated files</h2><ul><li>aesthetic_feature_profiles.csv</li><li>aesthetic_profiles_z.csv</li><li>feature_spearman_correlations.csv</li><li>feature_missingness.csv</li><li>pca_scores.csv</li><li>pca_loadings.csv</li><li>pca_explained_variance.csv</li><li>analysis_manifest.json</li></ul></html>'''
    (out/'report.html').write_text(html, encoding='utf-8')
