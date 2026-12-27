from __future__ import annotations
import json
from datetime import datetime, timezone
from pathlib import Path
import pandas as pd

CATEGORICAL_FIELDS = [
    'platform', 'image_type', 'source_label', 'people',
    'natural_objects', 'space_type', 'review_status'
]
RECOMMENDED_FIELDS = ['image_id', 'aesthetic', 'file_path', 'pin_url', 'source_url', 'search_query', 'platform', 'collection_date', 'image_type', 'source_label', 'people', 'natural_objects', 'space_type', 'cross_tags', 'review_status']


def run_metadata_audit(metadata_path: str, out_dir: str, qc_path: str | None = None) -> dict:
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(metadata_path, dtype=str).fillna('')
    if df.empty:
        raise ValueError('Metadata CSV is empty')
    if 'image_id' not in df or 'aesthetic' not in df:
        raise ValueError("Metadata must contain 'image_id' and 'aesthetic' columns")

    # Duplicate identifiers and paths are structural errors, not merely missingness.
    duplicate_ids = df[df['image_id'].duplicated(keep=False)] if 'image_id' in df else df.iloc[0:0]
    duplicate_paths = df[df['file_path'].duplicated(keep=False)] if 'file_path' in df else df.iloc[0:0]
    missing_rows = []
    for field in RECOMMENDED_FIELDS:
        if field not in df.columns:
            missing_rows.append({'field': field, 'n_missing': len(df), 'fraction_missing': 1.0, 'status': 'column_absent'})
        else:
            miss = df[field].astype(str).str.strip().eq('')
            missing_rows.append({'field': field, 'n_missing': int(miss.sum()), 'fraction_missing': float(miss.mean()), 'status': 'present'})
    pd.DataFrame(missing_rows).to_csv(out / 'metadata_completeness.csv', index=False)

    cross_tabs = []
    for field in CATEGORICAL_FIELDS:
        if field in df.columns:
            tab = pd.crosstab(df['aesthetic'].replace('', 'UNLABELLED'), df[field].replace('', 'MISSING'), dropna=False)
            tab.to_csv(out / f'composition_aesthetic_by_{field}.csv')
            for aesthetic, row in tab.iterrows():
                total = int(row.sum())
                for level, count in row.items():
                    cross_tabs.append({'field': field, 'aesthetic': aesthetic, 'level': level, 'n': int(count), 'within_aesthetic_fraction': float(count / total) if total else 0.0})
    pd.DataFrame(cross_tabs).to_csv(out / 'composition_long.csv', index=False)

    duplicate_summary = {'qc_file_supplied': bool(qc_path), 'n_exact_duplicate_rows': 0, 'n_cross_aesthetic_exact_duplicate_groups': 0}
    if qc_path:
        qc = pd.read_csv(qc_path, dtype=str).fillna('')
        if {'image_id', 'exact_duplicate_of'} <= set(qc.columns):
            merged = qc.merge(df[['image_id', 'aesthetic']], on='image_id', how='left')
            exact = merged[merged['exact_duplicate_of'].astype(str).str.strip().ne('')].copy()
            duplicate_summary['n_exact_duplicate_rows'] = int(len(exact))
            if not exact.empty:
                first = df[['image_id', 'aesthetic']].rename(columns={'image_id':'exact_duplicate_of','aesthetic':'original_aesthetic'})
                exact = exact.merge(first, on='exact_duplicate_of', how='left')
                cross = exact[exact['aesthetic'].ne(exact['original_aesthetic'])]
                duplicate_summary['n_cross_aesthetic_exact_duplicate_groups'] = int(len(cross))
                cross.to_csv(out / 'cross_aesthetic_exact_duplicates.csv', index=False)

    warnings = []
    if len(duplicate_ids): warnings.append(f'{len(duplicate_ids)} rows participate in duplicated image_id values.')
    if len(duplicate_paths): warnings.append(f'{len(duplicate_paths)} rows participate in duplicated file_path values.')
    if 'aesthetic' in df and df['aesthetic'].astype(str).str.strip().eq('').any(): warnings.append('Some images have no aesthetic label.')
    if 'platform' not in df or df['platform'].astype(str).str.strip().eq('').any(): warnings.append('Platform provenance is incomplete; platform effects cannot be audited reliably.')
    if 'image_type' not in df or df['image_type'].astype(str).str.strip().eq('').any(): warnings.append('Image-type annotation is incomplete; photograph/illustration/collage composition may confound comparisons.')
    if duplicate_summary['n_cross_aesthetic_exact_duplicate_groups']: warnings.append('Exact duplicate files occur under different aesthetic labels; resolve before inferential analysis.')

    report = {
        'created_utc': datetime.now(timezone.utc).isoformat(), 'metadata_path': str(Path(metadata_path).resolve()),
        'n_rows': int(len(df)), 'n_aesthetics': int(df['aesthetic'].replace('', pd.NA).nunique()),
        'n_duplicate_image_ids': int(len(duplicate_ids)), 'n_duplicate_file_paths': int(len(duplicate_paths)),
        'duplicate_summary': duplicate_summary, 'warnings': warnings,
        'interpretation': 'This audit describes metadata completeness and sample composition. It does not remove confounds or establish that groups are comparable. Cross-tabs are descriptive; use a pre-specified statistical model and adequate sample size for adjusted inference.'
    }
    (out / 'metadata_audit.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    _write_report(out, report)
    return report


def _write_report(out: Path, report: dict) -> None:
    warnings = ''.join(f'<li>{w}</li>' for w in report['warnings']) or '<li>No structural warnings detected. This does not establish representativeness.</li>'
    html = f'''<!doctype html><html lang="en"><meta charset="utf-8"><title>Aesthetic Lab metadata audit</title>
    <style>body{{font:16px/1.5 system-ui,sans-serif;max-width:950px;margin:40px auto;padding:0 20px;color:#222}}.note{{padding:14px;background:#f2f2f2}}</style>
    <h1>Aesthetic Lab — metadata and composition audit</h1><p>Rows: <b>{report['n_rows']}</b> · Aesthetic labels: <b>{report['n_aesthetics']}</b></p>
    <h2>Warnings</h2><ul>{warnings}</ul><h2>Interpretation</h2><p class="note">{report['interpretation']}</p>
    <h2>Files</h2><ul><li>metadata_completeness.csv</li><li>composition_long.csv</li><li>composition_aesthetic_by_*.csv</li><li>metadata_audit.json</li></ul></html>'''
    (out/'metadata_audit.html').write_text(html, encoding='utf-8')
