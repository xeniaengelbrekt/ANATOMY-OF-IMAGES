from __future__ import annotations
import json, platform
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from patsy import build_design_matrices
from itertools import combinations

DEFAULT_COVARIATES = ['platform', 'image_type', 'people', 'natural_objects', 'space_type']
NON_FEATURES = {'image_id','aesthetic','file_path','difference_hash','width_original','height_original','width_processed','height_processed','pixel_count_original'}

def run_adjusted_analysis(features_path: str, metadata_path: str, out_dir: str,
                          covariates: list[str] | None = None, min_n: int = 20) -> dict:
    """Exploratory per-feature OLS with HC3 robust SE and omnibus aesthetic term tests.

    This is not a causal model. Covariates are selected explicitly and sparse levels are
    excluded from adjustment rather than silently pooled.
    """
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    feat = pd.read_csv(features_path)
    meta = pd.read_csv(metadata_path)
    if 'image_id' not in feat or 'image_id' not in meta:
        raise ValueError("Both inputs must contain 'image_id'")
    if 'aesthetic' not in meta:
        raise ValueError("Metadata must contain 'aesthetic'")
    df = feat.merge(meta, on='image_id', how='inner', suffixes=('', '_meta'), validate='one_to_one')
    df['aesthetic'] = df['aesthetic'].astype('string').str.strip()
    df = df[df['aesthetic'].notna() & df['aesthetic'].ne('')].copy()
    if df['aesthetic'].nunique() < 2:
        raise ValueError('At least two labeled aesthetics are required')
    covariates = DEFAULT_COVARIATES if covariates is None else covariates
    used_cov = []
    cov_notes = []
    for c in covariates:
        if c not in df.columns:
            cov_notes.append(f'{c}: absent; not adjusted')
            continue
        vals = df[c].astype('string').str.strip()
        counts = vals.dropna().value_counts()
        # Avoid unstable dummy parameters from very sparse categories.
        if len(counts) < 2 or (counts < 3).any():
            cov_notes.append(f'{c}: fewer than two usable levels or a level with n<3; not adjusted')
            continue
        used_cov.append(c)
    numeric = [c for c in feat.columns if c not in NON_FEATURES and pd.api.types.is_numeric_dtype(feat[c])]
    results=[]
    pairwise_results=[]
    for feature in numeric:
        cols=[feature,'aesthetic']+used_cov
        d=df[cols].replace([np.inf,-np.inf],np.nan).dropna()
        if len(d)<min_n or d['aesthetic'].nunique()<2:
            results.append({'feature':feature,'n':len(d),'status':'skipped_insufficient_data'})
            continue
        # Require at least 3 observations per aesthetic in the actual model subset.
        if (d['aesthetic'].value_counts()<3).any():
            results.append({'feature':feature,'n':len(d),'status':'skipped_sparse_aesthetic'})
            continue
        formula = f'Q("{feature}") ~ C(aesthetic)' + ''.join(f' + C(Q("{c}"))' for c in used_cov)
        try:
            fit=smf.ols(formula, data=d).fit(cov_type='HC3')
            term=fit.wald_test_terms(skip_single=False, scalar=True).table
            row=term.loc['C(aesthetic)']
            results.append({'feature':feature,'n':int(fit.nobs),'status':'ok','aesthetic_wald_stat':float(np.asarray(row['statistic']).squeeze()),
                'aesthetic_df':float(row['df_constraint']),'aesthetic_p':float(row['pvalue']),
                'r_squared':float(fit.rsquared),'adjusted_r_squared':float(fit.rsquared_adj),
                'residual_df':float(fit.df_resid),'residual_sd':float(np.sqrt(fit.mse_resid))})
            # Marginal means standardized over the same observed covariate distribution.
            design_info = fit.model.data.design_info
            aesthetics = sorted(d['aesthetic'].astype(str).unique())
            means = {}
            for level in aesthetics:
                counterfactual = d.copy()
                counterfactual['aesthetic'] = level
                matrix = np.asarray(build_design_matrices([design_info], counterfactual)[0])
                means[level] = matrix.mean(axis=0)
            for a, b in combinations(aesthetics, 2):
                contrast = means[a] - means[b]
                test = fit.t_test(contrast)
                estimate = float(np.asarray(test.effect).squeeze())
                se = float(np.asarray(test.sd).squeeze())
                ci = np.asarray(test.conf_int()).reshape(-1, 2)[0]
                pairwise_results.append({'feature':feature,'aesthetic_a':a,'aesthetic_b':b,
                    'difference_a_minus_b':estimate,'std_error':se,'ci95_low':float(ci[0]),
                    'ci95_high':float(ci[1]),'p_value':float(np.asarray(test.pvalue).squeeze()),
                    'n':int(fit.nobs),'status':'ok'})
        except Exception as e:
            results.append({'feature':feature,'n':len(d),'status':'model_error','error':str(e)[:300]})
    res=pd.DataFrame(results)
    ok=res['status'].eq('ok') if len(res) else pd.Series(dtype=bool)
    if ok.any():
        # Benjamini-Hochberg FDR across the tested features.
        p=res.loc[ok,'aesthetic_p'].to_numpy(); order=np.argsort(p); ranked=p[order]
        q=np.minimum.accumulate((ranked*len(p)/np.arange(1,len(p)+1))[::-1])[::-1]
        q=np.clip(q,0,1); qvals=np.empty_like(q); qvals[order]=q
        res.loc[ok,'aesthetic_q_BH']=qvals
    res.to_csv(out/'adjusted_feature_models.csv',index=False)
    pairwise = pd.DataFrame(pairwise_results)
    if len(pairwise):
        # Two complementary FDR summaries: within each feature and across all contrasts.
        pairwise['q_BH_within_feature'] = pairwise.groupby('feature')['p_value'].transform(_bh_adjust)
        pairwise['q_BH_all_contrasts'] = _bh_adjust(pairwise['p_value'].to_numpy())
    pairwise.to_csv(out/'adjusted_pairwise_contrasts.csv',index=False)
    counts=df.groupby('aesthetic').size().rename('n_images').reset_index()
    counts.to_csv(out/'model_sample_sizes.csv',index=False)
    manifest={'created_utc':datetime.now(timezone.utc).isoformat(),'n_joined_images':int(len(df)),
      'aesthetics':{str(k):int(v) for k,v in df['aesthetic'].value_counts().items()},
      'features_tested':int(len(numeric)),'pairwise_contrasts':int(len(pairwise)),'pairwise_method':'HC3 robust t contrasts of marginal means standardized over the observed covariate distribution','covariates_requested':covariates,'covariates_used':used_cov,
      'covariate_notes':cov_notes,'minimum_complete_case_n':min_n,'standard_errors':'HC3 heteroskedasticity-robust',
      'multiple_testing':'Benjamini-Hochberg FDR across successfully fitted feature-level omnibus tests',
      'interpretation':'Exploratory adjusted associations, not causal effects. Covariate adjustment can remove meaningful parts of an aesthetic or introduce bias; justify the causal/measurement role of each covariate before confirmatory use. Complete-case analysis may change sample composition.'}
    (out/'model_manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
    _write_report(out,manifest,res)
    return manifest

def _bh_adjust(p_values):
    p = np.asarray(p_values, dtype=float)
    if not len(p): return p
    order = np.argsort(p); ranked = p[order]
    adjusted = np.minimum.accumulate((ranked * len(p) / np.arange(1, len(p)+1))[::-1])[::-1]
    result = np.empty_like(adjusted); result[order] = np.clip(adjusted, 0, 1)
    return result

def _write_report(out, manifest, results):
    rows=results.head(30).to_html(index=False,escape=True) if len(results) else '<p>No results</p>'
    notes=''.join(f'<li>{x}</li>' for x in manifest['covariate_notes']) or '<li>None</li>'
    html=f'''<!doctype html><html lang="en"><meta charset="utf-8"><title>Aesthetic Lab adjusted models</title><style>body{{font:15px/1.5 system-ui;max-width:1100px;margin:32px auto;padding:0 18px}}table{{border-collapse:collapse;font-size:12px}}td,th{{border:1px solid #ccc;padding:4px}}</style><h1>Adjusted feature models</h1><p>Images: {manifest['n_joined_images']} · Features: {manifest['features_tested']}</p><p>Covariates used: {', '.join(manifest['covariates_used']) or 'none'}</p><ul>{notes}</ul><p>{manifest['interpretation']}</p>{rows}</html>'''
    (out/'adjusted_models.html').write_text(html,encoding='utf-8')


def run_bootstrap_sensitivity(features_path: str, metadata_path: str, out_dir: str,
                              covariates: list[str] | None = None, n_boot: int = 500,
                              seed: int = 20261227, min_n: int = 20) -> dict:
    """Stratified image-level bootstrap for adjusted pairwise mean differences.

    Resamples images with replacement within each aesthetic, preserving group sizes.
    This quantifies corpus-sampling uncertainty conditional on the observed strata and
    specified model; it does not address platform/source sampling or causal effects.
    """
    if n_boot < 50:
        raise ValueError('n_boot must be at least 50 for a minimally useful interval')
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    feat = pd.read_csv(features_path); meta = pd.read_csv(metadata_path)
    if 'image_id' not in feat or 'image_id' not in meta or 'aesthetic' not in meta:
        raise ValueError("Both inputs need image_id and metadata needs aesthetic")
    df = feat.merge(meta, on='image_id', how='inner', validate='one_to_one')
    df['aesthetic'] = df['aesthetic'].astype('string').str.strip()
    df = df[df.aesthetic.notna() & df.aesthetic.ne('')].copy()
    covariates = DEFAULT_COVARIATES if covariates is None else covariates
    used_cov=[]
    for c in covariates:
        if c in df.columns:
            vals=df[c].astype('string').str.strip(); counts=vals.dropna().value_counts()
            if len(counts)>=2 and (counts>=3).all(): used_cov.append(c)
    numeric=[c for c in feat.columns if c not in NON_FEATURES and pd.api.types.is_numeric_dtype(feat[c])]
    rng=np.random.default_rng(seed); rows=[]; summary=[]
    for feature in numeric:
        cols=[feature,'aesthetic']+used_cov
        d=df[cols].replace([np.inf,-np.inf],np.nan).dropna().copy()
        if len(d)<min_n or d.aesthetic.nunique()<2 or (d.aesthetic.value_counts()<3).any():
            summary.append({'feature':feature,'status':'skipped_insufficient_data','n':len(d)}); continue
        formula=f'Q("{feature}") ~ C(aesthetic)'+''.join(f' + C(Q("{c}"))' for c in used_cov)
        levels=sorted(d.aesthetic.astype(str).unique())
        groups={k:d[d.aesthetic.astype(str)==k] for k in levels}
        draws={}
        for b in range(n_boot):
            sample=pd.concat([g.iloc[rng.integers(0,len(g),len(g))] for g in groups.values()],ignore_index=True)
            try:
                fit=smf.ols(formula,data=sample).fit()
                di=fit.model.data.design_info
                mm={}
                for level in levels:
                    cf=sample.copy(); cf['aesthetic']=level
                    mat=np.asarray(build_design_matrices([di],cf)[0]); mm[level]=mat.mean(axis=0)
                for a,blev in combinations(levels,2):
                    est=float(np.asarray(fit.params).dot(mm[a]-mm[blev]))
                    draws.setdefault((a,blev),[]).append(est)
            except Exception:
                continue
        for (a,b),vals in draws.items():
            arr=np.asarray(vals,float)
            if len(arr)<max(30,int(n_boot*.6)):
                rows.append({'feature':feature,'aesthetic_a':a,'aesthetic_b':b,'n_boot_valid':len(arr),'status':'unstable_bootstrap'}); continue
            # Standardized effect uses pooled residual SD from the original fitted model.
            base=smf.ols(formula,data=d).fit()
            sd=float(np.sqrt(base.mse_resid))
            rows.append({'feature':feature,'aesthetic_a':a,'aesthetic_b':b,
                         'difference_a_minus_b_boot_median':float(np.median(arr)),
                         'bootstrap_ci95_low':float(np.quantile(arr,.025)),
                         'bootstrap_ci95_high':float(np.quantile(arr,.975)),
                         'standardized_difference_residual_sd':float(np.mean(arr)/sd) if sd>0 else np.nan,
                         'n_boot_valid':len(arr),'n_boot_requested':n_boot,'status':'ok'})
        summary.append({'feature':feature,'status':'ok' if draws else 'bootstrap_failed','n':len(d),'valid_contrasts':len(draws)})
    pd.DataFrame(rows).to_csv(out/'bootstrap_pairwise_contrasts.csv',index=False)
    pd.DataFrame(summary).to_csv(out/'bootstrap_feature_status.csv',index=False)
    manifest={'created_utc':datetime.now(timezone.utc).isoformat(),'n_joined_images':len(df),'n_boot':n_boot,'seed':seed,
              'covariates_requested':covariates,'covariates_used':used_cov,'features_tested':len(numeric),
              'resampling':'image-level stratified bootstrap within aesthetic; group sizes preserved',
              'interpretation':'Intervals quantify resampling uncertainty conditional on observed aesthetic strata and model. They do not correct source/platform selection bias or establish causal effects. Standardized differences divide adjusted mean contrast by original-model residual SD.'}
    (out/'bootstrap_manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
    return manifest
