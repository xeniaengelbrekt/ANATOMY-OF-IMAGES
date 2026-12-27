from __future__ import annotations
import json
from pathlib import Path
from datetime import datetime, timezone
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


def _read(path: Path):
    try:
        return pd.read_csv(path) if path.exists() else None
    except Exception:
        return None


def build_research_report(results_dir: str, out_dir: str, title: str = 'Aesthetic Lab — корпусный анализ') -> dict:
    """Assemble existing pipeline outputs into a navigable report; never refits models."""
    src, out = Path(results_dir), Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    files = {
        'features': _read(src/'image_features.csv'),
        'qc': _read(src/'quality_control.csv'),
        'audit': _read(src/'metadata_audit_summary.csv'),
        'models': _read(src/'adjusted_feature_models.csv'),
        'pairs': _read(src/'adjusted_pairwise_contrasts.csv'),
        'bootstrap': _read(src/'bootstrap_pairwise_contrasts.csv'),
        'correlations': _read(src/'feature_spearman_correlations.csv'),
        'pca': _read(src/'pca_explained_variance.csv'),
    }
    manifest_files = [src/'run_manifest.json', src/'analysis_manifest.json', src/'model_manifest.json', src/'bootstrap_manifest.json']
    manifests = {}
    for p in manifest_files:
        if p.exists():
            try: manifests[p.name] = json.loads(p.read_text(encoding='utf-8'))
            except Exception: manifests[p.name] = {'warning':'Could not parse manifest'}
    # Add standardized effect sizes using the residual SD when model metadata allows it.
    if files['pairs'] is not None and not files['pairs'].empty:
        pairs = files['pairs'].copy()
        if files['models'] is not None and {'feature','residual_sd'} <= set(files['models'].columns):
            pairs = pairs.merge(files['models'][['feature','residual_sd']], on='feature', how='left')
            pairs['standardized_difference_residual_sd'] = pairs['difference_a_minus_b'] / pairs['residual_sd'].replace(0, np.nan)
        pairs.to_csv(out/'report_pairwise_effects.csv', index=False)
        plot = pairs[pairs.get('status', pd.Series('ok', index=pairs.index)).eq('ok')].copy()
        if len(plot):
            plot['label'] = plot['feature'].astype(str)+' · '+plot['aesthetic_a'].astype(str)+' − '+plot['aesthetic_b'].astype(str)
            plot = plot.head(40).iloc[::-1]
            fig_h = max(4, min(18, .32*len(plot)+1.5))
            fig, ax = plt.subplots(figsize=(10, fig_h))
            y = np.arange(len(plot))
            effects = plot['difference_a_minus_b'].to_numpy(dtype=float)
            lower_errors = (plot['difference_a_minus_b'] - plot['ci95_low']).to_numpy(dtype=float)
            upper_errors = (plot['ci95_high'] - plot['difference_a_minus_b']).to_numpy(dtype=float)
            ax.errorbar(effects, y,
                        xerr=np.vstack((lower_errors, upper_errors)),
                        fmt='o', capsize=2)
            ax.axvline(0, linewidth=1)
            ax.set_yticks(y); ax.set_yticklabels(plot['label'], fontsize=8)
            ax.set_xlabel('Скорректированная разность (A − B)')
            ax.set_title('Попарные контрасты: первые 40 строк')
            fig.tight_layout(); fig.savefig(out/'pairwise_forest.png', dpi=160); plt.close(fig)
    sections=[]
    def section(name, df, note=''):
        if df is None: return
        preview=df.head(30).to_html(index=False, escape=True)
        sections.append(f'<section><h2>{name}</h2><p>{note}</p>{preview}</section>')
    section('Контроль качества', files['qc'], 'Сводка файлов и ошибок, если она присутствует в исходной папке.')
    section('Модели по признакам', files['models'], 'Омнибусные тесты эстетической категории; интерпретация зависит от спецификации и полноты метаданных.')
    section('Попарные контрасты', files['pairs'], 'Скорректированные ассоциации, не причинные эффекты.')
    section('Bootstrap', files['bootstrap'], 'Условная неопределённость при повторной выборке изображений внутри категорий.')
    section('PCA — объяснённая дисперсия', files['pca'], 'Разведочная проекция; не является тестом различий между эстетиками.')
    section('Корреляции признаков', files['correlations'], 'Используется для выявления потенциально избыточных показателей.')
    if (out/'pairwise_forest.png').exists():
        sections.insert(0, '<section><h2>График попарных различий</h2><img style="max-width:100%" src="pairwise_forest.png"></section>')
    warnings=[]
    if files['features'] is None: warnings.append('Не найден image_features.csv: отчёт не содержит описания извлечённых признаков.')
    if files['models'] is None: warnings.append('Не найдены adjusted_feature_models.csv: статистические модели ещё не запускались или результаты находятся в другой папке.')
    if files['pairs'] is None: warnings.append('Не найдены adjusted_pairwise_contrasts.csv.')
    warning_html=''.join(f'<li>{w}</li>' for w in warnings) or '<li>Автоматических предупреждений о недостающих файлах нет.</li>'
    html=f'''<!doctype html><html lang="ru"><meta charset="utf-8"><title>{title}</title><style>body{{font:15px/1.5 system-ui;max-width:1200px;margin:32px auto;padding:0 20px;color:#222}}table{{border-collapse:collapse;font-size:12px;display:block;overflow-x:auto}}td,th{{border:1px solid #ccc;padding:5px}}h1,h2{{line-height:1.2}}section{{margin:30px 0}}li{{margin:6px 0}}.note{{background:#f4f4f4;padding:12px}}</style><h1>{title}</h1><p>Сформировано: {datetime.now(timezone.utc).isoformat()}</p><div class="note"><b>Важно.</b> Этот документ собирает уже рассчитанные результаты и не запускает повторное моделирование. Отсутствие таблицы означает, что соответствующий этап не запускался либо его результаты не находятся в указанной папке. Все выводы описывают данный корпус и выбранные модели.</div><h2>Проверка полноты</h2><ul>{warning_html}</ul>{''.join(sections)}<h2>Манифесты запусков</h2><pre>{json.dumps(manifests,ensure_ascii=False,indent=2)}</pre></html>'''
    (out/'research_report.html').write_text(html, encoding='utf-8')
    summary={'created_utc':datetime.now(timezone.utc).isoformat(),'source_dir':str(src),'output_dir':str(out),
             'available_outputs':[k for k,v in files.items() if v is not None], 'warnings':warnings,
             'note':'Report assembly only; no models were refit and no missing results were inferred.'}
    (out/'research_report_manifest.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    return summary
