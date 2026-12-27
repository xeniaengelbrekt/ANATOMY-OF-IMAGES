# Aesthetic Lab — технический прототип

Инструмент для воспроизводимого извлечения низкоуровневых и структурных визуальных признаков из корпуса изображений интернет-эстетик.

## Научные ограничения

Программа измеряет свойства цифровых изображений. Она **не** измеряет субъективную сложность, эмоциональность, странность, красоту, ностальгию или переживание лиминальности. Энтропия пиксельных значений не тождественна психологической неопределённости. Показатели ниже — операциональные характеристики изображения, а не психологические конструкты.

## Быстрый старт

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\\Scripts\\activate
pip install -e .[dev]
```

Положите изображения в папки по эстетикам (или в одну папку; тогда эстетика берётся из CSV):

```text
images/
  cottagecore/CC_001.jpg
  goblincore/GC_001.png
```

Запуск:

```bash
aesthetic-lab analyze --images ./images --out ./results
```

Можно передать CSV с метаданными, содержащий столбцы `image_id`, `aesthetic`, `file_path`:

```bash
aesthetic-lab analyze --images ./images --metadata metadata.csv --out ./results
```

Результаты:
- `image_features.csv` — одна строка на изображение;
- `quality_control.csv` — ошибки чтения, размеры, хеши и возможные дубликаты;
- `run_manifest.json` — параметры запуска и версии библиотек.

## Реализованные группы признаков (v0.1)

- Геометрия: ширина, высота, соотношение сторон, число пикселей.
- Цвет: средние и стандартные отклонения RGB, насыщенность и яркость; круговое среднее оттенка и концентрация оттенков с весом по насыщенности; цветность Hasler–Süsstrunk. Для почти ахроматических изображений средний оттенок не определён и записывается как NaN.
- Распределение интенсивности: энтропия яркости, энтропия каналов RGB.
- Текстура: GLCM contrast, dissimilarity, homogeneity, energy, correlation.
- Границы и резкость: плотность границ Canny, дисперсия лапласиана.
- Пространственная организация: энтропия распределения яркости по сетке 4×4, горизонтальная и вертикальная асимметрия отражения.
- Контроль: SHA-256 и perceptual difference hash для поиска точных и потенциально близких дубликатов.

Показатели чувствительны к размеру, сжатию, цветовой обработке и содержанию. До основного анализа следует проверить их устойчивость на пилотном наборе и зафиксировать протокол предобработки.

## Проверка чувствительности признаков (v0.2)

В ходе аудита исправлены две методические ошибки первой версии: среднее значение Hue заменено круговой статистикой (Hue цикличен), а показатель Hasler–Süsstrunk рассчитывается по знаковым opponent-colour разностям, как в исходной формуле.

Добавлена команда стресс-тестирования на контролируемых преобразованиях:

```bash
aesthetic-lab stability --images ./images --out ./stability
```

Она рассчитывает признаки для исходных изображений и для пяти вариантов: уменьшение до 75% размера, JPEG quality 85, небольшое изменение яркости (+5%), контраста (+5%) и насыщенности (+5%). Выходные файлы:
- `stability_values.csv` — значения признаков для каждой версии каждого изображения;
- `stability_summary.csv` — медиана и 95-й процентиль абсолютного изменения по признакам;
- `stability_errors.csv` — ошибки;
- `stability_manifest.json` — параметры и ограничения анализа.

Это анализ чувствительности к техническим преобразованиям, а не оценка психометрической надёжности. Величины изменений находятся в исходных шкалах признаков; их нельзя напрямую сравнивать между разными показателями.

## Следующие этапы

1. Расширить набор тестов устойчивости (разрешение, JPEG, цветовые преобразования) и оценить зависимость результатов от контента.
2. Добавить более содержательные пространственные признаки: композиционную асимметрию, распределение локального контраста и многомасштабную структуру.
3. Добавить диагностические графики и отчёт по корпусу.
4. Отдельным модулем подключить saliency/сегментацию, фиксируя модель, веса и версию.
5. Проверять межкатегориальные сравнения только после аудита происхождения, состава корпуса и дубликатов.

## Структура

`src/aesthetic_lab/` — исходный код; `tests/` — тесты; `examples/` — шаблон метаданных.

## Version 0.3.0 — spatial organization and diagnostic maps

This version adds descriptive spatial summaries:
- region-wise edge density, local contrast and mean luminance at 2×2 and 4×4 grids (means, dispersion and coefficient of variation);
- edge density after resampling to 64, 128 and 256 pixel square scales;
- center-versus-periphery mean luminance difference using a centered ellipse;
- per-image diagnostic triptychs in `diagnostic_maps/` (luminance, Canny edges, local contrast).

These are image-structure descriptors, not estimates of gaze, attention, saliency or subjective experience. Grid summaries depend on image framing and aspect ratio; scale-specific edge densities depend on resampling and should be treated as operational measures rather than scale-invariant properties. Diagnostic maps are intended for quality inspection, not as ground-truth annotations.

The local-contrast map uses a neighborhood whose size is tied to the processed image dimensions. All preprocessing and map parameters should be reported with analyses. Version 0.3.0 is a development release; conduct perturbation and corpus-specific validation before inferential comparisons.

## Version 0.4.0 — exploratory corpus analysis

After running `analyze`, summarize the resulting feature table:

```bash
aesthetic-lab corpus --features ./results/image_features.csv --out ./corpus_report
```

The command creates:
- `aesthetic_feature_profiles.csv` — group-wise count, mean, SD and median for each numeric feature;
- `aesthetic_sample_sizes.csv` — image counts per category;
- `aesthetic_profiles_z.csv` and `aesthetic_profiles_heatmap.png` — relative standardized profiles of category means;
- `feature_spearman_correlations.csv` and `feature_correlation_heatmap.png` — exploratory rank correlations between features;
- `feature_missingness.csv` — missing-value fractions;
- `pca_scores.csv`, `pca_loadings.csv`, `pca_explained_variance.csv`, `pca_scatter.png` — exploratory PCA using column-wise standardization and median imputation;
- `analysis_manifest.json` and `report.html` — parameters, limitations and a self-contained local report with linked image files.

PCA and profile plots are descriptive. They do not establish inferential differences, category validity or causal structure. Median imputation is used only for exploratory PCA; original feature values remain untouched. Group means should not be interpreted without considering sample size, within-group dispersion, platform/source, content composition, duplicate images and provenance.


## Version 0.5.0 — metadata and sample-composition audit

Run a metadata audit before comparing aesthetic categories:

```bash
aesthetic-lab audit --metadata ./metadata.csv --out ./metadata_audit
# optionally include quality-control results to detect exact duplicates across labels
aesthetic-lab audit --metadata ./metadata.csv --qc ./results/quality_control.csv --out ./metadata_audit
```

The audit reports required/recommended metadata completeness, duplicate image IDs and paths, and cross-tabulations of aesthetic label by platform, image type, source-label status, people, natural objects, space type and review status. It flags exact duplicates that appear under different aesthetic labels when a QC file is supplied. These are descriptive diagnostics only: the audit does not automatically delete rows, balance groups, adjust confounding, or validate annotations. Near-duplicate dHash candidates still require manual review.


## v0.6.0 — exploratory adjusted models

Join extracted image features to the metadata table by `image_id`, then fit per-feature OLS models with HC3 robust standard errors and omnibus Wald tests for the aesthetic term:

```bash
aesthetic-lab model --features ./results/image_features.csv --metadata ./metadata.csv --out ./model_results
```

Default adjustment candidates: `platform,image_type,people,natural_objects,space_type`. Override with `--covariates`. A covariate is skipped if it has fewer than two levels or any level with fewer than three observations. Results include Benjamini–Hochberg FDR q-values across successfully fitted feature tests. Models are exploratory adjusted associations, not causal estimates. Decide in advance whether each covariate is a confounder, a component/mediator of the aesthetic, or a selection variable; indiscriminate adjustment can distort the estimand. Complete-case models may represent a different subset of the corpus.

## v0.7.0 — robust pairwise contrasts

The `model` command now also writes `adjusted_pairwise_contrasts.csv`. Pairwise
contrasts are differences between model-based marginal means, standardized over
the observed covariate distribution in the complete-case model sample. They use
the fitted HC3 covariance estimator and report 95% confidence intervals. Two
Benjamini–Hochberg adjustments are provided: within each feature and across all
pairwise contrasts in the run. These are exploratory adjusted associations, not
causal effects. The marginal-mean estimand is conditional on the observed
covariate distribution and the specified model.


## v0.8.0 — stratified bootstrap sensitivity

New command `bootstrap` estimates image-level resampling uncertainty for adjusted pairwise aesthetic contrasts. Images are resampled with replacement **within each aesthetic stratum**, preserving observed group sizes. The model is refitted in every replicate and adjusted marginal means are standardized over that replicate's observed covariate distribution.

```bash
aesthetic-lab bootstrap \
  --features ./results/image_features.csv \
  --metadata ./metadata.csv \
  --out ./bootstrap_results \
  --n-boot 1000 \
  --seed 20261227
```

Outputs: `bootstrap_pairwise_contrasts.csv`, `bootstrap_feature_status.csv`, and `bootstrap_manifest.json`. The manifest records the seed, requested and used covariates, and interpretation limits. The bootstrap intervals quantify uncertainty conditional on the observed corpus strata and model; they do not correct platform/source selection bias, establish causal effects, or generalize beyond the sampling frame. The standardized contrast divides the bootstrap mean contrast by the original-model residual standard deviation and should be treated as a descriptive standardized effect, not a universal effect size.

## v0.9.0 — Integrated research report

The new `report` command assembles outputs already produced by `analyze`, `corpus`, `model`, and `bootstrap` into a navigable HTML research report. It creates a pairwise contrast forest plot and a derived table with residual-SD-standardized contrasts when the model output contains residual standard deviations. Missing outputs are explicitly reported; the report never fabricates results or refits models.

```bash
aesthetic-lab report --results ./results --out ./research_report
```

The report is an assembly and audit layer, not a substitute for checking model assumptions, the sampling design, or the role of covariates. It does not interpret exploratory PCA as inferential evidence.

Tests: `pytest -q` (11 passed in the development environment).


## Semantic module (v1.0.0)

Optional CLIP image embeddings are available separately from low-level image features. Install with `pip install -e ".[semantic]"`. The first run downloads the selected pretrained model unless it is already cached. Example:

```bash
aesthetic-lab semantic --images ./images --metadata ./metadata.csv --out ./semantic_results --model openai/clip-vit-base-patch32
```

Outputs: `semantic_embeddings.npy`, `semantic_index.csv`, `semantic_pairwise_similarity.csv`, `semantic_within_group_summary.csv`, `semantic_errors.csv`, and `semantic_manifest.json`. CLIP cosine similarity is model-dependent and must not be interpreted as human-rated semantic similarity or as proof of aesthetic identity. For large corpora, pairwise similarity output grows quadratically (N*(N-1)/2); run on a pilot subset first.


## Version 1.2.0 — cross-modal geometry

After running `analyze` and `semantic`, compare low-level image-feature geometry with CLIP image-embedding geometry:

```bash
aesthetic-lab crossmodal \
  --features ./results/image_features.csv \
  --semantic-index ./semantic_results/semantic_index.csv \
  --embeddings ./semantic_results/semantic_embeddings.npy \
  --out ./crossmodal_results
```

The module intersects records by unique `image_id`, z-scores numeric low-level features, computes Euclidean distances in that standardized feature space, and compares them with cosine similarity between L2-normalized CLIP embeddings. It reports a descriptive Spearman association across image pairs, plus per-image nearest neighbors in both spaces and cases where the nearest-neighbor identity differs.

Outputs:
- `crossmodal_pair_distances.csv` — analyzed image pairs and both distance/similarity measures;
- `crossmodal_nearest_neighbors.csv` — nearest neighbor under each representation;
- `crossmodal_summary.json` and `crossmodal_manifest.json` — summary, parameters and limitations.

Important: pairs are statistically dependent because each image appears in many pairs. The reported Spearman p-value is descriptive and is **not** a valid independent-pairs inferential test. The low-level Euclidean metric depends on the selected features, missing-value median imputation, and z-scoring. This module is a diagnostic comparison of two model spaces, not a measure of human perception or aesthetic identity.
