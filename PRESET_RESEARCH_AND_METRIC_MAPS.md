# ANATOMY OF IMAGES — Preset Research & Metric Maps

**Status:** research draft for product and UX decisions  
**Date:** 2026-12-27  
**Scope:** first public set of analysis presets; classical, interpretable image descriptors only.  
**Related documents:** `METRIC_PASSPORTS.md`, `ANATOMY_OF_IMAGES_PRODUCT_SPEC.md`, `DEVELOPMENT_BACKLOG.md`.

---

## 1. Executive decision

Recommend **four visible analysis presets**, not five:

1. **Общий профиль** — broad first-pass description of an image.
2. **Цвет и тон** — chromatic and tonal distribution.
3. **Текстура и детализация** — local variation, texture and edge structure.
4. **Пространственная организация** — where measured properties occur within the image.

A fifth item, **Аудит корпуса**, should be a dataset-quality workflow/tool rather than an analysis preset. Its purpose is different: it checks technical consistency and possible confounds across a collection, rather than describing one family of image properties. It can appear as an action when a user uploads multiple images or opens a dataset.

All presets are editable starting configurations, not standards, validated batteries, professional categories, or mutually exclusive modes. A user can add/remove metrics and adjust parameters. The interface should state the question each preset helps answer, show the selected metrics before running, and explain what the outputs cannot establish.

### Why four

The four presets represent distinct analytical questions and measurement families. A separate corpus-audit preset would make the choice more confusing because it is a quality-control procedure, not a fifth image-property domain. It belongs in the workflow after upload and before interpretation/comparison.

---

## 2. Research basis and selection principles

### 2.1 Main reference: Aesthetics Toolbox (Redies et al., 2025)

Redies et al. describe an open toolbox for quantitative image properties in visual-aesthetics research. It includes image dimensions, lightness and colour statistics, complexity, symmetry, balance, Fourier-spectrum properties, fractal dimension, self-similarity and entropy measures. The paper is particularly relevant because it discusses operational definitions, original implementations, preprocessing and comparability.

The paper makes several points that directly affect our design:

- Image size and aspect ratio need explicit definitions; different studies use different conventions.
- Many complexity measures depend on image resolution. Comparisons require controlled or at least documented image sizes.
- Changing aspect ratio can distort image content and should not be used as an innocuous normalization step.
- Colour properties depend on the colour model and profile. RGB, HSV and CIELAB describe different representations.
- RMS contrast can be operationalized as the standard deviation of CIELAB lightness (L*); a generic grayscale standard deviation is not the same measure.
- Lightness entropy, spatial homogeneity and edge-orientation entropy are distinct measures; the word “entropy” alone is underspecified.
- Their edge-density implementation uses a bank of oriented Gabor filters and is not equivalent to our current Canny edge-pixel proportion.
- The toolbox explicitly warns that preprocessing and image size affect results and that scripts should be aligned with original implementations for comparability.

**Product consequence:** borrow the discipline of explicit metric definitions and parameter provenance, not necessarily every metric or implementation. Do not label our current Canny proportion as the Aesthetics Toolbox's Gabor edge density or call our grayscale histogram entropy “CIELAB lightness entropy”.

Primary source:
- Redies, C., et al. (2025). *A toolbox for calculating quantitative image properties in aesthetics research*. Behavior Research Methods. https://doi.org/10.3758/s13428-025-02632-3
- Open full text: https://pmc.ncbi.nlm.nih.gov/articles/PMC11909096/
- Project: https://github.com/RBartho/Aesthetics-Toolbox

### 2.2 Foundational methods

**Texture / GLCM**
- Haralick, R. M., Shanmugam, K., & Dinstein, I. (1973). *Textural Features for Image Classification*. IEEE Transactions on Systems, Man, and Cybernetics, SMC-3(6), 610–621. https://doi.org/10.1109/TSMC.1973.4309314
- GLCM features describe gray-tone spatial dependencies. Their values depend on quantization, pixel distances, directions, symmetry and aggregation. A single averaged value can hide directional differences.

**Edge detection**
- Canny, J. (1986). *A Computational Approach to Edge Detection*. IEEE Transactions on Pattern Analysis and Machine Intelligence, PAMI-8(6), 679–698. https://doi.org/10.1109/TPAMI.1986.4767851
- Canny is an edge detector, not a direct measure of semantic detail, visual importance, attention or complexity. Edge density is the proportion of pixels marked as edges under a specific parameterization.

**Colourfulness**
- Hasler, D., & Süsstrunk, S. E. (2003). *Measuring Colorfulness in Natural Images*. Proceedings of SPIE 5007, 87–95. https://doi.org/10.1117/12.477378
- The Hasler–Süsstrunk formula is a particular colourfulness descriptor. It is not equivalent to mean HSV saturation, perceived beauty, colour harmony or preference. Its domain and RGB assumptions must be documented.

**Contrast**
- Peli, E. (1990). *Contrast in complex images*. Journal of the Optical Society of America A, 7(10), 2032–2040. https://doi.org/10.1364/JOSAA.7.002032
- Contrast in complex images can vary spatially. A single global contrast number cannot describe all local contrast structure. For a standard global RMS contrast, use a clearly specified signal and colour/lightness space.

### 2.3 Implementation references

- scikit-image documentation: https://scikit-image.org/docs/stable/
  - GLCM: `graycomatrix`, `graycoprops`
  - colour conversions: `rgb2lab`, `rgb2gray`
  - edge detection: `feature.canny`
- ImageJ Analyze documentation: https://imagej.net/ij/docs/menus/analyze
  - useful practical reference for measurement selection, histograms and explicit RGB-to-brightness conversion choices.

These are implementation/documentation references, not substitutes for primary methodological papers.

### 2.4 Rules for including a metric in a preset

A metric belongs in a preset only if:
1. It answers the preset's stated question.
2. Its operational definition and parameters can be explained in plain language.
3. Its preprocessing requirements are compatible with the current pipeline or clearly marked as future work.
4. Its interpretation does not imply a psychological or semantic construct that was not measured.
5. It adds information not already represented by a near-duplicate measure, or the redundancy is educationally intentional.
6. It can be visualized or otherwise explained usefully, not merely added as another number.

---

## 3. Preset maps

## Preset 1 — Общий профиль

**User-facing question:** «Что можно сказать об основных формальных характеристиках этого изображения?»

**Purpose:** first-pass descriptive overview; useful when the user does not yet know which property to investigate.

**Included metrics in the initial configuration**

| Family | Metric | Current pipeline status | Interpretation / caution |
|---|---|---|---|
| Geometry | Original width, height, pixel count, aspect ratio | Implemented | Technical properties; aspect-ratio convention must be stated as width / height. |
| Colour | RGB means and standard deviations | Implemented | Channel statistics in normalized sRGB; not perceptually uniform. |
| Colour | HSV S and V means / standard deviations | Implemented | V is HSV value, not calibrated luminance; S is not colourfulness. |
| Colour | Hasler–Süsstrunk colourfulness | Implemented | Specific colourfulness formula; not harmony or preference. |
| Tone | Grayscale histogram entropy | Implemented | Entropy of the current grayscale signal; not spatial entropy, complexity or attention. |
| Texture | GLCM contrast | Implemented | Depends on quantization, distances, directions and averaging. |
| Edges | Canny edge density | Implemented | Fraction of edge pixels under sigma=1.0; not the Gabor edge-density metric. |
| Sharpness proxy | Laplacian variance | Implemented | Image-dependent focus/detail proxy; sensitive to resolution, noise and compression. |

**Visual outputs**
- image preview and technical metadata;
- RGB / grayscale histograms;
- compact colour summary;
- Canny edge map;
- concise metric cards with definitions available on demand.

**Do not include by default**
- all five GLCM properties (too much detail for an overview);
- all spatial-grid metrics;
- any global “complexity score”;
- inferred aesthetic or psychological labels.

**Why this composition:** it samples several different families while keeping the first result screen legible. The profile is a gateway, not an exhaustive audit.

---

## Preset 2 — Цвет и тон

**User-facing question:** «Как распределены цвета и светлота в изображении?»

**Purpose:** detailed description and comparison of chromatic and tonal properties.

**Core metrics**
1. RGB channel means and standard deviations.
2. RGB histograms.
3. HSV saturation (S) mean and standard deviation.
4. HSV value (V) mean and standard deviation.
5. Circular hue mean and concentration, with undefined hue direction for achromatic / near-zero-resultant cases.
6. Hasler–Süsstrunk colourfulness.
7. Grayscale histogram entropy, explicitly labelled as entropy of the pipeline's grayscale signal.
8. Spatial mean luminance by 2×2 and 4×4 grid as a basic spatial distribution descriptor.

**Recommended additions before calling this a mature colour preset**
- CIELAB L*, a*, b* means and standard deviations.
- RMS contrast defined as standard deviation of CIELAB L*.
- Optional hue histogram / hue entropy with a clear treatment of low-saturation pixels.
- Perceptual colour difference between images, using a specified CIEDE2000 implementation and reference conditions, only when comparison of colour appearance is the explicit task.

**Visual outputs**
- channel histograms;
- HSV hue/saturation distribution with low-saturation handling;
- CIELAB channel distributions (after implementation);
- colour palette / quantized colour distribution, explicitly described as a visualization rather than a perceptual taxonomy;
- spatial tone map and grid summaries.

**Important exclusions**
- Do not use RGB Euclidean distance as a perceptual colour difference.
- Do not call HSV V “brightness” without qualification; prefer “значение V” or explain the convention.
- Do not interpret colourfulness as emotional tone, mood, attractiveness or aesthetic quality.
- Do not compare images in different untracked ICC conditions.

**Implementation status:** core RGB/HSV/Hasler/grayscale measures exist. CIELAB and L*-based RMS contrast are not yet in the current pipeline and should be a priority for this preset.

---

## Preset 3 — Текстура и детализация

**User-facing question:** «Какие локальные структуры, перепады и текстурные характеристики присутствуют в изображении?»

**Purpose:** quantify texture, edge structure and local variation without collapsing them into a single “complexity” number.

**Core metrics**
1. GLCM contrast.
2. GLCM dissimilarity.
3. GLCM homogeneity.
4. GLCM energy.
5. GLCM correlation.
6. Canny edge density.
7. Laplacian variance.
8. Local contrast map and summary.
9. Multiscale Canny edge density at 64 / 128 / 256 px reference longest sides.

**Parameters that must be exposed in the metric passport**
- grayscale conversion;
- GLCM quantization (current pipeline: 64 levels, rounded after clipping);
- GLCM distances (current: 1 and 3 pixels);
- GLCM angles (current: 0°, 45°, 90°, 135°);
- symmetric and normalized settings;
- whether properties are averaged across distances and angles;
- Canny sigma and any thresholds;
- Laplacian kernel / boundary handling;
- local-contrast window and downsampling policy;
- image resize policy.

**Recommended additions for later research**
- Gabor filter bank responses, if we want a literature-aligned oriented edge / texture descriptor comparable in concept (not automatically identical) to the Aesthetics Toolbox.
- HOG / PHOG descriptors for gradient orientation and spatial structure.
- Fourier amplitude-spectrum descriptors, with carefully specified detrending, windowing and radial aggregation.
- Fractal dimension only after selecting one algorithm and testing it on synthetic controls and natural-image examples.

**Visual outputs**
- Canny edge map;
- local-contrast map;
- GLCM metric cards and parameter explanation;
- multiscale edge-density plot;
- optional orientation / frequency maps after those methods are implemented.

**Interpretive limits**
- GLCM values are not universal texture labels.
- Canny edge density is not visual attention or semantic detail.
- Laplacian variance is not an absolute image-quality score.
- High entropy does not necessarily mean high perceived complexity.
- Results can change with resolution and compression.

**Implementation status:** most core measures exist. Current GLCM values are averaged over the configured distances and angles; this is convenient for overview but hides directional structure. Consider exporting per-distance / per-angle values in a future version.

---

## Preset 4 — Пространственная организация

**User-facing question:** «Как измеряемые свойства распределены по разным областям изображения?»

**Purpose:** investigate spatial variation and coarse composition descriptors.

**Core metrics**
1. Regional mean luminance at 2×2 and 4×4 grids.
2. Regional edge-density mean / standard deviation / coefficient of variation at 2×2 and 4×4.
3. Regional local-contrast mean / standard deviation / coefficient of variation at 2×2 and 4×4.
4. 4×4 grid luminance entropy.
5. Horizontal mirror difference.
6. Vertical mirror difference.
7. Geometric center versus periphery mean grayscale signal and their difference.

**Recommended additions**
- Spatial colour distributions (e.g. CIELAB means per cell).
- RMS balance or centre-of-mass descriptors only with a precise formula and clear explanation of what is being weighted.
- Gradient orientation anisotropy / PHOG for more detailed spatial structure.
- Fourier anisotropy for directional regularity, after independent validation.

**Visual outputs**
- 2×2 and 4×4 grid overlay with per-cell values;
- heatmaps for luminance, edge density and local contrast;
- mirror-difference visualization;
- centre/periphery mask;
- side-by-side spatial profile comparison.

**Interpretive limits**
- A geometric centre is not a gaze location or attentional centre.
- Centre/periphery masks are geometric choices and depend on aspect ratio.
- Mirror difference is a pixelwise deviation from a reflected image, not a complete measure of compositional balance or aesthetic symmetry.
- Grid statistics depend on grid size, crop and aspect ratio. They describe coarse spatial organization only.

**Implementation status:** most basic metrics already exist. The current pipeline uses a central ellipse with radii tied to image dimensions for centre/periphery; this must be stated in the passport and visualization.

---

## 4. Corpus audit — separate workflow, not a fifth preset

**User-facing question:** «Насколько технически однороден мой набор изображений и какие различия стоит проверить до сравнения?»

Run automatically as a dataset check after multi-image upload, with a separate report.

**Checks already implemented**
- original dimensions and aspect ratios;
- exact duplicates (SHA-256);
- near-duplicate candidates (dHash; candidates require visual review);
- short-side resolution;
- mixed resize settings;
- embedded ICC profile handling / assumed sRGB provenance;
- basic per-image descriptors to help identify possible group imbalances.

**Potential future checks**
- file format and compression profile summaries;
- alpha-channel / transparency policy;
- colour-space/profile heterogeneity;
- resolution and aspect-ratio distribution by group;
- distribution of selected key descriptors by experimental group;
- user-defined acceptance thresholds, never presented as universal standards.

**Critical distinction:** the audit flags potential technical confounds; it does not certify that stimuli are psychologically equivalent or experimentally valid. Near-duplicate hash distance is only a candidate detector. A user must review flagged pairs.

---

## 5. Shared rules across presets

### 5.1 One metric passport, reused everywhere

Each metric should have one canonical passport reused in:
- preset selection preview;
- results and chart tooltips;
- metric library;
- educational step-by-step mode;
- exports and reproducibility manifest.

Passport fields:
- canonical name and short display name;
- measurement family;
- research question it helps answer;
- operational definition and formula;
- input signal / colour space;
- preprocessing;
- algorithm and implementation;
- all parameters and defaults;
- output unit and theoretical / observed range;
- interpretation;
- sensitivity to image size, compression, noise, crop, colour profile and other relevant transformations;
- limitations / invalid interpretations;
- primary source and implementation documentation;
- project validation status and version.

### 5.2 Keep four kinds of information separate

1. **File facts:** dimensions, format, embedded profile, file hash.
2. **Computed descriptors:** numeric results from the algorithm.
3. **User annotations:** group labels, stimulus category, manually defined regions, notes.
4. **Interpretation:** cautious explanation of what a descriptor means and does not mean.

Do not mix user annotations or interpretations into the raw feature values.

### 5.3 Comparison and statistics

- Two individual images: descriptive side-by-side comparison; do not report inferential p-values as if there were replicated observations.
- Two or more image groups: statistical method depends on the sampling and experimental design, independence / pairing, distribution and variance assumptions, and multiple comparisons.
- Pixels within a single image are not independent experimental observations for group-level inference. Treating them as such is pseudoreplication.
- Group comparisons should report sample size, estimate, uncertainty interval, effect size, method, assumptions and multiplicity correction where applicable—not only a p-value.
- The first implementation should prioritize descriptive distributions and visual comparisons. Inferential statistics require a separate design-aware specification.

### 5.4 Normalization and comparability

- Never silently crop images to a square or distort aspect ratio.
- Preserve original dimensions and processed dimensions.
- Every metric should declare whether it is resolution-dependent and which scale it uses.
- Any resize must be recorded in the manifest.
- Colour profile handling and alpha compositing policy must be recorded.
- Do not imply that one preprocessing policy is appropriate for every research question.

---

## 6. Current implementation mapping

The current feature pipeline is version **0.5.0**. Existing implementation is not equivalent to every literature method with a similar name.

| Current field / feature | Proposed home | Current status | Next methodological action |
|---|---|---|---|
| `width_original`, `height_original`, `pixel_count_original`, `aspect_ratio` | General / Corpus audit | Implemented | Clarify width/height convention and original vs processed dimensions in UI. |
| `r/g/b_mean`, `r/g/b_std`, channel entropy | General / Colour & tone | Implemented | Keep encoded sRGB basis explicit. |
| `s_mean`, `s_std`, `v_mean`, `v_std` | General / Colour & tone | Implemented | Explain HSV representation and V limitation. |
| `hue_circular_mean`, `hue_circular_concentration` | Colour & tone | Implemented | Explain undefined direction for low resultant / achromatic images. |
| `colorfulness_hasler` | General / Colour & tone | Implemented | Passport must retain formula and sRGB assumptions. |
| `gray_entropy` | General / Colour & tone / Texture | Implemented | Label as histogram entropy of pipeline grayscale signal. |
| `glcm_*` | General (contrast only) / Texture | Implemented | Expose parameter details; consider directional output. |
| `edge_density_canny` | General / Texture | Implemented | Never conflate with Gabor edge density. |
| `laplacian_variance` | General / Texture | Implemented | Present as a scale- and noise-sensitive proxy. |
| `spatial_*` | Spatial organization | Implemented | Visualize grid and explain cell aggregation. |
| `grid_luminance_entropy_4x4` | Spatial organization | Implemented | Explain that entropy is over 16 cell means, not pixel entropy. |
| `horizontal_mirror_difference`, `vertical_mirror_difference` | Spatial organization | Implemented | Explain pixelwise mirror difference. |
| `center_luminance_mean`, `periphery_luminance_mean`, `center_periphery_luminance_difference` | Spatial organization | Implemented | Show exact geometric ellipse mask. |
| `edge_density_scale_*` | Texture | Implemented | Explain that each scale is resized preserving aspect ratio. |
| SHA-256 / dHash | Corpus audit | Implemented | dHash is candidate-only; manual review required. |
| CIELAB / L* RMS contrast | Colour & tone | Not implemented | Add after tests against reference implementation. |
| Gabor / HOG / PHOG / Fourier descriptors | Texture / Spatial | Not implemented | Research and validate individually; do not add as a bundle. |

---

## 7. Recommended development sequence

### P0 — Product definition
1. Adopt the four-preset navigation.
2. Move corpus checks into the post-upload dataset audit.
3. Define each preset as editable configuration data, not duplicated feature code.
4. Add a visible metric preview before analysis.
5. Link every selected metric to its passport.

### P1 — Improve the colour preset
1. Add CIELAB conversion with explicit ICC-to-sRGB policy.
2. Add L*, a*, b* means and standard deviations.
3. Add RMS contrast on L*.
4. Validate outputs against an independent reference implementation and synthetic controls.
5. Add visualizations and sensitivity tests.

### P1 — Improve the texture preset
1. Preserve current GLCM parameters and add explicit UI documentation.
2. Consider returning per-distance / per-angle GLCM outputs in addition to the current aggregate.
3. Research Gabor and HOG/PHOG as distinct candidate descriptors.
4. Extend sensitivity analysis to curated natural images before making broad claims.

### P2 — Improve spatial analysis
1. Add per-cell colour summaries after CIELAB implementation.
2. Consider gradient-orientation anisotropy and balance measures only with exact operational definitions.
3. Test grid sensitivity and crop sensitivity on natural images.

### P2 — Dataset audit
1. Group-wise technical distribution report.
2. User-configurable acceptance criteria.
3. Export audit report with warnings and provenance.

### Out of scope for these presets
- automatic aesthetic-quality ratings;
- emotion / mood inference from image pixels;
- gaze or attention prediction;
- semantic image classification;
- a single universal “visual complexity” score;
- automatic declaration that experimental stimuli are equivalent.

---

## 8. Suggested home-screen copy

**Что вы хотите исследовать?**

- **Общий профиль** — получить обзор основных характеристик изображения.
- **Цвет и тон** — изучить цветовые и тональные распределения.
- **Текстура и детализация** — измерить локальную структуру, границы и текстурные свойства.
- **Пространственная организация** — посмотреть, как характеристики распределены по изображению.

Below the four cards:
- **Собрать собственный анализ** — выбрать метрики вручную.
- **Изучить метрики на своём изображении** — интерактивный образовательный маршрут.

After multi-image upload, offer:
- **Проверить корпус** — технический аудит набора изображений.

Each preset card should show no more than:
1. one sentence describing the question;
2. two or three example tasks;
3. a short expandable list of included metric families.

Do not show the full metric list on the home screen.

---

## 9. Research sources

1. Redies, C., et al. (2025). *A toolbox for calculating quantitative image properties in aesthetics research*. Behavior Research Methods. https://doi.org/10.3758/s13428-025-02632-3 — main reference for the scope of quantitative image properties, preprocessing and comparability.
2. Haralick, R. M., Shanmugam, K., & Dinstein, I. (1973). *Textural Features for Image Classification*. IEEE Transactions on Systems, Man, and Cybernetics, SMC-3(6), 610–621. https://doi.org/10.1109/TSMC.1973.4309314 — GLCM / texture.
3. Canny, J. (1986). *A Computational Approach to Edge Detection*. IEEE Transactions on Pattern Analysis and Machine Intelligence, PAMI-8(6), 679–698. https://doi.org/10.1109/TPAMI.1986.4767851 — edge detector.
4. Hasler, D., & Süsstrunk, S. E. (2003). *Measuring Colorfulness in Natural Images*. Proceedings of SPIE 5007, 87–95. https://doi.org/10.1117/12.477378 — colourfulness descriptor.
5. Peli, E. (1990). *Contrast in complex images*. Journal of the Optical Society of America A, 7(10), 2032–2040. https://doi.org/10.1364/JOSAA.7.002032 — contrast in complex images.
6. Shannon, C. E. (1948). *A Mathematical Theory of Communication*. Bell System Technical Journal, 27, 379–423, 623–656. https://people.math.harvard.edu/~ctm/home/text/others/shannon/entropy/entropy.pdf — information-theoretic entropy.
7. scikit-image documentation. https://scikit-image.org/docs/stable/ — implementation reference.
8. ImageJ Analyze menu documentation. https://imagej.net/ij/docs/menus/analyze — practical reference for measurement and histogram workflows.

---

## 10. Decision log

- [x] Limit visible analysis presets to four.
- [x] Treat corpus audit as a separate workflow, not a fifth preset.
- [x] Presets are editable starting configurations.
- [x] Avoid professional labels and psychological / aesthetic overclaims.
- [x] Separate current implementation from proposed metrics.
- [ ] User approval of the four names and boundaries.
- [ ] Confirm whether “Общий профиль” should be the default first route.
- [ ] Turn preset maps into configuration objects and UX screens after approval.
