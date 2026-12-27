# Changelog — ANATOMY OF IMAGES

## 0.8.0 — 2026-12-27

**Feature pipeline:** 0.5.0  
**Metric passport schema:** 1.0.0

- Expanded the sensitivity-analysis reference set from one to four deterministic synthetic patterns: mixed geometry, smooth gradients, high-frequency texture and step edges.
- Added a selector to run the same 11 transformations against each selected pattern.
- Added tests for distinctness, repeatability, metadata and interface switching.
- Feature-computation formulas did not change; the feature-pipeline version remains 0.5.0.

## 0.7.0 — 2026-12-27

**Feature pipeline:** 0.5.0  
**Metric passport schema:** 1.0.0

- Added a reproducible sensitivity-analysis module for three resize levels, three JPEG qualities, three additive Gaussian-noise levels and two central-crop levels.
- Added 11 selected descriptors per variant (121 measurements in total), including baseline values, absolute/relative changes and pixel MAE after size alignment.
- Added machine-readable transformation parameters to every result row and exports.
- Added full sensitivity-profile tests for all four synthetic reference patterns.
- Added machine-readable transformation parameter provenance to each result row.
- Added independent numerical reference tests for center/periphery and spatial-grid luminance descriptors.
- Added interactive **«Анализ чувствительности»** page with per-feature charts and CSV/JSON export.
- Added deterministic repeatability and geometry tests plus a Streamlit page smoke test.
- Feature-computation formulas did not change; the feature-pipeline version remains 0.5.0.

## 0.6.0 — 2026-12-27

**Feature pipeline:** 0.5.0  
**Metric passport schema:** 1.0.0

- Added an interactive synthetic reference validation page with five deterministic image examples and ten pre-specified numeric checks.
- Added per-example results plus CSV and JSON protocol exports.
- Added Streamlit navigation and module tests for the synthetic validation suite.

## 0.5.0 — 2026-12-27

**Feature pipeline:** 0.5.0  
**Metric passport schema:** 1.0.0

- Added embedded ICC-profile conversion to sRGB through LittleCMS using perceptual rendering intent for RGB, CMYK and Gray source profiles.
- Untagged RGB-like files are explicitly assumed to be sRGB; unprofiled CMYK is rejected instead of receiving an undocumented guessed conversion.
- Per-image profile provenance (profile name, source colour space and SHA-256) is retained in the session, feature CSV and reproducibility manifest.
- Transparent images are composited on white in linear-light sRGB after colour-profile conversion.
- Added regression tests for tagged sRGB, untagged RGB assumptions, malformed ICC profiles, unprofiled CMYK, profile/mode mismatches and both tagged and untagged alpha compositing.
- Added LittleCMS version to the reproducibility manifest.

Versions below distinguish the application release from changes to the feature-computation pipeline and metric-passport schema. A change to a calculation can make new outputs non-equivalent to results produced by an earlier pipeline version.

## 0.4.0 — 2026-12-27

**Feature pipeline:** 0.4.0  
**Metric passport schema:** 1.0.0

- Corrected 64-level GLCM quantization to round to the nearest gray level after clipping. This avoids assigning a mathematically white pixel to level 62 when float32 grayscale conversion yields a value just below 1.0.
- Added independent synthetic reference-value tests for Shannon histogram entropy, Hasler–Süsstrunk colourfulness, GLCM properties and mirror-difference values.
- Added explicit sRGB assumption and ICC-profile caveat to the Hasler–Süsstrunk passport.
- Added JSON and CSV exports for the metric passport registry.
- Updated the reproducibility manifest with application, feature-pipeline, passport-schema and runtime-library versions.

## 0.3.0 — 2026-12-27

**Feature pipeline:** 0.3.0

- Preserved aspect ratio in multiscale edge-density descriptors.
- Preserved aspect ratio when downsampling for local-contrast maps; small images are no longer upscaled for that calculation.
- Added versioned metric passports for all engine output features, including formulas, parameters, units/ranges, preprocessing, sensitivities, interpretation limits and source references.
- Added a dedicated passport page and per-metric passport details in the image explorer.
- Corrected the circular hue mean for near-zero weighted resultant vectors: mean direction is undefined below the documented relative tolerance; concentration remains available.
- Added synthetic-image invariants and Streamlit navigation smoke tests.

## 0.2.0 — 2026-12-27

- Added technical corpus audit for resolution, aspect ratio, exact duplicates, candidate near-duplicates and mixed resize settings.
- Added configurable review thresholds and CSV export for corpus audit.

## 0.1.0 — 2026-12-27

- First public Streamlit preview with image import, classical descriptors, per-image exploration, descriptive group comparison, transformation experiments, starter presets, CSV/JSON export and educational explanations.


## Unreleased — group comparison
- Added a dedicated statistical helper module for two independent image-level groups.
- Added Welch mean comparison with confidence interval and Hedges' g, Mann–Whitney rank/distribution test, and Holm correction across selected metrics.
- Statistical tests remain opt-in and require explicit confirmation of independence; paired and clustered designs are not supported.
- Added unit tests for test calculations, missing values, minimum sample sizes and multiplicity correction.
