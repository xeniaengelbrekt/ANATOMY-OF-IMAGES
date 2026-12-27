# ANATOMY OF IMAGES — current status

**Application version:** 0.7.0 preview  
**Feature pipeline:** 0.5.0  
**Metric passport schema:** 1.0.0  
**Repository:** xeniaengelbrekt/ANATOMY-OF-IMAGES  
**Public preview:** https://anatomy-of-images.streamlit.app/  
**Deployment status:** Public Streamlit Community Cloud deployment confirmed by the user on 2026-12-27.

## Implemented

- Streamlit application entry point at repository root (app.py).
- Dependency specification (requirements.txt, pyproject.toml) and Streamlit visual configuration.
- Versioned changelog for application, feature-pipeline and passport-schema changes.
- Domain-neutral image import without mandatory metadata.
- Unique image IDs based on SHA-256 fingerprints and exact-duplicate diagnostics.
- Technical metadata: original and processed dimensions, aspect ratio, file fingerprint.
- EXIF orientation handling, embedded ICC-to-sRGB conversion, linear-light alpha compositing on white, proportional resizing.
- Upload limits: 20 MB per file, 30 files and 150 MB per batch, 40 million decoded pixels per image.
- Classical feature extraction: RGB/HSV summaries, circular hue statistics, Hasler–Süsstrunk colourfulness, histogram entropy, GLCM texture properties, Canny edge density, Laplacian variance, grid intensity entropy, mirror-difference descriptors and spatial summaries.
- Multi-resolution edge-density descriptors resize to a target longest side while preserving aspect ratio. Spatial local-contrast maps also reduce large images proportionally without upscaling small images (pipeline 0.3.0).
- Circular mean hue is returned as undefined when the weighted resultant direction is effectively zero; concentration remains separately available.
- Versioned metric passport registry for every engine feature output, including operational definitions, formulas, parameters, units/ranges, preprocessing, sensitivities, interpretation limits and source references.
- ICC policy: embedded RGB/CMYK/Gray profiles are converted to sRGB with LittleCMS perceptual rendering intent; untagged RGB-like files are assumed sRGB; unprofiled CMYK is rejected.
- Per-image colour metadata includes profile status, source profile name, source colour space and embedded profile SHA-256; included in JSON reproducibility manifest and feature CSV.
- New Streamlit page **«Паспорта метрик»**; passports can also be opened from individual metric details.
- JSON reproducibility manifest includes application, feature-pipeline and passport versions, runtime library versions (including LittleCMS), and colour/grayscale preprocessing notes.
- Passport registry export is available as JSON and flattened CSV from the **«Паспорта метрик»** page.
- Synthetic reference validation page **«Контрольные образцы»** generates five deterministic examples and checks ten numeric expectations; results can be exported to CSV/JSON.
- Sensitivity analysis page **«Анализ чувствительности»** measures 11 descriptors across 11 controlled transformations (resolution, JPEG compression, additive Gaussian noise and central crop), producing 121 observations and CSV/JSON exports. Results are explicitly limited to one deterministic synthetic reference image.
- Per-image exploration and diagnostic maps for grayscale intensity, edges and local contrast.
- User-defined group labels, descriptive group comparison and CSV export.
- Technical corpus audit: configurable screening for short-side resolution, aspect-ratio bounds, exact duplicates, dHash near-duplicate candidates and mixed resize settings; per-image review table and CSV export.
- Controlled brightness, contrast, saturation and blur transformations on copies.
- Introductory educational explanations and transparent starter presets.
- GitHub Actions workflow for dependency installation, automated tests and Python syntax validation.

## Scientific scope and safeguards

- The application core uses classical, interpretable image-processing methods; neural networks, CLIP and semantic image classification are not used by the new application.
- Presets are transparent starting configurations, not profession-specific scientific standards.
- Metrics describe digital image files; they do not measure beauty, emotion, attention, preference or psychological response.
- Group comparisons are descriptive and must not be interpreted as causal effects.
- Corpus audit thresholds are technical review prompts, not universal suitability standards. dHash results are candidate pairs only and require manual inspection.
- Untagged RGB-like files are assumed to be sRGB. This assumption cannot be confirmed from the file pixels alone; users should include ICC profiles where known.
- The grayscale signal uses scikit-image rgb2gray weights on the RGB values after Pillow conversion; it is a processing signal, not a calibrated photometric luminance measurement.
- Metric passports document implementation but do not constitute independent validation or construct validation.
- The previous src/aesthetic_lab/ package is retained as legacy code; its semantic and cross-modal modules are not used by the new app.

## Verification performed

**Previously verified HEAD:** `a07a63ae16cb5c1bd087d293f26a70dbc4757d5e` (0.6.0). CI for the new 0.7.0 sensitivity page is running.

GitHub Actions Tests workflow:
- Dependency installation: successful.
- pytest -q: **55 passed; no warnings**.
- Python syntax check for app.py and the new package: successful.
- Streamlit AppTest startup, metric-passport page navigation and synthetic-validation page navigation: successful.
- ICC profile conversion, transparency handling, profile/mode mismatch rejection, and synthetic numeric checks: passed.

The previous Matplotlib FutureWarning in the legacy reporting module was also removed by converting plotted pandas Series to NumPy arrays before calling Matplotlib.

## Limitations of preview 0.7

- Images and results live only in the current Streamlit session; there are no accounts, database, permanent storage or project synchronization.
- The user must download CSV and JSON outputs before the session ends.
- Only common raster formats are supported.
- ICC support is limited to embedded RGB, CMYK and Gray profiles; unsupported profile spaces and inconsistent image/profile modes are rejected. Broader profile-corpus parity testing is still needed.
- The current sensitivity profile uses one deterministic synthetic reference image; it does not estimate sensitivity across natural-image content or establish acceptable-change thresholds.
- Metric implementation validation and broader corpus testing remain necessary before research-grade claims.
- The live deployment is confirmed, but manual end-to-end testing with uploaded images and responsive-layout review remain outstanding.
- The pairwise dHash scan is skipped when more than 500 images contain hashes to avoid an expensive all-pairs calculation.
- No persistent project save/open, custom preset editor or HTML research report is included yet.

## Next steps

1. Complete CI for application 0.7.0.
2. Validate ICC conversion across a broader profile fixture corpus.
3. Extend sensitivity analysis to several synthetic patterns and then curated natural-image corpora.
4. Compare metric implementations with independent calculations/reference implementations.
5. Manually test the public browser version when convenient.
6. Continue toward project bundles, custom presets and downloadable research reports.
