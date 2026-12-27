# ANATOMY OF IMAGES — current status

**Application version:** 0.1.0 preview  
**Repository:** xeniaengelbrekt/ANATOMY-OF-IMAGES  
**Public preview:** https://anatomy-of-images.streamlit.app/  
**Deployment status:** Public Streamlit Community Cloud deployment confirmed by the user on 2026-12-27.

## Implemented

- Streamlit application entry point at repository root (app.py).
- Dependency specification (requirements.txt, pyproject.toml) and Streamlit visual configuration.
- Domain-neutral image import without mandatory metadata.
- Unique image IDs based on SHA-256 fingerprints and exact-duplicate diagnostics.
- Technical metadata: original and processed dimensions, aspect ratio, file fingerprint.
- EXIF orientation handling, transparent-image compositing, proportional resizing.
- Upload limits: 20 MB per file, 30 files and 150 MB per batch, 40 million decoded pixels per image.
- Classical feature extraction: RGB/HSV summaries, circular hue statistics, Hasler–Süsstrunk colourfulness, histogram entropy, GLCM texture properties, Canny edge density, Laplacian variance, grid luminance distribution, mirror-difference descriptors and spatial summaries.
- Per-image exploration and diagnostic maps for luminance, edges and local contrast.
- User-defined group labels, descriptive group comparison and CSV export.
- **Technical corpus audit:** configurable screening for short-side resolution, aspect-ratio bounds, exact duplicates, dHash near-duplicate candidates and mixed resize settings; per-image review table and CSV export.
- Controlled brightness, contrast, saturation and blur transformations on copies.
- Introductory educational explanations, transparent starter presets and JSON reproducibility manifest.
- Automated unit tests, including a Streamlit AppTest startup smoke test.
- GitHub Actions workflow for dependency installation, tests and Python syntax validation.

## Scientific scope

- The application core uses classical, interpretable image-processing methods.
- Neural networks, CLIP and semantic image classification are not used by the new application.
- Presets are transparent starting configurations, not profession-specific scientific standards.
- Metrics describe digital image files; they do not measure beauty, emotion, attention, preference or psychological response.
- Group comparisons are descriptive and must not be interpreted as causal effects.
- The previous src/aesthetic_lab/ package is retained as legacy code; its semantic and cross-modal modules are not used by the new app.
- Corpus audit thresholds are technical review prompts, not universal suitability standards. dHash results are candidate pairs only and require manual inspection.

## Verification performed

**Application commit with corpus audit:** 7ac2726e6728bafd028c757a2677e2af58688e56.

GitHub Actions Tests workflow:
- Dependency installation: successful.
- pytest -q: **25 passed, 1 warning**.
- Python syntax check for app.py and the new package: successful.
- Streamlit AppTest startup: included in the passing test suite.

The warning comes from a legacy Matplotlib call in the retained prototype; it does not fail the new app's tests.

## Limitations of preview 0.1

- Images and results live only in the current Streamlit session; there are no accounts, database, permanent storage or project synchronization.
- The user must download CSV and JSON outputs before the session ends.
- Only common raster formats are supported.
- The feature set is preliminary. Formal metric passports, external reference checks, sensitivity validation and broader corpus testing remain necessary before research-grade claims.
- The live deployment is confirmed, but manual end-to-end testing with uploaded images and responsive-layout review remain outstanding.
- The pairwise dHash scan is skipped when more than 500 images contain hashes to avoid an expensive all-pairs calculation.
- No persistent project save/open, custom preset editor or HTML research report is included yet.

## Next steps

1. Manual browser smoke test with a few non-sensitive sample images when convenient.
2. Check desktop and mobile layout, upload edge cases, group comparison, experiment mode and CSV/JSON downloads.
3. Review audit thresholds and duplicate candidates against a small curated example corpus.
4. Continue metric-by-metric methodological validation before scientific use.
