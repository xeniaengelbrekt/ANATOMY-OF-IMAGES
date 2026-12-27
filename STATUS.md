# ANATOMY OF IMAGES — current status

**Application version:** 0.1.0 preview  
**Repository:** xeniaengelbrekt/ANATOMY-OF-IMAGES  
**Deployment target:** Streamlit Community Cloud (not deployed yet)

## Implemented in this repository

- Streamlit entry point (app.py) and Community Cloud dependency file (requirements.txt).
- Domain-neutral image import with no required metadata.
- Technical IDs based on SHA-256 fingerprints, original dimensions, EXIF orientation handling, transparent-image compositing, proportional resizing and exact-duplicate flags.
- Classical feature extraction: RGB/HSV summaries, circular hue statistics, Hasler–Süsstrunk colourfulness, histogram entropy, GLCM texture properties, Canny edge density, Laplacian variance, grid luminance distribution, mirror-difference descriptors and spatial summaries.
- Image exploration with diagnostic luminance, edge and local-contrast maps.
- User-defined group labels, descriptive group comparison and CSV export.
- Controlled brightness, contrast, saturation and blur transformations on copies of the original image.
- Introductory educational explanations, professional starter presets and JSON run manifest.
- Test coverage for the new image-processing engine.

## Important scope decisions

- The new application core does not use neural networks, CLIP or semantic image classification.
- Presets are transparent starting configurations, not profession-specific scientific standards.
- Metrics describe digital image files; they do not measure beauty, emotion, attention, preference or psychological response.
- The previous src/aesthetic_lab/ CLI implementation is retained as legacy code. Its optional semantic and cross-modal functionality is not used by the new app.

## Verification status

- New engine unit tests: 5 passed in the local development environment.
- app.py and new package modules: syntax compilation passed locally.
- Full legacy test suite: pending GitHub Actions run after commit.
- Live Streamlit Cloud deployment: not yet performed.
- Real-world usability and metric validity: not yet established.

## Known limitations before public deployment

- Session-only operation; no accounts, database, permanent storage or project synchronization.
- Upload size is capped at 20 MB per file; decoded images are capped at 40 million pixels.
- Only common raster formats are supported.
- Current feature set is a preview and requires formal metric passports, external reference checks and sensitivity validation.
- Group comparisons are descriptive; no automatic inferential or causal conclusions are produced.
