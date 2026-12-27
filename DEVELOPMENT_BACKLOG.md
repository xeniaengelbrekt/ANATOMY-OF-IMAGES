# ANATOMY OF IMAGES — development backlog

## Completed for preview 0.8
- [x] Add Streamlit application entry point and deployment dependencies.
- [x] Build domain-neutral image import without mandatory metadata.
- [x] Add classical feature extraction, diagnostic maps and descriptive group comparison.
- [x] Add per-image inspection, user-defined groups, CSV export and JSON manifest.
- [x] Add reversible transformation experiments and educational notes.
- [x] Add transparent starter presets.
- [x] Add technical corpus audit for resolution, aspect ratio, exact duplicates, dHash candidate pairs and preprocessing consistency.
- [x] Export per-image corpus audit table to CSV.
- [x] Add versioned metric passport registry and UI page, linked to every engine feature output.
- [x] Record metric-pipeline, passport-schema, and runtime library versions in the JSON manifest.
- [x] Preserve aspect ratio in multiscale edge-density calculations.
- [x] Preserve aspect ratio when downsampling for local-contrast maps; avoid upscaling small images.
- [x] Bump application and feature pipeline to 0.3.0 after calculation changes.
- [x] Mark circular mean hue undefined when its weighted resultant direction vanishes.
- [x] Add synthetic-image invariants, aspect-ratio resize tests and independent numeric reference fixtures for entropy, Hasler colourfulness, GLCM and mirror difference.
- [x] Round GLCM quantization to nearest gray level to avoid white-endpoint truncation from float precision; bump pipeline to 0.4.0.
- [x] Convert embedded RGB, CMYK and Gray ICC profiles to sRGB with LittleCMS perceptual intent; record profile name, colour space and SHA-256.
- [x] Declare sRGB assumption for untagged RGB-like files and reject unprofiled CMYK rather than guessing.
- [x] Composite transparency over white in linear-light sRGB after profile conversion.
- [x] Add regression tests for ICC conversion, malformed profiles, untagged CMYK and alpha compositing.
- [x] Add a synthetic validation module and UI page with five deterministic examples and ten expected-value checks.
- [x] Export the synthetic validation protocol as CSV and JSON.
- [x] Deploy public preview to Streamlit Community Cloud.
- [x] Add reproducible synthetic sensitivity analysis for resize, JPEG compression, additive Gaussian noise and central crop.
- [x] Add interactive sensitivity page with per-feature profile charts and CSV/JSON exports.
- [x] Add four distinct synthetic reference patterns and switch between them in the sensitivity page.
- [x] Run all 11 transformations × 11 descriptors on all four patterns in automated checks.
- [x] Store exact transformation parameters in every sensitivity result row as machine-readable JSON.

## Next — preview QA
- [x] Complete CI for preview 0.6.0: 55 tests passed with no warnings; Python syntax and research-tool page navigation checks succeeded.
- [x] Complete CI for preview 0.7.0 sensitivity module and page: 62 tests passed without warnings; syntax and page navigation passed.
- [x] Complete CI for preview 0.8.0 with four sensitivity reference patterns: 69 tests passed without warnings; syntax and page navigation passed.
- [ ] Manually test on desktop and mobile browsers.
- [ ] Test file upload, unsupported/corrupt files, batch limits and exact duplicates.
- [ ] Test metric passport page, per-image passport links, group comparisons, transformation controls and downloads.
- [ ] Review corpus-audit flags against a small curated set of known examples.
- [ ] Review visual hierarchy, accessibility and error messages with a first-time user.

## P0 — before treating metrics as research-grade
- [ ] Validate ICC conversion on a broader set of embedded RGB, CMYK and Gray profiles, including unusual profile tags and malformed input.
- [ ] Compare every included metric with primary literature and trusted reference implementations; source-level formula checks are documented, full reference parity remains open.
- [ ] Add independent numeric reference fixtures for every family (beyond current synthetic invariants).
- [ ] Extend sensitivity analysis to curated natural-image corpora; do not infer universal thresholds from synthetic patterns alone.
- [ ] Review duplicate detection and input-file edge cases on a larger fixture corpus.
- [ ] Add stable project-level metadata editing and optional user-defined fields.
- [x] Add a guarded two-independent-group comparison with Welch mean-difference interval, Hedges' g, Mann–Whitney rank test and Holm correction; require explicit image-level independence confirmation.\n- [ ] Add paired and clustered designs only after project metadata can represent participant/source/session IDs and pairing keys.

## P1 — product usability
- [ ] Add project save/open format and downloadable project bundle.
- [ ] Add a guided first-run tutorial and sample image set with suitable licenses.
- [ ] Improve gallery navigation and metric filtering.
- [ ] Add a custom preset builder and versioned preset export/import.
- [ ] Add downloadable HTML report with figures and method details.
- [ ] Add accessibility review and responsive layout checks.

## P2 — education and research validation
- [ ] Expand Learn modules with references and visual demonstrations.
- [ ] Conduct usability sessions with novice users from at least two target audiences.
- [ ] Validate the tool on two contrasting real-world corpora, one of which is internet aesthetics.
- [ ] Compare overlap and differences with Aesthetics Toolbox, ImageJ/Fiji and relevant Python/R toolboxes.
- [ ] Review licensing, citation and attribution requirements for all reused methods.
