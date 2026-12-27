# ANATOMY OF IMAGES — development backlog

## Completed for preview 0.1
- [x] Add Streamlit application entry point and deployment dependencies.
- [x] Build domain-neutral image import without mandatory metadata.
- [x] Add classical feature extraction, diagnostic maps and descriptive group comparison.
- [x] Add per-image inspection, user-defined groups, CSV export and JSON manifest.
- [x] Add reversible transformation experiments and educational notes.
- [x] Add transparent starter presets.
- [x] Add technical corpus audit for resolution, aspect ratio, exact duplicates, dHash candidate pairs and preprocessing consistency.
- [x] Export per-image corpus audit table to CSV.
- [x] Add unit tests and Streamlit startup smoke test.
- [x] Add GitHub Actions checks; corpus-audit commit passed 25 tests and Python syntax validation.
- [x] Pin compatible dependency ranges for reproducible installation.
- [x] Deploy public preview to Streamlit Community Cloud.

## Next — preview QA
- [ ] Manually test on desktop and mobile browsers.
- [ ] Test file upload, unsupported/corrupt files, batch limits and exact duplicates.
- [ ] Test per-image explanations, group comparisons, transformation controls and downloads.
- [ ] Review corpus-audit flags against a small curated set of known examples.
- [ ] Review visual hierarchy, accessibility and error messages with a first-time user.

## P0 — before treating metrics as research-grade
- [ ] Compare every included metric with primary literature and trusted reference implementations.
- [ ] Complete versioned metric passports: mathematical definition, parameters, units, preprocessing, known sensitivities, validation references and interpretation limits.
- [ ] Add synthetic-image validation with known colour, texture, edge and spatial properties.
- [ ] Expand sensitivity tests for resolution, aspect ratio, compression, colour modes/profiles, resizing and noise.
- [ ] Review duplicate detection and input-file edge cases on a larger fixture corpus.
- [ ] Add stable project-level metadata editing and optional user-defined fields.
- [ ] Add group comparisons with uncertainty intervals only after sampling and model assumptions are specified.

## P1 — product usability
- [ ] Add project save/open format and downloadable project bundle.
- [ ] Add a guided first-run tutorial and sample image set with suitable licenses.
- [ ] Improve gallery navigation and metric filtering.
- [ ] Add a custom preset builder and versioned preset export/import.
- [ ] Add downloadable HTML report with figures and method details.
- [ ] Add accessibility review and responsive layout checks.

## P2 — education and research validation
- [ ] Expand Learn modules with references and visual demonstrations.
- [ ] Conduct usability sessions with psychology students and novice designers.
- [ ] Validate the tool on two contrasting real-world corpora, one of which is internet aesthetics.
- [ ] Compare overlap and differences with Aesthetics Toolbox, ImageJ/Fiji and relevant Python/R toolboxes.
- [ ] Review licensing, citation and attribution requirements for all reused methods.
