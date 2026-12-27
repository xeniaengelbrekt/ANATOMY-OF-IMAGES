# ANATOMY OF IMAGES — development backlog

## Completed for preview 0.1
- [x] Add Streamlit application entry point and deployment dependencies.
- [x] Build domain-neutral image import without mandatory metadata.
- [x] Add a first classical feature extraction workflow and diagnostic maps.
- [x] Add per-image inspection, user-defined groups, descriptive comparisons and CSV export.
- [x] Add reversible transformation experiments and educational notes.
- [x] Add transparent starter presets and JSON run manifest.
- [x] Add basic unit tests for the new engine.

## P0 — before treating the metrics as research-grade
- [ ] Compare every included metric with primary literature and trusted reference implementations.
- [ ] Complete versioned metric passports: mathematical definition, parameters, units, preprocessing, known sensitivities, validation references and interpretation limits.
- [ ] Add synthetic-image validation with known colour, texture, edge and spatial properties.
- [ ] Expand sensitivity tests for resolution, aspect ratio, compression, colour modes/profiles, resizing and noise.
- [ ] Review duplicate detection and input-file edge cases on a larger fixture corpus.
- [ ] Add stable project-level metadata editing and optional user-defined fields.
- [ ] Add group comparisons with uncertainty intervals only after the sampling and model assumptions are specified.

## P1 — product usability
- [ ] Add project save/open format and downloadable project bundle.
- [ ] Add a guided first-run tutorial and sample image set with suitable licenses.
- [ ] Improve gallery navigation and metric filtering.
- [ ] Add a custom preset builder and versioned preset export/import.
- [ ] Add downloadable HTML report with figures and method details.
- [ ] Add accessibility review and responsive layout checks.

## P2 — educational and research validation
- [ ] Expand Learn modules with references and visual demonstrations.
- [ ] Conduct usability sessions with psychology students and novice designers.
- [ ] Validate the tool on two contrasting real-world corpora, one of which is internet aesthetics.
- [ ] Compare overlap and differences with Aesthetics Toolbox, ImageJ/Fiji and relevant Python/R toolboxes.
- [ ] Review licensing, citation and attribution requirements for all reused methods.

## Deployment checklist
- [x] app.py at repository root.
- [x] requirements.txt at repository root.
- [x] Streamlit configuration file.
- [ ] GitHub Actions checks passing on main.
- [ ] Deploy preview from Streamlit Community Cloud.
- [ ] Manual browser smoke test on desktop and mobile layouts.
