# ANATOMY OF IMAGES — development backlog

## P0 — scientific and technical foundation
- [ ] Compare every existing feature against Aesthetics Toolbox and other relevant tools; identify duplicates, gaps, licensing, and implementation provenance.
- [ ] Decide the minimal core feature set; do not expand metrics before validation.
- [ ] Create metric passports for all retained features.
- [ ] Generalize `aesthetic` metadata to optional user-defined `group` labels throughout import, audit, summaries, modelling, and reports.
- [ ] Allow image-only projects with no metadata and no group labels.
- [ ] Fix metadata matching: exact normalized relative path first; basename fallback only when unambiguous; report ambiguous matches.
- [ ] Generate collision-resistant IDs when metadata is absent; detect duplicates before analysis.
- [ ] Unify output filenames and manifests across all analysis stages.
- [ ] Add end-to-end integration tests for an unlabeled corpus and a grouped corpus.
- [ ] Remove CLIP and cross-modal functionality from the core product; preserve old prototype archive separately.

## P1 — usable product
- [ ] Create project-based import workflow.
- [ ] Build image gallery and per-image feature inspection.
- [ ] Add user-facing explanations and diagnostic visualizations.
- [ ] Add configurable analysis profiles and editable preset builder.
- [ ] Add safe transformation experiments with original-file preservation.
- [ ] Add accessible report and export workflow.

## P2 — education and validation
- [ ] Write concise learning modules for colour, luminance/contrast, texture, edges, spatial distribution, frequency structure, and technical artifacts.
- [ ] Create worked examples showing what each metric does and does not mean.
- [ ] Validate metric behaviour on synthetic images with known properties.
- [ ] Test sensitivity to image size, aspect ratio, JPEG quality, colour mode/profile, and preprocessing.
- [ ] Conduct usability sessions with psychology students and novice designers.
- [ ] Validate the tool on two contrasting real-world corpora, one of which is internet aesthetics.

## Acceptance criteria for P0
- A folder of ordinary images can be analyzed without metadata.
- IDs are unique and stable within a project; collisions are detected.
- Group labels are optional and user-defined, not hard-coded to aesthetics.
- Each retained metric has a complete passport and tests.
- No neural/semantic model is imported or required by the core package.
- The full pipeline runs end-to-end and emits a reproducibility manifest.
