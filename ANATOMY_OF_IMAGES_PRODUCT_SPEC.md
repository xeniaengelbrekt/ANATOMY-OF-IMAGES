# ANATOMY OF IMAGES — product and research specification

**Status:** working specification, 0.1-draft  
**Product type:** research and educational desktop/web application  
**Core principle:** describe and measure image properties; do not infer beauty, meaning, emotion, attention, or psychological response from pixel statistics.

## 1. Product definition

ANATOMY OF IMAGES is an accessible research-and-learning environment for exploring, measuring, comparing, and understanding formal properties of digital images. Its core uses interpretable, non-neural image-processing methods. It is not restricted to internet aesthetics or to any professional discipline.

## 2. Intended users

- Psychology and cognitive-science students and researchers
- Designers (graphic, interface, communication)
- Photographers, illustrators, and visual artists
- Researchers in art history, media, and visual culture
- Educators teaching visual literacy and image analysis
- Marketing and communication specialists
- Any user who wants to inspect image structure systematically

## 3. Product modes

### Explore
A guided, educational view of one image or a small set. Explains what a metric measures, shows diagnostic visualizations, and states interpretation limits.

### Analyze
A reproducible workflow for single images and image collections: import, metadata, quality checks, feature extraction, descriptive summaries, group comparisons, export, and reports.

### Experiment
Controlled transformations (e.g. brightness, contrast, saturation, blur, resizing, compression, noise) with before/after metric values. Transformations are explicit and reversible; the original file is never overwritten.

## 4. Core workflow

1. Import files or folders; metadata is optional.
2. Generate stable image IDs and technical metadata.
3. Run file checks and duplicate diagnostics.
4. Choose a general analysis profile or a saved preset.
5. Calculate the selected, documented image features.
6. Inspect values, distributions, and diagnostic maps.
7. Optionally assign user-defined groups and compare them.
8. Export tables, figures, configuration, and a reproducibility manifest.

No automatic semantic labelling is performed. A cluster is a statistical grouping, not a discovered cultural category.

## 5. Proposed information architecture

- **Home / Projects** — recent projects, new analysis, example project.
- **Import** — files, folders, optional metadata, import summary.
- **Image Explorer** — image viewer, feature cards, histograms, diagnostic maps.
- **Analysis** — choose metrics and run extraction.
- **Compare** — user-defined groups, distributions, effect estimates and uncertainty.
- **Experiment** — controlled transformations and sensitivity inspection.
- **Learn** — short concept explanations, worked examples, glossary, limitations.
- **Presets** — recommended analysis configurations and user-created presets.
- **Reports & Export** — CSV, figures, HTML/PDF report, configuration and manifest.
- **Settings** — processing parameters, reproducibility, privacy, accessibility.

## 6. Preset model

Presets are transparent configurations, not profession-specific scientific standards. Each preset must display its purpose, included metrics, parameter values, rationale, exclusions, version, and limitations. Users can inspect and edit every selection.

Initial candidate presets:
- General Image Overview
- Psychology & Cognition
- Neuromarketing and Visual Communication
- Graphic Design
- UX/UI and Interface Review
- Photography
- Illustration & Digital Art
- Art and Visual Culture Research
- Teaching / Visual Literacy
- Custom Preset

A preset must not claim to measure a psychological outcome. For example, a marketing preset can describe colour, contrast, spatial distribution, and texture; it cannot infer persuasion or purchase intention.

## 7. Methodological architecture

Every metric requires a versioned metric passport:
- name and stable identifier;
- construct or image property being operationalized;
- exact mathematical definition;
- implementation and parameter defaults;
- preprocessing dependencies;
- expected input range and output units;
- known sensitivity (resolution, aspect ratio, compression, colour profile, image content);
- diagnostic visualization where meaningful;
- validation tests and reference implementation/source;
- interpretation boundaries.

Metric families are provisional: colour; luminance and contrast; texture; edge/contour structure; spatial distribution; frequency structure; image integrity/technical properties. A metric is included only after its definition, implementation, and limitations are documented.

## 8. Scientific safeguards

- Separate file-derived facts, computed image descriptors, user annotations, and interpretations.
- Preserve original files; record every transformation.
- Do not silently normalize, crop, resize, or discard images.
- Record colour handling, orientation, alpha handling, resize policy, and all parameters.
- Distinguish pixel entropy from perceptual complexity and subjective uncertainty.
- Distinguish edge density from visual attention or saliency.
- Do not label image clusters as aesthetic categories without independent cultural evidence.
- Treat group comparisons as descriptive or exploratory unless sampling and inferential assumptions are justified.
- Report missingness, duplicate candidates, and sample composition.
- Export a machine-readable run manifest with software version, dependencies, configuration, random seeds, and input fingerprints.

## 9. First research case: internet aesthetics

The existing eight-category plan remains a first case study, not a restriction on the software. Cultural labels and provenance belong in user-supplied metadata. The software calculates the same core descriptors for every image and does not decide whether an image is Cottagecore, Dreamcore, or another category.

## 10. Explicit non-goals for the core product

- Neural networks, CLIP, semantic image classification, or model-generated labels
- Automatic recognition of internet aesthetics or artistic movements
- Beauty, quality, emotional valence, attention, or preference scoring
- Replacing expert judgement or human annotation
- Claiming universal perceptual meaning for low-level image statistics

## 11. Current prototype status

The previous Aesthetic Lab 1.2.0 archive contains a working command-line prototype for classical feature extraction, QC, corpus summaries, exploratory modelling, bootstrap analysis, and report assembly. Its optional CLIP and cross-modal modules conflict with the new core scope and are excluded from the target product. The prototype is not yet a user-friendly educational application. It also retains aesthetic-specific metadata assumptions that must be generalized to arbitrary user-defined groups.

## 12. Development sequence

1. Audit and compare existing tools, especially Aesthetics Toolbox, before duplicating metrics.
2. Freeze a minimal, defensible core metric set and complete metric passports.
3. Refactor metadata and group handling to be domain-neutral.
4. Add an end-to-end integration test on a synthetic, non-aesthetic image corpus.
5. Add import/QC/feature inspection UI.
6. Add Learn content and Experiment mode.
7. Add editable, versioned presets.
8. Validate on the internet-aesthetics case and a second unrelated image corpus.
9. Conduct usability testing with novice users from at least two target audiences.

## 13. Definition of a credible first release

A first public research/education release should allow a novice to import a folder, run a clearly documented general analysis, inspect explanations and diagnostic views, compare user-defined groups, export results, and reproduce the run from its manifest. It must include automated tests, a sample project, a limitations page, and a transparent list of included metrics.
