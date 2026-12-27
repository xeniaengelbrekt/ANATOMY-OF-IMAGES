# Current development status

This bundle contains two distinct things:

1. **ANATOMY OF IMAGES product specification** — the new domain-neutral research/education concept and its proposed architecture.
2. **Aesthetic Lab 1.2.0 legacy prototype** — the previous command-line implementation, included as a source baseline so working classical image-analysis code is not lost.

The legacy prototype has not yet been converted into the new product. Its CLI still exposes optional CLIP and cross-modal commands, and some metadata/statistical routines still use the field name `aesthetic`. Those are known migration tasks, not features of the intended ANATOMY OF IMAGES core.

Verification performed on 2026-12-27:
- `pytest -q`: 14 passed, 1 Matplotlib FutureWarning.
- CLI help smoke test: successful.
- Archive integrity test: successful.

Not yet verified:
- Full end-to-end processing of a real user corpus.
- CLIP execution with downloaded model weights (not part of target product).
- GUI, educational content, preset workflows, and user experience.
- Scientific validity of the entire metric set as a unified battery.

The next implementation step is to generalize the data model so projects can be unlabeled or use arbitrary user-defined groups, then add an end-to-end test on a synthetic corpus unrelated to internet aesthetics.
