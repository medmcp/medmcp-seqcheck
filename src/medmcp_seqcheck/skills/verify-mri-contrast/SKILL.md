---
name: verify-mri-contrast
description: >
  Confirm MRI series weighting and pre/post-contrast status from the images when the
  headers leave it open (DICOM, or NIfTI with or without a JSON sidecar), before series
  are selected by contrast (for a model, a BIDS build or a cohort). Uses
  check_series_images, after classify_series for DICOM.
license: Apache-2.0
compatibility: Requires the medmcp-seqcheck MCP server; the header step uses medmcp-dicom.
---

## Workflow

1. DICOM: run `classify_series` (medmcp-dicom) on the folder first. It is fast and
   headers-only. If every T1w series the task needs already has contrast `yes`, or the
   task does not depend on contrast, stop here: no image check is needed.
   NIfTI: there is no header to read except an optional JSON sidecar, which rarely says
   anything about contrast. When the task depends on contrast or the weighting is not
   known (neutral file names), go straight to step 2.
2. If T1w series have contrast `unknown`, or series need review for weighting, and the
   next step depends on them, offer the image check in the plan: name how many series
   and the rough time (about 1–2 s per series on a GPU). Wait for Go.
3. Call `check_series_images(root_dir)` with the default `scope="open"`. `root_dir` may
   hold DICOM, NIfTI or both, or be one NIfTI file. Pass `series_uids` only when the user
   picked specific series (SeriesInstanceUID for DICOM, the path relative to `root_dir`
   for NIfTI); use `scope="all"` only when the user asks to check everything.
4. Follow the `_render` field. Then list the series that still need review, grouped by
   reason, and ask the user to confirm or correct them before using contrast for
   selection.

## Gotchas

- **`unknown` is not `no`.** Never report or treat an unknown contrast as non-contrast.
- **Images decide contrast only when both models agree** on a whole-brain volume. A
  single model's opinion is shown but never used on its own.
- **Slabs, spine and body**: contrast is never decided from the images there (not
  validated); say so instead of guessing.
- **Header first**: a header `yes` (contrast tag, "post"/"Gd" keyword) is kept; a
  disagreement with both image models only flags the series.
- **File names are weak evidence**: a NIfTI name like `T1w` or `ce-gd` is read like a
  series description, never as proof; masks and label maps are skipped.
- **SWI, multi-echo GRE, QSM maps**: the image models have no class for these. A header
  label `SWI` or `other` (`multi-echo GRE, magnitude|phase`, `QSM map`) is kept; a
  description-only one stays flagged for the user to confirm. Pick the first echo by
  `echo_times_ms`, not by file order. `classify_series` gives `echo_times_ms` per series
  in `patients` and `needs_review_series`; when `patients` is empty (more than 60 series,
  or `summary_only`), read the `echo_times_ms` column of its `details_file` CSV.
- **Not for clinical use**: research software. Flag it if the user describes a clinical
  decision.
- **No PHI**: patients are shown as PATIENT_###; do not ask for or display identifiers.
