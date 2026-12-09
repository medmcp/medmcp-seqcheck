# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.3.1] - 2026-12-09

### Changed

- NOTICE: where the bundled HD-SEQ-ID weights come from and that they are redistributed as covered by the HD-SEQ-ID repository's Apache-2.0 licence; repository link now CCI-Bonn/HD-SEQ-ID. No code changes.

## [0.3.0] - 2026-12-09

### Changed

- `check_series_images` skips MedMCP derivatives when it looks for NIfTI series: files with `_desc-` in the name (`T1w_desc-hdbet.nii.gz`) and folders with `_desc-` in the name (`T1w_desc-totalseg/`), as written beside their source by the other stacks under the file convention. Before, a skull-stripped or registered copy beside the source was checked as a series of its own. The tool itself writes no files (temporary files only), so it has no output names or places to change.

### Fixed

- `verify-mri-contrast` skill: the first echo's `echo_times_ms` is read from `classify_series`' `patients`, `needs_review_series` or, when `patients` is empty (over 60 series), its `details_file` CSV. Before, the skill assumed the per-series list was always inline.
- `check_series_images` shows what an `other` series is (`weighting_detail`: multi-echo GRE magnitude/phase, QSM map) in the header and final labels. Before, the table only said "other".
- `check_series_images` runs HD-SEQ-ID on signed images (phase, QSM maps): the centre slice is found from absolute intensities. Before, a 7 T phase image failed with "index out of bounds" and got no image check.
- `check_series_images` keeps a header `SWI` or `other` label (multi-echo GRE, QSM map) and flags it when it came from the description only; per-echo NIfTI files (`_e2`, `echo-2`) are labelled as one multi-echo GRE from their sibling sidecars. Before, the image model, which has no SWI/QSM class, turned description-only SWI into T2w/FLAIR (12/12 Philips SWIp in openneuro ds004265) and echo 1 of a multi-echo GRE read as T1w/PD.

## [0.2.0] - 2026-12-03

### Added

- `check_series_images` takes NIfTI too: a folder of DICOM and/or `.nii(.gz)` files, or one file; a dcm2niix/BIDS JSON sidecar goes through the same header rules, without one the images decide. Before, NIfTI could not be checked at all.

### Changed

- Weighting without a header is no longer flagged when DINO and HD-SEQ-ID agree (1,987/1,989 correct on held-out NIfTI). Before, every series without header weighting needed review.

## [0.1.0] - 2026-12-02

### Added

- `check_series_images`: checks MRI series weighting and contrast on the images (DINOv2-S probe and HD-SEQ-ID) where the DICOM headers left them open, and decides contrast only when both models agree on a whole-brain volume. Before, contrast without a header tag or keyword stayed unknown.
- Weights baked into the image and checked at build: DINOv2-S at a pinned revision, HD-SEQ-ID folds against SHA256SUMS; the stack's heads ship in the package (CC BY-SA 4.0, trained without non-commercial data).
