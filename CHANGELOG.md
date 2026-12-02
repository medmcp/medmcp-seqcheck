# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.1.0] - 2026-12-02

### Added

- `check_series_images`: checks MRI series weighting and contrast on the images (DINOv2-S probe and HD-SEQ-ID) where the DICOM headers left them open, and decides contrast only when both models agree on a whole-brain volume. Before, contrast without a header tag or keyword stayed unknown.
- Weights baked into the image and checked at build: DINOv2-S at a pinned revision, HD-SEQ-ID folds against SHA256SUMS; the stack's heads ship in the package (CC BY-SA 4.0, trained without non-commercial data).
