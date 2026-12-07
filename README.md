# medmcp-seqcheck

Image check of MRI series **weighting** and **contrast** for the [medmcp](https://github.com/medmcp) ecosystem: a second opinion to the header labels of `medmcp-dicom`'s `classify_series`, for DICOM and NIfTI.

> [!WARNING]
> MedMCP and its ecosystem are research software under active development and are **not licensed for clinical use**.

---

## Tool inventory

| Tool name | Description | Inputs | Outputs |
|---|---|---|---|
| `check_series_images` | Labels each MR series from its headers (DICOM, or the JSON sidecar of a NIfTI file), then runs two image models on the series the headers left open and combines the answers | `root_dir` (DICOM and/or NIfTI folder, or one NIfTI file), `scope` (`open` / `all`), `series_uids`, `max_series` | per series: header, DINO, HD-SEQ-ID and final weighting/contrast with `needs_review` and reasons; summary |

### How the answer is decided

- **Weighting**: the header decides when its acquisition tags did. The DINO model only cross-checks (a disagreement sets `needs_review`). When the header could not decide, the DINO class is used and flagged.
- **Contrast (T1-weighted series)**: a header `yes` stays `yes`. A header `unknown` becomes `yes` or `no` only when **both** image models agree confidently (DINO p ≥ 0.8 or ≤ 0.2; HD-SEQ-ID mean probability ≥ 0.8) on a **whole-brain** volume (smallest extent ≥ 100 mm). Everything else stays `unknown` and is flagged. `unknown` never means "no contrast".
- **NIfTI**: each `.nii(.gz)` file is one series. A dcm2niix/BIDS JSON sidecar goes through the same header rules (TR/TE/TI, flip angle, ScanningSequence, ImageType, contrast fields). Without a sidecar weighting and contrast start as `unknown` and the images decide under the same rule; a file name such as `T1w` or `ce-gd` counts only like a series description. Masks, label maps and dcm2niix side products (`_ph`, `_ROI` …) are skipped.
- Scope `open` (default) checks only what the header left open: T1w with unknown contrast, unknown weighting, weighting read from the description only. Localizers are never checked.

### Validation (open data, 2026-12-02)

| Model | Data (not seen in training) | Result |
|---|---|---|
| Header rules (`classify_series`) | 2,255 series: UPENN-GBM, VS-MC-RC, IDC, dcm_qa | weighting agreement 0.98 |
| HD-SEQ-ID, reoriented | UPENN-GBM 1,046 volumes / IXI 1,159 | 0.957 / 0.996 correct; false post-contrast 2.6 %, missed 3.1 % (UPENN) |
| DINOv2-S probe, leave-one-dataset-out | 17 dataset groups, brain T1/T1C/T2/FLAIR | mean macro-F1 0.92; contrast AUC per dataset 0.985 |
| Both | thin slabs (VS-MC-RC) | contrast not reliable → never decided from images there |
| **Combined rule** (DINO trained without these sites) | 1,150 T1 series: UPENN, VS, IXI | headers as exported: 92 % decided, 2/1,053 wrong (both wrong header tags), 98 % of post-contrast found. **Headers stripped**: 81 % decided, **0/926 wrong** (95 % CI ≤ 0.4 %); the rest stays `unknown` for review |
| **NIfTI** (same sites, DINO held out; shipped `check_series_images` code) | 2,505 files, 1,150 T1 | **no sidecar**: weighting 97.4 % correct (1,987/1,989 where both models agree), contrast 81 % decided, **0/926 wrong**, 24 % flagged for review. **Sidecar stripped**: weighting 98.8 % (all 15 errors are VS slabs, all flagged). **Sidecar as exported**: weighting 100 %, contrast 86 % decided, 1/486 wrong |

Known limits: contrast only on whole-brain series; spine/body contrast is not usable; 2D spin-echo T1 at some sites looks post-contrast to the DINO model, so it never decides alone. The full experiment notes are kept with the development data, not in this repo.

Multi-echo GRE, SWI and QSM (open data, 2026-12-07): the image models have no class for them, so the header label decides. openneuro ds008825 (Siemens 3 T QSM protocol, 5 echoes magnitude + phase, SEPIA QSM maps, 2 subjects) and ds007418 (7 T, 6 echoes, sparse sidecars): all 34 GRE / QSM files are labelled `other` (`multi-echo GRE, magnitude|phase`, `QSM map`); with 0.2.0 the QSM maps became T1w, echo 1 FLAIR/T2w, the other echoes SWI or FLAIR. ds004265 (Philips SWIp): 12/12 stay SWI (0.2.0: T2w/FLAIR).

Not human: ds004265 is **macaque** data (its README). HD-SEQ-ID calls its T1 TFE `T2star-DSCrelated` (p = 1.0) and DINO calls one of them T2; both models were trained on human brains, so this is out of their domain, not a model fault. The header label (T1w) is kept and the disagreement flagged. Do not use non-human data to judge the image models.

### Bundled tools

| Tool / weights | Used by | Source | License |
|---|---|---|---|
| HD-SEQ-ID (5 ResNet-18 folds) | `check_series_images` | [neuroAI-HD/HD-SEQ-ID](https://github.com/neuroAI-HD/HD-SEQ-ID), commit 3b687f1; weights from the project's download link, in `weights/hdseqid` with SHA256SUMS | Apache-2.0 (repository licence) |
| FSL `robustfov` (algorithm, ported to Python) | HD-SEQ-ID preprocessing | FSL bet2/robustfov.cc | see NOTICE |
| DINOv2-S encoder | `check_series_images` | [facebook/dinov2-small](https://huggingface.co/facebook/dinov2-small), revision ed25f3a, baked at build | Apache-2.0 |
| Stack heads (`model/head.pt`) | `check_series_images` | trained here on 24 open datasets (CC0, CC BY, CC BY-SA; no non-commercial data) | CC BY-SA 4.0 (share-alike from IXI and MSD) |
| dcm2niix | DICOM conversion (via `medmcp-dicom`) | [rordenlab/dcm2niix](https://github.com/rordenlab/dcm2niix) | BSD-style |

### Citation

- **HD-SEQ-ID** — Mahmutoglu MA, et al. Deep Learning-based Identification of Brain MRI Sequences Using a Model Trained on Large Multicentric Study Cohorts. *Radiology: Artificial Intelligence* (2023). [doi:10.1148/ryai.230095](https://doi.org/10.1148/ryai.230095)
- **DINOv2** — Oquab M, et al. DINOv2: Learning Robust Visual Features without Supervision. *TMLR* (2024). [arXiv:2304.07193](https://arxiv.org/abs/2304.07193)
- **dcm2niix** — Li X, et al. The first step for neuroimaging data analysis: DICOM to NIfTI conversion. *J Neurosci Methods* (2016). [doi:10.1016/j.jneumeth.2016.03.001](https://doi.org/10.1016/j.jneumeth.2016.03.001)

Full third-party attribution belongs in [`NOTICE`](NOTICE).

### Hardware requirements

- `check_series_images`: GPU recommended (under 1 GB VRAM); about 1–2 s per series, mostly DICOM conversion and loading. CPU works, roughly twice as slow.

---

## Skill inventory

| Skill | What it is for |
|---|---|
| `verify-mri-contrast` | When and how to confirm MRI weighting/contrast from the images before selecting series by contrast. |

Skills live in `src/<package>/skills/<task-name>/SKILL.md`. The `name:` field must match the directory name.

---

## Development

### Develop in the dev container (recommended)

This repo ships a dev container (`.devcontainer/`) with the full toolchain
(Python 3.12 + uv, `just`, git, Docker CLI). It derives from the shared
`medmcp-base` image, so build that once from the core repo first (`just docker-base`
in a `medmcp` checkout). Then open the repo with the **Dev Container** action in
PyCharm (2024.2+) or **Reopen in Container** in VS Code — `uv sync` runs on first
start. See the core repo's [CONTRIBUTING](https://github.com/medmcp/medmcp/blob/main/CONTRIBUTING.md)
for IDE specifics.

### Local install (alternative)

```bash
just setup     # install uv, sync dev environment, register pre-commit hooks
just check     # lint + format-check + typecheck + tests
just fix       # auto-fix lint and format
```

For local agent use, install the stack into its own uv tool environment:

```bash
uv tool install --editable .
```

The package registers itself via the `[medmcp.stacks]` entry point. The local
agent autodiscovers it on the next session — no manual config needed.

### Container image (deployment)

```bash
just docker-build           # build the stack image (FROM medmcp-base)
```

It is a stdio MCP server. The medmcp **core** launches it on demand via a
`stacks.d/<your-package>.toml` manifest (`docker run -i …`; GPU stacks add
`--device nvidia.com/gpu=all`, CDI), so deployment nodes need no host Python
install. Build both architectures — the core refuses to install a foreign-arch
image rather than failing later with "exec format error". Pin any GPU/CUDA build
in `pyproject.toml` against the fleet driver floor (CUDA 12.8 / driver R570).

### Staying in sync with the template

Files shared with [medmcp-template](https://github.com/medmcp/medmcp-template) are
listed in `scripts/shared-files.txt`. The **Template drift** workflow reports when
one of them diverges; `./scripts/sync-from-template.sh` pulls them back. A change
that belongs in every stack goes in the template, not here.

---

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md). Short version: fork, `just setup`, `just check`, open a PR against `main`.

### Contributors

<!-- ALL-CONTRIBUTORS-LIST:START - Do not remove or modify this section -->
<!-- prettier-ignore-start -->
<!-- markdownlint-disable -->
<!-- ALL-CONTRIBUTORS-LIST:END -->

This project follows the [all-contributors](https://allcontributors.org) specification — contributions of any kind are welcome!

## License

Code: [Apache 2.0](LICENSE). The stack's trained heads (`src/medmcp_seqcheck/model/`) are
CC BY-SA 4.0. Third-party tools and model weights bundled by this stack retain their own
licenses and are attributed in [`NOTICE`](NOTICE).
