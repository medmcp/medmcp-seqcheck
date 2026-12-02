# syntax=docker/dockerfile:1
#
# medmcp-seqcheck — stack packaged as a fixed-environment MCP stdio server.
# Derives from the shared `medmcp-base` image (built in the medmcp core repo:
# `just docker-base`). CPU stacks just use it; GPU stacks request the GPU in their
# stacks.d manifest (`--device nvidia.com/gpu=all`, CDI). Add any system packages
# or baked model weights your tools need before `uv sync`.
ARG BASE_IMAGE=medmcp-base:dev
FROM ${BASE_IMAGE} AS runtime

# Stack metadata for one-click install/discovery (read via `docker inspect`, never
# by executing the image). Keep name/skills_path in sync with the package; set
# "gpu": true for GPU stacks (the core then launches with --device nvidia.com/gpu=all).
LABEL org.medmcp.stack='{"name": "medmcp-seqcheck", "gpu": true, "tool_timeout_sec": 1800, "skills_path": "/app/src/medmcp_seqcheck/skills"}'

# What this image is: the stack version (pyproject's, passed in by the image workflow)
# and the commit it was built from, as the standard OCI labels. A local build without
# the build args says so instead of claiming a version.
ARG STACK_VERSION=0.0.0+local
ARG VCS_REF=unknown
LABEL org.opencontainers.image.version="${STACK_VERSION}" \
      org.opencontainers.image.revision="${VCS_REF}" \
      org.opencontainers.image.source="https://github.com/medmcp/medmcp-seqcheck"

RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Dependencies first (multi-gigabyte torch layer keyed on the lock only).
COPY pyproject.toml uv.lock README.md LICENSE ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --no-install-project \
 && find /app/.venv -name '__pycache__' -type d -prune -exec rm -rf {} +

# Weights. DINOv2-S (Apache-2.0) from Hugging Face at a pinned revision, checked
# against the file's sha256; HD-SEQ-ID's five folds (Apache-2.0) from this repo,
# checked against SHA256SUMS. The stack's own heads ship inside the package.
ENV MEDMCP_SEQCHECK_WEIGHTS=/opt/medmcp-seqcheck
ARG DINOV2_REVISION=ed25f3a31f01632728cabb09d1542f84ab7b0056
ARG DINOV2_SHA256=ae1e99fcefd534ed978cdeb8326f08030c96e28b7a81ffcbc98a857c84d14be1
RUN /app/.venv/bin/python -c "import sys; from huggingface_hub import snapshot_download; \
snapshot_download('facebook/dinov2-small', revision=sys.argv[1], local_dir=sys.argv[2], \
allow_patterns=['config.json', 'model.safetensors'])" \
        "${DINOV2_REVISION}" "${MEDMCP_SEQCHECK_WEIGHTS}/dinov2-small" \
 && echo "${DINOV2_SHA256}  ${MEDMCP_SEQCHECK_WEIGHTS}/dinov2-small/model.safetensors" | sha256sum -c - \
 && rm -rf "${MEDMCP_SEQCHECK_WEIGHTS}/dinov2-small/.cache"
COPY weights/hdseqid ${MEDMCP_SEQCHECK_WEIGHTS}/hdseqid
RUN cd ${MEDMCP_SEQCHECK_WEIGHTS}/hdseqid && sha256sum -c SHA256SUMS

COPY src ./src
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev \
 && find /app/.venv -name '__pycache__' -type d -prune -exec rm -rf {} +

# Load both models once (on CPU) so missing or mismatched weights fail the build,
# not the first tool call; also checks that dcm2niix is reachable.
RUN HF_HUB_OFFLINE=1 /app/.venv/bin/python -c \
    "from medmcp_seqcheck.models import load_models; load_models(); \
from medmcp_seqcheck.image.volume import _dcm2niix; print(_dcm2niix())"

ENV PATH=/app/.venv/bin:$PATH \
    UV_NO_SYNC=1 \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1

# stdio MCP server. tini reaps the process and forwards signals; stdio passes through.
ENTRYPOINT ["tini", "--", "medmcp-seqcheck"]
