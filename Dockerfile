# Base image pinned by digest (python:3.10-slim as of 2026-10-06) so rebuilds
# are reproducible; bump deliberately.
FROM python:3.10-slim@sha256:6ff506466f8b1e981719b468cc0023b8ef000b983cdec0eafe119d01f379e31d AS env-builder

ARG GIT_SHA=unknown
ARG IMAGE_TAG=unset
ARG IMAGE_DIGEST=unset

# Install system build tools
RUN apt-get update && apt-get install -y \
    build-essential \
    curl \
    git \
    && rm -rf /var/lib/apt/lists/*

# Install uv
COPY --from=ghcr.io/astral-sh/uv:0.9.7 /uv /uvx /bin/

WORKDIR /app

LABEL org.opencontainers.image.revision=$GIT_SHA
LABEL org.opencontainers.image.version=$IMAGE_TAG

# Copy project files (including .git for faster HF Spaces dev)
# CACHE BUST: 2026-02-10 - Added setuptools to fix pkg_resources import
COPY pyproject.toml uv.lock README.md ./
COPY .git/ ./.git/
COPY src/ ./src/
# Served at /terms (the terms of use)
COPY LICENSE ./
# COPY of a directory copies its contents, so metadata/ needs its own line.
COPY data/*.csv ./data/
COPY data/metadata/ ./data/metadata/

# Install exactly the versions in uv.lock (all deps are public HTTPS).
# --frozen fails the build if uv.lock is out of date instead of re-resolving,
# so the image always matches the lock that was tested.
# IMPORTANT: setuptools (pinned <70 in pyproject) provides pkg_resources,
# required by pytorch_lightning.
RUN uv sync --frozen --no-dev

# Create non-root user for runtime
RUN useradd -m -u 1000 user && \
    chown -R user:user /app

USER user

ENV PATH="/app/.venv/bin:$PATH"
ENV MOSAIC_BUILD_SHA=$GIT_SHA
ENV MOSAIC_IMAGE_TAG=$IMAGE_TAG
ENV MOSAIC_IMAGE_DIGEST=$IMAGE_DIGEST
# Set OMP_NUM_THREADS to a safe default to avoid libgomp errors
ENV OMP_NUM_THREADS=4
# Prevent PyTorch from calling getpass.getuser() which fails with arbitrary UIDs
# (common in OpenShift/Kubernetes environments)
ENV TORCHINDUCTOR_CACHE_DIR=/tmp/torchinductor_cache

# Run the web UI under a supervisor that restarts it after a fatal CUDA error
# or a wedged analysis (see src/mosaic/health.py). CLI runs are unaffected.
ENV MOSAIC_SUPERVISE=1

EXPOSE 7860

# The mosaic command (mosaic.launcher) supervises the UI when MOSAIC_SUPERVISE=1
CMD ["mosaic"]
