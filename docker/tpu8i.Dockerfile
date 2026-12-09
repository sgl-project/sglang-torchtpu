# syntax=docker/dockerfile:1.7
#
# SGLang on Google Cloud TPU 8i (Sunfish, linux/arm64) via torch_tpu.
#
# Layers SGLang's runtime dependencies and editable installs of sglang and
# sglang-tpu onto the NPI TPU 8i TorchTPU nightly base image, preserving the
# base image's native arm64 PyTorch, torch_tpu, tcmalloc, and NPI libtpu.so
# (/libtpu/libtpu.so) while upgrading JAX/jaxlib to the pinned version in
# python/pyproject_tpu.toml (required for TPU_8I Pallas hardware metadata).
#
# Build on an arm64 host or via buildx/Cloud Build (`--platform=linux/arm64`):
#   docker buildx build --platform=linux/arm64 -f docker/tpu8i.Dockerfile -t <image> .
#
ARG BASE_IMAGE=us-docker.pkg.dev/cloud-tpu-v2-images-dev/tpu8i-staging/tpu8i_torchtpu_nightly_base:latest
FROM ${BASE_IMAGE} AS final

# TPU_LIBRARY_PATH=/libtpu/libtpu.so and
# LD_PRELOAD=/usr/lib/aarch64-linux-gnu/libtcmalloc.so.4 are inherited from
# the TPU 8i base image.
ENV DEBIAN_FRONTEND=noninteractive \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    SETUPTOOLS_SCM_PRETEND_VERSION=0.0.0.dev0 \
    SGLANG_BUILD_RUST_EXTS=none \
    SGLANG_PLATFORM=tpu

# System runtime dependencies not already present in tpu8i_torchtpu_nightly_base
# (which ships libgoogle-perftools-dev / libtcmalloc.so.4, git, curl, python3-dev).
# libssl-dev: HiCache page-hash extension; libsndfile1: soundfile audio backend;
# netcat-openbsd: multi-host startup/health scripts.
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
        libgomp1 \
        libibverbs1 \
        libsndfile1 \
        libssl-dev \
        netcat-openbsd \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /sgl-workspace/sglang

# Copy only the dependency manifest and cache warmer first so SGLang source
# changes do not invalidate the dependency layer.
COPY README.md LICENSE ./
COPY python/pyproject_tpu.toml ./python/pyproject.toml
COPY scripts/ci/tpu/warm_mmlu_cache.py ./scripts/ci/tpu/warm_mmlu_cache.py

# Install SGLang's TPU dependencies on arm64 while preserving the base image's
# native arm64 torch, torchvision, torch_tpu, and /libtpu/libtpu.so:
# - Strip x86_64-only pins (libtpu, tpu-sync-torch) and base-provided pins
#   (torch, torchvision, torch_tpu), plus the x86_64 private uv source table.
# - Constrain torch/torchvision/torch_tpu to the exact versions already
#   installed in the base image so transitive deps cannot overwrite them.
# - Keep jax/jaxlib from pyproject_tpu.toml so JAX upgrades from the base
#   image's 0.9.x to the pinned 0.11.x with ChipVersion.TPU_8I support.
RUN cd python && \
    mkdir -p sglang && \
    touch sglang/__init__.py && \
    command -v uv >/dev/null 2>&1 || pip install --no-cache-dir uv && \
    pip freeze | grep -Ei '^(torch|torchvision)==' \
      > /tmp/tpu8i-base-constraints.txt && \
    cat /tmp/tpu8i-base-constraints.txt && \
    python3 -c 'import pathlib, re; p = pathlib.Path("pyproject.toml"); s = p.read_text(); s = re.sub(r"^\s*\"(torch_tpu|tpu-sync-torch|libtpu|torch|torchvision)==[^\"]*\",?\s*\n", "", s, flags=re.MULTILINE); s = re.sub(r"\n\[\[tool\.uv\.index\]\].*", "\n", s, flags=re.DOTALL); p.write_text(s)' && \
    uv pip install --system --no-cache \
      --index-strategy unsafe-best-match \
      --extra-index-url https://download.pytorch.org/whl/cpu \
      -c /tmp/tpu8i-base-constraints.txt \
      ".[dev_tpu,diffusion_tpu]" && \
    uv pip uninstall --system sglang && \
    rm -rf sglang /tmp/tpu8i-base-constraints.txt && \
    # x86_64 tpu-base.Dockerfile gets triton transitively from PyPI torch, whereas
    # the arm64 base ships CPU torch without triton; sglang_tpu/hooks and
    # dp_attention/rotary_triton import triton unconditionally at startup.
    uv pip install --system --no-cache "antlr4-python3-runtime==4.9.3" "sgl-eval==0.1.0" "triton==3.6.0"

# Fill sgl-eval's MMLU cache so accuracy evals can run offline.
RUN python3 scripts/ci/tpu/warm_mmlu_cache.py

# Verify base stack integrity: NPI libtpu.so intact, no PyPI libtpu wheel
# pulled in, native arm64 torch_tpu preserved, and JAX exposes ChipVersion.TPU_8I.
RUN test -f /libtpu/libtpu.so \
 && ! pip show libtpu >/dev/null 2>&1 \
 && pip show torch_tpu >/dev/null 2>&1 \
 && python3 -c "import torch, jax, triton; from jax.experimental.pallas import tpu as pltpu; assert hasattr(pltpu.ChipVersion, 'TPU_8I'), 'JAX lacks TPU_8I'; print('torch', torch.__version__, '| jax', jax.__version__, '| triton', triton.__version__)" \
 && (python3 -c "import torch_tpu; print('torch_tpu OK:', torch_tpu.__file__)" \
       || echo "warn: torch_tpu import needs a TPU device; deferring to the on-hardware test")

# Copy source trees
COPY README.md LICENSE NOTICE ./
COPY python     ./python
COPY sglang_tpu ./sglang_tpu
COPY pyproject.toml ./pyproject.toml
COPY test       ./test
COPY scripts    ./scripts
COPY benchmark  ./benchmark

# Swap the TPU dependency manifest into place (without x86_64-only pins).
RUN cd python && rm -f pyproject.toml && cp pyproject_tpu.toml pyproject.toml \
 && python3 -c 'import pathlib, re; p = pathlib.Path("pyproject.toml"); s = p.read_text(); s = re.sub(r"^\s*\"(torch_tpu|tpu-sync-torch|libtpu|torch|torchvision)==[^\"]*\",?\s*\n", "", s, flags=re.MULTILINE); s = re.sub(r"\n\[\[tool\.uv\.index\]\].*", "\n", s, flags=re.DOTALL); p.write_text(s)'

# Install SGLang and the TPU plugin in editable mode without reinstalling deps.
ARG SGLANG_VERSION=""
ARG SGLANG_TPU_VERSION=""
RUN if [ -n "$SGLANG_VERSION" ]; then export SETUPTOOLS_SCM_PRETEND_VERSION_FOR_SGLANG="$SGLANG_VERSION"; fi \
 && if [ -n "$SGLANG_TPU_VERSION" ]; then export SETUPTOOLS_SCM_PRETEND_VERSION_FOR_SGLANG_TPU="$SGLANG_TPU_VERSION"; fi \
 && pip install --no-deps -e ./python && pip install --no-deps -e .

# Override the base image's accelerator-trapping entrypoint so K8s/CDK commands
# and CPU-only unit tests behave identically to docker/tpu.Dockerfile.
ENTRYPOINT []
CMD ["/bin/bash"]
