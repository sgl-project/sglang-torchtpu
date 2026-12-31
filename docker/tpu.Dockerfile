# syntax=docker/dockerfile:1.7
#
# SGLang on Google Cloud TPU (tpu7x) via torch_tpu
# Builds on top of sglang-tpu-base (which provides all pinned dependencies).
#
ARG BASE_IMAGE=us-central1-docker.pkg.dev/sglang-torchtpu/sglang-torchtpu-ci/sglang-tpu-base:latest

# Build the Rust TreeCore extension (rust/sglang-radix-tree) against the base
# image's torch, in its own stage so the Rust toolchain stays out of the image.
FROM ${BASE_IMAGE} AS rust_tree_core
SHELL ["/bin/bash", "-o", "pipefail", "-c"]
WORKDIR /build
COPY rust/rust-toolchain.toml ./rust/rust-toolchain.toml
# Includes the crate's own Cargo.lock for `cargo build --locked`
# (.dockerignore's Cargo.lock entry matches only the root one).
COPY rust/sglang-radix-tree ./rust/sglang-radix-tree
COPY python/sglang/srt/rust_extensions/torch_build.py ./python/sglang/srt/rust_extensions/torch_build.py
COPY scripts/tpu/build_rust_tree_core.py ./scripts/tpu/build_rust_tree_core.py
# rustup installs the toolchain pinned in rust/rust-toolchain.toml.
RUN curl --proto '=https' --tlsv1.2 --retry 3 --retry-delay 2 -sSf https://sh.rustup.rs \
        | sh -s -- -y --profile minimal --default-toolchain none \
    && export PATH="/root/.cargo/bin:${PATH}" \
    && (cd rust/sglang-radix-tree && rustup toolchain install) \
    && python scripts/tpu/build_rust_tree_core.py --output-dir /out

FROM ${BASE_IMAGE} AS final

WORKDIR /sgl-workspace/sglang

# Copy source trees
COPY README.md LICENSE NOTICE ./
COPY python    ./python
COPY sglang_tpu ./sglang_tpu
COPY pyproject.toml ./pyproject.toml
COPY test      ./test
COPY scripts   ./scripts
COPY benchmark ./benchmark
# The Rust TreeCore module, imported as the bundled
# sglang.srt.mem_cache.rust_tree_core.mem_cache (no rust/ sources in the image).
COPY --from=rust_tree_core /out/ ./python/sglang/srt/mem_cache/rust_tree_core/

# Swap the TPU dependency manifest into place
RUN cd python && rm -f pyproject.toml && cp pyproject_tpu.toml pyproject.toml

# Install SGLang and the TPU plugin in editable mode without reinstalling
# dependencies. Fast build on top of base.
# setuptools-scm cannot read a version here (.git is not in the build context),
# so release builds pass SGLANG_VERSION (fork sglang) and SGLANG_TPU_VERSION
# (sglang-tpu); CI builds leave them empty and get the 0.0.0.dev0 fallback.
# Only export when set: an empty pretend version is not the same as an unset one.
ARG SGLANG_VERSION=""
ARG SGLANG_TPU_VERSION=""
RUN if [ -n "$SGLANG_VERSION" ]; then export SETUPTOOLS_SCM_PRETEND_VERSION_FOR_SGLANG="$SGLANG_VERSION"; fi \
 && if [ -n "$SGLANG_TPU_VERSION" ]; then export SETUPTOOLS_SCM_PRETEND_VERSION_FOR_SGLANG_TPU="$SGLANG_TPU_VERSION"; fi \
 && pip install --no-deps -e ./python && pip install --no-deps -e .

# Both TPU platform entry points (tpu = mode A, tpu_oot = mode B) come from the
# plugin's metadata (sglang_tpu/README.md); fail the build if either is missing.
RUN python -c "from importlib.metadata import entry_points; \
eps = {ep.name: ep.dist.name for ep in entry_points(group='sglang.srt.platforms')}; \
assert eps.get('tpu') == eps.get('tpu_oot') == 'sglang-tpu', eps"

# Run in Mode B (out-of-tree plugin platform) by default, overriding older
# base images until sglang-tpu-base is rebuilt.
ENV SGLANG_PLATFORM=tpu_oot

# Load the Rust TreeCore extension against the image's torch.
RUN python -c "from sglang.srt.mem_cache.rust_tree_core.extension import bindings; \
assert hasattr(bindings.RustUnifiedTreeCoreBinding, 'touch_match_path'); \
print('Rust TreeCore extension OK:', bindings.__file__)"

CMD ["/bin/bash"]
