#!/bin/bash
# Build the Rust TreeCore extension (sglang.srt.mem_cache.rust_tree_core.mem_cache)
# against the installed torch and stage it under OUT_DIR.
#
# Used by tpu.Dockerfile: the TPU pyproject builds no Rust extensions and the
# image ships no rust/ sources, so the runtime loader imports this bundled module
# instead of falling back to the Python TreeCore.
#
# Usage: build_tpu_rust_tree_core.sh <source root> <output dir>
set -euxo pipefail

SRC="$(cd "$1" && pwd)"
OUT_DIR="$2"
CRATE_DIR="${SRC}/rust/sglang-radix-tree"

bash "${SRC}/scripts/ci/utils/install_rustup.sh"
export PATH="${CARGO_HOME:-$HOME/.cargo}/bin:${PATH}"

# The same libtorch/PyO3 environment the runtime loader and setup.py use.
eval "$(python3 - "${SRC}" "${CRATE_DIR}" <<'PY'
import pathlib
import shlex
import sys

import torch

src, crate = map(pathlib.Path, sys.argv[1:])
sys.path.insert(0, str(src / "python/sglang/srt/rust_extensions"))
from torch_build import torch_build_configuration

build = torch_build_configuration(
    compat_header=crate / "torch_compat.h",
    python_module="sglang.srt.mem_cache.rust_tree_core.mem_cache",
    torch_module=torch,
    include_absolute_rpath=False,
)
for key, value in build.environment.items():
    print(f"export {key}={shlex.quote(value)}")
PY
)"

cd "${CRATE_DIR}"
cargo build --release --locked --features python-extension

suffix="$(python3 -c 'import sysconfig; print(sysconfig.get_config_var("EXT_SUFFIX"))')"
mkdir -p "${OUT_DIR}"
cp target/release/libmem_cache.so "${OUT_DIR}/mem_cache${suffix}"
ls -la "${OUT_DIR}"
