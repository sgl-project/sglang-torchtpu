"""Build the Rust TreeCore extension (rust/sglang-radix-tree) for a TPU image.

TPU images install SGLang without Rust extensions (SGLANG_BUILD_RUST_EXTS=none)
and carry no Rust toolchain, so the TreeCore loader cannot build the module at
startup. This builds it once against the PyTorch of the running interpreter,
with the same torch build settings as the loader and the wheel build
(python/sglang/srt/rust_extensions/torch_build.py), and writes it as
``mem_cache<EXT_SUFFIX>`` into the ``sglang.srt.mem_cache.rust_tree_core``
package directory, where the loader imports it as the bundled module. Needs
``cargo`` on PATH (the toolchain pinned in rust/rust-toolchain.toml).

Usage (from an SGLang checkout, with the image's torch installed):

    python scripts/tpu/build_rust_tree_core.py [--output-dir DIR]

Without --output-dir the module goes into the installed sglang package.
"""

import argparse
import importlib.util
import os
import runpy
import shutil
import subprocess
import sysconfig
import tempfile
import tomllib
from pathlib import Path

_REPO = Path(__file__).resolve().parents[2]
_CRATE = _REPO / "rust" / "sglang-radix-tree"
_TORCH_BUILD = (
    _REPO / "python" / "sglang" / "srt" / "rust_extensions" / "torch_build.py"
)
_PACKAGE = "sglang.srt.mem_cache.rust_tree_core"


def _default_output_dir() -> Path:
    spec = importlib.util.find_spec(_PACKAGE)
    if spec is None or not spec.submodule_search_locations:
        raise SystemExit(f"{_PACKAGE} is not importable; pass --output-dir")
    return Path(list(spec.submodule_search_locations)[0])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help=f"where to write the module (default: the installed {_PACKAGE})",
    )
    args = parser.parse_args()

    manifest = tomllib.loads((_CRATE / "Cargo.toml").read_text(encoding="utf-8"))
    metadata = manifest["package"]["metadata"]["sglang"]
    python_module = metadata["python-module"]
    if python_module.rpartition(".")[0] != _PACKAGE:
        raise SystemExit(f"unexpected TreeCore module {python_module}")
    build = runpy.run_path(os.fspath(_TORCH_BUILD))["torch_build_configuration"](
        compat_header=_CRATE / metadata["torch-compat-header"],
        python_module=python_module,
    )
    output_dir = args.output_dir or _default_output_dir()
    output_dir.mkdir(parents=True, exist_ok=True)
    output = output_dir / (
        python_module.rpartition(".")[2] + sysconfig.get_config_var("EXT_SUFFIX")
    )

    with tempfile.TemporaryDirectory(prefix="rust-tree-core-") as target_dir:
        command = ["cargo", "build", "--release", "--locked"]
        if metadata.get("features"):
            command += ["--features", ",".join(metadata["features"])]
        environment = dict(build.environment, CARGO_TARGET_DIR=target_dir)
        print("+", " ".join(command), flush=True)
        subprocess.run(command, cwd=_CRATE, env=environment, check=True)
        library = Path(target_dir) / "release" / f"lib{manifest['lib']['name']}.so"
        shutil.copyfile(library, output)
    print(f"wrote {output}")


if __name__ == "__main__":
    main()
