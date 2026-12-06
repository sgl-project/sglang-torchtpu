# Adapted from vllm-project/vllm-torchtpu (Apache-2.0), commit c78529c; modified.
# Source: tools/megakernel/__main__.py
# SPDX-License-Identifier: Apache-2.0
"""Write Kimi-K3.1-Pro and its DSpark draft in the programs' per-rank layout
(host-side, no TPU; see ``preshard``):

    python -m sglang_tpu.k3_programs.tools preshard k3 --checkpoint DIR --output DIR
    python -m sglang_tpu.k3_programs.tools preshard prefill --checkpoint DIR --output DIR
    python -m sglang_tpu.k3_programs.tools preshard dspark --draft DIR \\
        --checkpoint DIR --output DIR
"""

from __future__ import annotations

import argparse
import os
import sys
import time

from sglang_tpu.k3_programs.tools import preshard

T0 = time.perf_counter()


def log(msg: str) -> None:
    print(f"[{time.perf_counter() - T0:7.1f}s] {msg}", flush=True)


def parser() -> argparse.ArgumentParser:
    top = argparse.ArgumentParser(
        prog="python -m sglang_tpu.k3_programs.tools",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    commands = top.add_subparsers(dest="command", required=True)
    preshard.add_arguments(
        commands.add_parser(
            "preshard", help="write the checkpoints in the kernels' per-rank layout"
        )
    )
    return top


def main(argv: list[str]) -> int:
    args = parser().parse_args(argv)
    os.environ.setdefault("JAX_PLATFORMS", "cpu")
    status = preshard.run(args, log)
    log("done")
    return status


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
