# Adapted from vllm-project/vllm-torchtpu (Apache-2.0), commit c78529c; modified.
# Source: tools/megakernel/preshard.py
# SPDX-License-Identifier: Apache-2.0
"""Write the checkpoints in the kernels' per-rank layout (``preshard``).

    preshard k3 --checkpoint DIR --output DIR [--ranks 0,1,..] [--in-flight 4]
    preshard prefill --checkpoint DIR --output DIR
    preshard dspark --draft DIR --checkpoint DIR --output DIR [--max-position 16384]

The HF checkpoint is organized by layer (every expert of a layer spread over
the safetensors shards), so loading it directly reads nearly all of it on
every host. ``k3`` reads Kimi-K3.1-Pro's checkpoint once and writes, per rank,
the arrays the programs load (``kernels.rank_loader`` streams them onto the
TPU):

    DIR/layout.json
    DIR/rank00/index.json           file, offset, shape and dtype per family
    DIR/rank00/dense.bin            every non-expert family, back to back
    DIR/rank00/expert_gu_{0..3}.bin packed MXFP4 gate/up, by layer range
    DIR/rank00/expert_gus.bin       gate/up E8M0 scales
    DIR/rank00/expert_down_{0,1}.bin, expert_ds.bin

``k3`` converts the ranks ``--ranks`` lists (default all 32), ``--in-flight``
at a time; ``--upload`` copies each finished file to a directory (e.g. a
gcsfuse path) and drops the local copy. ``prefill`` writes
``DIR/prefill-sp-cache/layout.json`` and six BF16 family files for layers
1..92: latent projections replicated, shared-expert channels grouped by rank
parity, one layer in memory at a time; it refuses to overwrite an existing
cache directory. ``dspark`` writes the DSpark draft's shards
(``kernels.dspark.save_kernel_shards``) into ``DIR/dspark-<revision[:8]>``,
where the draft looks for them, with the embedding and LM head it shares read
from the target checkpoint. All three run where they are started, without a
TPU.
"""

from __future__ import annotations

import contextlib
import errno
import json
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

FORMAT = 1
GU_FILES = 4  # gate/up split into layer ranges
DOWN_FILES = 2
EXPERT_FAMILIES = ("expert_gu", "expert_gus", "expert_down", "expert_ds")
EXPERT_DTYPES = {
    "expert_gu": np.uint32,
    "expert_gus": np.uint8,
    "expert_down": np.uint32,
    "expert_ds": np.uint8,
}
LAYERS = 93


def add_arguments(parser) -> None:
    sub = parser.add_subparsers(dest="target", required=True)
    model = sub.add_parser("k3", help="the Kimi-K3.1-Pro checkpoint")
    model.add_argument(
        "--checkpoint", required=True, help="the Kimi-K3.1-Pro checkpoint"
    )
    model.add_argument("--output", required=True)
    model.add_argument("--ranks", default="", help="ranks to convert (default: all 32)")
    model.add_argument(
        "--in-flight", type=int, default=4, help="ranks converted concurrently per host"
    )
    model.add_argument(
        "--skip-complete",
        action="store_true",
        help="with --upload: skip ranks whose index.json there lists only files that exist",
    )
    model.add_argument(
        "--upload",
        default="",
        help="copy each finished file to DIR (e.g. a gcsfuse path) and drop the local "
        "copy: a host then holds a few files a rank, not its whole pre-shard",
    )
    prefill = sub.add_parser("prefill", help="the prefill projection cache")
    prefill.add_argument(
        "--checkpoint", required=True, help="the Kimi-K3.1-Pro checkpoint"
    )
    prefill.add_argument("--output", required=True)
    draft = sub.add_parser("dspark", help="the DSpark draft")
    draft.add_argument(
        "--draft",
        required=True,
        help="the DSpark draft checkpoint (Inferact/Kimi-K3.1-Pro-DSpark)",
    )
    draft.add_argument(
        "--checkpoint",
        default="",
        help="the target checkpoint, for the embedding and LM head the draft "
        "shares with it",
    )
    draft.add_argument("--output", required=True)
    draft.add_argument(
        "--max-position",
        type=int,
        default=16384,
        help="RoPE table length (the loader regenerates it)",
    )


def _modules():
    """The checkpoint readers, imported directly: the op registry would bring
    in torch_tpu, which a host-side conversion must not touch."""
    import importlib

    return tuple(
        importlib.import_module(f"sglang_tpu.k3_programs.kimi_k3.kernels.{m}")
        for m in ("load", "dspark")
    )


def _layer_ranges(layers: int, files: int):
    edges = [round(i * layers / files) for i in range(files + 1)]
    return [(edges[i], edges[i + 1]) for i in range(files)]


def _experts_of(checkpoint, rank: int) -> tuple[int, int, int]:
    """``(first expert, experts, quarter)``: the rank's slice of a layer's
    experts (8 expert groups of 4 ranks, each rank a quarter of the
    intermediate dimension)."""
    count = checkpoint.config.experts // 8
    return count * (rank // 4), count, rank % 4


def dense_value(checkpoint, name: str, rank: int, layer: int | None):
    """A dense family's rank slice at checkpoint ``layer`` (None: a family
    that is not per layer)."""
    return checkpoint.dense_selected(name, 0 if layer is None else layer, rank)


def expert_values(checkpoint, rank: int, layer: int) -> dict[str, np.ndarray]:
    first, count, part = _experts_of(checkpoint, rank)
    gate_up, gate_up_scales, downs, down_scale = checkpoint.experts(
        layer, first, count, part=part, parts=4
    )
    return {
        name: np.ascontiguousarray(np.asarray(value, EXPERT_DTYPES[name]))
        for name, value in zip(
            EXPERT_FAMILIES, (gate_up, gate_up_scales, downs, down_scale)
        )
    }


class Uploader:
    """Copies finished files to ``directory`` (same relative path) in the
    background and removes the local copies."""

    def __init__(self, directory: str, output: Path, threads: int = 4) -> None:
        self.directory, self.output = Path(directory), output
        self.pool = ThreadPoolExecutor(threads)
        self.futures = []

    def _copy(self, path: Path) -> None:
        target = self.directory / path.relative_to(self.output)
        target.parent.mkdir(parents=True, exist_ok=True)
        for attempt in range(5):
            try:
                if attempt:  # gcsfuse: an object written through another mount is a stale handle here
                    with contextlib.suppress(FileNotFoundError):
                        target.unlink()
                shutil.copyfile(path, target)
                break
            except OSError as error:
                if error.errno != errno.ESTALE or attempt == 4:
                    raise
                time.sleep(1 + 2 * attempt)
        path.unlink()

    def complete(self, rank: int) -> bool:
        """Whether rank ``rank`` is already there: its index.json lists only
        files that exist (an interrupted copy leaves no object)."""
        rank_dir = self.directory / f"rank{rank:02d}"
        try:
            index = json.loads((rank_dir / "index.json").read_text())
        except (OSError, ValueError):
            return False
        names = {"dense.bin"}
        for family in index.get("families", {}).values():
            names.update(family.get("files", [family.get("file", "dense.bin")]))
        return (
            index.get("rank") == rank
            and all((rank_dir / n).is_file() for n in names)
            and all(family in index["families"] for family in EXPERT_FAMILIES)
        )

    def put(self, path: Path) -> None:
        self.futures.append(self.pool.submit(self._copy, path))

    def wait(self) -> None:
        for future in self.futures:
            future.result()
        self.pool.shutdown()


def convert_rank(
    load, checkpoint, rank: int, output: Path, log, upload: Uploader | None = None
) -> dict:
    """Write one rank's files; returns its index. With ``upload`` each file
    goes out (and its local copy away) as soon as it is complete."""
    shapes = load.selected_local_shapes(
        LAYERS,
        checkpoint.config.dim,
        vocab=checkpoint.config.vocab,
        dsa=checkpoint.config.dsa,
    )
    rank_dir = output / f"rank{rank:02d}"
    rank_dir.mkdir(parents=True, exist_ok=True)
    index = {"format": FORMAT, "rank": rank, "layers": LAYERS, "families": {}}
    started = time.perf_counter()

    offset = 0
    with open(rank_dir / "dense.bin", "wb") as dense:
        for name, shape in shapes.items():
            if name in EXPERT_FAMILIES:
                continue
            ids = load._family_layers(checkpoint.config, name, LAYERS)
            if ids is None:
                value = dense_value(checkpoint, name, rank, None)
            else:
                first = dense_value(checkpoint, name, rank, ids[0])
                value = np.empty((len(ids), *first.shape), first.dtype)
                value[0] = first
                with ThreadPoolExecutor(checkpoint.READ_THREADS) as pool:
                    for i, layer_value in enumerate(
                        pool.map(
                            lambda layer, name=name: dense_value(
                                checkpoint, name, rank, layer
                            ),
                            ids[1:],
                        ),
                        start=1,
                    ):
                        value[i] = layer_value
            if tuple(value.shape) != tuple(shape):
                raise ValueError((name, value.shape, shape))
            value = np.ascontiguousarray(value)
            dense.write(value.tobytes())
            index["families"][name] = {
                "file": "dense.bin",
                "offset": offset,
                "shape": list(value.shape),
                "dtype": str(value.dtype),
            }
            offset += value.nbytes
            del value
    log(
        f"rank {rank}: dense families written ({offset / 1e9:.1f} GB) "
        f"after {time.perf_counter() - started:.0f} s"
    )
    if upload is not None:
        upload.put(rank_dir / "dense.bin")

    expert_layers = LAYERS - 1
    ranges = {
        "expert_gu": _layer_ranges(expert_layers, GU_FILES),
        "expert_gus": [(0, expert_layers)],
        "expert_down": _layer_ranges(expert_layers, DOWN_FILES),
        "expert_ds": [(0, expert_layers)],
    }
    files = {
        name: (
            [f"{name}_{k}.bin" for k in range(len(spans))]
            if len(spans) > 1
            else [f"{name}.bin"]
        )
        for name, spans in ranges.items()
    }
    with contextlib.ExitStack() as stack:
        handles = {
            name: [stack.enter_context(open(rank_dir / f, "wb")) for f in names]
            for name, names in files.items()
        }
        for position, layer in enumerate(range(1, LAYERS)):
            for name, array in expert_values(checkpoint, rank, layer).items():
                if tuple(array.shape) != tuple(shapes[name][1:]):
                    raise ValueError((name, array.shape, shapes[name]))
                k = next(
                    k for k, (lo, hi) in enumerate(ranges[name]) if lo <= position < hi
                )
                handles[name][k].write(array.tobytes())
                if (
                    upload is not None
                    and len(files[name]) > 1
                    and position == ranges[name][k][1] - 1
                ):
                    handles[name][k].close()  # this layer range is complete
                    upload.put(rank_dir / files[name][k])
            if layer % 8 == 0 or layer == LAYERS - 1:
                log(
                    f"rank {rank}: expert layer {layer}/{LAYERS - 1} "
                    f"after {time.perf_counter() - started:.0f} s"
                )
    for name in EXPERT_FAMILIES:
        index["families"][name] = {
            "files": files[name],
            "layer_ranges": [list(r) for r in ranges[name]],
            "shape": list(shapes[name]),
            "dtype": np.dtype(EXPERT_DTYPES[name]).name,
        }
    (rank_dir / "index.json").write_text(json.dumps(index, indent=1))
    if upload is not None:
        for name in EXPERT_FAMILIES:
            if len(files[name]) == 1:
                upload.put(rank_dir / files[name][0])
        upload.put(rank_dir / "index.json")
    log(f"rank {rank}: done in {time.perf_counter() - started:.0f} s")
    return index


def write_k3(args, log) -> None:
    load, _ = _modules()
    ranks = [int(r) for r in args.ranks.split(",")] if args.ranks else list(range(32))
    checkpoint = load.Checkpoint(args.checkpoint)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    (output / "layout.json").write_text(
        json.dumps(
            {
                "format": FORMAT,
                "checkpoint": str(args.checkpoint),
                "layers": LAYERS,
                "ranks": 32,
                "gate_up_files": GU_FILES,
                "down_files": DOWN_FILES,
            },
            indent=1,
        )
    )
    upload = Uploader(args.upload, output) if getattr(args, "upload", "") else None
    if upload is not None and getattr(args, "skip_complete", False):
        done = [r for r in ranks if upload.complete(r)]
        ranks = [r for r in ranks if r not in done]
        log(f"ranks {done} already in {args.upload}; converting {ranks}")
    if upload is not None:
        upload.put(output / "layout.json")
    started = time.perf_counter()
    with ThreadPoolExecutor(max(1, args.in_flight)) as pool:
        list(
            pool.map(
                lambda rank: convert_rank(load, checkpoint, rank, output, log, upload),
                ranks,
            )
        )
    if upload is not None:
        upload.wait()
        log(f"ranks {ranks} uploaded to {args.upload}")
    log(f"ranks {ranks} converted in {time.perf_counter() - started:.0f} s")


def prefill_projection_values(load, checkpoint, layer: int) -> dict[str, np.ndarray]:
    stem = f"{load.PREFIX}layers.{layer}.block_sparse_moe."
    values = {
        "latent_down": np.ascontiguousarray(
            np.pad(
                checkpoint.read(stem + "routed_expert_down_proj.weight").T,
                ((0, 0), (0, 512)),
            )
        ),
        "latent_up": np.ascontiguousarray(
            checkpoint.read(stem + "routed_expert_up_proj.weight").T
        ),
    }
    shared = {
        name: checkpoint.read(stem + f"shared_experts.{name}_proj.weight")
        for name in ("gate", "up", "down")
    }
    for parity in (0, 1):
        channels = np.concatenate(
            [np.arange(rank * 192, (rank + 1) * 192) for rank in range(parity, 32, 2)]
        )
        values[f"shared_gu_{parity}"] = np.ascontiguousarray(
            np.concatenate(
                (shared["gate"][channels].T, shared["up"][channels].T), axis=1
            )
        )
        values[f"shared_down_{parity}"] = np.ascontiguousarray(
            shared["down"][:, channels].T
        )
    return values


def write_prefill(args, log) -> None:
    load, _ = _modules()
    checkpoint = load.Checkpoint(args.checkpoint)
    output = Path(args.output) / "prefill-sp-cache"
    output.mkdir(parents=True, exist_ok=False)
    shapes = {
        "latent_down": (7168, 4096),
        "latent_up": (3584, 7168),
        "shared_gu_0": (7168, 6144),
        "shared_gu_1": (7168, 6144),
        "shared_down_0": (3072, 7168),
        "shared_down_1": (3072, 7168),
    }
    layout = {
        "format": FORMAT,
        "layers": LAYERS,
        "checkpoint": str(args.checkpoint),
        "families": {
            name: {
                "file": f"{name}.bin",
                "shape": [LAYERS - 1, *shape],
                "dtype": "bfloat16",
            }
            for name, shape in shapes.items()
        },
    }
    started = time.perf_counter()
    with contextlib.ExitStack() as stack:
        handles = {
            name: stack.enter_context(open(output / f"{name}.bin", "xb"))
            for name in shapes
        }
        for layer in range(1, LAYERS):
            values = prefill_projection_values(load, checkpoint, layer)
            for name, value in values.items():
                if value.shape != shapes[name] or value.dtype != load.BF16:
                    raise ValueError((name, layer, value.shape, value.dtype))
                handles[name].write(value.tobytes())
            del values
            if layer % 8 == 0 or layer == LAYERS - 1:
                log(
                    f"prefill projections: layer {layer}/{LAYERS - 1} "
                    f"after {time.perf_counter() - started:.0f} s"
                )
    (output / "layout.json").write_text(json.dumps(layout, indent=2) + "\n")
    log(
        f"prefill projections written to {output} "
        f"in {time.perf_counter() - started:.0f} s"
    )


def draft_shards(dspark, draft: str, max_position: int, checkpoint: str = ""):
    """The DSpark draft's kernel-layout shards (``kernels.dspark``). A draft
    without its own embedding and LM head takes the target's from
    ``checkpoint``."""
    config = dspark.DraftConfig.from_checkpoint(Path(draft))
    shared = None
    missing = dspark.missing_shared(Path(draft))
    if missing:
        if not checkpoint:
            raise ValueError(
                f"{draft} shares the target's {list(missing)}: pass --checkpoint "
                "(the target checkpoint)"
            )
        load, _ = _modules()
        target = load.Checkpoint(checkpoint)
        shared = {
            name: target.read(dspark.SHARED_WITH_TARGET[name]) for name in missing
        }
    weights = dspark.load_checkpoint_weights(Path(draft), config, shared)
    return dspark.kernel_weight_shards(config, weights, max_position=max_position)


def draft_directory(output: str, draft: str) -> Path:
    return Path(output) / f"dspark-{Path(draft).resolve().name[:8]}"


def write_dspark(args, log) -> None:
    _, dspark = _modules()
    started = time.perf_counter()
    shards = draft_shards(dspark, args.draft, args.max_position, args.checkpoint)
    log(f"kernel layout built in {time.perf_counter() - started:.0f} s")
    directory = draft_directory(args.output, args.draft)
    dspark.save_kernel_shards(shards, directory)
    log(f"written to {directory} in {time.perf_counter() - started:.0f} s")


def run(args, log) -> int:
    {"k3": write_k3, "prefill": write_prefill, "dspark": write_dspark}[args.target](
        args, log
    )
    return 0
