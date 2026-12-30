# SPDX-License-Identifier: Apache-2.0
"""EP-local safetensors reads: each TPU EP rank reads only its own routed experts."""

import json
import logging
import os
import re
import struct
import threading

import safetensors
import torch

from sglang.srt.utils import is_tpu, log_info_on_rank0

logger = logging.getLogger(__name__)

_is_tpu = is_tpu()

# Bound on a single readinto() call while filling a span buffer (not tuned).
_READ_CHUNK_BYTES = 64 * 1024 * 1024
# Kept tensors at most this far apart are read with one seek + read: a little
# extra read for fewer seeks on network filesystems (not tuned).
_SPAN_MERGE_GAP_BYTES = 16 * 1024 * 1024
_EXPERT_ID_KEY_RE = re.compile(r"^(.*)\.experts\.(\d+)\.")
_UNUSED_TARGET_PREFIXES = ("mtp.", "model.mtp.")


def is_unused_target_key(name: str) -> bool:
    """True for MTP draft-only checkpoint keys that opted-in target CausalLM loads drop."""
    return name.startswith(_UNUSED_TARGET_PREFIXES)


class _LocalExpertRange(tuple):
    """``(start, end)`` range carrying opt-in MTP target-key skipping."""

    skip_unused_target_keys: bool

    def __new__(
        cls, start: int, end: int, *, skip_unused_target_keys: bool = False
    ) -> "_LocalExpertRange":
        obj = super().__new__(cls, (start, end))
        obj.skip_unused_target_keys = skip_unused_target_keys
        return obj


_SAFETENSORS_DTYPES = {
    "BOOL": torch.bool,
    "U8": torch.uint8,
    "I8": torch.int8,
    "I16": torch.int16,
    "U16": torch.uint16,
    "I32": torch.int32,
    "U32": torch.uint32,
    "I64": torch.int64,
    "U64": torch.uint64,
    "F16": torch.float16,
    "BF16": torch.bfloat16,
    "F32": torch.float32,
    "F64": torch.float64,
    "F8_E4M3": torch.float8_e4m3fn,
    "F8_E5M2": torch.float8_e5m2,
    "F8_E4M3FNUZ": torch.float8_e4m3fnuz,
    "F8_E5M2FNUZ": torch.float8_e5m2fnuz,
    "C64": torch.complex64,
    "F8_E8M0": torch.float8_e8m0fnu,
}


def local_expert_id(name: str, expert_range: tuple[int, int]) -> int | None:
    """Routed-expert id of a checkpoint tensor in ``expert_range``; -1 for an
    expert outside it, None for a tensor that is not a routed expert."""
    m = _EXPERT_ID_KEY_RE.match(name)
    if m is None:
        return None
    eid = int(m.group(2))
    return eid if expert_range[0] <= eid < expert_range[1] else -1


def _log_whole_shards(reason: str) -> None:
    # An opted-in model reading whole shards can need far more host memory.
    log_info_on_rank0(
        logger, f"EP-local expert reads off ({reason}); reading whole shards."
    )


# Core model classes opted in from the plugin, so core carries no TPU-only flag.
# Every `.experts.<id>.` checkpoint key of these loads into FusedMoE expert <id>.
_PLUGIN_EP_LOCAL_EXPERT_READ_MODELS = frozenset(
    {
        "sglang.srt.models.deepseek_v4.DeepseekV4ForCausalLM",
        "sglang.srt.models.qwen3_5.Qwen3_5MoeForConditionalGeneration",
        "sglang.srt.models.qwen3_5.Qwen3_5TextForCausalLM",
        "sglang.srt.models.qwen3_5_text.Qwen3_5MoeForCausalLM",
    }
)

# Opt-in target model classes whose load_weights() drops MTP draft-only keys
# (`mtp.*`, `model.mtp.*`). Kept explicit so models that load MTP weights
# inside their target or draft class never lose MTP keys.
_PLUGIN_SKIP_UNUSED_MTP_TARGET_MODELS = frozenset(
    {
        "sglang.srt.models.qwen3_5.Qwen3_5MoeForConditionalGeneration",
        "sglang.srt.models.qwen3_5.Qwen3_5TextForCausalLM",
        "sglang.srt.models.qwen3_5_text.Qwen3_5MoeForCausalLM",
    }
)


def _supports_ep_local_expert_reads(model: torch.nn.Module) -> bool:
    cls = type(model)
    return (
        getattr(model, "supports_tpu_ep_local_expert_reads", False)
        or f"{cls.__module__}.{cls.__qualname__}" in _PLUGIN_EP_LOCAL_EXPERT_READ_MODELS
    )


def tpu_skips_unused_mtp_target_keys(model: torch.nn.Module) -> bool:
    """True only for explicitly opted-in target models that drop ``mtp.*`` / ``model.mtp.*``."""
    cls = type(model)
    return (
        f"{cls.__module__}.{cls.__qualname__}" in _PLUGIN_SKIP_UNUSED_MTP_TARGET_MODELS
    )


def routed_expert_key(name: str) -> tuple[str, int] | None:
    """``(prefix, expert id)`` of a routed-expert checkpoint tensor name (the
    prefix is what precedes ``.experts.<id>.``); None for any other tensor."""
    m = _EXPERT_ID_KEY_RE.match(name)
    return None if m is None else (m.group(1), int(m.group(2)))


def _ep_local_moe_layers(model: torch.nn.Module, *, allow_expert_location: bool):
    """``(FusedMoE layers, EP storage rank, local routed experts)`` when EP-local
    reads apply to ``model``, else None (read everything). Every None after the
    first two guards says why on rank 0. Expert location metadata is a reason to
    read whole shards unless ``allow_expert_location``."""
    if not _is_tpu or not _supports_ep_local_expert_reads(model):
        return None
    from sglang.srt.eplb.expert_location import get_global_expert_location_metadata
    from sglang.srt.layers.moe.fused_moe_triton.layer import FusedMoE
    from sglang.srt.runtime_context import get_exec
    from sglang_tpu.envs import envs

    moes = [m for m in model.modules() if isinstance(m, FusedMoE)]
    # Without MoE layers or EP there is nothing to skip, and nothing to report.
    if not moes or all(m.moe_ep_size <= 1 for m in moes):
        return None
    if envs.SGLANG_TPU_DISABLE_EP_LOCAL_EXPERT_READS.get():
        return _log_whole_shards("SGLANG_TPU_DISABLE_EP_LOCAL_EXPERT_READS")
    if not allow_expert_location and get_global_expert_location_metadata() is not None:
        return _log_whole_shards("expert location metadata")
    if get_exec().moe.ep_join_mode == "scale":
        return _log_whole_shards("elastic EP join")
    if any(
        m._has_fused_shared
        or any(
            getattr(p, "_sglang_require_global_experts", False) for p in m.parameters()
        )
        for m in moes
    ):
        return _log_whole_shards("a MoE layer loads experts outside its routed range")
    layouts = {
        (m.moe_ep_size, m._expert_storage_rank, m._num_local_routed) for m in moes
    }
    if len(layouts) != 1:
        return _log_whole_shards("MoE layers disagree on the expert layout")
    _, storage_rank, num_local_routed = layouts.pop()
    return moes, storage_rank, num_local_routed


def tpu_local_routed_expert_range(model: torch.nn.Module) -> tuple[int, int] | None:
    """Routed-expert ids [start, end) this EP rank stores, for EP-local reads.

    For models that set ``supports_tpu_ep_local_expert_reads`` or are listed in
    ``_PLUGIN_EP_LOCAL_EXPERT_READ_MODELS`` (every
    ``.experts.<id>.`` checkpoint key loads into FusedMoE expert ``<id>``), the
    range is ``local_routed_expert_range`` of their FusedMoE layers. None (read
    everything) off TPU, without EP, with EPLB metadata or elastic EP join, when
    the layers disagree, when a layer also loads ids outside its routed range
    (fused shared experts, parameters that need every expert), or when
    SGLANG_TPU_DISABLE_EP_LOCAL_EXPERT_READS is true.
    """
    layers = _ep_local_moe_layers(model, allow_expert_location=False)
    if layers is None:
        return None
    from sglang.srt.layers.moe.utils import local_routed_expert_range

    _, storage_rank, num_local_routed = layers
    start, end = local_routed_expert_range(storage_rank, num_local_routed)
    if tpu_skips_unused_mtp_target_keys(model):
        return _LocalExpertRange(start, end, skip_unused_target_keys=True)
    return (start, end)


def tpu_local_routed_experts_by_layer(
    model: torch.nn.Module,
) -> dict[int, frozenset[int]] | None:
    """MoE layer id -> the logical routed experts this EP rank stores, for EP-local
    reads under expert location metadata (a rank's physical slots hold the
    logical experts ``physical_to_logical_map`` lists, replicas included).

    The same opt-in and guards as :func:`tpu_local_routed_expert_range`, which
    serves a model without metadata. None (read everything) without metadata, or
    when some FusedMoE layer does not load by the metadata.
    """
    layers = _ep_local_moe_layers(model, allow_expert_location=True)
    if layers is None:
        return None
    from sglang.srt.eplb.expert_location import get_global_expert_location_metadata
    from sglang.srt.layers.moe.utils import local_routed_expert_range

    metadata = get_global_expert_location_metadata()
    if metadata is None:
        return None
    moes, storage_rank, num_local_routed = layers
    if any(
        not m.uses_expert_location
        or m.layer_id >= metadata.num_layers
        or m._num_global_routed != metadata.num_physical_experts
        for m in moes
    ):
        return _log_whole_shards("a MoE layer does not load by expert location")
    start, end = local_routed_expert_range(storage_rank, num_local_routed)
    return {
        int(m.layer_id): frozenset(
            metadata.physical_to_logical_map_cpu[m.layer_id, start:end].tolist()
        )
        for m in moes
    }


class EpLocalExpertReader:
    """Reads safetensors shards skipping routed experts outside one EP rank's range.

    Only files listed in the checkpoint index are filtered (others, e.g. an MTP
    shard added beside the index, are read whole). ``verify()`` checks that every
    local expert the index lists was read.
    """

    def __init__(
        self,
        hf_weights_files: list[str],
        expert_range: tuple[int, int],
        *,
        skip_unused_target_keys: bool | None = None,
    ):
        self.expert_range = expert_range
        if skip_unused_target_keys is None:
            skip_unused_target_keys = bool(
                getattr(expert_range, "skip_unused_target_keys", False)
            )
        self.skip_unused_target_keys = skip_unused_target_keys
        index_path = os.path.join(
            os.path.dirname(hf_weights_files[0]), "model.safetensors.index.json"
        )
        with open(index_path) as f:
            weight_map = json.load(f)["weight_map"]
        self.indexed_files = set(weight_map.values())
        # Index entries for this rank's routed experts in the shards this load
        # reads: all must be read (excluding unused MTP keys when opted in).
        loaded = {os.path.basename(path) for path in hf_weights_files}
        self.expected: set[str] = {
            name
            for name, shard in weight_map.items()
            if shard in loaded
            and not (self.skip_unused_target_keys and is_unused_target_key(name))
            and self._local_expert_id(name) not in (None, -1)
        }
        self.seen: set[str] = set()
        self._seen_lock = threading.Lock()

    @classmethod
    def maybe_create(
        cls,
        hf_weights_files: list[str],
        expert_range: tuple[int, int],
        *,
        disable_mmap: bool,
        skip_unused_target_keys: bool | None = None,
    ) -> "EpLocalExpertReader | None":
        if not hf_weights_files:
            return None
        if not disable_mmap:
            _log_whole_shards("they need --weight-loader-disable-mmap")
            return None
        index_path = os.path.join(
            os.path.dirname(hf_weights_files[0]), "model.safetensors.index.json"
        )
        if not os.path.isfile(index_path):
            _log_whole_shards("no model.safetensors.index.json")
            return None
        log_info_on_rank0(
            logger,
            f"Reading only this EP rank's routed experts: ids [{expert_range[0]}, "
            f"{expert_range[1]}) on rank 0.",
        )
        return cls(
            hf_weights_files,
            expert_range,
            skip_unused_target_keys=skip_unused_target_keys,
        )

    def _local_expert_id(self, name: str) -> int | None:
        return local_expert_id(name, self.expert_range)

    def handles(self, st_file: str) -> bool:
        return os.path.basename(st_file) in self.indexed_files

    def read(self, st_file: str) -> dict[str, torch.Tensor]:
        with open(st_file, "rb") as f:
            header_len = struct.unpack("<Q", f.read(8))[0]
            header = json.loads(f.read(header_len))
            data_base = 8 + header_len
            header.pop("__metadata__", None)
            data_end = max((m["data_offsets"][1] for m in header.values()), default=0)
            file_size = os.fstat(f.fileno()).st_size
            if file_size < data_base + data_end:
                raise IOError(
                    f"{st_file} is truncated: its header needs "
                    f"{data_base + data_end} bytes, the file has {file_size}."
                )
            kept, unviewable = [], []
            for name, meta in header.items():
                if self._local_expert_id(name) == -1 or (
                    self.skip_unused_target_keys and is_unused_target_key(name)
                ):
                    continue
                if meta["dtype"] not in _SAFETENSORS_DTYPES:
                    unviewable.append(name)
                    continue
                start, end = meta["data_offsets"]
                kept.append((start, end, name, meta))
            kept.sort(key=lambda item: item[0])

            spans = []
            for item in kept:
                if not spans or item[0] - spans[-1][1] > _SPAN_MERGE_GAP_BYTES:
                    spans.append([item[0], item[1], [item]])
                else:
                    spans[-1][1] = max(spans[-1][1], item[1])
                    spans[-1][2].append(item)

            result = {}
            for span_start, span_end, items in spans:
                f.seek(data_base + span_start)
                buf = bytearray(span_end - span_start)
                view, pos = memoryview(buf), 0
                while pos < len(buf):
                    n = f.readinto(view[pos : pos + _READ_CHUNK_BYTES])
                    if not n:
                        raise IOError(f"{st_file} shrank while being read")
                    pos += n
                for start, end, name, meta in items:
                    dtype = _SAFETENSORS_DTYPES[meta["dtype"]]
                    if end == start:
                        result[name] = torch.empty(meta["shape"], dtype=dtype)
                        continue
                    offset = start - span_start
                    if offset % dtype.itemsize:
                        # A writer that does not align tensors to their dtype
                        # leaves this one unaligned in the span: copy it out.
                        tensor = torch.frombuffer(
                            buf, dtype=torch.uint8, count=end - start, offset=offset
                        )
                        tensor = tensor.clone().view(dtype)
                    else:
                        tensor = torch.frombuffer(
                            buf,
                            dtype=dtype,
                            count=(end - start) // dtype.itemsize,
                            offset=offset,
                        )
                    result[name] = tensor.view(meta["shape"])
        if unviewable:
            # Dtypes missing from _SAFETENSORS_DTYPES are read through safetensors,
            # which maps the file; no Kimi-K3 checkpoint has one.
            with safetensors.safe_open(st_file, framework="pt", device="cpu") as sf:
                for name in unviewable:
                    result[name] = sf.get_tensor(name)
        with self._seen_lock:  # read() runs on loader threads
            self.seen.update(result)
        return result

    def verify(self) -> None:
        missing = sorted(self.expected - self.seen)
        if missing:
            raise RuntimeError(
                f"EP-local expert read missed {len(missing)} local expert tensors "
                f"listed in the index, e.g. {missing[:3]}. "
                "SGLANG_TPU_DISABLE_EP_LOCAL_EXPERT_READS=1 reads whole shards."
            )
