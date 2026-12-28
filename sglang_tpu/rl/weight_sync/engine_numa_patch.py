# SPDX-License-Identifier: Apache-2.0
"""Opt-in per-worker NUMA pinning helper for sglang-torchtpu engine startup.

Call ``apply_engine_numa_policy()`` inside ``TpuSRTPlatform.init_backend()`` BEFORE
``import torch_tpu`` so that:
  1. libtpu's premapped host staging pool (``TPU_PREMAPPED_BUFFER_SIZE``, 4 GiB),
  2. plain CPU mirrors, ``ws_chunks``, and zstd/decode heap allocations (~11 GiB), and
  3. every ``ThreadingMixIn`` TCP receiver thread spawned later
all inherit the matching TPU socket's ``MPOL_PREFERRED`` mempolicy and CPU affinity.

Env flags (default off):
  - ``TPU_DELTA_NUMA_PIN=1`` to enable.
  - ``TPU_DELTA_NUMA_MAP`` optional comma-separated node map, e.g. ``0,0,0,0,1,1,1,1``.
  - ``LOCAL_WORLD_SIZE`` (default ``8``) and ``LOCAL_RANK`` / ``TPU_VISIBLE_CHIPS`` / ``tp_rank``.
"""

from __future__ import annotations

import ctypes
import logging
import os
import platform

logger = logging.getLogger(__name__)

_MPOL_PREFERRED = 1
_SYS_SET_MEMPOLICY_BY_ARCH = {
    "x86_64": 238,
    "amd64": 238,
    "aarch64": 237,
    "arm64": 237,
}


def _parse_cpulist(spec: str) -> list[int]:
    cpus: list[int] = []
    for part in spec.strip().split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo_s, hi_s = part.split("-", 1)
            lo, hi = int(lo_s), int(hi_s)
            if hi < lo:
                raise ValueError(f"Invalid cpulist range {part!r}")
            cpus.extend(range(lo, hi + 1))
        else:
            cpus.append(int(part))
    return sorted(set(cpus))


def _discover_numa_nodes(sys_node_root: str = "/sys/devices/system/node") -> list[int]:
    online_path = os.path.join(sys_node_root, "online")
    if os.path.exists(online_path):
        with open(online_path, encoding="utf-8") as f:
            nodes = _parse_cpulist(f.read())
        if nodes:
            return nodes
    if os.path.isdir(sys_node_root):
        found = [
            int(name[4:])
            for name in os.listdir(sys_node_root)
            if name.startswith("node") and name[4:].isdigit()
        ]
        if found:
            return sorted(found)
    return []


def _infer_local_rank(local_world: int, tp_rank_hint: int | None) -> int:
    # Prefer explicit TPU_VISIBLE_CHIPS when single-chip integer (set by SGLang TPU worker spawn).
    vis = os.environ.get("TPU_VISIBLE_CHIPS", "").strip()
    if vis.isdigit():
        return int(vis) % local_world
    raw_lr = os.environ.get("LOCAL_RANK", "").strip()
    if raw_lr:
        return int(raw_lr)
    if tp_rank_hint is not None:
        return int(tp_rank_hint) % local_world
    raw_r = os.environ.get("RANK", "").strip()
    if raw_r:
        return int(raw_r) % local_world
    return 0


def _resolve_node(local_rank_hint: int | None) -> tuple[int, int, int]:
    raw_map = os.environ.get("TPU_DELTA_NUMA_MAP", "").strip()
    if raw_map:
        node_map = [int(x.strip()) for x in raw_map.split(",") if x.strip()]
        if not node_map or any(n < 0 for n in node_map):
            raise ValueError(f"Invalid TPU_DELTA_NUMA_MAP={raw_map!r}")
        local_world = len(node_map)
        lr = _infer_local_rank(local_world, local_rank_hint)
        if not 0 <= lr < local_world:
            raise ValueError(
                f"local_rank={lr} out of range for TPU_DELTA_NUMA_MAP len={local_world}"
            )
        return node_map[lr], lr, local_world
    nodes = _discover_numa_nodes()
    if not nodes:
        raise RuntimeError("No NUMA nodes found under /sys/devices/system/node")
    local_world = int(os.environ.get("LOCAL_WORLD_SIZE", "8") or "8")
    if local_world <= 0:
        raise ValueError(f"LOCAL_WORLD_SIZE must be positive, got {local_world}")
    lr = _infer_local_rank(local_world, local_rank_hint)
    node_idx = min(((lr % local_world) * len(nodes)) // local_world, len(nodes) - 1)
    return nodes[node_idx], lr, local_world


def _set_mempolicy_preferred(node: int) -> tuple[bool, str]:
    if os.uname().sysname != "Linux":
        return False, f"unsupported_os:{os.uname().sysname}"
    word_bits = ctypes.sizeof(ctypes.c_ulong) * 8
    n_words = (node // word_bits) + 1
    mask = (ctypes.c_ulong * n_words)()
    mask[node // word_bits] = 1 << (node % word_bits)
    maxnode = ctypes.c_ulong(n_words * word_bits + 1)
    try:
        libnuma = ctypes.CDLL("libnuma.so.1", use_errno=True)
        ctypes.set_errno(0)
        if libnuma.set_mempolicy(_MPOL_PREFERRED, mask, maxnode) == 0:
            return True, "libnuma"
        err = ctypes.get_errno()
        return False, f"libnuma_errno={err}({os.strerror(err)})"
    except OSError:
        pass
    arch = platform.machine().lower()
    sys_nr = _SYS_SET_MEMPOLICY_BY_ARCH.get(arch)
    if sys_nr is None:
        return False, f"unsupported_arch:{arch}"
    try:
        libc = ctypes.CDLL("libc.so.6", use_errno=True)
        ctypes.set_errno(0)
        if (
            libc.syscall(
                ctypes.c_long(sys_nr), ctypes.c_int(_MPOL_PREFERRED), mask, maxnode
            )
            == 0
        ):
            return True, f"syscall({sys_nr})"
        err = ctypes.get_errno()
        return False, f"syscall_errno={err}({os.strerror(err)})"
    except OSError as exc:
        return False, f"libc_error:{exc}"


def apply_engine_numa_policy(tp_rank_hint: int | None = None) -> tuple[bool, bool, str]:
    """Bind current scheduler worker (affinity + MPOL_PREFERRED) before ``import torch_tpu``."""
    if os.environ.get("TPU_DELTA_NUMA_PIN", "0") != "1":
        return False, False, "disabled"
    try:
        node, lr, lw = _resolve_node(tp_rank_hint)
        with open(
            f"/sys/devices/system/node/node{node}/cpulist", encoding="utf-8"
        ) as f:
            raw_cpus = frozenset(_parse_cpulist(f.read()))
        node_cpus = (
            raw_cpus & os.sched_getaffinity(0)
            if hasattr(os, "sched_getaffinity")
            else raw_cpus
        )
        if not node_cpus:
            raise RuntimeError(f"NUMA node {node} has no allowed CPUs")
        aff_ok = False
        aff_detail = "unavailable"
        if hasattr(os, "sched_setaffinity"):
            os.sched_setaffinity(0, node_cpus)
            aff_ok = True
            aff_detail = f"ok({len(node_cpus)})"
        mp_ok, mp_detail = _set_mempolicy_preferred(node)
        msg = f"tp_hint={tp_rank_hint} local_rank={lr}/{lw} node={node} aff={aff_detail} mp={mp_detail}"
        (logger.info if (aff_ok and mp_ok) else logger.warning)(
            "[tpu-delta-numa-boot] %s", msg
        )
        return aff_ok, mp_ok, msg
    except Exception as exc:  # noqa: BLE001 — never crash engine boot
        logger.warning("[tpu-delta-numa-boot] disabled due to error: %s", exc)
        return False, False, f"error:{exc}"
