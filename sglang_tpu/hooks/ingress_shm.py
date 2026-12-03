# SPDX-License-Identifier: Apache-2.0
"""Scheduler ingress host cuts under DP attention (opt-in, SGLANG_TPU_INGRESS_SHM).

Why: every scheduler pass, under DP attention, the control requests are broadcast from global
     rank 0 over the full tp_group with a plain gloo broadcast_pyobj
     (request_receiver._broadcast_reqs_across_ranks), nearly always an empty list. A CPU
     microbench (8 ranks, dsv41-tp-continue/CTRL-BCAST-BENCH.md) measured ~580 us p50 per empty
     gloo broadcast vs ~6 us through the shared-memory size exchange. The core shm exchange
     (_broadcast_via_exchange) exists only in the non-DP-attention branch. Separately, TP0 drains
     its two zmq sockets with non-blocking recv loops that each end in a raised ZMQError.
How (both only with SGLANG_TPU_INGRESS_SHM set; unset = no hook registered):
  1. AROUND process_group.broadcast_pyobj, active only inside
     SchedulerRequestReceiver._broadcast_reqs_across_ranks under DP attention and only for the
     call over the full tp_group's cpu group with src = tp_group.ranks[0] (the control
     broadcast). The source publishes whether its list is empty through a ShmTagExchange over
     that same group ("ingctl"); an empty list then costs no gloo collective (receivers return
     []); a non-empty list runs the stock broadcast_pyobj on every member, so the payload path
     (tensor buffers included) is unchanged. SAME 8-rank tp_group, same src, same result: only
     the empty/non-empty handshake moves to shared memory.
     This is NOT enable_dp_attention_local_control_broadcast, which narrows the control
     broadcast to each DP group (a scope change); the scope here is unchanged.
     The transport is chosen once per group, collectively; a group spanning hosts or
     --sleep-on-idle keeps the stock path.
  2. AROUND SchedulerRequestReceiver._pull_raw_reqs on the receiving rank (pp 0, attention TP/CP
     rank 0, zmq sockets, not the Rust ring backend): one zmq.poll(0) over both sockets; when
     neither is readable the pass returns [] (exactly what the two drain loops return when both
     raise EAGAIN), otherwise the stock drain runs unchanged (same socket order, same limit).
Upstream PR or issue: none.
Remove when: core routes the DP-attention control broadcast through the shm exchange.
"""

from __future__ import annotations

import logging
import threading
from typing import Dict, Optional

logger = logging.getLogger(__name__)

_TLS = threading.local()
_EXCHANGES: Dict[int, Optional[object]] = {}
# One cached (tokenizer socket, rpc socket, zmq.Poller), validated by socket identity and
# liveness on every use (the receiver is a frozen, slotted dataclass: no attribute, no weakref).
_POLL_CACHE: list = []
_LOGGED = set()


def _log_once(key: str, msg: str, *args) -> None:
    if key not in _LOGGED:
        _LOGGED.add(key)
        logger.info(msg, *args)


def _exchange_for(group) -> Optional[object]:
    """ShmTagExchange over `group`, or None (stock path). Collective on the first call."""
    key = id(group)
    if key not in _EXCHANGES:
        from sglang.srt.distributed.parallel_state import in_the_same_node_as
        from sglang.srt.runtime_context import get_device

        exchange = None
        # Both inputs are identical on every member, so all members pick the same transport.
        if not get_device().sleep_on_idle and all(
            in_the_same_node_as(group, source_rank=0)
        ):
            from sglang.srt.managers.scheduler_components.shm_tag_exchange import (
                ShmTagExchange,
            )

            exchange = ShmTagExchange(group, "ingctl")
        _EXCHANGES[key] = exchange
        _log_once(
            "ctrl",
            "ingress_shm: DP-attention control broadcast via shared-memory handshake: %s",
            "on"
            if exchange is not None
            else "off (group spans hosts or sleep_on_idle)",
        )
    return _EXCHANGES[key]


def broadcast_reqs_scope(original, self, *args, **kwargs):
    """AROUND SchedulerRequestReceiver._broadcast_reqs_across_ranks: marks the scope."""
    prev = getattr(_TLS, "active", False)
    _TLS.active = True
    try:
        return original(self, *args, **kwargs)
    finally:
        _TLS.active = prev


def broadcast_pyobj_ctrl(original, data, rank, dist_group=None, src=0, *args, **kwargs):
    """AROUND process_group.broadcast_pyobj (acts only on the DP-attention control broadcast)."""
    if not getattr(_TLS, "active", False):
        return original(data, rank, dist_group, src, *args, **kwargs)
    from sglang.srt.runtime_context import get_parallel

    par = get_parallel()
    # attn_dp_size 1 would alias the attention-TP group to tp_group and catch the work broadcast.
    if (
        not par.attn_dp_enabled
        or par.tp_size == 1
        or getattr(par, "attn_dp_size", 2) <= 1
    ):
        return original(data, rank, dist_group, src, *args, **kwargs)
    tp_group = par.tp_group
    if dist_group is not tp_group.cpu_group or src != tp_group.ranks[0]:
        return original(data, rank, dist_group, src, *args, **kwargs)
    exchange = _exchange_for(dist_group)
    if exchange is None:
        return original(data, rank, dist_group, src, *args, **kwargs)
    is_src = rank == src
    # 0 = the source's list is empty (no gloo collective); 1 = run the stock broadcast.
    flag = int(not (isinstance(data, list) and not data)) if is_src else 0
    if exchange.allgather([flag])[0][0] == 0:
        return data if is_src else []
    return original(data, rank, dist_group, src, *args, **kwargs)


def pull_raw_reqs_poll(original, self, *args, **kwargs):
    """AROUND SchedulerRequestReceiver._pull_raw_reqs: skip both drain loops when idle."""
    import zmq

    from sglang.srt.runtime_context import get_parallel

    par = get_parallel()
    if (
        par.pp_rank != 0
        or par.attn_tp_rank != 0
        or par.attn_cp_rank != 0
        or getattr(self, "rust_server_mode", False)
    ):
        return original(self, *args, **kwargs)
    tok = self.recv_from_tokenizer
    rpc = getattr(self, "recv_from_rpc", None)
    if (
        tok is None
        or not isinstance(tok, zmq.Socket)
        or not (rpc is None or isinstance(rpc, zmq.Socket))
        or tok.closed
        or (rpc is not None and rpc.closed)
    ):
        return original(self, *args, **kwargs)  # proxies / closed sockets: stock path
    if _POLL_CACHE and _POLL_CACHE[0] is tok and _POLL_CACHE[1] is rpc:
        poller = _POLL_CACHE[2]
    else:
        poller = zmq.Poller()
        poller.register(tok, zmq.POLLIN)
        if rpc is not None:
            poller.register(rpc, zmq.POLLIN)
        _POLL_CACHE[:] = [tok, rpc, poller]
        _log_once("poll", "ingress_shm: one-poll idle check before the zmq drain: on")
    try:
        ready = poller.poll(0)
    except zmq.ZMQError:
        return original(self, *args, **kwargs)
    if not ready:
        return []
    return original(self, *args, **kwargs)


def hook_specs():
    from sglang.srt.plugins.hook_registry import HookType
    from sglang_tpu.envs import envs as tpu_envs

    if not tpu_envs.SGLANG_TPU_INGRESS_SHM.get():
        return []
    rr = "sglang.srt.managers.scheduler_components.request_receiver.SchedulerRequestReceiver"
    return [
        (f"{rr}._broadcast_reqs_across_ranks", broadcast_reqs_scope, HookType.AROUND),
        (
            "sglang.srt.utils.process_group.broadcast_pyobj",
            broadcast_pyobj_ctrl,
            HookType.AROUND,
        ),
        (f"{rr}._pull_raw_reqs", pull_raw_reqs_poll, HookType.AROUND),
    ]
