"""Scheduler ingress host cuts (sglang_tpu/hooks/ingress_shm.py).

Control broadcast: eight real gloo processes on one host, through the public entry
SchedulerRequestReceiver._broadcast_reqs_across_ranks (DP attention, attention TP 1), with the
hooks registered from hook_specs() and applied by HookRegistry. Every rank must receive the same
work + control lists with the flag on and off; with the flag on, empty control broadcasts use no
gloo collective. One-poll drain: real zmq PUSH/PULL sockets through _pull_raw_reqs."""

from sglang.test.ci.ci_register import register_tpu_ci

register_tpu_ci(est_time=60, suite="stage-a-test-tpu-unit", chips=1)

import datetime
import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch.multiprocessing as mp

WORLD = 8
_SMALL = ["ctrl-a", {"k": 1}]
_LARGE = ["x" * 200_000, list(range(5000))]


def _keep_off_tpu() -> None:
    """These gloo workers only use the CPU. On a TPU runner torch loads torch_tpu
    on import, and torch.distributed.barrier() calls torch._C._get_accelerator(),
    which opens the TPU. Every worker inherits the same single pinned chip, so the
    first one takes it and the others fail. Report no accelerator instead, so
    barrier() picks the CPU as it does on a CPU-only host."""
    import torch

    torch._C._get_accelerator = lambda: torch.device("cpu")


def _worker(rank, init_file, mode, out):
    import torch.distributed as dist

    _keep_off_tpu()
    os.environ["TORCH_DISTRIBUTED_DEFAULT_TIMEOUT"] = "60"
    os.environ["SGLANG_TPU_INGRESS_SHM"] = "1" if mode != "off" else "0"
    dist.init_process_group(
        "gloo",
        init_method=f"file://{init_file}",
        rank=rank,
        world_size=WORLD,
        timeout=datetime.timedelta(seconds=60),
    )
    from sglang.srt.managers.scheduler_components import request_receiver
    from sglang.srt.plugins.hook_registry import HookRegistry
    from sglang_tpu.hooks import ingress_shm

    tp = SimpleNamespace(
        world_size=WORLD,
        rank=rank,
        ranks=list(range(WORLD)),
        cpu_group=dist.group.WORLD,
    )
    par = SimpleNamespace(
        attn_dp_enabled=True,
        attn_tp_rank=0,
        attn_cp_rank=0,
        pp_rank=0,
        tp_size=WORLD,
        attn_dp_size=WORLD,
        tp_group=tp,
        enable_dp_attention_local_control_broadcast=False,
    )
    exe = SimpleNamespace(moe=SimpleNamespace(is_ep_scale_joiner=False))
    calls = {"broadcast": 0}
    real_broadcast = dist.broadcast

    def counting_broadcast(*a, **k):
        calls["broadcast"] += 1
        return real_broadcast(*a, **k)

    results = []
    with (
        patch.object(request_receiver, "get_parallel", return_value=par),
        patch.object(request_receiver, "get_exec", return_value=exe),
        patch.object(request_receiver, "node_fanout_enabled", return_value=False),
        # attention TP 1: the per-DP-group work broadcast is the identity.
        patch.object(
            request_receiver,
            "attn_cp_tp_broadcast_pyobj",
            side_effect=lambda x: x if x is not None else [],
        ),
        patch("sglang.srt.runtime_context.get_parallel", return_value=par),
        patch(
            "sglang.srt.runtime_context.get_device",
            return_value=SimpleNamespace(sleep_on_idle=(mode == "sleep")),
        ),
    ):
        specs = ingress_shm.hook_specs()
        results.append(("specs", len(specs)))
        for target, hook, hook_type in specs:
            HookRegistry.register(target, hook, hook_type)
        HookRegistry.apply_hooks()
        recv = object.__new__(request_receiver.SchedulerRequestReceiver)
        entry = recv._broadcast_reqs_across_ranks
        # Non-source ranks hold their own (ignored) control items: stock semantics drop them.
        own = [f"own-{rank}"] if rank else []
        entry(
            [] if rank == 0 else list(own)
        )  # first call builds the exchange (collective)
        seq = [[], list(_SMALL), [], list(_LARGE), []]
        with patch.object(dist, "broadcast", counting_broadcast):
            got = [entry(list(item) if rank == 0 else list(own)) for item in seq]
        results.append(("got", got))
        results.append(("gloo_broadcasts", calls["broadcast"]))
    out.put((rank, results))
    dist.destroy_process_group()


def _run(mode):
    ctx = mp.get_context("spawn")
    out = ctx.Queue()
    with tempfile.TemporaryDirectory() as d:
        init_file = os.path.join(d, "init")
        procs = [
            ctx.Process(target=_worker, args=(r, init_file, mode, out))
            for r in range(WORLD)
        ]
        try:
            for p in procs:
                p.start()
            res = dict(out.get(timeout=300) for _ in procs)
            for p in procs:
                p.join(timeout=60)
                assert p.exitcode == 0, p.exitcode
        finally:
            for p in procs:
                if p.is_alive():
                    p.terminate()
                p.join(timeout=10)
    return {r: dict(v) for r, v in res.items()}


_EXPECTED = [[], _SMALL, [], _LARGE, []]


class TestIngressShmControlBroadcast(unittest.TestCase):
    def test_on_same_results_and_no_gloo_for_empty(self):
        res = _run("on")
        for rank in range(WORLD):
            self.assertEqual(res[rank]["specs"], 3)
            self.assertEqual(res[rank]["got"], _EXPECTED)
        # stock: 1 broadcast per empty call, >=2 per payload call. With the flag the 3 empty
        # calls cost none, so the count is exactly the 2 payload calls' stock broadcasts.
        off = _run("off")
        for rank in range(WORLD):
            self.assertEqual(off[rank]["specs"], 0)
            self.assertEqual(off[rank]["got"], _EXPECTED)
            self.assertEqual(off[rank]["gloo_broadcasts"], 7)
            self.assertEqual(res[rank]["gloo_broadcasts"], 4)

    def test_sleep_on_idle_falls_back_to_stock(self):
        res = _run("sleep")
        for rank in range(WORLD):
            self.assertEqual(res[rank]["specs"], 3)
            self.assertEqual(res[rank]["got"], _EXPECTED)
            # stock path: 1 broadcast per empty call (3) + sizes and stream per payload call (4)
            self.assertEqual(res[rank]["gloo_broadcasts"], 7)


class TestIngressShmPollDrain(unittest.TestCase):
    def _receiver(self, ctx):
        import zmq

        from sglang.srt.managers.scheduler_components import request_receiver

        pulls, pushes = [], []
        for _ in range(2):
            pull = ctx.socket(zmq.PULL)
            port = pull.bind_to_random_port("tcp://127.0.0.1")
            push = ctx.socket(zmq.PUSH)
            push.connect(f"tcp://127.0.0.1:{port}")
            pulls.append(pull)
            pushes.append(push)
        recv = object.__new__(request_receiver.SchedulerRequestReceiver)
        for name, value in (
            ("recv_from_tokenizer", pulls[0]),
            ("recv_from_rpc", pulls[1]),
            ("rust_server_mode", False),
            ("max_recv_per_poll", -1),
        ):
            object.__setattr__(recv, name, value)
        return recv, pulls, pushes

    def test_new_receiver_is_not_served_by_a_stale_poller(self):
        """A receiver replaced in-process (new sockets) must not reuse the old poller."""
        import time

        import zmq

        from sglang.srt.managers.io_struct import sock_send
        from sglang.srt.managers.scheduler_components import request_receiver
        from sglang_tpu.hooks import ingress_shm

        par = SimpleNamespace(pp_rank=0, attn_tp_rank=0, attn_cp_rank=0)
        stock = request_receiver.SchedulerRequestReceiver._pull_raw_reqs
        with (
            patch.object(request_receiver, "get_parallel", return_value=par),
            patch("sglang.srt.runtime_context.get_parallel", return_value=par),
        ):
            ctx1 = zmq.Context()
            recv1, _, _ = self._receiver(ctx1)
            self.assertEqual(ingress_shm.pull_raw_reqs_poll(stock, recv1), [])
            ctx1.destroy(linger=0)
            # closed sockets: falls back to stock (which returns [] on ZMQError), no raise
            self.assertEqual(ingress_shm.pull_raw_reqs_poll(stock, recv1), [])
            ctx2 = zmq.Context()
            try:
                recv2, _, pushes2 = self._receiver(ctx2)
                sock_send(pushes2[0], {"tok": 9})
                time.sleep(0.5)
                self.assertEqual(
                    ingress_shm.pull_raw_reqs_poll(stock, recv2), [{"tok": 9}]
                )
            finally:
                ctx2.destroy(linger=0)

    def test_idle_returns_empty_and_busy_matches_stock(self):
        import zmq

        from sglang.srt.managers.io_struct import sock_send
        from sglang.srt.managers.scheduler_components import request_receiver
        from sglang_tpu.hooks import ingress_shm

        ctx = zmq.Context()
        try:
            pulls, pushes = [], []
            for _ in range(2):
                pull = ctx.socket(zmq.PULL)
                port = pull.bind_to_random_port("tcp://127.0.0.1")
                push = ctx.socket(zmq.PUSH)
                push.connect(f"tcp://127.0.0.1:{port}")
                pulls.append(pull)
                pushes.append(push)
            recv = object.__new__(request_receiver.SchedulerRequestReceiver)
            # frozen dataclass: set the fields the drain reads
            for name, value in (
                ("recv_from_tokenizer", pulls[0]),
                ("recv_from_rpc", pulls[1]),
                ("rust_server_mode", False),
                ("max_recv_per_poll", -1),
            ):
                object.__setattr__(recv, name, value)
            par = SimpleNamespace(pp_rank=0, attn_tp_rank=0, attn_cp_rank=0)
            stock = request_receiver.SchedulerRequestReceiver._pull_raw_reqs
            with (
                patch.object(request_receiver, "get_parallel", return_value=par),
                patch("sglang.srt.runtime_context.get_parallel", return_value=par),
            ):
                self.assertEqual(ingress_shm.pull_raw_reqs_poll(stock, recv), [])
                sock_send(pushes[1], {"rpc": 1})
                sock_send(pushes[0], {"tok": 1})
                sock_send(pushes[0], {"tok": 2})
                import time

                time.sleep(
                    0.5
                )  # let all three arrive, so one pass sees both sockets ready
                got = ingress_shm.pull_raw_reqs_poll(stock, recv)
                # tokenizer socket drained before the rpc socket, as the stock loops do
                self.assertEqual(got, [{"tok": 1}, {"tok": 2}, {"rpc": 1}])
                self.assertEqual(ingress_shm.pull_raw_reqs_poll(stock, recv), [])
        finally:
            ctx.destroy(linger=0)


if __name__ == "__main__":
    unittest.main()
