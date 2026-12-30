# SPDX-License-Identifier: Apache-2.0
"""A TPU engine inside a process that already owns the TorchTPU runtime.

A TPU device is opened by one process, so serving rollouts and training on the
same devices needs the engine inside the trainer's processes. Every rank of the
caller's torch.distributed world launches one single-device engine, together.
The engine reaches the caller's world only through an ``EngineSession``: its
groups are engine-local, and shutting it down neither destroys nor aborts the
caller's process groups.

The caller calls ``prepare_process_env`` before it imports torch (which can
load torch_tpu), then drives the in-process ``Scheduler`` from the thread that
launched it: it admits requests (``Scheduler.process_input_requests``, or the
IPC endpoints in ``port_args``), steps the scheduler, and reads outputs from
``port_args``. Between rollouts it trains inside ``training()``, then calls
``install_weights``.
"""

from __future__ import annotations

import os
import sys
from collections.abc import Iterable, Iterator, Sequence
from contextlib import contextmanager
from itertools import chain
from typing import TYPE_CHECKING

# Nothing here imports torch at module scope: prepare_process_env() must be
# callable before torch_tpu loads, and `import torch` can load it.
if TYPE_CHECKING:
    import torch

    from sglang.srt.managers.scheduler import Scheduler
    from sglang.srt.server_args import PortArgs, ServerArgs
    from sglang_tpu.shared_slice import EngineSession

_CONTEXT = "an embedded TPU engine"


def prepare_process_env() -> None:
    """Set the libtpu flags the engine needs; call before the process imports torch_tpu.

    libtpu reads them once, when torch_tpu loads it, and ``import torch`` may
    load torch_tpu as a device backend. Flags the caller already set keep their
    values.
    """
    if "torch_tpu" in sys.modules:
        raise RuntimeError(
            "prepare_process_env() must run before the process imports torch_tpu"
        )
    from sglang_tpu.env_override import apply_tpu_env_overrides

    apply_tpu_env_overrides()


def _validate_server_args(cfg) -> None:
    """Refuse what a single-device engine inside its caller's world cannot serve."""
    from sglang_tpu import shared_slice

    requirements = {
        "--device tpu": cfg.device == "tpu",
        "one device (TP, PP, DP and EP of 1)": (
            cfg.tp_size == cfg.pp_size == cfg.dp_size == cfg.ep_size == 1
        ),
        "no attention DP/CP or MoE DP": (
            cfg.attn_dp_size == cfg.attn_cp_size == cfg.moe_dp_size == 1
        ),
        "one node": cfg.nnodes == 1,
        "no Ray": not cfg.use_ray,
        "no P/D disaggregation": cfg.disaggregation_mode == "null",
        "no speculative decoding": cfg.speculative_algorithm is None,
        # HiCache storage creates world-wide sync groups.
        "no HiCache storage backend": cfg.hicache_storage_backend is None,
    }
    failed = [name for name, satisfied in requirements.items() if not satisfied]
    if failed:
        raise ValueError("An embedded TPU engine requires: " + ", ".join(failed))
    shared_slice.check_world_groups(_CONTEXT)


def _open_engine_session(backend: str) -> EngineSession:
    """Join the caller's world as a one-device engine. Every rank calls this together."""
    import torch.distributed as dist

    from sglang_tpu import shared_slice

    shared_slice.check_no_engine_session()
    rank = dist.get_rank()
    # TorchTPU creates a device group with a gather over the whole world, and the
    # groups created together must have one size and partition the world: each
    # rank creates every rank's group, in rank order.
    groups = [
        dist.new_group([member], backend=backend)
        for member in range(dist.get_world_size())
    ]
    own = groups[rank]
    session = shared_slice.EngineSession(
        rank_base=rank, engine_size=1, device_groups={(rank,): own}
    )
    # Unqualified Pallas meshes would otherwise span the caller's whole world.
    shared_slice.default_pallas_mesh_to_engine(tp_group=own, tp_size=1)
    shared_slice.set_engine_session(session)
    return session


def _libtpu_flags() -> set[str]:
    return set(os.environ.get("LIBTPU_INIT_ARGS", "").split())


def _resolve(*, server_args: ServerArgs, platform) -> list[str]:
    """Resolve for a runtime that already runs; return the libtpu flags it added."""
    # The TPU defaults append the flags a configuration needs, such as the
    # small-KV-pool VMEM override, but libtpu read its flags at runtime start.
    env_at_start = os.environ.get("LIBTPU_INIT_ARGS")
    flags_at_start = _libtpu_flags()
    try:
        with platform.embedded_launch():
            server_args.resolve_once()
        return sorted(_libtpu_flags() - flags_at_start)
    finally:
        # Keep the variable as libtpu read it, so a retry cannot pass on these flags.
        if env_at_start is None:
            os.environ.pop("LIBTPU_INIT_ARGS", None)
        else:
            os.environ["LIBTPU_INIT_ARGS"] = env_at_start


class EmbeddedEngine:
    """This rank's engine, built and driven in the caller's process."""

    def __init__(
        self,
        *,
        scheduler: Scheduler,
        port_args: PortArgs,
        session: EngineSession,
    ) -> None:
        self._scheduler = scheduler
        self._port_args = port_args
        self._session = session
        self._training = False
        self._failed = False
        self._closed = False

    @classmethod
    def launch(cls, server_args: ServerArgs) -> EmbeddedEngine:
        """Build this rank's engine; every rank of the default world calls this together.

        The caller has started TorchTPU (after ``prepare_process_env``) and
        initialized the default process group on it. ``server_args`` are
        unresolved: this resolves them for an engine inside the caller's
        runtime. It resolves ``server_args`` first, even when it then refuses;
        build new ones to retry. One embedded engine per process.
        """
        import psutil
        import torch.distributed as dist

        from sglang.srt.arg_groups.overrides import resolved_view
        from sglang.srt.managers.scheduler import Scheduler
        from sglang.srt.platforms import current_platform
        from sglang.srt.plugins import load_plugins
        from sglang.srt.runtime_context import SpawnRanks, publish
        from sglang.srt.server_args import PortArgs
        from sglang_tpu import shared_slice

        late_flags = _resolve(server_args=server_args, platform=current_platform)
        # Report a refused configuration before the flags it would add.
        _validate_server_args(resolved_view(server_args))
        if late_flags:
            raise RuntimeError(
                f"{_CONTEXT} needs the libtpu flags {' '.join(late_flags)} before "
                "TorchTPU starts: call prepare_process_env(), or export them, before "
                "the process first imports torch_tpu"
            )
        backend = current_platform.get_torch_distributed_backend_str()
        if not dist.is_initialized() or dist.get_backend() != backend:
            raise RuntimeError(
                f"{_CONTEXT} needs the caller's {backend} default process group"
            )
        current_platform.init_embedded_backend()
        session = _open_engine_session(backend)
        try:
            # Plugins may override the Scheduler, as in a scheduler worker.
            load_plugins()
            publish(
                server_args,
                role="scheduler",
                ranks=SpawnRanks(world_rank=0, gpu_id=0),
            )
            port_args = PortArgs.init_new(server_args)
            scheduler = Scheduler(server_args, port_args)
        except BaseException:
            shared_slice.clear_engine_session(session)
            raise
        # A hard watchdog timeout signals the parent process, which here is the
        # caller's launcher rather than an SGLang one.
        scheduler.watchdog.parent_process = psutil.Process()
        return cls(scheduler=scheduler, port_args=port_args, session=session)

    @property
    def scheduler(self) -> Scheduler:
        self._check_usable()
        return self._scheduler

    @property
    def port_args(self) -> PortArgs:
        return self._port_args

    @contextmanager
    def training(self) -> Iterator[None]:
        """Run caller work that is not serving, such as a training step.

        The engine must be idle and must not be stepped inside the block, which
        runs without serving's process-wide settings: the compiler stance that
        fails on recompiles and the engine's default Pallas mesh.
        """
        import torch

        from sglang_tpu import shared_slice
        from sglang_tpu.compilation.recompilation_checker import (
            snapshot_recompilation_baseline,
        )

        self._check_idle("start training")
        self._training = True
        try:
            with (
                torch.compiler.set_stance("default"),
                shared_slice.process_pallas_mesh(),
            ):
                yield
        finally:
            self._training = False
            # What the caller compiled is not a serving-time recompile.
            snapshot_recompilation_baseline()

    def install_weights(
        self,
        buckets: Iterable[Sequence[tuple[str, torch.Tensor]]],
        *,
        weight_version: str,
    ) -> None:
        """Load new weights from tensors in this process; serve them as ``weight_version``.

        Each bucket holds full tensors under their checkpoint names, as the
        model's ``load_weights`` reads a checkpoint; a name appears once per
        install. The engine must be idle, and its cache is flushed. If loading
        fails once begun, the weights may be partly new: the engine is then
        marked failed and refuses every call but ``shutdown``.
        """
        self._check_idle("install weights")
        scheduler = self._scheduler
        updaters = [
            runner.weight_updater
            for _, runner in scheduler.tp_worker.weight_update_runners()
        ]
        for updater in updaters:
            rejection = updater.load_rejection("install_weights")
            if rejection is not None:
                raise RuntimeError(rejection)
        # A bucket is read twice (its names, then the load): hold each as a list.
        buckets = (list(bucket) for bucket in buckets)
        first = next((bucket for bucket in buckets if bucket), None)
        if first is None:
            raise ValueError("The install holds no weights")
        try:
            self._load_buckets(updaters=updaters, buckets=chain([first], buckets))
            if not scheduler.flush_cache(empty_cache=False):
                raise RuntimeError("The engine kept the old weights' cache")
        except BaseException:
            self._failed = True
            raise
        scheduler.record_weight_version_change(new_version=weight_version)

    def _load_buckets(self, *, updaters, buckets) -> None:
        # An update_weights_from_distributed session without its transport.
        self._scheduler.wait_for_launched_forward()
        for updater in updaters:
            updater.begin_weight_update()
        seen: set[str] = set()
        for bucket in buckets:
            for name, _ in bucket:
                if name in seen:
                    raise ValueError(f"Weight {name!r} appears twice in one install")
                seen.add(name)
            for updater in updaters:
                loaded, message = updater.load_weights_from_distributed(list(bucket))
                if not loaded:
                    raise RuntimeError(message)
        # load_weights already ran the model's own post-load step.
        for updater in updaters:
            updater.end_weight_update(run_post_load=False)

    def shutdown(self) -> None:
        """Release the engine's resources and groups; the caller's groups stay alive.

        SGLang's own teardown aborts or destroys every process group, the
        caller's default group included. This also returns torch.compile to the
        default stance and disarms the scheduler watchdogs, whose threads outlive
        the engine in the caller's process.
        """
        import torch

        from sglang.srt.distributed import parallel_state
        from sglang_tpu import shared_slice

        if self._closed:
            return
        if self._training:
            raise RuntimeError(f"Cannot shut down {_CONTEXT} inside training()")
        self._closed = True
        scheduler = self._scheduler
        # Both scheduler watchdogs act only while a batch is in flight; their threads
        # outlive the engine, so drop the batch a failed or abandoned step left.
        scheduler.cur_batch_for_debug = None
        try:
            # As the stock teardown does, for the forward-pass metrics publisher.
            scheduler.metrics_reporter._shutdown_fpm()
            if scheduler.async_d2h_worker is not None:
                scheduler.async_d2h_worker.shutdown()
                scheduler.async_d2h_worker = None
            scheduler.release_host_resources()
            world = parallel_state.get_world_group()
            parallel_state.destroy_model_parallel()
            # Its coordinator drops the borrowed device group and ends the session.
            world.destroy()
        finally:
            # Whatever failed above, the caller's process gets its own settings back.
            shared_slice.clear_engine_session(self._session)
            # on_warmup_complete froze torch.compile for serving.
            if scheduler.recompile_stance_set:
                torch.compiler.set_stance("default")

    def _check_usable(self) -> None:
        if self._closed:
            raise RuntimeError(f"{_CONTEXT} was shut down")
        if self._failed:
            raise RuntimeError(
                f"A weight install failed, so {_CONTEXT} may hold partly new "
                "weights; shut it down"
            )

    def _check_idle(self, action: str) -> None:
        self._check_usable()
        if self._training:
            raise RuntimeError(f"Cannot {action} inside training()")
        if not self._scheduler.is_fully_idle():
            raise RuntimeError(
                f"Cannot {action} while the engine has queued or running requests"
            )
