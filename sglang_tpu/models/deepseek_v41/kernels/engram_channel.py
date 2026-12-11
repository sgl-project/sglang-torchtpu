# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Pallas kernels for device-initiated host row gathering and DMA."""

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from jax.extend import core
from jax.interpreters import mlir

PAGE_BYTES = 4096
PAGE_WORDS = PAGE_BYTES // 4
STOPPED = -2147483648
DEFAULT_MAX_POLLS = 1 << 22

# Preserve the physical int32 DMA semaphore SSA value across two pallas_calls
# inside one compiled XLA graph without emitting any HLO instruction.
_semaphore_view = core.Primitive("host_row_channel_semaphore_view")
_semaphore_view.def_abstract_eval(lambda aval, *, dtype: aval.update(dtype=dtype))
mlir.register_lowering(_semaphore_view, lambda ctx, value, *, dtype: [value])


def align_page_words(words: int) -> int:
    assert words > 0, f"Host DMA word count must be positive, got {words}"
    return -(-words // PAGE_WORDS) * PAGE_WORDS


def issue_request(
    payload: jax.Array,
    host_ids: jax.Array,
    host_request: jax.Array,
) -> jax.Array:
    """Write ``payload`` then ``generation_page`` directly to pinned Host pages."""
    assert payload.ndim == 1 and payload.dtype == jnp.int32
    assert payload.shape[0] % PAGE_WORDS == 0 and payload.shape[0] <= host_ids.shape[0]
    assert host_request.shape == (PAGE_WORDS,) and host_request.dtype == jnp.int32
    payload_words = payload.shape[0]

    def send_kernel(ids_ref, h_ids_in, h_req_in, receipt_out, sem, previous):
        pltpu.make_async_copy(h_req_in, receipt_out, sem).start()
        pltpu.make_async_copy(h_req_in, receipt_out, sem).wait()
        pltpu.make_async_copy(receipt_out, previous, sem).start()
        pltpu.make_async_copy(receipt_out, previous, sem).wait()
        previous[0] = jnp.where(previous[0] == 0x7FFFFFFF, 1, previous[0] + 1)
        pltpu.make_async_copy(previous, receipt_out, sem).start()
        pltpu.make_async_copy(previous, receipt_out, sem).wait()
        target_ids = h_ids_in.at[pl.ds(0, payload_words)]
        pltpu.make_async_copy(ids_ref, target_ids, sem).start()
        pltpu.make_async_copy(ids_ref, target_ids, sem).wait()
        pltpu.make_async_copy(receipt_out, h_req_in, sem).start()
        pltpu.make_async_copy(receipt_out, h_req_in, sem).wait()

    return pl.pallas_call(
        send_kernel,
        out_shape=pltpu.HBM((PAGE_WORDS,), jnp.int32),
        in_specs=(
            pl.BlockSpec(memory_space=pltpu.HBM),
            pl.BlockSpec(memory_space=pl.HOST),
            pl.BlockSpec(memory_space=pl.HOST),
        ),
        out_specs=pl.BlockSpec(memory_space=pltpu.HBM),
        scratch_shapes=(pltpu.SemaphoreType.DMA, pltpu.SMEM((PAGE_WORDS,), jnp.int32)),
        name="host_row_channel_issue",
    )(payload, host_ids, host_request)


def poll_ready(receipt, host_response, after):
    """Read the small generation page before launching either core's payload."""

    def poll(
        receipt_ref,
        resp_ref,
        after_ref,
        status_out,
        after_out,
        expected,
        observed,
        psem,
    ):
        del after_ref, after_out
        pltpu.make_async_copy(receipt_ref, expected, psem).start()
        pltpu.make_async_copy(receipt_ref, expected, psem).wait()

        def read_once(polls):
            pltpu.make_async_copy(resp_ref, status_out, psem).start()
            pltpu.make_async_copy(resp_ref, status_out, psem).wait()
            pltpu.make_async_copy(status_out, observed, psem).start()
            pltpu.make_async_copy(status_out, observed, psem).wait()
            return polls + 1

        def is_pending(polls):
            ans, gen = observed[0], expected[0]
            done = (ans == gen) | (ans == -gen) | (ans == jnp.int32(STOPPED))
            return ~done & (polls < DEFAULT_MAX_POLLS)

        polls = lax.while_loop(is_pending, read_once, read_once(jnp.int32(0)))
        observed[1] = polls
        pltpu.make_async_copy(observed, status_out, psem).start()
        pltpu.make_async_copy(observed, status_out, psem).wait()

    hbm = pl.BlockSpec(memory_space=pltpu.HBM)
    return pl.pallas_call(
        poll,
        out_shape=(
            pltpu.HBM((PAGE_WORDS,), jnp.int32),
            pltpu.HBM(after.shape, after.dtype),
        ),
        in_specs=(hbm, pl.BlockSpec(memory_space=pl.HOST), hbm),
        out_specs=(hbm, hbm),
        input_output_aliases={2: 1},
        scratch_shapes=(
            pltpu.SMEM((PAGE_WORDS,), jnp.int32),
            pltpu.SMEM((PAGE_WORDS,), jnp.int32),
            pltpu.SemaphoreType.DMA,
        ),
        name="host_row_channel_poll_ready",
    )(receipt, host_response, after)


def start_h2d(status, rows, after, *, words):
    assert 0 < words <= rows.shape[0] and words % PAGE_WORDS == 0

    def start(
        status_ref, rows_ref, after_ref, status_out, dma_sem, dest_out, after_out
    ):
        del status_ref, after_ref, status_out, after_out
        pltpu.make_async_copy(
            rows_ref.at[pl.ds(0, words)], dest_out.at[pl.ds(0, words)], dma_sem.at[0]
        ).start()

    hbm = pl.BlockSpec(memory_space=pltpu.HBM)
    checked, sem, dst, after = pl.pallas_call(
        start,
        out_shape=(
            pltpu.HBM(status.shape, status.dtype),
            pltpu.SemaphoreType.DMA((1,)),
            pltpu.HBM(rows.shape, rows.dtype),
            pltpu.HBM(after.shape, after.dtype),
        ),
        in_specs=(hbm, pl.BlockSpec(memory_space=pl.HOST), hbm),
        out_specs=(hbm, pl.BlockSpec(memory_space=pltpu.SEMAPHORE), hbm, hbm),
        input_output_aliases={0: 0, 2: 3},
        name="host_row_channel_h2d_start",
    )(status, rows, after)
    return checked, _semaphore_view.bind(sem, dtype=jnp.dtype(jnp.int32)), dst, after


def await_h2d(
    status: jax.Array,
    host_rows: jax.Array,
    semaphore: jax.Array,
    destination: jax.Array,
    after: jax.Array,
    *,
    words: int | None = None,
) -> tuple[jax.Array, jax.Array]:
    """Preserve the consumer dependency, finish an in-flight ``HOST -> HBM`` DMA and zero-mask failed requests."""
    dma_sem = _semaphore_view.bind(semaphore, dtype=pltpu.SemaphoreType.DMA.dtype)
    copy_words = destination.shape[0] if words is None else words
    assert 0 < copy_words <= destination.shape[0] and copy_words % PAGE_WORDS == 0

    def wait_kernel(rows_ref, sem_ref, target_ref, after_ref, result_ref, after_out):
        del result_ref, after_ref, after_out
        pltpu.make_async_copy(
            rows_ref.at[pl.ds(0, copy_words)],
            target_ref.at[pl.ds(0, copy_words)],
            sem_ref.at[0],
        ).wait()

    completed, after = pl.pallas_call(
        wait_kernel,
        out_shape=(
            pltpu.HBM(destination.shape, destination.dtype),
            pltpu.HBM(after.shape, after.dtype),
        ),
        in_specs=(
            pl.BlockSpec(memory_space=pl.HOST),
            pl.BlockSpec(memory_space=pltpu.SEMAPHORE),
            pl.BlockSpec(memory_space=pltpu.HBM),
            pl.BlockSpec(memory_space=pltpu.HBM),
        ),
        out_specs=(
            pl.BlockSpec(memory_space=pltpu.HBM),
            pl.BlockSpec(memory_space=pltpu.HBM),
        ),
        input_output_aliases={2: 0, 3: 1},
        name="host_row_channel_h2d_wait",
    )(host_rows, dma_sem, destination, after)
    prefix = completed[:copy_words]
    ok = (status[0] > 0) & (status[1] < DEFAULT_MAX_POLLS)
    return jnp.where(ok, prefix, jnp.zeros_like(prefix)), after
