"""SGLANG_TPU_DSV41_B24_FUSED_PATHS: the c256 144-row (bs 24) decode bucket takes the
indexer's fused sorted FP8 K write and the fused CSA2 main-record resolution.
SGLANG_TPU_DSV41_FP8_SORTED_ONEBANK: the fused K write also takes the served
one-bank index cache.

CPU: the admissions follow the flags (and nothing else changes). TPU: at 144 rows /
(144, 24) the fused paths are bitwise equal to the native ones (records and counts;
every bank word), with the already admitted 128 / (96, 16) as controls; with one
bank, at every admitted row count, directly and through the served op's function,
whose exported program then carries the fused prepare kernel."""

import os
import re
import sys
from unittest.mock import patch

import jax
import jax.numpy as jnp
import pytest
from jax import export

from sglang.test.ci.ci_register import register_tpu_ci
from sglang_tpu.envs import envs as tpu_envs

register_tpu_ci(
    est_time=300,
    suite="stage-a-test-tpu-unit",
    chips=1,
    labels=["singlehost", "deepseek-v4.1-flash", "accuracy", "compile"],
)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def test_admissions_follow_the_flag():
    from sglang_tpu.kernels.deepseek_v41.index_selection.fp8 import prepare
    from sglang_tpu.models.deepseek_v41.kernels import decode_preparation as prep

    flag = tpu_envs.SGLANG_TPU_DSV41_B24_FUSED_PATHS
    with flag.override(False):
        assert not prepare._measured_tokens(144) and prepare._measured_tokens(128)
        assert (144, 24) not in prep.main_record_batches()
        assert prep.main_record_batches() == prep.MAIN_RECORD_BATCHES
    with flag.override(True):
        assert prepare._measured_tokens(144) and not prepare._measured_tokens(120)
        assert (144, 24) in prep.main_record_batches()
        assert prep.main_record_batches() - {(144, 24)} == prep.MAIN_RECORD_BATCHES
    assert (144, 24) not in prep.MAIN_RECORD_BATCHES  # the module constant is unchanged


def test_one_bank_admission_follows_the_flag():
    from sglang_tpu.kernels.deepseek_v41.index_selection.fp8 import prepare

    keys = jax.ShapeDtypeStruct((128, 128), jnp.bfloat16)
    records = jax.ShapeDtypeStruct((128,), jnp.int32)
    bank = jax.ShapeDtypeStruct((132, 128), jnp.int32)
    flag = tpu_envs.SGLANG_TPU_DSV41_FP8_SORTED_ONEBANK
    assert flag.default is False
    # The shape clauses hold; only the bank count and the flag decide.
    with patch.object(jax, "default_backend", return_value="tpu"):
        for on in (False, True):
            with flag.override(on):
                assert prepare.supports_sorted_fp8((bank,), records, keys, 256) is on
                assert prepare.supports_sorted_fp8((bank, bank), records, keys, 256)
                assert not prepare.supports_sorted_fp8((bank,) * 3, records, keys, 256)


tpu_only = pytest.mark.skipif(jax.default_backend() != "tpu", reason="requires a TPU")

COLS, PAGE, CALLS = 772, 64, 4


def _main_record_inputs(tokens, requests, seed):
    k = jax.random.PRNGKey(seed)
    rows = tokens // requests
    starts = jnp.arange(requests + 1, dtype=jnp.int32) * rows
    pages = (
        jax.random.permutation(k, requests * COLS * 4)[: requests * COLS]
        .reshape(requests, COLS)
        .astype(jnp.int32)
    )
    lens = jax.random.randint(jax.random.fold_in(k, 1), (CALLS, tokens, 1), 0, 513)
    logical = jax.random.randint(
        jax.random.fold_in(k, 2), (CALLS, tokens, 512), 0, COLS * PAGE
    )
    sel = jnp.where(jnp.arange(512)[None, None, :] < lens, logical, -1).astype(
        jnp.int32
    )
    return sel, pages, starts


@tpu_only
@pytest.mark.parametrize("tokens, requests", [(144, 24), (96, 16)])
def test_main_records_fused_is_bitwise_native(tokens, requests):
    from sglang_tpu.models.deepseek_v41.kernels import decode_preparation as prep
    from sglang_tpu.models.deepseek_v41.kernels.csa2 import cache

    sel, pages, starts = _main_record_inputs(tokens, requests, seed=tokens)
    fn = cache.prepare_main_records.__wrapped__
    with tpu_envs.SGLANG_TPU_DSV41_B24_FUSED_PATHS.override(True):
        assert (tokens, requests) in prep.main_record_batches()
        fused = [
            jax.jit(lambda s: fn(s, pages, starts, page_size=PAGE))(s) for s in sel
        ]
    native_batches = prep.MAIN_RECORD_BATCHES - {(tokens, requests)}
    saved = prep.MAIN_RECORD_BATCHES
    try:
        prep.MAIN_RECORD_BATCHES = native_batches
        with tpu_envs.SGLANG_TPU_DSV41_B24_FUSED_PATHS.override(False):
            assert (tokens, requests) not in prep.main_record_batches()
            native = [
                jax.jit(lambda s: fn(s, pages, starts, page_size=PAGE))(s) for s in sel
            ]
    finally:
        prep.MAIN_RECORD_BATCHES = saved
    for (fr, fc), (nr, nc) in zip(fused, native):
        assert bool(jnp.array_equal(fr, nr)), "records differ"
        assert bool(jnp.array_equal(fc, nc)), "counts differ"


FP8_PAGE_LAYOUTS = 512


def _fp8_write_inputs(tokens, page, layers=4):
    from sglang_tpu.kernels.deepseek_v41.index_selection.fp8 import cache

    rows = cache.PackedFP8Layout(1, page_size=page).page_rows
    k = jax.random.PRNGKey(tokens)
    keys = (
        jax.random.normal(jax.random.fold_in(k, 9), (layers, tokens, 128)) * 3
    ).astype(jnp.bfloat16)
    layouts = [
        cache.PackedFP8Layout(
            FP8_PAGE_LAYOUTS,
            page_stride=rows,
            page_offset=l * FP8_PAGE_LAYOUTS * rows,
            page_size=page,
        )
        for l in range(layers)
    ]
    n = FP8_PAGE_LAYOUTS * page
    rec = jnp.stack(
        [
            jax.random.permutation(jax.random.fold_in(k, l), n)[:tokens].astype(
                jnp.int32
            )
            for l in range(layers)
        ]
    )
    rec = rec.at[:, 3].set(-1)  # an invalid slot, as served
    return keys, rec, layouts, layers * FP8_PAGE_LAYOUTS * rows


def _write_layers(write, banks, rec, keys, layouts):
    for l, layout in enumerate(layouts):
        banks = jax.jit(lambda b, r, x, layout=layout: write(b, r, x, layout))(
            banks, rec[l], keys[l]
        )
    return banks


@tpu_only
@pytest.mark.parametrize(
    "tokens, page, bank_count",
    [(144, 256, 2), (128, 256, 2)]
    + [(t, 256, 1) for t in (128, 144, 256, 288, 384, 512)]
    + [(128, 128, 1), (512, 128, 1)],
)
def test_fp8_k_write_fused_is_bitwise_native(tokens, page, bank_count):
    from sglang_tpu.kernels.deepseek_v41.index_selection.fp8 import cache, prepare

    keys, rec, layouts, total_rows = _fp8_write_inputs(tokens, page)
    split = total_rows // bank_count
    banks0 = (jnp.zeros((split, 128), jnp.int32),) * bank_count

    with (
        tpu_envs.SGLANG_TPU_DSV41_B24_FUSED_PATHS.override(True),
        tpu_envs.SGLANG_TPU_DSV41_FP8_SORTED_ONEBANK.override(True),
    ):
        # The fused path is actually taken at this shape (else the check is vacuous).
        assert prepare.supports_sorted_fp8(banks0, rec[0], keys[0], page)
        fused = _write_layers(cache.write_fp8_records, banks0, rec, keys, layouts)
        native = _write_layers(
            cache._write_fp8_records_native, banks0, rec, keys, layouts
        )
    for f, x in zip(fused, native):
        assert bool(jnp.array_equal(f, x)), "bank words differ"
    assert any(bool(jnp.any(f != 0)) for f in fused), "nothing was written"


def _write_index_k(onebank, index_k, rec, keys, layout):
    from sglang_tpu.models.deepseek_v41.ops import indexer

    # A fresh function per call: the flag is not in jax.jit's cache key, so a
    # shared jitted function would reuse the other arm's trace.
    def write(index_k, rec, keys):
        return indexer._write_index_k(
            index_k,
            rec,
            keys,
            layout.pages,
            layout.page_stride,
            layout.page_offset,
            layout.page_size,
        )

    with (
        tpu_envs.SGLANG_TPU_DSV41_B24_FUSED_PATHS.override(True),
        tpu_envs.SGLANG_TPU_DSV41_FP8_SORTED_ONEBANK.override(onebank),
    ):
        return jax.jit(write)(index_k, rec, keys)


@tpu_only
@pytest.mark.parametrize("tokens", [144, 512])
def test_served_index_k_write_is_bitwise_native(tokens):
    keys, rec, layouts, total_rows = _fp8_write_inputs(tokens, page=256)
    index_k = jnp.zeros((total_rows, 128), jnp.int32)
    fused, native = index_k, index_k
    for l, layout in enumerate(layouts):
        fused = _write_index_k(True, fused, rec[l], keys[l], layout)
        native = _write_index_k(False, native, rec[l], keys[l], layout)
    assert bool(jnp.array_equal(fused, native)), "index_k words differ"


def _exported_index_k_kernels(onebank, tokens, page=256):
    """Pallas kernel names in the served write op's program, exported for TPU as
    the op bridge exports it (the kernel_name attribute, not debug locations).
    Served, default_backend() is "tpu" inside the bridge; a CPU host patches it."""
    from sglang_tpu.models.deepseek_v41.ops import indexer
    from sglang_tpu.pallas_export import tpu_info_for_cpu_export

    _, _, layouts, total_rows = _fp8_write_inputs(tokens, page, layers=1)
    layout = layouts[0]

    def write(index_k, rec, keys):
        return indexer._write_index_k(
            index_k,
            rec,
            keys,
            layout.pages,
            layout.page_stride,
            layout.page_offset,
            layout.page_size,
        )

    with (
        tpu_envs.SGLANG_TPU_DSV41_FP8_SORTED_ONEBANK.override(onebank),
        patch.object(jax, "default_backend", return_value="tpu"),
        patch(
            "sglang_tpu.pallas_export.get_pallas_tpu_device_kind", return_value="TPU7x"
        ),
        tpu_info_for_cpu_export(),
    ):
        ir = export.export(jax.jit(write), platforms=("tpu",))(
            jax.ShapeDtypeStruct((total_rows, 128), jnp.int32),
            jax.ShapeDtypeStruct((tokens,), jnp.int32),
            jax.ShapeDtypeStruct((tokens, 128), jnp.bfloat16),
        ).mlir_module()
    return set(re.findall(r'kernel_name = "([^"]+)"', ir))


def test_fused_prepare_in_exported_index_k_write():
    on = _exported_index_k_kernels(True, tokens=128)
    assert "indexer_sorted_fp8_prepare" in on
    assert "write_packed_fp8_pages" in on
    off = _exported_index_k_kernels(False, tokens=128)
    assert "indexer_sorted_fp8_prepare" not in off
    assert "write_packed_fp8_pages" in off  # the native writer's page merge
    # Outside the admitted row counts the flag changes nothing.
    assert "indexer_sorted_fp8_prepare" not in _exported_index_k_kernels(
        True, tokens=200
    )


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-p", "no:cacheprovider"]))
