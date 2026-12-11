"""DSV4.1 TPU pool: a SparseCore-gathered records buffer over 16 GiB fails at pool
build, naming the buffer, its source layers and the largest --max-total-tokens
that fits (otherwise layout 2 fails later, in decoder warmup, e.g. on
s32[124245632, 128] = 63.6 GB)."""

import unittest
from unittest import mock

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang_tpu.models.deepseek_v41 import memory_pool as mp  # noqa: E402

register_cpu_ci(est_time=3, suite="base-a-test-cpu")

LIMIT_RECORDS = 33_554_432  # 16 GiB / (128 int32 = 512 B)


def _check(rows, **kw):
    mp.check_sparsecore_tensor(
        what="main-record KV buffer",
        ratio=kw.get("ratio", 1),
        layers=kw.get("layers", [20]),
        full_size=kw.get("full_size", 10**9),
        rows_of=kw.get("rows_of", lambda n: rows),
        row_bytes=512,
    )


class SparseCoreTensorGuardTest(CustomTestCase):
    def test_boundary_records(self):
        _check(LIMIT_RECORDS)  # exactly 16 GiB passes
        with self.assertRaises(ValueError):
            _check(LIMIT_RECORDS + 1)

    def test_main_records_boundary_through_num_main_records(self):
        for ratio in (1, 2):
            per_page = mp.FULL_PAGE_TOKENS // ratio
            pages = LIMIT_RECORDS // per_page
            fits = (pages - 1) * mp.FULL_PAGE_TOKENS  # num_main_records == LIMIT
            self.assertEqual(mp.num_main_records(fits, ratio), LIMIT_RECORDS)
            rows_of = lambda n, r=ratio: mp.num_main_records(n, r)
            _check(0, ratio=ratio, full_size=fits, rows_of=rows_of)
            with self.assertRaises(ValueError) as err:
                _check(0, ratio=ratio, full_size=fits + 1, rows_of=rows_of)
            self.assertIn(
                f"cap --max-total-tokens at {fits} or less", str(err.exception)
            )

    def test_message_names_buffer_layers_and_cap(self):
        rows_of = lambda n: mp.num_main_records(n, 2)
        with self.assertRaises(ValueError) as err:
            _check(0, ratio=2, layers=[0], full_size=248_491_008, rows_of=rows_of)
        msg = str(err.exception)
        for part in (
            "main-record KV buffer",
            "compress ratio 2",
            "source layers [0]",
            "16 GiB",
            "full_size is 248491008",
            "cap --max-total-tokens at 67108608 or less",
        ):
            self.assertIn(part, msg)

    def test_pool_raises_before_allocating(self):
        with mock.patch.object(mp, "_zeros_kv_buffer") as zeros:
            with self.assertRaises(ValueError):
                mp.DSV41TPUMainKVPool(
                    full_size=248_491_008,
                    ratio=2,
                    layer_num=1,
                    device="cpu",
                    enable_memory_saver=False,
                    qk_nope_head_dim=448,
                    qk_rope_head_dim=64,
                    source_layers=[0],
                )
        zeros.assert_not_called()


if __name__ == "__main__":
    unittest.main()
