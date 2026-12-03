# SPDX-License-Identifier: Apache-2.0
"""SGLANG_TPU_DSV41_FUSED_DEVICE_ROWS: the one-program JAX build of the spec device
rows equals the torch device ops it replaces (token rows, ring table, request-window
plan or page moves with the plan trim, low-ratio rows), on CPU."""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=30, suite="base-a-test-cpu")

import itertools
import unittest

import jax.numpy as jnp
import numpy as np
import torch

from sglang.test.test_utils import CustomTestCase
from sglang_tpu.envs import envs as tpu_envs
from sglang_tpu.models.deepseek_v41 import device_rows
from sglang_tpu.models.deepseek_v41 import request_window as rw

B, T, COLUMNS, NUM_SLOTS = 8, 40, 48, 12
BASE_PAGE = rw.RESERVED_PAGES + NUM_SLOTS * rw.RING_PAGES
RATIOS = (4, 128)


def _inputs(gen):
    slots = torch.randint(1, NUM_SLOTS, (B,), generator=gen, dtype=torch.int32)
    slots[-1] = 0  # padded request
    slots[-2] = slots[0]  # repeated slot: only its first request moves rows
    counts = torch.randint(0, 9, (B,), generator=gen, dtype=torch.int32)
    counts[-1] = 0
    host_rows = torch.full((T,), -1, dtype=torch.int32)
    first_row = torch.zeros(B, dtype=torch.int32)
    start = 0
    for row, count in enumerate(counts.tolist()):
        host_rows[start : start + count] = row
        first_row[row] = min(start, T - 1)
        start += count
    positions = torch.randint(0, 3000, (T,), generator=gen, dtype=torch.int32)
    for row, count in enumerate(counts.tolist()):  # consecutive rows per request
        s = int(first_row[row])
        positions[s : s + count] = positions[s] + torch.arange(count, dtype=torch.int32)
    out_cache_loc = torch.randint(0, 5000, (T,), generator=gen, dtype=torch.int32)
    minimum = (
        (positions[first_row] - torch.randint(0, 200, (B,), generator=gen))
        .clamp(min=0)
        .to(torch.int32)
    )
    live = device_rows.window_live(slots, counts)
    return positions, out_cache_loc, host_rows, slots, counts, live, first_row, minimum


def _reference(inp, *, window, requests, ring):
    positions, loc, host_rows, slots, counts, live, first_row, minimum = inp
    rows, valid, req = device_rows.token_rows(
        host_rows=host_rows, out_cache_loc=loc, req_pool_indices=slots
    )
    out = [rows, valid, req]
    if window:
        pages, plan = device_rows.window_pages(
            first=positions.index_select(0, first_row),
            counts=counts,
            live=live,
            slots=slots,
            minimum=minimum,
            columns=COLUMNS,
            base_page=BASE_PAGE,
            requests=requests,
        )
        out += [pages.to(torch.int32), *plan]
    elif ring:
        out.append(device_rows.ring_window_pages(slots, ring))
    for ratio in RATIOS:
        out += device_rows.low_ratio_rows(
            ratio=ratio,
            positions=positions,
            out_cache_loc=loc,
            valid=valid,
            compress_valid=valid,
        )
    return out


class TestFusedDeviceRows(CustomTestCase):
    def test_matches_torch_device_ops(self):
        variants = [
            (False, False, None, 0),
            (False, False, None, 16),
            *itertools.product((True,), (False, True), (None, 3), (0,)),
        ]
        for seed, (window, moves, requests, ring) in itertools.product(
            range(4), variants
        ):
            with (
                self.subTest(
                    seed=seed, window=window, moves=moves, requests=requests, ring=ring
                ),
                tpu_envs.SGLANG_TPU_DSV41_SWA_PAGE_MOVES.override(moves),
            ):
                inp = _inputs(torch.Generator().manual_seed(seed))
                want = _reference(inp, window=window, requests=requests, ring=ring)
                fn = device_rows._fused_fields_fn(
                    window, moves, COLUMNS, BASE_PAGE, requests, ring, RATIOS
                )
                got = fn(
                    *(jnp.asarray(t.numpy()) for t in (inp if window else inp[:4]))
                )
                self.assertEqual(len(got), len(fn.__annotations__["return"].__args__))
                self.assertEqual(len(got), len(want))
                for i, (g, w) in enumerate(zip(got, want)):
                    np.testing.assert_array_equal(
                        np.asarray(g), w.numpy(), err_msg=f"output {i}"
                    )


if __name__ == "__main__":
    unittest.main()
