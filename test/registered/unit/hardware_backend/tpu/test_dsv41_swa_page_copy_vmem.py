# SPDX-License-Identifier: Apache-2.0
"""SGLANG_TPU_DSV41_SWA_PAGE_COPY_VMEM: the VMEM-bounced page copy (interpreted)
is bitwise the HBM-to-HBM one's reference for every block split of the valid
moves, leaves the other pages untouched, and the flag routes csa2's op to it."""

import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")

from sglang.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=60, suite="base-a-test-cpu")

from unittest import mock  # noqa: E402

import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

from sglang_tpu.envs import envs as tpu_envs  # noqa: E402
from sglang_tpu.models.deepseek_v41.kernels import swa_page_copy as kernel  # noqa: E402
from sglang_tpu.models.deepseek_v41.ops import csa2  # noqa: E402

BLOCK = kernel.VMEM_BLOCK_PAGES


def _moves(rng, pages, count, valid):
    """``count`` move slots, ``valid`` of them live at random positions, with
    disjoint sources and unique destinations (copy_swa_pages' contract)."""
    perm = rng.permutation(pages)
    src = np.full(count, -1, np.int32)
    dst = np.full(count, -1, np.int32)
    at = rng.choice(count, valid, replace=False)
    src[at] = perm[:valid]
    dst[at] = perm[valid : 2 * valid]
    return jnp.asarray(src), jnp.asarray(dst)


def _bits(x):
    return np.asarray(x.view(jnp.uint16))


@pytest.mark.parametrize(
    "count,valid",
    [
        (24, 0),  # no live move (padding-only plan)
        (24, 5),  # one partial block
        (3 * BLOCK, BLOCK),  # exactly one block
        (96, BLOCK + 1),  # a 1-page second block
        (96, 2 * BLOCK),  # two full blocks: no read waits on a write
        (288, 3 * BLOCK + 7),  # buffer reuse (block 2 reuses block 0's half)
        (60, 60),  # every slot live
    ],
)
def test_vmem_copy_matches_reference(count, valid):
    rng = np.random.default_rng(count * 131 + valid)
    total = 300
    pages = jnp.asarray(rng.standard_normal((total, 16, 128)), jnp.bfloat16)
    src, dst = _moves(rng, total, count, valid)
    want = kernel.reference_copy_swa_pages(pages, src, dst)
    got = kernel.copy_swa_pages_vmem(jnp.array(pages), src, dst, interpret=True)
    np.testing.assert_array_equal(_bits(got), _bits(want))
    # The oracle is not vacuous: the live moves changed pages.
    assert valid == 0 or (_bits(want) != _bits(pages)).any()


@pytest.mark.parametrize("flag,name", [(False, "hbm"), (True, "vmem")])
def test_flag_selects_the_kernel(flag, name):
    pages = jnp.zeros((8, 16, 128), jnp.bfloat16)
    src = dst = jnp.full((3,), -1, jnp.int32)
    with (
        tpu_envs.SGLANG_TPU_DSV41_SWA_PAGE_COPY_VMEM.override(flag),
        mock.patch.object(csa2, "_jax_copy_swa_pages", return_value="hbm"),
        mock.patch.object(csa2, "_jax_copy_swa_pages_vmem", return_value="vmem"),
    ):
        assert csa2._copy_swa_pages(pages, src, dst) == name


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__, "-v", "-p", "no:cacheprovider"]))
