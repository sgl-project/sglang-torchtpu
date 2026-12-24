# SPDX-License-Identifier: Apache-2.0
"""SWA page moves (copy_swa_pages and copy_swa_pages_vmem): 64-token page
copies on the 64-token view and on the pool's 256-token SWA root, interpreted
on the CPU against the plain-array reference, and the TPU7x lowering of both,
aliased in place."""

import contextlib
import os
import unittest
from unittest.mock import patch

# CPU JAX for interpret mode and CPU-side TPU7x export (TPU unit lane has jax).
os.environ["JAX_PLATFORMS"] = "cpu"

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
from jax.experimental.pallas import tpu as pltpu  # noqa: E402

from sglang.test.ci.ci_register import register_tpu_ci  # noqa: E402
from sglang_tpu.models.deepseek_v41.kernels.swa_page_copy import (  # noqa: E402
    PAGE_TOKENS,
    copy_swa_pages,
    copy_swa_pages_vmem,
    reference_copy_swa_pages,
)

register_tpu_ci(
    est_time=40,
    suite="stage-a-test-tpu-unit",
    chips=1,
    labels=["singlehost", "deepseek-v4.1-flash", "accuracy", "compile"],
)

D = 512
# The pool's SWA root of one layer is [num_pages256, 256, 512]; its 64-token
# view is [num_pages256 * 4, 64, 512].
ROOT_SHAPES = ((156, 64, D), (39, 256, D))


@contextlib.contextmanager
def _tpu7x_interpret():
    """A TPU7x Pallas kernel interpreted on the CPU (see test_dsv41_qa_chain)."""
    try:
        from jax.sharding import AbstractDevice, AbstractMesh, use_abstract_mesh
    except ImportError:
        AbstractDevice = None
    with contextlib.ExitStack() as stack:
        if AbstractDevice is not None:
            mesh = AbstractMesh(
                (), (), (), abstract_device=AbstractDevice("TPU7x", 1, "tpu")
            )
            stack.enter_context(jax.default_device(jax.devices("cpu")[0]))
            stack.enter_context(use_abstract_mesh(mesh))
            stack.enter_context(pltpu.force_tpu_interpret_mode(pltpu.InterpretParams()))
        else:
            from jax._src.pallas.mosaic import tpu_info

            info = tpu_info.get_tpu_info_for_chip(
                tpu_info.chip_version_from_device_kind("TPU7x"), 1
            )
            saved = pltpu.get_tpu_info, tpu_info.get_tpu_info
            pltpu.get_tpu_info = tpu_info.get_tpu_info = lambda: info
            stack.callback(
                lambda: (
                    setattr(pltpu, "get_tpu_info", saved[0])
                    or setattr(tpu_info, "get_tpu_info", saved[1])
                )
            )
            stack.enter_context(pltpu.force_tpu_interpret_mode())
        yield


def _moves(total, count, seed):
    """Disjoint source and destination 64-token pages, unique destinations, with
    some -1 (unused) slots, as WindowPageMoves pads them."""
    rng = np.random.RandomState(seed)
    ids = rng.permutation(total)[: 2 * count]
    src, dst = ids[:count].copy(), ids[count:].copy()
    src[rng.rand(count) < 0.25] = -1
    return jnp.asarray(src, jnp.int32), jnp.asarray(dst, jnp.int32)


class TestSwaPageCopy(unittest.TestCase):
    def test_interpret_matches_reference(self):
        for shape in ROOT_SHAPES:
            total = shape[0] * shape[1] // PAGE_TOKENS
            for count, seed in ((1, 0), (9, 1), (24, 2)):
                with self.subTest(shape=shape, count=count):
                    pages = jax.random.normal(
                        jax.random.PRNGKey(seed), shape, jnp.float32
                    ).astype(jnp.bfloat16)
                    src, dst = _moves(total, count, seed)
                    want = reference_copy_swa_pages(pages, src, dst)
                    with _tpu7x_interpret():
                        got = copy_swa_pages(jnp.array(pages), src, dst)
                    self.assertEqual(got.shape, shape)
                    np.testing.assert_array_equal(
                        np.asarray(got.view(jnp.uint16)),
                        np.asarray(want.view(jnp.uint16)),
                    )

    def test_root_and_view_moves_agree(self):
        # The same 64-token page ids move the same rows on the root and its view.
        root = jax.random.normal(jax.random.PRNGKey(3), (39, 256, D)).astype(
            jnp.bfloat16
        )
        src, dst = _moves(156, 12, 3)
        on_root = reference_copy_swa_pages(root, src, dst)
        on_view = reference_copy_swa_pages(root.reshape(156, 64, D), src, dst)
        np.testing.assert_array_equal(
            np.asarray(on_root.reshape(156, 64, D).view(jnp.uint16)),
            np.asarray(on_view.view(jnp.uint16)),
        )

    def test_rejects_pages_not_a_multiple_of_64(self):
        for fn in (copy_swa_pages, copy_swa_pages_vmem):
            with self.subTest(fn=fn.__name__), self.assertRaises(ValueError):
                fn(
                    jnp.zeros((4, 96, D), jnp.bfloat16),
                    jnp.zeros((1,), jnp.int32),
                    jnp.zeros((1,), jnp.int32),
                )

    def test_tpu7x_export_aliases_the_root(self):
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export

        with (
            patch(
                "sglang_tpu.pallas_export.get_pallas_tpu_device_kind",
                return_value="TPU7x",
            ),
            patch("jax.default_backend", return_value="tpu"),
            tpu_info_for_cpu_export(),
            jax._src.config.export_ignore_forward_compatibility(True),
        ):
            for fn, expected_name in (
                (copy_swa_pages, "copy_swa_pages"),
                (copy_swa_pages_vmem, "copy_swa_pages_vmem"),
            ):
                for shape in ROOT_SHAPES:
                    with self.subTest(fn=expected_name, shape=shape):
                        exported = jax.export.export(fn, platforms=("tpu",))(
                            jax.ShapeDtypeStruct(shape, jnp.bfloat16),
                            jax.ShapeDtypeStruct((24,), jnp.int32),
                            jax.ShapeDtypeStruct((24,), jnp.int32),
                        )
                        mlir = exported.mlir_module()
                        self.assertIn(expected_name, mlir)
                        self.assertEqual(exported.out_avals[0].shape, shape)
                        # The pallas call writes the donated root in place.
                        self.assertIn("output_operand_aliases", mlir)


if __name__ == "__main__":
    unittest.main()
