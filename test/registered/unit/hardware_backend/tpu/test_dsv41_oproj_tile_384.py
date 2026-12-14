# SPDX-License-Identifier: Apache-2.0
"""SGLANG_TPU_DSV41_OPROJ_TILE_384 on CPU: the 384-row extend tile cap engages only
where it saves a tile over today's cap, and the tiling it picks."""

import sys

import pytest  # noqa: E402

from sglang.test.ci.ci_register import register_cpu_ci  # noqa: E402
from sglang_tpu.envs import envs as tpu_envs  # noqa: E402
from sglang_tpu.kernels import dsv41_output_projection as k  # noqa: E402

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


@pytest.mark.parametrize(
    "total,saves,tiles",
    [
        (2112, False, None),
        (2176, True, (5, 384, 256)),
        (4096, True, (10, 384, 256)),
        (4224, True, (11, 384, 0)),
        (4352, True, (11, 384, 128)),
        (300, False, None),
    ],
)
def test_gate_and_tiling(total, saves, tiles):
    with tpu_envs.SGLANG_TPU_DSV41_OPROJ_EXTEND_TILE_352.override(True):
        with tpu_envs.SGLANG_TPU_DSV41_OPROJ_TILE_384.override(True):
            assert k._tile_384(total) is saves
        if tiles is not None:
            assert k.token_tiles(total, tile_384=True) == tiles


def test_flag_defaults_off(monkeypatch):
    monkeypatch.delenv("SGLANG_TPU_DSV41_OPROJ_TILE_384", raising=False)
    assert not tpu_envs.SGLANG_TPU_DSV41_OPROJ_TILE_384.get()
    assert not k._tile_384(4096)


def test_engagement_logged_once_per_rows(monkeypatch):
    from sglang_tpu.models.deepseek_v41 import output_projection as oproj

    seen = []
    monkeypatch.setattr(oproj, "_LOGGED", set())
    monkeypatch.setattr(oproj.logger, "info", lambda msg, *a: seen.append(msg % a))
    oproj._log_tile_384(4096, True, 11, 384)
    with tpu_envs.SGLANG_TPU_DSV41_OPROJ_TILE_384.override(True):
        oproj._log_tile_384(4096, True, 11, 384)
        oproj._log_tile_384(4096, True, 11, 384)
        oproj._log_tile_384(2112, False, 6, 352)
    assert seen == [
        "[dsv41] site=oproj_tile_384 used=True rows=4096 tiles=11 tile=384",
        "[dsv41] site=oproj_tile_384 used=False rows=2112 tiles=6 tile=352",
    ]


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-p", "no:cacheprovider"]))
