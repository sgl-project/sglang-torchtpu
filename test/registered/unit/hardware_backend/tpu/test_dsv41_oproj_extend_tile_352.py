"""SGLANG_TPU_DSV41_OPROJ_EXTEND_TILE_352: extend-sized fused o-proj inputs tile
at up to 352 rows (one weight pass fewer at T1024 / T2048); smaller inputs and
the flag-off tiling are unchanged."""

import sys

import pytest

from sglang.test.ci.ci_register import register_cpu_ci
from sglang_tpu.kernels import dsv41_output_projection as op

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

ENV = "SGLANG_TPU_DSV41_OPROJ_EXTEND_TILE_352"
TOTALS = (1, 64, 288, 320, 416, 512, 1024, 1152, 2048, 4096)


def _cover(total):
    count, tokens, rest = op.token_tiles(total)
    assert count * tokens + rest == total
    return count, tokens, rest


def test_default_off_keeps_the_320_tiling(monkeypatch):
    monkeypatch.delenv(ENV, raising=False)
    got = {t: _cover(t) for t in TOTALS}
    assert got[1024] == (4, 256, 0)
    assert got[2048] == (6, 320, 128)
    assert all(
        tokens <= op.MAX_TILE and rest <= op.MAX_TILE
        for _, tokens, rest in got.values()
    )


def test_on_tiles_extends_at_up_to_352_rows(monkeypatch):
    monkeypatch.setenv(ENV, "1")
    assert _cover(1024) == (2, 352, 320)  # 3 tiles instead of 4
    assert _cover(2048) == (5, 352, 288)  # 6 tiles instead of 7
    assert _cover(4096) == (11, 352, 224)  # 12 tiles instead of 13
    for total in TOTALS:
        count, tokens, rest = _cover(total)
        assert tokens <= op.EXTEND_MAX_TILE and rest <= op.EXTEND_MAX_TILE
        assert tokens % op.QUANT_ROWS == 0


@pytest.mark.parametrize("total", [1, 64, 288, 320, 321, 352, 384, 415, 1152])
def test_on_leaves_small_and_unchanged_totals_alone(monkeypatch, total):
    monkeypatch.delenv(ENV, raising=False)
    off = _cover(total)
    monkeypatch.setenv(ENV, "1")
    assert _cover(total) == off


@pytest.mark.parametrize("on", ["0", "1"])
def test_every_total_covers_with_aligned_bounded_tiles(monkeypatch, on):
    """All totals up to 4096: full tiles are QUANT_ROWS multiples within the cap,
    the remainder is shorter than a full tile, and the tile count is minimal."""
    monkeypatch.setenv(ENV, on)
    for total in range(1, 4097):
        count, tokens, rest = _cover(total)
        if count == 0:
            assert rest == total <= op.MAX_TILE
            continue
        extend = on == "1" and total >= op.TWO_TILE_MIN
        cap = op.EXTEND_MAX_TILE if extend else op.MAX_TILE
        assert tokens % op.QUANT_ROWS == 0 and tokens <= cap
        assert 0 <= rest < tokens
        assert count + bool(rest) == -(-total // cap)


def test_on_unaligned_remainders_may_exceed_320_but_not_352(monkeypatch):
    monkeypatch.setenv(ENV, "1")
    assert _cover(673) == (1, 352, 321)
    assert _cover(700) == (1, 352, 348)


def test_cap_is_a_quant_rows_multiple_above_max_tile():
    assert op.EXTEND_MAX_TILE % op.QUANT_ROWS == 0
    assert op.MAX_TILE < op.EXTEND_MAX_TILE < op.TWO_TILE_MIN


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-p", "no:cacheprovider"]))
