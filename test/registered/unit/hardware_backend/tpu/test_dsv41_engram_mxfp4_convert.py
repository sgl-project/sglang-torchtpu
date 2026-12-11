# SPDX-License-Identifier: Apache-2.0
"""CPU tests for the DSV4.1 Engram FP8 -> MXFP4 converter: the OCP block rule
(floor exponent, ties to even, saturation), the e/e+1 MSE rule, the packing core's
unpack_mxfp4_rows reads, and a streamed conversion of a synthetic shard (chunked,
multi-worker, both layouts) that the TPU host path then serves."""

import json
import struct

import numpy as np
import pytest
import torch
from safetensors.torch import load_file, save_file

from sglang.kernels.ops.embeddings.engram_gather import unpack_mxfp4_rows
from sglang.test.ci.ci_register import register_cpu_ci
from sglang_tpu.models.deepseek_v41 import engram_mxfp4_convert as cv
from sglang_tpu.models.deepseek_v41.engram_host import pack_rows, unpack_rows

register_cpu_ci(est_time=15, suite="base-a-test-cpu")


def _fp8_bytes(values: torch.Tensor) -> torch.Tensor:
    return values.to(torch.float8_e4m3fn).view(torch.uint8)


def _ref_decode(packed, scale):
    """Core reference: unpack_mxfp4_rows times the E8M0 power."""
    rows = unpack_mxfp4_rows(packed).float().unflatten(-1, (-1, 32))
    return (rows * cv.e8m0_power(scale).unsqueeze(-1)).flatten(-2)


def _random_fp8(rows, dim=256, seed=0):
    gen = torch.Generator().manual_seed(seed)
    w = torch.randint(0, 0x7F, (rows, dim), dtype=torch.uint8, generator=gen)
    w |= torch.randint(0, 2, (rows, dim), dtype=torch.uint8, generator=gen) << 7
    s = torch.randint(110, 135, (rows, dim // 32), dtype=torch.uint8, generator=gen)
    return w, s


def _reference_fp8_to_mxfp4(weight_u8, scale_u8, rule):
    """Direct fp32 version of the converter's lookup-table quantizer."""
    rows, dim = weight_u8.shape
    x = weight_u8.view(torch.float8_e4m3fn).float().view(rows, dim // 32, 32)
    s_old = scale_u8.to(torch.int32)
    amax = x.abs().amax(-1)
    _, exp = torch.frexp(torch.where(amax == 0, 1.0, amax))
    k = exp.to(torch.int32) - 3
    grid = torch.tensor(cv.E2M1_GRID, dtype=torch.float64)

    def quant(k):
        kc = torch.clamp(k, -s_old, 254 - s_old)
        y = x * torch.exp2(-kc.float()).unsqueeze(-1)
        code = cv._e2m1_codes(y.abs())
        neg = (y < 0) & (code > 0)
        v = grid[code.long()] * torch.exp2(kc.double()).unsqueeze(-1)
        return kc, code, neg, (v - x.abs().double()).square().sum(-1)

    kc, code, neg, err = quant(k)
    if rule == "mse":
        k1, code1, neg1, err1 = quant(k + 1)
        better = err1 < err
        kc = torch.where(better, k1, kc)
        code = torch.where(better.unsqueeze(-1), code1, code)
        neg = torch.where(better.unsqueeze(-1), neg1, neg)
    nib = (code | (neg.to(torch.uint8) << 3)).view(rows, dim)
    return nib[:, 0::2] | (nib[:, 1::2] << 4), (s_old + kc).to(torch.uint8)


@pytest.mark.parametrize("rule", ["ocp", "mse"])
def test_lookup_tables_match_direct_quantizer(rule):
    w, s = _random_fp8(2048, seed=7)
    w[0, :32] = 0  # a zero block
    w[1, :32] = _fp8_bytes(torch.full((32,), 448.0))  # amax 448
    w[2, :32] = 1  # smallest denormal 2**-9
    s[3, 0], s[4, 1] = 2, 252  # new exponents clamped into [0, 254]
    packed, s_new, stats = cv.fp8_to_mxfp4(w, s, rule)
    ref_p, ref_s = _reference_fp8_to_mxfp4(w, s, rule)
    assert torch.equal(packed, ref_p) and torch.equal(s_new, ref_s)
    assert stats.zero_blocks >= 1 and stats.clamped_blocks >= 1


def test_ocp_rule_values():
    # One row, 8 blocks of 32 (block value pattern, source scale byte 127).
    blocks = torch.zeros(8, 32)
    blocks[0, :4] = torch.tensor([6.0, -3.0, 0.25, 0.75])  # amax 6: k = 0
    blocks[1, :3] = torch.tensor([7.0, 5.0, -0.5])  # amax 7 -> k = 0, 7 saturates
    blocks[2, :2] = torch.tensor([1.0, 0.125])  # amax 1 -> k = -2: 4.0, 0.5
    blocks[3, :7] = torch.tensor([4.0, 2.5, 3.5, 1.25, 1.75, 5.0, 0.5])  # ties
    blocks[5, :2] = torch.tensor([-448.0, 1.0])  # amax 448 -> k = 6
    w = _fp8_bytes(blocks.view(1, 256))
    s = torch.full((1, 8), 127, dtype=torch.uint8)
    packed, s_new, stats = cv.fp8_to_mxfp4(w, s, "ocp")
    got = _ref_decode(packed, s_new).view(8, 32)
    assert s_new[0].tolist()[:6] == [127, 127, 125, 127, 125, 133]
    assert got[0, :4].tolist() == [6.0, -3.0, 0.0, 1.0]  # 0.25 -> 0, 0.75 -> 1
    assert got[1, :3].tolist() == [6.0, 4.0, -0.5]  # 5.0 ties to 4.0
    assert got[2, :2].tolist() == [1.0, 0.125]
    assert got[3, :7].tolist() == [4.0, 2.0, 4.0, 1.0, 2.0, 4.0, 0.5]
    assert torch.all(got[4] == 0) and stats.zero_blocks == 3
    assert got[5, :2].tolist() == [-384.0, 0.0]  # 448 saturates to 6 * 2**6


def test_grid_values_round_trip_exactly():
    gen = torch.Generator().manual_seed(1)
    grid = torch.tensor(cv.E2M1_GRID)
    codes = torch.randint(0, 8, (64, 256), generator=gen)
    sign = torch.where(torch.rand(64, 256, generator=gen) < 0.5, -1.0, 1.0)
    shift = torch.randint(-6, 3, (64, 8, 1), generator=gen).float()
    values = (grid[codes] * sign).view(64, 8, 32) * torch.exp2(shift)
    w = _fp8_bytes(values.view(64, 256))
    s = torch.randint(120, 130, (64, 8), dtype=torch.uint8, generator=gen)
    packed, s_new, _ = cv.fp8_to_mxfp4(w, s, "ocp")
    assert torch.equal(_ref_decode(packed, s_new), cv.decode_fp8(w, s))


def test_packing_matches_core_reference_and_mse_not_worse():
    w, s = _random_fp8(512, seed=2)
    ref = cv.decode_fp8(w, s)
    err = {}
    for rule in ("ocp", "mse"):
        packed, s_new, stats = cv.fp8_to_mxfp4(w, s, rule)
        assert packed.shape == (512, 128) and packed.dtype == torch.uint8
        assert s_new.shape == (512, 8) and int(s_new.max()) <= 254
        assert torch.equal(cv.decode_mxfp4(packed, s_new), _ref_decode(packed, s_new))
        err[rule] = (cv.decode_mxfp4(packed, s_new) - ref).view(512, 8, 32)
        err[rule] = err[rule].square().sum(-1)
    assert torch.all(err["mse"] <= err["ocp"])
    assert stats.plus_one_blocks > 0


def _write_shard(path, rows=3000, dim=256, layer=1, hc=4, d=64, n_cols=2):
    w, s = _random_fp8(rows, dim, seed=layer)
    gen = torch.Generator().manual_seed(9)
    out_dim, in_dim = (hc + 1) * d, n_cols * dim
    wkv = (torch.randn(out_dim, in_dim, generator=gen) * 0.5).to(torch.float8_e4m3fn)
    wkv_s = torch.randint(118, 124, (out_dim // 32, in_dim // 32), dtype=torch.uint8)
    p = f"layers.{layer}.engram."
    save_file(
        {
            p + "embed.weight": w.view(torch.float8_e4m3fn),
            p + "embed.scale": s.view(torch.float8_e8m0fnu),
            p + "q_weight": torch.randn(hc, d, generator=gen).to(torch.bfloat16),
            p + "k_weight": torch.randn(hc, d, generator=gen).to(torch.bfloat16),
            p + "wkv.weight": wkv,
            p + "wkv.scale": wkv_s.view(torch.float8_e8m0fnu),
        },
        str(path),
    )
    return w, s


@pytest.mark.parametrize("rule", ["ocp", "mse"])
def test_streamed_conversion_of_synthetic_shard(tmp_path, rule):
    src = tmp_path / "model-00047-of-00048.safetensors"
    w, s = _write_shard(src)
    expect_p, expect_s, _ = cv.fp8_to_mxfp4(w, s, rule)
    outs = {}
    for layout, workers, chunk in [("replace-shard", 3, 128), ("engram-only", 1, 4096)]:
        out = tmp_path / f"{layout}.safetensors"
        assert (
            cv.main(
                [
                    "--source",
                    str(src),
                    "--output",
                    str(out),
                    "--rule",
                    rule,
                    "--layout",
                    layout,
                    "--workers",
                    str(workers),
                    "--chunk-rows",
                    str(chunk),
                    "--task-rows",
                    "700",
                ]
            )
            == 0
        )
        outs[layout] = load_file(str(out))
        got = outs[layout]
        assert got["layers.1.engram.embed.weight"].dtype == torch.uint8
        assert torch.equal(got["layers.1.engram.embed.weight"], expect_p)
        assert torch.equal(
            got["layers.1.engram.embed.scale"].view(torch.uint8), expect_s
        )
        raw = out.read_bytes()
        header = json.loads(raw[8 : 8 + struct.unpack("<Q", raw[:8])[0]])
        assert header["layers.1.engram.embed.weight"]["dtype"] == "U8"
    original = load_file(str(src))
    rest = [k for k in original if ".embed." not in k]
    assert sorted(k for k in outs["replace-shard"] if ".embed." not in k) == sorted(
        rest
    )
    for k in rest:
        assert torch.equal(
            outs["replace-shard"][k].view(torch.uint8), original[k].view(torch.uint8)
        )
    assert set(outs["engram-only"]) == {
        "layers.1.engram.embed.weight",
        "layers.1.engram.embed.scale",
    }

    # The TPU host path serves the converted table as core's reference decodes it.
    table = outs["replace-shard"]["layers.1.engram.embed.weight"]
    scale = outs["replace-shard"]["layers.1.engram.embed.scale"]
    idx = torch.randint(0, 3000, (6, 4), generator=torch.Generator().manual_seed(4))
    packed = pack_rows(table, scale, idx, row_start=0, padded_tokens=8, mxfp4=True)
    staged = unpack_rows(packed, tokens=8, heads=4, dim=256, mxfp4=True)
    assert torch.equal(
        staged[:6],
        _ref_decode(table[idx], scale.view(torch.uint8)[idx]).to(torch.bfloat16),
    )


def test_verify_and_dry_run(tmp_path, capsys):
    src = tmp_path / "shard.safetensors"
    _write_shard(src, rows=4096)
    out = tmp_path / "out.safetensors"
    cv.main(["--source", str(src), "--output", str(out), "--layout", "engram-only"])
    report = tmp_path / "report.json"
    assert (
        cv.main(
            [
                "--source",
                str(src),
                "--output",
                str(out),
                "--verify",
                "--rows",
                "1024",
                "--run-rows",
                "64",
                "--wkv",
                "--report",
                str(report),
            ]
        )
        == 0
    )
    layer = json.loads(report.read_text())["layers"]["1"]
    assert layer["sampled_rows"] == 1024
    assert layer["ocp"]["output_bit_exact"] and not layer["mse"]["output_bit_exact"]
    assert layer["output"] == {
        k: v for k, v in layer["ocp"].items() if k not in ("stats", "output_bit_exact")
    }
    assert 0.05 < layer["ocp"]["global_rel_rms"] < 0.3
    assert layer["mse"]["global_rel_rms"] <= layer["ocp"]["global_rel_rms"]
    assert (
        layer["wkv"]["tokens"] == 512 and 0.9 < layer["wkv"]["ocp"]["value"]["cos_mean"]
    )
    (tmp_path / "config.json").write_text(
        json.dumps({"quantization_config": {"quant_method": "fp8"}, "hidden_size": 8})
    )
    assert (
        cv.main(
            [
                "--source",
                str(src),
                "--dry-run",
                "--config-out",
                str(tmp_path / "out_config.json"),
            ]
        )
        == 0
    )
    config = json.loads((tmp_path / "out_config.json").read_text())
    assert config["quantization_config"] == {
        "quant_method": "fp8",
        "engram_embed_quant": "mxfp4",
    }
    assert "write" in capsys.readouterr().out


def test_header_offsets_are_contiguous(tmp_path):
    src = tmp_path / "shard.safetensors"
    _write_shard(src, rows=100)
    _, header, tables = cv.find_tables(str(src))
    head, out = cv.output_header(header, tables, "replace-shard")
    spans = sorted(v["data_offsets"] for k, v in out.items() if k != "__metadata__")
    assert spans[0][0] == 0 and all(a[1] == b[0] for a, b in zip(spans, spans[1:]))
    assert len(head) % 8 == 0
    assert np.prod(out["layers.1.engram.embed.weight"]["shape"]) == 100 * 128


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v", "-p", "no:cacheprovider"]))
