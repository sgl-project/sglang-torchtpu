# SPDX-License-Identifier: Apache-2.0
"""CPU tests: the DSV4.1 TPU host Engram path stages and dequantizes MXFP4 tables
(E2M1 pairs + E8M0) exactly as core's torch reference (unpack_mxfp4_rows times the
E8M0 power), sizes slots from the logical dim, and leaves the FP8 path unchanged."""

from types import SimpleNamespace

import pytest
import torch

from sglang.kernels.ops.embeddings.engram_gather import unpack_mxfp4_rows
from sglang.test.ci.ci_register import register_cpu_ci
from sglang_tpu.models.deepseek_v41.engram_host import (
    _INVALID_SCALE,
    _e2m1_pairs_to_f32,
    local_row_ids,
    pack_rows,
    packed_row_words,
    staged_lookup,
    unpack_rows,
)

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _mxfp4_table(rows, dim, seed):
    gen = torch.Generator().manual_seed(seed)
    weight = torch.randint(0, 256, (rows, dim // 2), dtype=torch.uint8, generator=gen)
    scale = torch.randint(100, 150, (rows, dim // 32), dtype=torch.uint8, generator=gen)
    return weight, scale.view(torch.float8_e8m0fnu)


def _reference_mxfp4_dequant(weight, scale, indices):
    """EngramEmbedding._owned_rows (torch path) for owned rows."""
    rows = unpack_mxfp4_rows(weight[indices]).float()
    rows = rows.unflatten(-1, (-1, 32))
    return (rows * scale[indices].float().unsqueeze(-1)).flatten(-2).to(torch.bfloat16)


def test_e2m1_decode_matches_reference_for_every_byte():
    pairs = torch.arange(256, dtype=torch.int32).to(torch.uint8)
    got = _e2m1_pairs_to_f32(pairs)
    ref = unpack_mxfp4_rows(pairs).float()
    # Bitwise, so -0.0 keeps its sign.
    assert torch.equal(got.view(torch.int32), ref.view(torch.int32))


def test_packed_row_words_uses_logical_dim():
    # DSV4.1: 24 hash columns of 256: fp8 6144 + 192 B, mxfp4 3072 + 192 B per token.
    assert packed_row_words(24, 256, 1) == (6144 + 192) // 4
    assert packed_row_words(24, 256, 1, mxfp4=True) == (3072 + 192) // 4
    assert packed_row_words(3, 64, 5, mxfp4=True) == 5 * (96 + 8) // 4


@pytest.mark.parametrize("heads,dim", [(4, 256), (3, 64), (24, 256)])
@pytest.mark.parametrize("tokens,padded", [(0, 2), (1, 1), (5, 8)])
def test_mxfp4_pack_unpack_matches_reference(heads, dim, tokens, padded):
    weight, scale = _mxfp4_table(rows=60, dim=dim, seed=heads * 7 + tokens)
    gen = torch.Generator().manual_seed(tokens)
    indices = torch.randint(0, 60, (tokens, heads), dtype=torch.int64, generator=gen)
    out = torch.full(
        (packed_row_words(heads, dim, padded, mxfp4=True),), -1, dtype=torch.int32
    )
    packed = pack_rows(
        weight, scale, indices, row_start=0, padded_tokens=padded, out=out, mxfp4=True
    )
    assert packed.numel() == packed_row_words(heads, dim, padded, mxfp4=True)
    got = unpack_rows(packed, tokens=padded, heads=heads, dim=dim, mxfp4=True)
    assert got.shape == (padded, heads, dim) and got.dtype == torch.bfloat16
    assert torch.equal(got[:tokens], _reference_mxfp4_dequant(weight, scale, indices))
    assert torch.all(got[tokens:] == 0)


def test_mxfp4_scale_byte_zero_is_two_to_minus_127():
    weight, scale = _mxfp4_table(rows=8, dim=64, seed=3)
    scale = scale.view(torch.uint8).clone()
    scale[:, 0] = 0  # E8M0 byte 0 = 2**-127 (a bf16 normal once scaled by E2M1 >= 0.5)
    scale = scale.view(torch.float8_e8m0fnu)
    indices = torch.arange(8, dtype=torch.int64).view(4, 2)
    packed = pack_rows(weight, scale, indices, row_start=0, padded_tokens=4, mxfp4=True)
    got = unpack_rows(packed, tokens=4, heads=2, dim=64, mxfp4=True)
    assert torch.equal(got, _reference_mxfp4_dequant(weight, scale, indices))


def test_mxfp4_unowned_rows_are_zero():
    weight, scale = _mxfp4_table(rows=20, dim=64, seed=3)
    indices = torch.tensor([[0, 25, 7], [10, 11, 99]], dtype=torch.int64)
    packed = pack_rows(weight, scale, indices, row_start=5, padded_tokens=2, mxfp4=True)
    got = unpack_rows(packed, tokens=2, heads=3, dim=64, mxfp4=True)
    owned = torch.tensor([[False, False, True], [True, True, False]])
    ref = _reference_mxfp4_dequant(weight, scale, (indices - 5).clamp(0, 19))
    assert torch.equal(got[owned], ref[owned])
    assert torch.all(got[~owned] == 0)


def test_mxfp4_rejects_mismatched_scale():
    weight, _ = _mxfp4_table(rows=8, dim=64, seed=1)
    bad = torch.zeros(8, 4, dtype=torch.uint8)  # fp8 block count for dim 128
    with pytest.raises(ValueError, match="scale shape"):
        pack_rows(
            weight,
            bad,
            torch.zeros(1, 2, dtype=torch.int64),
            row_start=0,
            padded_tokens=1,
            mxfp4=True,
        )


def test_staged_lookup_mxfp4_full_and_tail():
    weight, scale = _mxfp4_table(rows=40, dim=256, seed=13)
    indices = torch.arange(1, 17, dtype=torch.int64).view(4, 4)
    packed = pack_rows(weight, scale, indices, row_start=0, padded_tokens=6, mxfp4=True)
    embedding = SimpleNamespace(dim=256, mxfp4=True, tpu_hash_index=0, tpu_hbm_op=None)
    full_ids = local_row_ids(6, 1, 4, "cpu")
    full = staged_lookup(embedding, full_ids[:, 0], (packed,))
    assert torch.equal(full[:4], _reference_mxfp4_dequant(weight, scale, indices))
    tail = torch.tensor([3, 1, 5])
    assert torch.equal(
        staged_lookup(embedding, full_ids[tail][:, 0], (packed,)), full[tail]
    )


def test_fp8_path_unchanged():
    """The FP8 default (no mxfp4 argument) is byte-identical to mxfp4=False and to
    the original layout: payload then scales padded to 4 bytes, 255 for padding."""
    gen = torch.Generator().manual_seed(5)
    weight = torch.randint(0, 127, (30, 64), dtype=torch.uint8, generator=gen)
    scale = torch.randint(100, 140, (30, 2), dtype=torch.uint8, generator=gen)
    weight, scale = weight.view(torch.float8_e4m3fn), scale.view(torch.float8_e8m0fnu)
    indices = torch.randint(0, 30, (3, 3), dtype=torch.int64, generator=gen)
    default = pack_rows(weight, scale, indices, row_start=0, padded_tokens=4)
    explicit = pack_rows(
        weight, scale, indices, row_start=0, padded_tokens=4, mxfp4=False
    )
    assert torch.equal(default, explicit)
    assert default.numel() == packed_row_words(3, 64, 4) == 4 * (192 + 8) // 4
    raw = default.view(torch.uint8).view(4, 200)
    assert torch.equal(
        raw[:3, :192].reshape(3, 3, 64), weight.view(torch.uint8)[indices]
    )
    assert torch.equal(
        raw[:3, 192:198].reshape(3, 3, 2), scale.view(torch.uint8)[indices]
    )
    assert torch.all(raw[:, 198:] == _INVALID_SCALE) and torch.all(raw[3, :192] == 0)
    got = unpack_rows(default, tokens=4, heads=3, dim=64)
    values = weight[indices].float().unflatten(-1, (2, 32))
    ref = (values * scale[indices].float().unsqueeze(-1)).flatten(-2)
    assert torch.equal(got[:3], ref.to(torch.bfloat16))
    embedding = SimpleNamespace(
        dim=64, tpu_hash_index=0, tpu_hbm_op=None
    )  # no mxfp4 attribute
    ids = local_row_ids(4, 1, 3, "cpu")
    assert torch.equal(staged_lookup(embedding, ids[:, 0], (default,)), got)


def test_row_reader_rejects_a_table_of_the_other_format():
    from sglang_tpu.models.deepseek_v41.engram_row_reader import (
        ROW_START_ATTR,
        load_local_rows,
    )

    embedding = SimpleNamespace(row_start=0, rows=4, _shared=True, host_table=None)
    fp8_param = torch.zeros(4, 256, dtype=torch.float8_e4m3fn)
    mxfp4_rows = torch.full((4, 128), 0x21, dtype=torch.uint8)
    setattr(mxfp4_rows, ROW_START_ATTR, 0)
    with pytest.raises(ValueError, match="engram_embed_quant"):
        load_local_rows(None, embedding, fp8_param, mxfp4_rows)
    mxfp4_param = torch.zeros(4, 128, dtype=torch.uint8)
    load_local_rows(None, embedding, mxfp4_param, mxfp4_rows)
    assert torch.equal(mxfp4_param, mxfp4_rows)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v", "-p", "no:cacheprovider"]))
