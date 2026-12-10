"""SGLANG_TPU_DSV41_ENGRAM_HBM_FP8_WORDS: an FP8 Engram HBM shard as int32
words on the word lookup path.

- make_lookup with fp8_words returns, on every rank of 8 CPU devices, exactly
  the words of the FP8 byte lookup (and so of pack_rows): even and uneven
  column splits, padded and idle ranks, ids past the table and -1 ids, 6 to
  2048 tokens (both sides of the byte path's 64-token merged exchange), with
  the packed layout, the SparseCore plumbing, spread pad and the glue fuse's
  row-range operand.
- upload_shard with fp8_words holds the byte shard's bytes as int32 words.
- An FP8 dim whose scales are not whole words (dim 96: 3 scale bytes per
  column) is refused on the word path.
- attach_shard: the env off keeps the FP8 byte op and its cache key; on, the
  shard is int32 words, the op key gains a trailing True, SC_GATHER and spread
  pad are accepted for FP8, and the boot self-test passes.
"""

import os
import subprocess
import sys
import textwrap

import pytest
import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang_tpu.envs import envs as tpu_envs
from sglang_tpu.models.deepseek_v41.engram_host import pack_rows

register_cpu_ci(est_time=120, suite="base-a-test-cpu")

_CHECK = textwrap.dedent(
    """
    import os
    os.environ["XLA_FLAGS"] = "--xla_force_host_platform_device_count=8"
    import jax, numpy as np, torch
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    from sglang_tpu.models.deepseek_v41 import engram_hbm

    W, BLOCK, DIM = 8, 32, 256
    mesh = Mesh(np.array(jax.devices()[:W]), ("model",))
    rng = np.random.default_rng(1)
    put = lambda a: jax.device_put(a, NamedSharding(mesh, P("model", None)))

    def table(bounds):
        n = bounds[-1]
        weight = torch.from_numpy(rng.integers(0, 256, (n, DIM), dtype=np.uint8))
        scale = torch.from_numpy(rng.integers(0, 255, (n, DIM // BLOCK), dtype=np.uint8))
        return weight.view(torch.float8_e4m3fn), scale

    def hashes(plan, tokens):
        bounds = plan.column_bounds
        lo, hi = np.array(bounds[:-1]), np.array(bounds[1:])
        ids = rng.integers(lo, hi, size=(W, tokens, plan.num_cols))
        cells = rng.integers(0, tokens * plan.num_cols, size=(W, max(1, tokens // 8)))
        for r in range(W):
            flat = ids[r].reshape(-1)
            flat[cells[r][::2]] = bounds[-1] + 5
            flat[cells[r][1::2]] = -1
        return ids

    def run(plan, weight, scale, sent, padded, **kw):
        words = kw.get("fp8_words", False)
        packed = kw.get("packed", False)
        shards = [engram_hbm.upload_shard(weight, scale, plan=plan, rank=r, device="cpu",
                                          chunk_bytes=1000, packed=packed, fp8_words=words)
                  for r in range(W)]
        assert shards[0][0].dtype == (torch.int32 if words else torch.uint8)
        if kw.get("glue_fuse"):
            op4 = np.array([plan.row_range(r) for r in range(W)], np.int32)
        else:
            op4 = np.arange(W, dtype=np.int32)[:, None]
        fn = jax.jit(engram_hbm.make_lookup(mesh, plan, dim=DIM, padded_tokens=padded, **kw))
        out = fn(put(sent.reshape(-1, plan.num_cols).astype(np.int32)),
                 put(np.concatenate([s[0].numpy() for s in shards])),
                 put(np.concatenate([s[1].numpy() for s in shards])),
                 put(op4))
        return np.asarray(out)

    def bounds_of(sizes):
        return tuple(int(x) for x in np.concatenate([[0], np.cumsum(sizes)]))

    uneven = bounds_of([211, 199, 223, 197, 227, 193])
    even = bounds_of(rng.integers(150, 300, 24))
    variants = (
        dict(),
        dict(packed=True),
        dict(packed=True, sparse_core=True),
        dict(spread_pad=True),
        dict(packed=True, sparse_core=True, spread_pad=True),
        dict(glue_fuse=True),
        dict(packed=True, spread_pad=True, glue_fuse=True),
    )
    n = 0
    for bounds in (uneven, even):
        plan = engram_hbm.plan_shards(bounds, W)
        weight, scale = table(bounds)
        for tokens, padded, counts in (
            (6, 6, [6] * W),
            (12, 16, [12, 0, 5, 12, 1, 12, 7, 3]),
            (64, 64, [60, 0, 5, 64, 1, 64, 7, 3]),
            (65, 72, [65, 65, 0, 65, 9, 65, 65, 65]),
            (512, 512, [512, 300, 512, 9, 512, 512, 0, 512]),
            (2048, 2048, [2048] * W),
        ):
            sent = hashes(plan, tokens)
            for r, c in enumerate(counts):
                sent[r, c:] = -1
            want = run(plan, weight, scale, sent, padded)  # the FP8 byte path
            for kw in variants:
                if kw.get("glue_fuse") and bounds == uneven:
                    continue  # the glue fuse's identity tables need even columns
                got = run(plan, weight, scale, sent, padded, fp8_words=True, **kw)
                assert got.dtype == want.dtype and got.shape == want.shape, kw
                assert np.array_equal(got, want), (bounds == even, tokens, kw)
                n += 1
        # Upload: the word shard holds the byte shard's bytes.
        for r in (0, 3, 7):
            bt, bs = engram_hbm.upload_shard(weight, scale, plan=plan, rank=r, device="cpu")
            wt, ws = engram_hbm.upload_shard(weight, scale, plan=plan, rank=r,
                                             device="cpu", fp8_words=True)
            assert torch.equal(wt.view(torch.uint8), bt) and torch.equal(ws.view(torch.uint8), bs)
    try:
        engram_hbm.make_lookup(mesh, engram_hbm.plan_shards(uneven, W), dim=96, fp8_words=True)
        raise AssertionError("FP8 words with 3 scale bytes per column was accepted")
    except ValueError as e:
        assert "whole words" in str(e)
    print("FP8_WORDS_OK", n)
    """
)


def test_fp8_word_lookup_equals_byte_lookup():
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), *[".."] * 5))
    env = dict(os.environ, JAX_PLATFORMS="cpu")
    env["PYTHONPATH"] = os.pathsep.join(
        [os.path.join(root, "python"), root, env.get("PYTHONPATH", "")]
    )
    proc = subprocess.run(
        [sys.executable, "-c", _CHECK],
        capture_output=True,
        text=True,
        timeout=900,
        env=env,
        stdin=subprocess.DEVNULL,
    )
    assert "FP8_WORDS_OK" in proc.stdout, proc.stderr[-3000:]


def _fp8_embed(rows=60, dim=256, seed=3):
    gen = torch.Generator().manual_seed(seed)
    embed = torch.nn.Module()
    embed.weight = torch.randint(
        0, 120, (rows, dim), dtype=torch.uint8, generator=gen
    ).view(torch.float8_e4m3fn)
    embed.scale = torch.randint(
        0, 255, (rows, dim // 32), dtype=torch.uint8, generator=gen
    )
    embed.dim, embed.mxfp4, embed.tpu_hash_index = dim, False, 0
    return embed


@pytest.mark.parametrize(
    "words,sc,spread",
    [
        (False, False, False),
        (True, False, False),
        (True, True, False),
        (True, False, True),
    ],
)
def test_attach_shard_fp8_words(words, sc, spread):
    from sglang_tpu.models.deepseek_v41 import engram_hbm

    bounds = (0, 20, 40, 60)
    plan = engram_hbm.plan_shards(bounds, 2)
    built = []
    embed = _fp8_embed()

    def build_op(*key):
        built.append(key)

        def op(hash_ids, table, scales, operand):
            # One rank holding every row (the self-test's contract).
            return pack_rows(
                embed.weight,
                embed.scale,
                hash_ids.long(),
                row_start=0,
                padded_tokens=hash_ids.shape[0],
                mxfp4=False,
            )

        return op

    with (
        tpu_envs.SGLANG_TPU_DSV41_ENGRAM_HBM_FP8_WORDS.override(words),
        tpu_envs.SGLANG_TPU_DSV41_ENGRAM_HBM_SC_GATHER.override(sc),
        tpu_envs.SGLANG_TPU_DSV41_ENGRAM_HBM_SPREAD_PAD.override(spread),
        tpu_envs.SGLANG_TPU_DSV41_ENGRAM_HBM_SC_MIN_TOKENS.override(4),
        tpu_envs.SGLANG_TPU_DSV41_ENGRAM_HBM_MAX_TOKENS.override(8),
    ):
        engram_hbm.attach_shard(
            embed,
            hash_index=0,
            column_bounds=bounds,
            world=2,
            rank=1,
            device="cpu",
            build_op=build_op,
        )
        engram_hbm._self_test_lookup(embed, layer=0, plan=plan)
    if not words:
        assert built == [(0, plan, 256, False)]
        assert embed.tpu_hbm_table.dtype == torch.uint8
        assert embed.tpu_hbm_words is False
        return
    assert embed.tpu_hbm_table.dtype == torch.int32 and embed.tpu_hbm_words is True
    if sc:
        assert built == [(0, plan, 256, False, True, True, 4, False, False, True)]
        assert embed.tpu_hbm_table.shape == engram_hbm.packed_shape(plan.rows, 64)
    elif spread:
        assert built == [(0, plan, 256, False, False, False, 0, True, False, True)]
    else:
        assert built == [(0, plan, 256, False, False, False, 0, False, False, True)]


def test_attach_shard_fp8_bytes_refuse_sc_gather():
    from sglang_tpu.models.deepseek_v41 import engram_hbm

    with (
        tpu_envs.SGLANG_TPU_DSV41_ENGRAM_HBM_FP8_WORDS.override(False),
        tpu_envs.SGLANG_TPU_DSV41_ENGRAM_HBM_SC_GATHER.override(True),
        pytest.raises(ValueError, match="FP8_WORDS"),
    ):
        engram_hbm.attach_shard(
            _fp8_embed(),
            hash_index=0,
            column_bounds=(0, 20, 40, 60),
            world=2,
            rank=0,
            device="cpu",
            build_op=lambda *key: "op",
        )


@pytest.mark.parametrize("words,packed", [(False, False), (True, False), (True, True)])
def test_host_assembled_upload_equals_chunked_upload(words, packed, monkeypatch):
    """SGLANG_TPU_DSV41_ENGRAM_HBM_HOST_ASSEMBLE: the shard is built on the host and
    each array crosses to the device once (one .to per array), with the chunked
    upload's exact contents."""
    from sglang_tpu.models.deepseek_v41 import engram_hbm

    embed = _fp8_embed(rows=200)
    plan = engram_hbm.plan_shards((0, 50, 120, 200), 2)
    for rank in range(2):
        want = engram_hbm.upload_shard(
            embed.weight,
            embed.scale,
            plan=plan,
            rank=rank,
            device="cpu",
            chunk_bytes=1000,
            packed=packed,
            fp8_words=words,
        )
        moves = []
        real_to = torch.Tensor.to

        def counting_to(self, *args, **kwargs):
            moves.append(args[0] if args else kwargs.get("device"))
            return real_to(self, *args, **kwargs)

        monkeypatch.setattr(torch.Tensor, "to", counting_to)
        got = engram_hbm.upload_shard(
            embed.weight,
            embed.scale,
            plan=plan,
            rank=rank,
            device="cpu",
            chunk_bytes=1000,
            packed=packed,
            fp8_words=words,
            host_assemble=True,
        )
        monkeypatch.setattr(torch.Tensor, "to", real_to)
        assert moves == ["cpu", "cpu"], moves
        for a, b in zip(got, want):
            assert a.dtype == b.dtype and a.shape == b.shape and torch.equal(a, b)


def test_attach_shard_reads_host_assemble_env(monkeypatch):
    from sglang_tpu.models.deepseek_v41 import engram_hbm

    seen = []
    real = engram_hbm.upload_shard

    def spy(*args, **kwargs):
        seen.append(kwargs.get("host_assemble"))
        return real(*args, **kwargs)

    monkeypatch.setattr(engram_hbm, "upload_shard", spy)
    for flag in (False, True):
        with tpu_envs.SGLANG_TPU_DSV41_ENGRAM_HBM_HOST_ASSEMBLE.override(flag):
            engram_hbm.attach_shard(
                _fp8_embed(),
                hash_index=0,
                column_bounds=(0, 20, 40, 60),
                world=2,
                rank=0,
                device="cpu",
                build_op=lambda *key: "op",
            )
    # The assembled upload builds its host shard through upload_shard itself (None).
    assert seen == [False, True, None]
