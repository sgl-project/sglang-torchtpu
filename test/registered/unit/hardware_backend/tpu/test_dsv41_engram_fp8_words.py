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


class _Group:
    def __init__(self):
        self.barriers = 0

    def barrier(self):
        self.barriers += 1


@pytest.fixture(autouse=True)
def _clear_release_flag():
    """The release refusal is process-wide; tests must not leak it."""
    yield
    from sglang_tpu.models.deepseek_v41 import engram_hbm

    engram_hbm._RELEASED_REASON = None


def _host_table(nbytes):
    import mmap
    from types import SimpleNamespace

    fd = os.memfd_create("engram_release_test", 0)
    os.ftruncate(fd, nbytes)
    mm = mmap.mmap(fd, nbytes, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE)
    mm[:] = b"\x07" * nbytes
    return SimpleNamespace(
        fd=fd,
        mm=mm,
        nbytes=nbytes,
        group=_Group(),
        bytes=torch.frombuffer(mm, dtype=torch.uint8),
    )


def test_release_host_tables_frees_pages_and_guards():
    from types import SimpleNamespace

    from sglang_tpu.models.deepseek_v41 import engram_hbm, engram_host

    nbytes = 1 << 20
    embs = {i: SimpleNamespace(host_table=_host_table(nbytes)) for i in (0, 1)}
    assert os.fstat(embs[0].host_table.fd).st_blocks > 0
    # Env off: nothing happens.
    with tpu_envs.SGLANG_TPU_DSV41_ENGRAM_HBM_RELEASE_HOST_TABLES.override(False):
        assert engram_hbm.release_host_tables(embs, (0, 1)) == 0
    assert os.fstat(embs[0].host_table.fd).st_blocks > 0
    with tpu_envs.SGLANG_TPU_DSV41_ENGRAM_HBM_RELEASE_HOST_TABLES.override(True):
        # A host-resident layer, or a host-side history, refuses.
        with tpu_envs.SGLANG_TPU_DSV41_ENGRAM_HBM_DEVICE_HISTORY.override(True):
            with pytest.raises(ValueError, match="every Engram layer in HBM"):
                engram_hbm.release_host_tables(embs, (0,))
        with tpu_envs.SGLANG_TPU_DSV41_ENGRAM_HBM_DEVICE_HISTORY.override(False):
            with pytest.raises(ValueError, match="DEVICE_HISTORY"):
                engram_hbm.release_host_tables(embs, (0, 1))
        assert os.fstat(embs[0].host_table.fd).st_blocks > 0
        with tpu_envs.SGLANG_TPU_DSV41_ENGRAM_HBM_DEVICE_HISTORY.override(True):
            assert engram_hbm.release_host_tables(embs, (0, 1)) == 2 * nbytes
    for e in embs.values():
        assert e.tpu_host_released is True
        assert e.host_table.group.barriers == 1
        assert os.fstat(e.host_table.fd).st_blocks == 0  # pages freed
        assert e.host_table.bytes[123].item() == 0  # mapping still valid
    # A released layer never serves host rows; its HBM path is unaffected.
    emb = SimpleNamespace(
        dim=256, mxfp4=False, tpu_hash_index=0, tpu_hbm_op=None, tpu_host_released=True
    )
    ids = engram_host.local_row_ids(6, 1, 24, "cpu")[:, 0]
    with pytest.raises(RuntimeError, match="released"):
        engram_host.staged_lookup(emb, ids, (torch.zeros(6 * 1584, dtype=torch.int32),))
    calls = []
    emb.tpu_hbm_op = lambda h, t, s, op: (
        calls.append(1) or torch.zeros(h.shape[0] * 1584, dtype=torch.int32)
    )
    emb.tpu_hbm_table = emb.tpu_hbm_scales = None
    emb.tpu_hbm_rank = torch.zeros((1, 1), dtype=torch.int32)
    with tpu_envs.SGLANG_TPU_DSV41_ENGRAM_HBM_MAX_TOKENS.override(64):
        out = engram_host.staged_lookup(
            emb, ids, (torch.zeros(6 * 24, dtype=torch.int32),)
        )
    assert calls and out.shape[0] == 6


def test_released_tables_refuse_reload_and_export():
    """After the release the host rows are zeros: every weight write (online
    updates, direct loads, the weight checker's reset; target or draft) is
    refused before it writes, a later weight load must not re-prepare (its
    sentinel check would compare zeros with zeros), and a weight export must
    refuse instead of saving them."""
    from types import SimpleNamespace
    from unittest import mock

    from sglang.srt.model_executor.model_runner_components import weight_exporter
    from sglang_tpu.models.deepseek_v41 import engram_hbm, engram_host

    nbytes = 1 << 16
    embs = {
        i: torch.nn.Module() for i in (0, 1)
    }  # real modules: the exporter walks .modules()
    for e in embs.values():
        e.host_table = _host_table(nbytes)
    with tpu_envs.SGLANG_TPU_DSV41_ENGRAM_HBM_RELEASE_HOST_TABLES.override(True):
        with tpu_envs.SGLANG_TPU_DSV41_ENGRAM_HBM_DEVICE_HISTORY.override(True):
            engram_hbm.release_host_tables(embs, (0, 1))
    model = torch.nn.ModuleDict({str(i): e for i, e in embs.items()})
    exporter = SimpleNamespace(get_model=lambda: model)
    reason = weight_exporter.WeightExporter._weight_export_unsupported_reason(exporter)
    assert reason is not None and "RELEASE_HOST_TABLES" in reason
    # Online updates are refused by the updaters' preflight, before any write.
    from sglang.srt.model_executor.model_runner_components.weight_updater import (
        _unsupported_derived_weight_cache_error,
    )

    reason = _unsupported_derived_weight_cache_error(model)
    assert reason is not None and "RELEASE_HOST_TABLES" in reason
    # Every writer is refused process-wide, target or draft selector (the draft
    # holds no released marker but shares target weights), before any write.
    with tpu_envs.SGLANG_TPU_DSV41_ENGRAM_HBM_RELEASE_HOST_TABLES.override(False):
        assert engram_hbm.release_hook_specs() == []
    with tpu_envs.SGLANG_TPU_DSV41_ENGRAM_HBM_RELEASE_HOST_TABLES.override(True):
        specs = engram_hbm.release_hook_specs()
    from sglang.srt.model_executor.model_runner_components import weight_updater as wu
    from sglang.srt.model_executor.weight_checker import WeightChecker
    from sglang.srt.plugins.hook_registry import _wrap_fn

    draft = torch.nn.Module()
    draft.w = torch.nn.Parameter(torch.ones(3), requires_grad=False)
    targets = {}
    for target, hook, kind in specs:
        owner = WeightChecker if "WeightChecker" in target else wu
        name = target.rsplit(".", 1)[1]
        targets[name] = _wrap_fn(getattr(owner, name), hook, kind)
    assert set(targets) == {
        "_unsupported_derived_weight_cache_error",
        "_model_load_weights_direct",
        "_reset_tensors",
    }
    assert "RELEASE_HOST_TABLES" in targets["_unsupported_derived_weight_cache_error"](
        draft
    )
    with pytest.raises(RuntimeError, match="RELEASE_HOST_TABLES"):
        targets["_model_load_weights_direct"](draft, [("w", torch.zeros(3))])
    checker = SimpleNamespace(
        _get_model=lambda: draft,
        _model_state=lambda: list(draft.named_parameters()),
    )
    with pytest.raises(RuntimeError, match="RELEASE_HOST_TABLES"):
        targets["_reset_tensors"](checker)
    assert torch.equal(draft.w, torch.ones(3))  # nothing was written
    with (
        mock.patch.object(engram_hbm, "check_mode_from_env", return_value="all"),
        mock.patch.object(engram_hbm, "_parallel_ranks", return_value=(1, 0)),
        mock.patch.object(
            engram_host, "shared_host_embeddings", return_value=list(embs.items())
        ),
    ):
        with pytest.raises(RuntimeError, match="released"):
            engram_hbm.prepare_engram_hbm(SimpleNamespace())


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
