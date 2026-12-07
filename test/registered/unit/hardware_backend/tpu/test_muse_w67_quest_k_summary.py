"""Unit tests for dec-edge-w19 decode-side Quest k_summary updater (Step (c) Full layers)."""

import numpy as np
import pytest


def _fp8_np():
    import ml_dtypes

    return ml_dtypes.float8_e4m3fn


def _reference_update(kv_list, sums, kvl, pg, ckv, n_seqs, page_size, bd4):
    """Numpy model: reset sub-page to [k, k] on first token of sub-page, else [max, min] merge."""
    f8 = _fp8_np()
    out = [s.copy() for s in sums]
    n_pages, n_sub, _ = sums[0].shape
    sub_toks = page_size // n_sub
    t_tokens = kv_list[0].shape[0]
    for s in range(min(n_seqs, t_tokens, kvl.shape[0])):
        kv_len = int(kvl[s])
        if kv_len <= 0:
            continue
        pos = kv_len - 1
        base = -(-int(ckv[s]) // page_size)
        page = int(pg[min(max(base + pos // page_size, 0), pg.shape[0] - 1)])
        page = min(max(page, 0), n_pages - 1)
        si = (pos % page_size) // sub_toks
        for li, kv in enumerate(kv_list):
            k = kv[s, 0, 0, :].astype(np.float32)
            if bd4:
                k[64:] = k[:64]
            if pos % sub_toks == 0:
                row = np.concatenate([k, k])
            else:
                old = out[li][page, si, :].astype(np.float32)
                row = np.concatenate([np.maximum(old[:128], k), np.minimum(old[128:], k)])
            out[li][page, si, :] = row.astype(f8)
    return out


@pytest.mark.parametrize("fmt", ["d2", "bd4", "512b"])
def test_w67_quest_k_summary_interpret_parity(fmt):
    """Race-detected interpret parity vs numpy across reset/merge/idle rows and all layers."""
    import jax
    import jax.numpy as jnp
    from jax.experimental.pallas import tpu as pltpu

    from sglang_tpu.muse_megakernel.decode.quest_k_summary_kernel import (
        update_quest_k_summary_multi_layer_jax,
    )

    f8 = _fp8_np()
    bd4 = fmt == "bd4"
    page_size = 512
    rng = np.random.default_rng({"d2": 1, "bd4": 2, "512b": 3}[fmt])
    for t_tokens, n_layers in ((16, 3), (64, 2)):
        max_seqs = t_tokens
        pps = 4
        n_pages = max_seqs * pps + 8
        n_seqs = t_tokens - 3  # trailing rows idle
        ctx = rng.integers(1, pps * page_size, size=(max_seqs,))
        ctx[0] = 1  # first token of page 0 -> reset
        ctx[1] = page_size + 1  # first token of page 1 -> reset
        ctx[2] = page_size  # last token of page 0 -> merge
        ctx[3] = 0  # inactive
        kvl = ctx.astype(np.int32)
        pg = rng.permutation(n_pages)[: max_seqs * pps].astype(np.int32)
        ckv = (np.arange(max_seqs + 1) * pps * page_size).astype(np.int32)
        cq = np.arange(max_seqs + 1, dtype=np.int32)
        dist = np.asarray([n_seqs, n_seqs, n_seqs], dtype=np.int32)

        kv_list = [
            (rng.standard_normal((t_tokens, 1, 4, 128)) * 2.0).astype(f8) for _ in range(n_layers)
        ]
        sums = [
            (rng.standard_normal((n_pages, 1, 256)) * 2.0).astype(f8) for _ in range(n_layers)
        ]
        # Reset rows must ignore stale contents, including NaN garbage on recycled pages.
        for s in (0, 1):
            page = pg[(ckv[s] // page_size) + (kvl[s] - 1) // page_size]
            for sm in sums:
                sm[page] = np.asarray(np.nan, dtype=np.float32).astype(f8)

        want = _reference_update(kv_list, sums, kvl, pg, ckv, n_seqs, page_size, bd4)
        ip = pltpu.InterpretParams(
            dma_execution_mode="on_wait", detect_races=True, uninitialized_memory="nan"
        )
        got = update_quest_k_summary_multi_layer_jax(
            tuple(jnp.asarray(k) for k in kv_list),
            tuple(jnp.asarray(s) for s in sums),
            jnp.asarray(kvl), jnp.asarray(pg), jnp.asarray(cq), jnp.asarray(ckv),
            jnp.asarray(dist),
            page_size=page_size, kv_pack_bd4=bd4, interpret=ip,
        )
        jax.block_until_ready(got)
        assert len(got) == n_layers
        for li in range(n_layers):
            assert np.array_equal(
                np.asarray(got[li]).view(np.uint8), want[li].view(np.uint8)
            ), f"{fmt} T={t_tokens} layer {li} mismatch"


def test_w67_quest_k_summary_flush_routing_and_op_schema():
    """Flush issues one summary op per group with e[12]; absent e[12] is byte-identical."""
    from unittest import mock

    import torch
    from torch._subclasses.fake_tensor import FakeTensorMode

    from sglang_tpu.muse_megakernel.decode import b1_moe_ops

    kvl = torch.zeros((32,), dtype=torch.int32)
    pg = torch.zeros((64,), dtype=torch.int32)
    cq = torch.arange(33, dtype=torch.int32)
    ckv = torch.arange(33, dtype=torch.int32) * 1024
    dist = torch.tensor([32, 32, 32], dtype=torch.int32)

    def _entries(n_layers, with_sum, dense2, bd4, phys_rows):
        return [
            (
                torch.zeros((8, phys_rows, 1, 4, 128), dtype=torch.float8_e4m3fn),
                kvl, pg, cq, ckv, dist, None,
                torch.zeros((32, 1, 4, 128), dtype=torch.float8_e4m3fn),
                dense2, bd4, ("full", dense2, bd4), 200 + i,
            )
            + ((torch.zeros((40, 1, 256), dtype=torch.float8_e4m3fn),) if with_sum else ())
            for i in range(n_layers)
        ]

    def _flush(pending):
        seen: list = []
        with (
            mock.patch.object(
                b1_moe_ops,
                "get_step_c_quest_k_summary_op",
                side_effect=lambda n, ps, **kw: (
                    lambda kv_list, *a: seen.append((n, ps, kw, kv_list, a))
                ),
            ),
            mock.patch.object(
                b1_moe_ops,
                "get_step_c_kv_write_multi_5d_op",
                side_effect=lambda k, **_kw: lambda *_a: None,
            ),
        ):
            b1_moe_ops.flush_pending_step_c_kv_writes(pending)
        return seen

    assert _flush(_entries(16, False, True, False, 256)) == []
    for dense2, bd4, phys_rows, page_size in (
        (True, False, 256, 512),
        (False, True, 128, 512),
        (False, False, 512, 512),
    ):
        pending = _entries(16, True, dense2, bd4, phys_rows)
        seen = _flush(pending)
        assert len(seen) == 1
        n, ps, kw, kv_list, rest = seen[0]
        assert (n, ps, kw) == (16, page_size, {"kv_pack_bd4": bd4})
        assert all(x is p[7] for x, p in zip(kv_list, pending))
        assert all(x is p[12] for x, p in zip(rest[:16], pending))
        assert rest[16:] == (kvl, pg, cq, ckv, dist)

    with pytest.raises(ValueError, match="1 <= num_layers <= 48"):
        b1_moe_ops.get_step_c_quest_k_summary_op(0, 512)

    fake_calls: list[tuple] = []
    with (
        mock.patch.dict(b1_moe_ops._STEP_C_QUEST_K_SUMMARY_OPS, {}, clear=True),
        mock.patch(
            "torch_tpu._internal.pallas.custom_jax_kernel",
            side_effect=lambda fn, **kw: (
                fake_calls.append((kw["donate_argnums"], kw["input_output_aliases"])) or fn
            ),
        ),
    ):
        op16 = b1_moe_ops.get_step_c_quest_k_summary_op(16, 512, kv_pack_bd4=True)
        assert b1_moe_ops.get_step_c_quest_k_summary_op(16, 512, kv_pack_bd4=True) is op16
        assert fake_calls == [(tuple(range(1, 17)), {1 + i: i for i in range(16)})]
        schema = op16._opoverload._schema
        assert "quest_k_summary_l16_p512_bd4" in str(schema.name)
        assert len(schema.arguments) == 22  # Tensor[] + 16 summaries + 5 meta
        assert str(schema.arguments[0].type) == "List[Tensor]"
        assert [a.alias_info.is_write if a.alias_info else False for a in schema.arguments] == (
            [False] + [True] * 16 + [False] * 5
        )
        with FakeTensorMode():
            kvs = [torch.empty((16, 1, 4, 128), dtype=torch.float8_e4m3fn) for _ in range(16)]
            ss = [torch.empty((40, 1, 256), dtype=torch.float8_e4m3fn) for _ in range(16)]
            meta = (
                torch.empty((16,), dtype=torch.int32),
                torch.empty((32,), dtype=torch.int32),
                torch.empty((17,), dtype=torch.int32),
                torch.empty((17,), dtype=torch.int32),
                torch.empty((3,), dtype=torch.int32),
            )
            assert op16(kvs, *ss, *meta) is None


def test_w67_quest_k_summary_tpu7x_aot_single_aliased_call():
    """TPU7x AOT: 16 Full layers lower to one aliased kernel with no k_summary copies."""
    from unittest import mock

    import jax
    import jax.numpy as jnp
    from jax.experimental import topologies
    from jax.sharding import Mesh
    from jax.sharding import PartitionSpec as P

    from sglang_tpu.muse_megakernel.decode.quest_k_summary_kernel import (
        update_quest_k_summary_multi_layer_jax,
    )

    n_layers = 16
    n_pages = 65536
    for bd4 in (False, True):
        topo = "tpu7x:2x2x2" if bd4 else "tpu7x:2x2x1"
        tpu_devs = topologies.get_topology_desc(topo, platform="tpu").devices
        mesh = Mesh(np.array(tpu_devs[:1]), ("x",))
        s = lambda sh, dt: jax.ShapeDtypeStruct(sh, dt)
        for t_tokens in (16, 64, 256):
            pps = 512
            abs_args = (
                tuple(s((t_tokens, 1, 4, 128), jnp.float8_e4m3fn) for _ in range(n_layers)),
                tuple(s((n_pages, 1, 256), jnp.float8_e4m3fn) for _ in range(n_layers)),
                s((t_tokens,), jnp.int32),
                s((t_tokens * pps,), jnp.int32),
                s((t_tokens + 1,), jnp.int32),
                s((t_tokens + 1,), jnp.int32),
                s((3,), jnp.int32),
            )
            with mock.patch("sglang_tpu.attention.pallas.util.get_tpu_version", return_value=7):
                compiled = jax.jit(
                    jax.shard_map(
                        lambda kvs, ss, kl, p, q, ck, d: update_quest_k_summary_multi_layer_jax(
                            kvs, ss, kl, p, q, ck, d, page_size=512, kv_pack_bd4=bd4
                        ),
                        mesh=mesh,
                        in_specs=(
                            tuple(P() for _ in range(n_layers)),
                            tuple(P() for _ in range(n_layers)),
                            P(), P(), P(), P(), P(),
                        ),
                        out_specs=tuple(P() for _ in range(n_layers)),
                        check_vma=False,
                    ),
                    donate_argnums=(1,),
                ).lower(*abs_args).compile()
            hlo = compiled.as_text()
            for out_i in range(n_layers):
                assert f"{{{out_i}}}: ({n_layers + out_i}, {{}}, may-alias)" in hlo
            calls = [
                ln for ln in hlo.splitlines()
                if "custom-call(" in ln and "StepC_quest_k_summary" in ln
            ]
            assert len(calls) == 1, f"T={t_tokens} bd4={bd4}: {len(calls)} kernels"
            bad = [
                ln for ln in hlo.splitlines()
                if f"f8e4m3fn[{n_pages},1,256]" in ln
                and any(
                    op in ln.split("backend_config=")[0]
                    for op in ("= copy(", "= dynamic-update-slice(", "= concatenate(")
                )
            ]
            assert not bad, f"Unexpected k_summary copies: {bad}"


def test_w69_quest_k_summary_prewarm_and_dynamo_fullgraph():
    """Prewarm registers Quest summary ops outside Dynamo so fullgraph compile never builds lazily."""
    from unittest import mock

    import torch

    from sglang_tpu.muse_megakernel.decode import b1_moe_ops

    noop = lambda *_a, **_kw: lambda *_x, **_y: None

    # 1. Prewarm routing: has_q=False registers 0 Quest ops; has_q=True covers 5D, 6D, D2, and BD4.
    #    Layer-indexed (6D) configs register the root-summary variant.
    for step_c_cfgs, expected_bd4_roots in (
        (((False, True, "rpa_base"), (True, True, "rpa_base")), set()),
        (((True, False, "rpa_quest", True, True),), {(True, True)}),
        (
            (
                (False, True, "rpa_quest", False, True),
                (False, False, "rpa_quest", True, True),
            ),
            {(False, False), (True, False)},
        ),
    ):
        recorded: set[tuple[int, int, bool, bool]] = set()
        with (
            mock.patch.object(b1_moe_ops, "get_b1_moe_chip_sharded_op", side_effect=noop),
            mock.patch.object(b1_moe_ops, "get_b1_moe_b2_chip_sharded_op", side_effect=noop),
            mock.patch.object(b1_moe_ops, "get_b1_moe_b2_rpad_chip_sharded_op", side_effect=noop),
            mock.patch.object(b1_moe_ops, "get_step_c_kv_write_op", side_effect=noop),
            mock.patch.object(b1_moe_ops, "get_step_c_kv_write_multi_5d_op", side_effect=noop),
            mock.patch.object(b1_moe_ops, "get_step_c_kv_write_multi_6d_op", side_effect=noop),
            mock.patch.object(
                b1_moe_ops,
                "get_step_c_quest_k_summary_op",
                side_effect=lambda nq, ps, kv_pack_bd4=False, root=False: recorded.add(
                    (int(nq), int(ps), bool(kv_pack_bd4), bool(root))
                ),
            ),
        ):
            b1_moe_ops.prewarm_b1_moe_superkernel_ops(
                16,
                [(0, False, "tiles", False)],
                bridge_qkv_epi=True,
                step_c_configs=step_c_cfgs,
            )
        expected = {
            (nq, ps, bd4, root)
            for bd4, root in expected_bd4_roots
            for ps in b1_moe_ops._STEP_C_QUEST_K_SUMMARY_PREWARM_PAGE_SIZES
            for nq in range(1, b1_moe_ops._STEP_C_QUEST_K_SUMMARY_PREWARM_MAX_LAYERS + 1)
        }
        assert recorded == expected

    # 2. Real prewarm (no mocked op builders) + torch.compile(fullgraph=True) over
    #    flush_pending_step_c_kv_writes for 15 Full layers in both D2 and BD4.
    captured_graphs: list = []

    def _capture_backend(gm, _example_inputs):
        captured_graphs.append(gm)
        return lambda *args: None

    with (
        mock.patch.object(b1_moe_ops, "get_b1_moe_chip_sharded_op", side_effect=noop),
        mock.patch.object(b1_moe_ops, "get_b1_moe_b2_chip_sharded_op", side_effect=noop),
        mock.patch.object(b1_moe_ops, "get_b1_moe_b2_rpad_chip_sharded_op", side_effect=noop),
    ):
        b1_moe_ops.prewarm_b1_moe_superkernel_ops(
            16,
            [(0, False, "tiles", False)],
            bridge_qkv_epi=True,
            step_c_configs=(
                (False, True, "rpa_quest", False, True),
                (False, False, "rpa_quest", True, True),
            ),
        )

    n_full = 15
    for dense2, bd4, phys_rows, expected_tag in (
        (True, False, 256, "muse_w9_step_c_quest_k_summary_l15_p512"),
        (False, True, 128, "muse_w9_step_c_quest_k_summary_l15_p512_bd4"),
    ):
        captured_graphs.clear()
        torch._dynamo.reset()

        def _step_flush(
            kv_caches, kv_news, k_sums, kvl, pg, cq, ckv, dist,
            _d2=dense2, _bd4=bd4, _nf=n_full,
        ):
            pending = [
                (
                    kv_caches[i], kvl, pg, cq, ckv, dist, None, kv_news[i],
                    _d2, _bd4, ("full", _d2, _bd4), i, k_sums[i],
                )
                for i in range(_nf)
            ]
            b1_moe_ops.flush_pending_step_c_kv_writes(pending)

        compiled = torch.compile(_step_flush, fullgraph=True, backend=_capture_backend)
        kv_caches = [
            torch.empty((8, phys_rows, 1, 4, 128), dtype=torch.float8_e4m3fn)
            for _ in range(n_full)
        ]
        kv_news = [
            torch.empty((16, 1, 4, 128), dtype=torch.float8_e4m3fn) for _ in range(n_full)
        ]
        k_sums = [
            torch.empty((40, 1, 256), dtype=torch.float8_e4m3fn) for _ in range(n_full)
        ]
        meta = (
            torch.empty((16,), dtype=torch.int32),
            torch.empty((32,), dtype=torch.int32),
            torch.empty((17,), dtype=torch.int32),
            torch.empty((17,), dtype=torch.int32),
            torch.empty((3,), dtype=torch.int32),
        )
        with mock.patch(
            "torch_tpu._internal.pallas.custom_jax_kernel",
            side_effect=AssertionError("lazy custom_jax_kernel inside Dynamo"),
        ):
            compiled(kv_caches, kv_news, k_sums, *meta)

        assert len(captured_graphs) == 1
        op_names = [
            str(n.target) for n in captured_graphs[0].graph.nodes if n.op == "call_function"
        ]
        assert any(expected_tag in nm for nm in op_names), f"missing {expected_tag} in {op_names}"

    # 3. Unprewarmed cache key reproduces the #13308 lazy-op Dynamo Unsupported failure.
    torch._dynamo.reset()

    def _unprewarmed(kv_cache0, kv_new0, k_sum0, kvl, pg, cq, ckv, dist):
        b1_moe_ops._flush_quest_k_summaries([
            (kv_cache0, kvl, pg, cq, ckv, dist, None, kv_new0, False, False, "g", 0, k_sum0)
        ])

    compiled_bad = torch.compile(_unprewarmed, fullgraph=True, backend=_capture_backend)
    with pytest.raises(torch._dynamo.exc.Unsupported):
        # phys_rows=32 -> page_size=32 is outside the prewarmed set, forcing lazy op creation.
        compiled_bad(
            torch.empty((8, 32, 1, 4, 128), dtype=torch.float8_e4m3fn),
            torch.empty((16, 1, 4, 128), dtype=torch.float8_e4m3fn),
            torch.empty((40, 1, 256), dtype=torch.float8_e4m3fn),
            torch.empty((16,), dtype=torch.int32),
            torch.empty((32,), dtype=torch.int32),
            torch.empty((17,), dtype=torch.int32),
            torch.empty((17,), dtype=torch.int32),
            torch.empty((3,), dtype=torch.int32),
        )


def test_w69_embed_l0_rpad_op_wrapper_and_symtable():
    """b1_moe_ops.py has 0 undefined globals (F821) and _get_embed_l0_rpad_op traces fullgraph."""
    import builtins
    import symtable
    from unittest import mock

    import jax
    import jax.numpy as jnp
    import numpy as np
    import torch
    from jax.sharding import Mesh

    from sglang_tpu.muse_megakernel.decode import b1_moe_ops

    # 1. Static symtable undefined-global scan across all nested scopes of b1_moe_ops.py.
    src = open(b1_moe_ops.__file__, encoding="utf-8").read()
    top = symtable.symtable(src, b1_moe_ops.__file__, "exec")
    module_bound = {
        s.get_name()
        for s in top.get_symbols()
        if s.is_assigned() or s.is_imported() or s.is_namespace()
    }
    allowed_globals = set(dir(builtins)) | module_bound | {
        "__file__", "__name__", "__package__", "__spec__", "__builtins__", "__doc__",
    }
    undefined: list[tuple[str, str]] = []

    def _walk(tbl):
        for sym in tbl.get_symbols():
            if sym.is_global() and sym.is_referenced() and sym.get_name() not in allowed_globals:
                undefined.append((tbl.get_name(), sym.get_name()))
        for child in tbl.get_children():
            _walk(child)

    _walk(top)
    assert undefined == [], f"Undefined globals in b1_moe_ops.py: {undefined}"

    # 2. Real torch.compile(fullgraph=True) + FakeTensor -> cpu_export_jax_op -> _local_embed_l0.
    captured_graphs: list = []

    def _capture_backend(gm, _example_inputs):
        captured_graphs.append(gm)
        return lambda *args: (
            torch.empty((16, 4096), dtype=torch.bfloat16),
            torch.empty((16, 4096), dtype=torch.bfloat16),
            torch.empty((16, 1, 4, 128), dtype=torch.float8_e4m3fn),
        )

    seen_calls: list[dict] = []

    def _stub_embed_l0_jax(*t_args, **kw):
        seen_calls.append({"n_pos": len(t_args), **kw})
        return (
            jnp.zeros((16, 4096), dtype=jnp.bfloat16),
            jnp.zeros((16, 4096), dtype=jnp.bfloat16),
            jnp.zeros((16, 1, 4, 128), dtype=jnp.float8_e4m3fn),
        )

    cpu_devs = np.array(jax.devices("cpu")[:1])
    fake_mesh = Mesh(cpu_devs, ("tp",))
    local_cache: dict[tuple, object] = {}

    for has_rope, has_lidx, dense2, bd4, tag in (
        (True, False, True, False, "w69_l0_test_tp8_d2_rope"),
        (False, True, False, True, "w69_l0_test_tp16_li_bd4_nope"),
    ):
        ws = 16 if bd4 else 8
        captured_graphs.clear()
        seen_calls.clear()
        torch._dynamo.reset()

        with mock.patch.object(b1_moe_ops, "_get_tp_mesh", return_value=fake_mesh):
            op_l0 = b1_moe_ops._get_embed_l0_rpad_op(
                ws,
                cache=local_cache,
                jax_fn=_stub_embed_l0_jax,
                op_prefix="w69_l0_test",
                has_rope=has_rope,
                has_layer_idx=has_lidx,
                kv_pack_dense2=dense2,
                kv_pack_bd4=bd4,
            )

        base_tensors = [
            torch.empty((16,), dtype=torch.int32),
            torch.empty((64, 512), dtype=torch.bfloat16),
            torch.empty((4096,), dtype=torch.float32),
            torch.empty((4, 4), dtype=torch.float8_e4m3fn),
            torch.empty((4,), dtype=torch.float32),
            torch.empty((4, 4), dtype=torch.float8_e4m3fn),
            torch.empty((4,), dtype=torch.float32),
            torch.empty((8, 128 if bd4 else 256, 1, 4, 128), dtype=torch.float8_e4m3fn),
            torch.empty((16,), dtype=torch.int32),
            torch.empty((32,), dtype=torch.int32),
            torch.empty((17,), dtype=torch.int32),
            torch.empty((17,), dtype=torch.int32),
            torch.empty((3,), dtype=torch.int32),
        ]
        if has_rope:
            base_tensors.append(torch.empty((16, 128), dtype=torch.float32))
        if has_lidx:
            base_tensors.append(torch.empty((1,), dtype=torch.int32))
        static_args = (1e-6, 1e-6, True, 1e-6, 1.0, 1.0, 1.0, 0.125, 2048, 1.0, 1.0, 1e-6)

        def _call_l0(*t_args, _op=op_l0, _s=static_args):
            return _op(*t_args, *_s)

        from sglang_tpu import pallas_jax_op as _pjo

        def _cpu_placeholder(aval, _sharding, _mesh):
            return torch.empty(
                tuple(int(d) for d in aval.shape),
                dtype=_pjo.pallas_impl.JAX_TO_TORCH_DTYPE_MAP[aval.dtype],
                device="cpu",
            )

        compiled = torch.compile(_call_l0, fullgraph=True, backend=_capture_backend)
        with mock.patch.object(_pjo, "_torch_placeholder", side_effect=_cpu_placeholder):
            compiled(*base_tensors)

        assert len(captured_graphs) == 1
        assert len(seen_calls) >= 1
        assert seen_calls[-1]["world_size"] == ws
        assert seen_calls[-1]["kv_pack_dense2"] is (dense2 and not bd4)
        assert seen_calls[-1]["kv_pack_bd4"] is bd4
        assert (seen_calls[-1]["cos_sin_step"] is not None) is has_rope
        assert (seen_calls[-1]["layer_idx"] is not None) is has_lidx
        op_names = [
            str(n.target) for n in captured_graphs[0].graph.nodes if n.op == "call_function"
        ]
        assert any(tag in nm for nm in op_names), f"missing {tag} in {op_names}"


@pytest.mark.parametrize("n_sub", [4, 8])
@pytest.mark.parametrize("fmt", ["d2", "bd4"])
def test_w70_quest_k_summary_nsub_interpret_parity(n_sub, fmt):
    """Race-detected interpret parity for n_sub=4,8 sub-pages (reset/merge/sibling preservation)."""
    import jax
    import jax.numpy as jnp
    from jax.experimental.pallas import tpu as pltpu

    from sglang_tpu.muse_megakernel.decode.quest_k_summary_kernel import (
        update_quest_k_summary_multi_layer_jax,
    )

    f8 = _fp8_np()
    bd4 = fmt == "bd4"
    page_size = 512
    sub_toks = page_size // n_sub
    rng = np.random.default_rng(100 * n_sub + (1 if bd4 else 0))
    t_tokens, n_layers = 16, 2
    pps = 4
    n_pages = t_tokens * pps + 8
    n_seqs = t_tokens - 3
    ctx = rng.integers(1, pps * page_size, size=(t_tokens,))
    ctx[0] = 1  # page 0, sub 0 reset
    ctx[1] = sub_toks + 1  # page 0, sub 1 reset
    ctx[2] = page_size + 2 * sub_toks + 1  # page 1, sub 2 reset
    ctx[3] = sub_toks  # page 0, sub 0 merge (last token of sub 0)
    ctx[4] = page_size  # page 0, last sub merge (last token of page)
    ctx[5] = 0  # inactive
    kvl = ctx.astype(np.int32)
    pg = rng.permutation(n_pages)[: t_tokens * pps].astype(np.int32)
    ckv = (np.arange(t_tokens + 1) * pps * page_size).astype(np.int32)
    cq = np.arange(t_tokens + 1, dtype=np.int32)
    dist = np.asarray([n_seqs, n_seqs, n_seqs], dtype=np.int32)

    kv_list = [
        (rng.standard_normal((t_tokens, 1, 4, 128)) * 2.0).astype(f8) for _ in range(n_layers)
    ]
    sums = [
        (rng.standard_normal((n_pages, n_sub, 256)) * 2.0).astype(f8) for _ in range(n_layers)
    ]
    # Recycled sub-pages with NaN garbage must reset cleanly without touching sibling sub-pages.
    for s in (0, 1, 2):
        pos = int(kvl[s]) - 1
        page = pg[(ckv[s] // page_size) + pos // page_size]
        si = (pos % page_size) // sub_toks
        for sm in sums:
            sm[page, si, :] = np.asarray(np.nan, dtype=np.float32).astype(f8)

    want = _reference_update(kv_list, sums, kvl, pg, ckv, n_seqs, page_size, bd4)
    ip = pltpu.InterpretParams(
        dma_execution_mode="on_wait", detect_races=True, uninitialized_memory="nan"
    )
    got = update_quest_k_summary_multi_layer_jax(
        tuple(jnp.asarray(k) for k in kv_list),
        tuple(jnp.asarray(s) for s in sums),
        jnp.asarray(kvl), jnp.asarray(pg), jnp.asarray(cq), jnp.asarray(ckv),
        jnp.asarray(dist),
        page_size=page_size, kv_pack_bd4=bd4, interpret=ip,
    )
    jax.block_until_ready(got)
    assert len(got) == n_layers
    for li in range(n_layers):
        assert np.array_equal(
            np.asarray(got[li]).view(np.uint8), want[li].view(np.uint8)
        ), f"n_sub={n_sub} {fmt} layer {li} mismatch"

    # Reject unsupported n_sub values cleanly.
    bad_sum = jnp.zeros((n_pages, 3, 256), dtype=jnp.float8_e4m3fn)
    with pytest.raises(ValueError, match="n_sub"):
        update_quest_k_summary_multi_layer_jax(
            (jnp.asarray(kv_list[0]),), (bad_sum,),
            jnp.asarray(kvl), jnp.asarray(pg), jnp.asarray(cq), jnp.asarray(ckv),
            jnp.asarray(dist),
            page_size=page_size, kv_pack_bd4=bd4, interpret=ip,
        )


def test_w70_quest_k_summary_nsub_tpu7x_aot_and_dynamo():
    """TPU7x AOT for n_sub=4,8 (single aliased kernel, 0 copies) + fullgraph flush tracing."""
    from unittest import mock

    import jax
    import jax.numpy as jnp
    import torch
    from jax.experimental import topologies
    from jax.sharding import Mesh
    from jax.sharding import PartitionSpec as P

    from sglang_tpu.muse_megakernel.decode import b1_moe_ops
    from sglang_tpu.muse_megakernel.decode.quest_k_summary_kernel import (
        update_quest_k_summary_multi_layer_jax,
    )

    n_layers = 16
    n_pages = 65536
    for bd4 in (False, True):
        topo = "tpu7x:2x2x2" if bd4 else "tpu7x:2x2x1"
        tpu_devs = topologies.get_topology_desc(topo, platform="tpu").devices
        mesh = Mesh(np.array(tpu_devs[:1]), ("x",))
        s = lambda sh, dt: jax.ShapeDtypeStruct(sh, dt)
        for n_sub in (4, 8):
            for t_tokens in (8, 64, 384):
                pps = 512
                abs_args = (
                    tuple(s((t_tokens, 1, 4, 128), jnp.float8_e4m3fn) for _ in range(n_layers)),
                    tuple(s((n_pages, n_sub, 256), jnp.float8_e4m3fn) for _ in range(n_layers)),
                    s((t_tokens,), jnp.int32),
                    s((t_tokens * pps,), jnp.int32),
                    s((t_tokens + 1,), jnp.int32),
                    s((t_tokens + 1,), jnp.int32),
                    s((3,), jnp.int32),
                )
                with mock.patch("sglang_tpu.attention.pallas.util.get_tpu_version", return_value=7):
                    compiled = jax.jit(
                        jax.shard_map(
                            lambda kvs, ss, kl, p, q, ck, d: update_quest_k_summary_multi_layer_jax(
                                kvs, ss, kl, p, q, ck, d, page_size=512, kv_pack_bd4=bd4
                            ),
                            mesh=mesh,
                            in_specs=(
                                tuple(P() for _ in range(n_layers)),
                                tuple(P() for _ in range(n_layers)),
                                P(), P(), P(), P(), P(),
                            ),
                            out_specs=tuple(P() for _ in range(n_layers)),
                            check_vma=False,
                        ),
                        donate_argnums=(1,),
                    ).lower(*abs_args).compile()
                hlo = compiled.as_text()
                for out_i in range(n_layers):
                    assert f"{{{out_i}}}: ({n_layers + out_i}, {{}}, may-alias)" in hlo
                calls = [
                    ln for ln in hlo.splitlines()
                    if "custom-call(" in ln and f"StepC_quest_k_summary_l16_sub{n_sub}" in ln
                ]
                assert len(calls) == 1, f"n_sub={n_sub} T={t_tokens} bd4={bd4}: {len(calls)} kernels"
                bad = [
                    ln for ln in hlo.splitlines()
                    if f"f8e4m3fn[{n_pages},{n_sub},256]" in ln
                    and any(
                        op in ln.split("backend_config=")[0]
                        for op in ("= copy(", "= dynamic-update-slice(", "= concatenate(")
                    )
                ]
                assert not bad, f"Unexpected k_summary copies: {bad}"

    # Verify existing prewarmed Step (c) custom op traces n_sub=4 summaries under fullgraph Dynamo.
    captured: list = []

    def _cap(gm, _inp):
        captured.append(gm)
        return lambda *_a: None

    b1_moe_ops.get_step_c_quest_k_summary_op(15, 512, kv_pack_bd4=True)
    torch._dynamo.reset()

    def _flush_sub4(kv_caches, kv_news, k_sums, kvl, pg, cq, ckv, dist):
        b1_moe_ops._flush_quest_k_summaries([
            (kv_caches[i], kvl, pg, cq, ckv, dist, None, kv_news[i], False, True, "g", i, k_sums[i])
            for i in range(15)
        ])

    compiled_fn = torch.compile(_flush_sub4, fullgraph=True, backend=_cap)
    with mock.patch(
        "torch_tpu._internal.pallas.custom_jax_kernel",
        side_effect=AssertionError("lazy custom_jax_kernel inside Dynamo"),
    ):
        compiled_fn(
            [torch.empty((8, 128, 1, 4, 128), dtype=torch.float8_e4m3fn) for _ in range(15)],
            [torch.empty((16, 1, 4, 128), dtype=torch.float8_e4m3fn) for _ in range(15)],
            [torch.empty((40, 4, 256), dtype=torch.float8_e4m3fn) for _ in range(15)],
            torch.empty((16,), dtype=torch.int32),
            torch.empty((32,), dtype=torch.int32),
            torch.empty((17,), dtype=torch.int32),
            torch.empty((17,), dtype=torch.int32),
            torch.empty((3,), dtype=torch.int32),
        )
    assert len(captured) == 1
    assert any(
        "muse_w9_step_c_quest_k_summary_l15_p512_bd4" in str(n.target)
        for n in captured[0].graph.nodes
        if n.op == "call_function"
    )


def test_w27_quest_k_summary_pg_pre_gather_lc544_aot():
    """Verify standalone quest_k_summary pre-gathers pg_indices on 256K LC (B=256/384/512 pps=544) without SMEM OOM."""
    from unittest import mock

    import jax
    import jax.numpy as jnp
    from jax.experimental import topologies
    from jax.sharding import Mesh, PartitionSpec as P

    from sglang_tpu.muse_megakernel.decode.quest_k_summary_kernel import (
        update_quest_k_summary_multi_layer_jax,
    )

    tpu_devs = topologies.get_topology_desc("tpu7x:2x2x2", platform="tpu").devices
    mesh = Mesh(np.array(tpu_devs[:1]), ("x",))
    s = lambda sh, dt: jax.ShapeDtypeStruct(sh, dt)
    for t_tokens in (256, 384, 512):
        pps = 544
        abs_args = (
            tuple(s((t_tokens, 1, 4, 128), jnp.float8_e4m3fn) for _ in range(16)),
            (s((65536, 4, 256), jnp.float8_e4m3fn),),
            s((t_tokens,), jnp.int32),
            s((t_tokens * pps,), jnp.int32),
            s((t_tokens + 1,), jnp.int32),
            s((t_tokens + 1,), jnp.int32),
            s((3,), jnp.int32),
            s((16,), jnp.int32),
        )
        with mock.patch("sglang_tpu.attention.pallas.util.get_tpu_version", return_value=7):
            comp = jax.jit(
                jax.shard_map(
                    lambda kvs, ss, kl, p, q, ck, d, lofs: update_quest_k_summary_multi_layer_jax(
                        kvs, ss, kl, p, q, ck, d, page_size=512, kv_pack_bd4=True, layer_page_offsets=lofs,
                    ),
                    mesh=mesh,
                    in_specs=(tuple(P() for _ in range(16)), (P(),), P(), P(), P(), P(), P(), P()),
                    out_specs=(P(),),
                    check_vma=False,
                ),
                donate_argnums=(1,),
            ).lower(*abs_args).compile()
        hlo = comp.as_text()
        assert "StepC_quest_k_summary_l16_root_sub4_bd4" in hlo
        tpu_calls = [ln for ln in hlo.splitlines() if 'custom_call_target="tpu_custom_call"' in ln]
        assert len(tpu_calls) == 1
        assert f"s32[{4 * t_tokens + 21}]" in tpu_calls[0]
        assert f"s32[{t_tokens * pps}" not in tpu_calls[0]
