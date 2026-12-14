# SPDX-License-Identifier: Apache-2.0
"""SGLANG_TPU_DSV41_SHARED_ROPE_ROWS on CPU: the flag's default, the per-forward
scratch, which RoPE consumers take the forward's shared rows (and which keep their
own gather), the new ops' names and fakes, and the rows-taking variants' values:

- the shared rows equal what each consumer gathers today (``cos_sin_rows`` of the
  lane table, CSA2's clipped gather), bitwise, incl. positions past the table;
- CSA2's rotation from the rows equals ``_inverse_rope`` from the table, bitwise;
- the Pallas ``rope_rows`` (TPU interpret mode) equals ``rope`` on the lane table;
- the qb_rope ``*_from_rows`` projections call ``fused_qb_rope`` exactly as the
  ``(positions, table)`` ones do.

The kernels on a TPU: test/registered/tpu/unit/test_dsv41_shared_rope_rows_jax.py
(JAX) and test_dsv41_shared_rope_rows_ops.py (the torch ops)."""

import contextlib
import os
import sys
import types
from types import SimpleNamespace

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402

from sglang.test.ci.ci_register import register_cpu_ci  # noqa: E402
from sglang_tpu.dsv4 import dsv4_memory_pool  # noqa: E402
from sglang_tpu.envs import envs as tpu_envs  # noqa: E402
from sglang_tpu.models.deepseek_v41 import attention_backend as ab  # noqa: E402

register_cpu_ci(est_time=90, suite="base-a-test-cpu")

MAX_POS = 4097  # odd: the lane table's padding slot is in play


def bits(x) -> np.ndarray:
    a = np.asarray(x)
    return a.view(np.dtype(f"u{a.dtype.itemsize}"))


def lane_table(max_pos: int = MAX_POS):
    dsv4_memory_pool._COS_SIN_CACHE.clear()
    dsv4_memory_pool._ROPE_LANE_TABLE.clear()
    inv = 1.0 / (10000.0 ** (torch.arange(0, 64, 2, dtype=torch.float32) / 64))
    angles = torch.outer(torch.arange(max_pos, dtype=torch.float32), inv)
    freqs = torch.polar(torch.ones_like(angles), angles)
    return dsv4_memory_pool.get_or_build_rope_lane_table(freqs)


def positions_with_edges(tokens: int, seed: int) -> np.ndarray:
    """In-range positions led by both table ends, then out-of-range padding-like
    positions (-1, MAX_POS, beyond) where there is room."""
    p = np.random.default_rng(seed).integers(0, MAX_POS, tokens)
    p[:4] = (0, 1, MAX_POS - 2, MAX_POS - 1)
    if tokens >= 8:
        p[4:8] = (-1, MAX_POS, MAX_POS + 1, MAX_POS + 9)
    return p.astype(np.int32)


# =============================================================================
# Flag, scratch and gating
# =============================================================================


def test_flag_defaults_off():
    assert tpu_envs.SGLANG_TPU_DSV41_SHARED_ROPE_ROWS.get() is False
    assert ab._shared_rope_rows_enabled() is False
    with tpu_envs.SGLANG_TPU_DSV41_SHARED_ROPE_ROWS.override(True):
        assert ab._shared_rope_rows_enabled() is True


def _metadata(tokens: int = 6) -> "ab.DSV41TPUForwardMetadata":
    i32 = lambda n: torch.zeros(n, dtype=torch.int32)  # noqa: E731
    return ab.DSV41TPUForwardMetadata(
        positions=torch.arange(tokens, dtype=torch.int32),
        query_start_loc=torch.tensor([0, tokens], dtype=torch.int32),
        token_rows=i32(tokens),
        token_req_pool=i32(tokens),
        valid=torch.ones(tokens, dtype=torch.bool),
        compress_valid=torch.ones(tokens, dtype=torch.bool),
        out_cache_loc=i32(tokens),
        full_pages=torch.zeros(1, 1, dtype=torch.int32),
        swa_pages=torch.zeros(1, 4, dtype=torch.int32),
        swa_minimum=i32(1),
        low_ratio={},
    )


def test_rope_rows_is_per_forward_scratch():
    """Not a graph input; every unflatten (warmup and serving traces) starts it
    empty, like inverse_rope."""
    jax = pytest.importorskip("jax")
    assert "rope_rows" not in ab._METADATA_INPUT_FIELDS
    m = _metadata()
    assert m.rope_rows == {} and _metadata().rope_rows is not m.rope_rows
    m.rope_rows[1] = torch.zeros(6, 64)
    m.inverse_rope[1] = torch.zeros(6, 2, 128)
    leaves, tree = jax.tree_util.tree_flatten(m)
    again = jax.tree_util.tree_unflatten(tree, leaves)
    assert again.rope_rows == {} and again.inverse_rope == {}
    assert again.positions is m.positions


class Dev:
    """A stand-in tensor on the "tpu" device: only what the routing reads."""

    def __init__(self, name, shape):
        self.name = name
        self.shape = torch.Size(shape)
        self.device = SimpleNamespace(type="tpu")

    def dim(self):
        return len(self.shape)

    def to(self, *args, **kwargs):
        return self

    def view(self, *args):
        return self

    def is_complex(self):
        return False

    def __repr__(self):
        return f"Dev({self.name})"


def _backend(on: bool, metadata=None):
    calls = []

    def rope_rows(table, positions):
        calls.append(("rope_rows", table, positions))
        return Dev(f"rows[{table.name}]", (positions.shape[0], 64))

    def inverse_rope(table, positions):
        calls.append(("inverse_rope", table, positions))
        return Dev("rotation", (positions.shape[0], 2, 128))

    def inverse_rope_rows(rows):
        calls.append(("inverse_rope_rows", rows))
        return Dev("rotation", (rows.shape[0], 2, 128))

    backend = SimpleNamespace(
        _shared_rope_rows_on=on,
        forward_metadata=metadata,
        csa2_ops=SimpleNamespace(
            rope_rows=rope_rows,
            inverse_rope=inverse_rope,
            inverse_rope_rows=inverse_rope_rows,
        ),
    )
    backend._shared_rope_rows = lambda table, md: (
        ab.DSV41TPUAttnBackend._shared_rope_rows(backend, table, md)
    )
    return backend, calls


def _md(tokens=6):
    return SimpleNamespace(
        positions=Dev("positions", (tokens,)), rope_rows={}, inverse_rope={}
    )


def test_shared_rows_once_per_forward_and_lane_table():
    shared = ab.DSV41TPUAttnBackend._shared_rope_rows
    t1, t2 = Dev("t1", (2049, 128)), Dev("t2", (2049, 128))
    m1, m2 = _md(), _md()
    backend, calls = _backend(True)
    a = shared(backend, t1, m1)
    assert shared(backend, t1, m1) is a
    b = shared(backend, t2, m1)
    c = shared(backend, t1, m2)
    assert a is not b and a is not c
    assert [
        (k, t.name, p is m.positions) for (k, t, p), m in zip(calls, (m1, m1, m2))
    ] == [
        ("rope_rows", "t1", True),
        ("rope_rows", "t2", True),
        ("rope_rows", "t1", True),
    ]
    assert set(m1.rope_rows) == {id(t1), id(t2)}


@pytest.mark.parametrize("case", ["off", "plain", "cpu", "rows0", "no_md"])
def test_shared_rows_declines(case):
    backend, calls = _backend(case != "off")
    table, md = Dev("t", (2049, 128)), _md()
    if case == "plain":
        table = Dev("t", (4097, 64))  # a plain table: each consumer keeps its own
    if case == "cpu":
        table.device = SimpleNamespace(type="cpu")
    if case == "rows0":
        md = _md(0)
    if case == "no_md":
        md = None
    assert ab.DSV41TPUAttnBackend._shared_rope_rows(backend, table, md) is None
    assert calls == []


@pytest.mark.parametrize("on", [False, True])
def test_csa2_rotation_from_the_shared_rows(on):
    backend, calls = _backend(on)
    table, md = Dev("t", (2049, 128)), _md()
    rot = ab.DSV41TPUAttnBackend._attention_cos_sin(backend, table, md)
    assert ab.DSV41TPUAttnBackend._attention_cos_sin(backend, table, md) is rot
    kinds = [c[0] for c in calls]
    assert kinds == (["rope_rows", "inverse_rope_rows"] if on else ["inverse_rope"])
    if on:
        assert calls[1][1] is md.rope_rows[id(table)]


@pytest.fixture
def rope_calls(monkeypatch):
    from sglang_tpu.dsv4 import dsv4_attention_backend as dab

    calls = []
    monkeypatch.setattr(
        ab, "apply_rope", lambda x, p, f: calls.append(("apply_rope", x, p)) or x
    )
    monkeypatch.setattr(
        dab,
        "apply_tpu_dsv4_rope_rows",
        lambda x, rows, inverse=False: calls.append(("rows", x, rows)) or x,
    )
    return calls


def test_backend_rope_takes_rows_only_for_the_forward_positions(rope_calls):
    """Indexer q / ratio-1 compressor (metadata.positions itself) share; the
    ratio-2 group positions (same shape, other values) keep apply_rope."""
    md = _md()
    backend, _ = _backend(True, md)
    table, x = Dev("t", (2049, 128)), Dev("x", (6, 512))
    ab._backend_rope(backend, x, md.positions, table)
    group_pos = Dev("group_pos", (6,))
    ab._backend_rope(backend, x, group_pos, table)
    rows = md.rope_rows[id(table)]
    assert [(k, p) for k, _, p in rope_calls] == [
        ("rows", rows),
        ("apply_rope", group_pos),
    ]
    rope_calls.clear()
    off, calls = _backend(False, md)
    ab._backend_rope(off, x, md.positions, table)
    assert [k for k, *_ in rope_calls] == ["apply_rope"] and calls == []


@pytest.mark.parametrize("on", [False, True])
@pytest.mark.parametrize("head", [False, True])
def test_prepare_mqa_qkv_routing(monkeypatch, rope_calls, on, head):
    """q (per-rank qb_rope or its resident-head op) and kv take the forward's
    shared rows with the flag; without it the (positions, table) ops as before."""
    from sglang_tpu.models.deepseek_v41 import qb_rope_head, qb_rope_pair

    md = _md(48)
    backend, calls = _backend(on, md)
    seen = []

    def op(name):
        return lambda *args: seen.append((name, args)) or Dev("q", (48, 64, 512))

    table = Dev("table", (2049, 128))
    layer = SimpleNamespace(
        q_head_norm=False,
        layer_id=3,
        q_norm=lambda t: t,
        freqs_cis=table,
        wq_b=SimpleNamespace(
            weight=Dev("w", (1280, 32768)), weight_scale=Dev("s", (32768,))
        ),
        n_local_heads=64,
        head_dim=512,
    )
    if head:
        setattr(layer, qb_rope_head.HEAD_ATTR, Dev("head", (1280, 4096)))
    backend.__dict__.update(
        rope_owners={},
        qb_rope_op=op("qb_rope"),
        qb_rope_head_op=op("qb_rope_head"),
        qb_rope_rows_op=op("qb_rope_rows") if on else None,
        qb_rope_head_rows_op=op("qb_rope_head_rows") if on else None,
        _hold_early_swa_kv=lambda layer, kv: None,
    )
    q_lora, kv = Dev("q_lora", (48, 1024)), Dev("kv", (48, 512))
    monkeypatch.setattr(
        ab, "take_precomputed", lambda x, with_rope: (q_lora, kv, False)
    )
    monkeypatch.setattr(ab, "supports_qb_rope", lambda *a: True)
    pair_calls = []
    monkeypatch.setattr(
        qb_rope_pair,
        "maybe_project",
        lambda *a, **kw: pair_calls.append(kw.get("rope_rows")),
    )
    positions = Dev("model_positions", (48,))
    ab.DSV41TPUAttnBackend.prepare_mqa_qkv(
        backend, layer, Dev("x", (48, 4096)), q_lora, None, positions
    )
    ((name, args),) = seen
    # The chip pair is offered the shared rows too (and declined here).
    assert pair_calls == [md.rope_rows[id(table)] if on else None]
    if on:
        rows = md.rope_rows[id(table)]
        assert name == ("qb_rope_head_rows" if head else "qb_rope_rows")
        assert args[3] is rows and len(args) == (5 if head else 4)
        assert [(k, x.name, r) for k, x, r in rope_calls] == [("rows", "kv", rows)]
        assert [c[0] for c in calls] == ["rope_rows"]
    else:
        assert name == ("qb_rope_head" if head else "qb_rope")
        assert args[3] is positions and args[4] is table
        assert [(k, x.name, p) for k, x, p in rope_calls] == [
            ("apply_rope", "kv", positions)
        ]
        assert calls == []


def test_prepare_mqa_qkv_other_row_count_keeps_its_gather(monkeypatch, rope_calls):
    """Positions of another row count than the forward metadata's never take the
    shared rows."""
    md = _md(48)
    backend, calls = _backend(True, md)
    backend.__dict__.update(
        rope_owners={}, qb_rope_op=None, _hold_early_swa_kv=lambda layer, kv: None
    )
    q, kv = Dev("q", (40, 64, 512)), Dev("kv", (40, 512))
    layer = SimpleNamespace(
        q_head_norm=False,
        layer_id=0,
        q_norm=lambda t: t,
        freqs_cis=Dev("table", (2049, 128)),
        wq_b=lambda t: (q, None),
        n_local_heads=64,
        head_dim=512,
    )
    monkeypatch.setattr(ab, "take_precomputed", lambda x, with_rope: (q, kv, False))
    positions = Dev("p", (40,))
    ab.DSV41TPUAttnBackend.prepare_mqa_qkv(
        backend, layer, Dev("x", (40, 4096)), q, None, positions
    )
    assert [k for k, *_ in rope_calls] == ["apply_rope", "apply_rope"]
    assert calls == []


def test_qa_epilogue_takes_the_shared_rows(monkeypatch):
    """qa-chain epilogue (QA_KV_ROPE): the boundary's (metadata.positions, table)
    get the forward's shared rows with the flag; none without it or without a backend."""
    from sglang.srt.model_executor import forward_context
    from sglang_tpu.models.deepseek_v41 import qa_chain_op

    md = _md(48)
    table = Dev("table", (2049, 128))
    for on in (False, True):
        backend, calls = _backend(on, md)
        monkeypatch.setattr(
            forward_context,
            "get_forward_context",
            lambda backend=backend: SimpleNamespace(attn_backend=backend),
        )
        rows = qa_chain_op._shared_kv_rope_rows((md.positions, table))
        assert (rows is md.rope_rows.get(id(table))) and ((rows is None) == (not on))
        # Positions of another row count keep the epilogue's own gather.
        other = _md(40).positions
        assert qa_chain_op._shared_kv_rope_rows((other, table)) is None
    monkeypatch.setattr(
        forward_context,
        "get_forward_context",
        lambda: (_ for _ in ()).throw(RuntimeError("no forward")),
    )
    assert qa_chain_op._shared_kv_rope_rows((md.positions, table)) is None


@pytest.mark.parametrize("fused", [False, True])
def test_pair_local_from_rows_calls_the_kernel_alike(monkeypatch, fused):
    """The chip pair's per-rank body on the shared rows hands the kernel (and the
    unfused pair's row gather) the same rope rows as on positions + table."""
    jnp = pytest.importorskip("jax.numpy")
    from sglang_tpu.dsv4.rope import cos_sin_rows
    from sglang_tpu.kernels import chip_pair
    from sglang_tpu.models.deepseek_v41 import qb_rope_pair as qp
    from sglang_tpu.models.deepseek_v41.kernels import qb_rope

    seen = []
    monkeypatch.setattr(
        qb_rope,
        "fused_qb_rope",
        lambda *a, **kw: seen.append(("kernel", a, kw)) or jnp.zeros((16, 32, 512)),
    )
    monkeypatch.setattr(
        chip_pair, "pair_gather_rows", lambda t, ids: seen.append(("gather", t)) or t
    )
    monkeypatch.setattr(chip_pair, "pair_swap_columns", lambda q, ids: q)
    table = jnp.asarray(lane_table().numpy())
    positions = jnp.asarray(positions_with_edges(12, 5))
    x = jnp.ones((12, 1280), jnp.bfloat16)
    w = jnp.zeros((1280, 32768), jnp.float8_e4m3fn)
    s = jnp.ones((32768,), jnp.float32)
    ids = jnp.asarray([0, 1], jnp.int32)
    qp.project_q_pair_local(x, w, s, positions, table, ids, fused=fused)
    qp.project_q_pair_local_from_rows(
        x, w, s, cos_sin_rows(table, positions), ids, fused=fused
    )
    half = len(seen) // 2
    for (k0, a0, *r0), (k1, a1, *r1) in zip(seen[:half], seen[half:]):
        assert k0 == k1
        for u, v in zip(jax_leaves(a0), jax_leaves(a1)):
            np.testing.assert_array_equal(bits(u), bits(v))


def jax_leaves(tree):
    import jax

    return [leaf for leaf in jax.tree.leaves(tree) if hasattr(leaf, "dtype")]


# =============================================================================
# Op registration and fakes
# =============================================================================


@contextlib.contextmanager
def _stub_cpu_export(names):
    """sglang_tpu.pallas_jax_op without TorchTPU: record the registered names."""

    def cpu_export_jax_op(name, function, **kwargs):
        names.append((name, function))
        return SimpleNamespace(register_fake=lambda fake: None, name=name)

    stub = types.ModuleType("sglang_tpu.pallas_jax_op")
    stub.cpu_export_jax_op = cpu_export_jax_op
    saved = sys.modules.get("sglang_tpu.pallas_jax_op")
    sys.modules["sglang_tpu.pallas_jax_op"] = stub
    try:
        yield
    finally:
        if saved is None:
            sys.modules.pop("sglang_tpu.pallas_jax_op", None)
        else:
            sys.modules["sglang_tpu.pallas_jax_op"] = saved


def test_csa2_rows_ops_register_on_their_own():
    from sglang_tpu.models.deepseek_v41.ops import csa2

    names = []
    saved = dict(csa2._OPS)
    try:
        csa2._OPS.clear()
        with _stub_cpu_export(names):
            csa2.register_csa2_ops()
            base = {n for n, _ in names}
            csa2.register_shared_rope_rows_ops()
    finally:
        csa2._OPS.clear()
        csa2._OPS.update(saved)
    rows_ops = [n for n, _ in names if n not in base]
    assert not any("rope_rows" in n for n in base)
    assert rows_ops == [
        csa2._OP_PREFIX + "rope_rows",
        csa2._OP_PREFIX + "inverse_rope_rows",
    ]


def test_csa2_rows_fakes():
    from sglang_tpu.models.deepseek_v41.ops import csa2

    table, positions = torch.zeros(2049, 128), torch.zeros(48, dtype=torch.int32)
    rows = csa2._fake_rope_rows(table, positions)
    assert rows.shape == (48, 64) and rows.dtype == torch.float32
    rot = csa2._fake_inverse_rope_rows(rows)
    assert rot.shape == (48, 2, 128) and rot.dtype == torch.float32


def test_qb_rope_rows_variants_register_as_their_own_ops():
    from sglang_tpu.models.deepseek_v41.kernels import qb_rope as kq
    from sglang_tpu.models.deepseek_v41.ops import qb_rope as oq

    names = []
    oq._register_qb_rope_variant.cache_clear()
    try:
        with _stub_cpu_export(names):
            for any_rows in (False, True):
                for head in (False, True):
                    oq._register_qb_rope_op(any_rows, head)
                    oq._register_qb_rope_op(any_rows, head, from_rows=True)
                    # Every spelling of a variant is one registration.
                    oq._register_qb_rope_op(any_rows, head=head, from_rows=False)
    finally:
        oq._register_qb_rope_variant.cache_clear()
    got = {n: f for n, f in names}
    assert len(names) == len(got) == 8
    p = "sglang_tpu::dsv41_project_q_rope"
    assert got[p + "_from_rows"] is kq.project_q_from_rows
    assert got[p + "_any_rows_from_rows"] is kq.project_q_any_rows_from_rows
    assert got[p + "_head_from_rows"] is kq.project_q_head_from_rows
    assert got[p + "_any_rows_head_from_rows"] is kq.project_q_any_rows_head_from_rows
    assert (
        got[p] is kq.project_q
        and got[p + "_any_rows_head"] is kq.project_q_any_rows_head
    )


# =============================================================================
# Values
# =============================================================================


@pytest.mark.parametrize("tokens", [48, 1024, 4096])
def test_shared_rows_are_every_consumers_rows(tokens):
    jnp = pytest.importorskip("jax.numpy")
    from sglang_tpu.dsv4.rope import _kernel_cos_sin, cos_sin_positions, cos_sin_rows
    from sglang_tpu.models.deepseek_v41.ops import csa2

    table = jnp.asarray(lane_table().numpy())
    positions = jnp.asarray(positions_with_edges(tokens, tokens))
    shared = csa2._rope_rows(table, positions)
    assert shared.shape == (tokens, 64) and shared.dtype == jnp.float32
    # Pallas RoPE (lane table) and qb_rope: cos_sin_rows(table, positions).
    none, kernel_rows = _kernel_cos_sin(positions, table)
    assert none is None
    np.testing.assert_array_equal(bits(shared), bits(kernel_rows))
    np.testing.assert_array_equal(bits(shared), bits(cos_sin_rows(table, positions)))
    # CSA2: clipped first, then the same gather.
    clipped = jnp.clip(positions, 0, cos_sin_positions(table) - 1)
    np.testing.assert_array_equal(
        bits(shared), bits(cos_sin_rows(table, clipped).astype(jnp.float32))
    )
    np.testing.assert_array_equal(
        bits(csa2._inverse_rope_rows(shared)),
        bits(csa2._inverse_rope(table, positions)),
    )
    # Positive control: other positions give other rows / another rotation.
    other = csa2._rope_rows(table, (positions + 1) % MAX_POS)
    assert not np.array_equal(bits(other), bits(shared))
    assert not np.array_equal(
        bits(csa2._inverse_rope_rows(other)), bits(csa2._inverse_rope(table, positions))
    )


def _interpret():
    import jax
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import AbstractDevice, AbstractMesh, use_abstract_mesh

    mesh = AbstractMesh((), (), (), abstract_device=AbstractDevice("TPU7x", 1, "tpu"))
    stack = contextlib.ExitStack()
    stack.enter_context(jax.default_device(jax.devices("cpu")[0]))
    stack.enter_context(use_abstract_mesh(mesh))
    stack.enter_context(pltpu.force_tpu_interpret_mode(pltpu.InterpretParams()))
    return stack


@pytest.mark.parametrize("tokens", [48, 384])
@pytest.mark.parametrize("shape", [(512,), (4, 512)])
@pytest.mark.parametrize("inverse", [False, True])
def test_rope_rows_kernel_is_rope_on_the_lane_table(tokens, shape, inverse):
    jnp = pytest.importorskip("jax.numpy")
    from sglang_tpu.dsv4.rope import cos_sin_rows, rope, rope_rows

    table = jnp.asarray(lane_table().numpy())
    positions = jnp.asarray(positions_with_edges(tokens, tokens + 1))
    rng = np.random.default_rng(tokens)
    x = jnp.asarray(rng.standard_normal((tokens, *shape)), jnp.bfloat16)
    rows = cos_sin_rows(table, positions)
    with _interpret():
        # x is donated: each call gets its own copy.
        expected = rope(jnp.copy(x), positions, table, inverse=inverse)
        actual = rope_rows(jnp.copy(x), rows, inverse=inverse)
        control = rope_rows(
            jnp.copy(x), cos_sin_rows(table, (positions + 1) % MAX_POS), inverse=inverse
        )
    np.testing.assert_array_equal(bits(actual), bits(expected))
    assert not np.array_equal(bits(control), bits(expected))
    assert not np.array_equal(bits(actual), bits(x))


@pytest.mark.parametrize(
    ("name", "head"),
    [
        ("project_q", False),
        ("project_q_any_rows", False),
        ("project_q_head", True),
        ("project_q_any_rows_head", True),
    ],
)
def test_qb_rope_from_rows_calls_the_kernel_alike(monkeypatch, name, head):
    jnp = pytest.importorskip("jax.numpy")
    from sglang_tpu.dsv4.rope import cos_sin_rows
    from sglang_tpu.models.deepseek_v41.kernels import qb_rope

    seen = []
    monkeypatch.setattr(
        qb_rope, "fused_qb_rope", lambda *a, **kw: seen.append((a, kw)) or a[0]
    )
    table = jnp.asarray(lane_table().numpy())
    positions = jnp.asarray(positions_with_edges(48, 3))
    x = jnp.ones((48, 1280), jnp.bfloat16)
    w = jnp.zeros((1280, 32768), jnp.float8_e4m3fn)
    s = jnp.ones((32768, 1), jnp.float32)
    extra = (jnp.zeros((1280, 4096), jnp.float8_e4m3fn),) if head else ()
    getattr(qb_rope, name)(x, w, s, positions, table, *extra)
    getattr(qb_rope, name + "_from_rows")(
        x, w, s, cos_sin_rows(table, positions), *extra
    )
    (a0, kw0), (a1, kw1) = seen
    assert kw0.keys() == kw1.keys() and len(a0) == len(a1) == 4
    for k in kw0:
        assert kw0[k] is kw1[k] or kw0[k] == kw1[k], k
    assert a0[0] is a1[0] and a0[1] is a1[1]
    np.testing.assert_array_equal(bits(a0[2]), bits(a1[2]))
    np.testing.assert_array_equal(bits(a0[3]), bits(a1[3]))


def test_engagement_log_is_dynamo_safe():
    """Under torch.compile(fullgraph) the engagement log neither graph-breaks nor
    guards on its set (one compile across row counts)."""
    import torch._dynamo.testing

    from sglang_tpu.models.deepseek_v41 import attention_backend as ab

    counter = torch._dynamo.testing.CompileCounter()

    @torch.compile(backend=counter, fullgraph=True, dynamic=False)
    def f(x):
        ab._log_shared_rope_rows(6, (2049, 128))
        return x + 1

    for _ in range(3):
        f(torch.zeros(4))
    assert counter.frame_count == 1


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-p", "no:cacheprovider"]))
