"""ragged_paged_attention v3 launch selection with uniform_decode_only.

_rpa_dispatch is the code ragged_paged_attention runs to pick its kernel
launches, so these cases check the production selection on CPU, without a TPU.
"""

import ast
from pathlib import Path

import jax.numpy as jnp
import pytest

from sglang.test.ci.ci_register import register_cpu_ci
from sglang_tpu.attention.pallas import ragged_paged_attention_v3 as rpa

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

RPA_V3 = Path(rpa.__file__)


def _dispatch(
    distribution, q_lens, *, decode_query_size, chunk_prefill_size, uniform_decode_only
):
    cu_q_lens = jnp.cumsum(jnp.array([0, *q_lens], jnp.int32))
    distribution, cases = rpa._rpa_dispatch(
        jnp.array(distribution, jnp.int32),
        cu_q_lens,
        max_num_seqs=len(q_lens),
        decode_query_size=decode_query_size,
        chunk_prefill_size=chunk_prefill_size,
        uniform_decode_only=uniform_decode_only,
        d_block_sizes="d",
        p_block_sizes="p",
        m_block_sizes="m",
    )
    return distribution.tolist(), [
        (case.name, sizes, q_len) for case, sizes, q_len in cases
    ]


@pytest.mark.parametrize("chunk_prefill_size", [None, 256])
@pytest.mark.parametrize("decode_query_size", [1, 4])
def test_uniform_decode_only_launches_decode_alone(
    decode_query_size, chunk_prefill_size
):
    """A batch the caller declares uniform decode launches DECODE only: the
    PREFILL and MIXED ranges are empty, and the distribution is left as is."""
    distribution, cases = _dispatch(
        [3, 3, 3],
        [decode_query_size] * 3,
        decode_query_size=decode_query_size,
        chunk_prefill_size=chunk_prefill_size,
        uniform_decode_only=True,
    )
    assert cases == [("DECODE", "d", decode_query_size)]
    assert distribution == [3, 3, 3]


@pytest.mark.parametrize(
    "chunk_prefill_size,expected",
    [
        (None, [("DECODE", "d", 4), ("MIXED", "m", None)]),
        (256, [("DECODE", "d", 4), ("PREFILL", "p", 256), ("MIXED", "m", None)]),
    ],
)
def test_default_keeps_every_launch(chunk_prefill_size, expected):
    """Without the opt-in, a uniform decode batch still launches every case, as
    before the flag existed."""
    _, cases = _dispatch(
        [3, 3, 3],
        [4, 4, 4],
        decode_query_size=4,
        chunk_prefill_size=chunk_prefill_size,
        uniform_decode_only=False,
    )
    assert cases == expected


def test_default_sends_a_non_uniform_batch_to_mixed():
    """Without the opt-in, decode rows that do not all have decode_query_size
    queries move the whole batch to MIXED, the only dynamic-q range."""
    distribution, _ = _dispatch(
        [3, 3, 3],
        [4, 2, 4],
        decode_query_size=4,
        chunk_prefill_size=256,
        uniform_decode_only=False,
    )
    assert distribution == [0, 0, 3]


def test_default_without_prefill_launch_sends_prefill_rows_to_mixed():
    """With no PREFILL launch (chunk_prefill_size None), prefill rows join the
    MIXED range; otherwise no launch would process them."""
    distribution, cases = _dispatch(
        [2, 4, 5],
        [1, 1, 6, 6, 3],
        decode_query_size=1,
        chunk_prefill_size=None,
        uniform_decode_only=False,
    )
    assert distribution == [2, 2, 5]
    assert [name for name, _, _ in cases] == ["DECODE", "MIXED"]


def test_ragged_paged_attention_launches_what_rpa_dispatch_selects():
    """ragged_paged_attention takes uniform_decode_only as a static argument,
    False by default, and launches the cases _rpa_dispatch returns."""
    tree = ast.parse(RPA_V3.read_text())
    fn = next(
        n
        for n in tree.body
        if isinstance(n, ast.FunctionDef) and n.name == "ragged_paged_attention"
    )
    kw_args = [a.arg for a in fn.args.kwonlyargs]
    assert "uniform_decode_only" in kw_args
    default = fn.args.kw_defaults[kw_args.index("uniform_decode_only")]
    assert isinstance(default, ast.Constant) and default.value is False
    decorators = " ".join(ast.unparse(d) for d in fn.decorator_list)
    assert (
        "'uniform_decode_only'" in decorators or '"uniform_decode_only"' in decorators
    )
    calls = [
        n.func.id
        for n in ast.walk(fn)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
    ]
    assert "_rpa_dispatch" in calls
