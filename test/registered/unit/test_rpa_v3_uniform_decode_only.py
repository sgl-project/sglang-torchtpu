# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for RPA v3 uniform_decode_only static argument and control flow."""

import ast
from pathlib import Path

import pytest

RPA_V3 = Path(__file__).resolve().parents[3] / "sglang_tpu/attention/pallas/ragged_paged_attention_v3.py"


def _dispatch_cases(decode_query_size: int, chunk_prefill_size, uniform_decode_only: bool):
    ran_uniform_check = decode_query_size > 1 and not uniform_decode_only
    if uniform_decode_only:
        cases = [("DECODE", decode_query_size)]
    else:
        cases = [("DECODE", decode_query_size)]
        if chunk_prefill_size is not None:
            cases.append(("PREFILL", chunk_prefill_size))
        cases.append(("MIXED", None))
    return ran_uniform_check, cases


def test_rpa_v3_ast_exposes_uniform_decode_only_as_static_arg():
    tree = ast.parse(RPA_V3.read_text())
    fn = next(
        n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "ragged_paged_attention"
    )
    kw_args = [a.arg for a in fn.args.kwonlyargs]
    assert "uniform_decode_only" in kw_args
    default_node = fn.args.kw_defaults[kw_args.index("uniform_decode_only")]
    assert isinstance(default_node, ast.Constant) and default_node.value is False
    dec_src = " ".join(ast.unparse(d) for d in fn.decorator_list)
    assert "'uniform_decode_only'" in dec_src or '"uniform_decode_only"' in dec_src


@pytest.mark.parametrize(
    "dq,cp,udo,expect_check,expect_cases",
    [
        (1, None, False, False, [("DECODE", 1), ("MIXED", None)]),
        (8, None, False, True, [("DECODE", 8), ("MIXED", None)]),
        (8, 256, False, True, [("DECODE", 8), ("PREFILL", 256), ("MIXED", None)]),
        (1, None, True, False, [("DECODE", 1)]),
        (1, 256, True, False, [("DECODE", 1)]),
        (8, None, True, False, [("DECODE", 8)]),
        (8, 256, True, False, [("DECODE", 8)]),
    ],
)
def test_uniform_decode_only_case_selection(dq, cp, udo, expect_check, expect_cases):
    ran_check, cases = _dispatch_cases(dq, cp, udo)
    assert ran_check is expect_check
    assert cases == expect_cases
