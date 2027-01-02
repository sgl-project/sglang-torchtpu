"""Checks of the SP + EP expert placement table (sglang_tpu/megakernels/muse_megakernel/common/ep_place.py).

    python test/manual/tpu/test_muse_ep_place.py [table.json]

Pure Python part: the table's two views agree (expert e sits at slot_of[l][e], and rank r's stack
holds experts_of(l, r) in slot order), bad tables are refused. With torch importable: take_experts
equals plain indexing for bf16 / f32 / fp8 / packed fp4 stacks and for 1-D per-expert tensors, and
the program's lookup (slot_of[ids]) lands every routed pair on the rank and local slot that holds
that expert's weights. Prints EP_PLACE_TEST_OK.
"""

import importlib.util
import json
import os
import random
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(
    HERE, "../../../sglang_tpu/megakernels/muse_megakernel/common/ep_place.py"
)
spec = importlib.util.spec_from_file_location("ep_place", SRC)
ep_place = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ep_place)


def write(table) -> str:
    f = tempfile.NamedTemporaryFile("w", suffix=".json", delete=False)
    json.dump(table, f)
    f.close()
    return f.name


def random_table(n_layers=5, n_experts=256, tp=8, seed=0):
    rng = random.Random(seed)
    rows = []
    for _ in range(n_layers):
        row = list(range(n_experts))
        rng.shuffle(row)
        rows.append(row)
    return {"tp": tp, "n_experts": n_experts, "n_layers": n_layers, "slot_of": rows}


def check_table(path, n_layers, n_experts, tp):
    os.environ[ep_place.ENV] = path
    slot_of = ep_place.table(n_layers, n_experts, tp)
    el = n_experts // tp
    for l in range(n_layers):
        seen = set()
        for r in range(tp):
            ids = ep_place.experts_of(l, r, n_layers, n_experts, tp)
            assert len(ids) == el
            for s, e in enumerate(ids):
                assert slot_of[l][e] == r * el + s, (l, r, s, e)
                seen.add(e)
        assert seen == set(range(n_experts))
    return slot_of


def main():
    os.environ.pop(ep_place.ENV, None)
    assert (
        ep_place.table(5, 256, 8) is None
        and ep_place.experts_of(0, 0, 5, 256, 8) is None
    )
    assert not ep_place.active()
    ep_place.refuse("x")  # no table: nothing to refuse

    t = random_table()
    path = write(t)
    slot_of = check_table(path, 5, 256, 8)
    assert ep_place.active()
    for bad_args in ((6, 256, 8), (5, 128, 8), (5, 256, 4)):
        try:
            ep_place.table(*bad_args)
        except ValueError:
            pass
        else:
            raise AssertionError(f"table accepted for {bad_args}")
    try:
        ep_place.refuse("the decode EP program")
    except NotImplementedError:
        pass
    else:
        raise AssertionError("refuse() did not raise with a table set")
    dup = random_table(seed=1)
    dup["slot_of"][2][0] = dup["slot_of"][2][1]
    os.environ[ep_place.ENV] = write(dup)
    try:
        ep_place.table(5, 256, 8)
    except ValueError:
        pass
    else:
        raise AssertionError("a table with a repeated slot was accepted")

    # identity table == the contiguous blocks
    ident = {
        "tp": 8,
        "n_experts": 256,
        "n_layers": 2,
        "slot_of": [list(range(256))] * 2,
    }
    os.environ[ep_place.ENV] = write(ident)
    assert ep_place.experts_of(1, 3, 2, 256, 8) == tuple(range(96, 128))

    n_real = None
    if len(sys.argv) > 1:
        real = json.load(open(sys.argv[1]))
        n_real = (real["n_layers"], real["n_experts"], real["tp"])
        check_table(os.path.abspath(sys.argv[1]), *n_real)
        # a relative name is taken next to ep_place.py
        os.environ[ep_place.ENV] = os.path.relpath(
            os.path.abspath(sys.argv[1]), os.path.dirname(os.path.abspath(SRC))
        )
        assert ep_place.table(*n_real) is not None
        print(
            f"table {sys.argv[1]}: {n_real[0]} layers, {n_real[1]} experts, tp {n_real[2]}: consistent"
        )

    try:
        import torch
    except Exception as e:  # the pure part stands on its own
        print(f"torch not importable ({type(e).__name__}); skipped the tensor part")
        print("EP_PLACE_TEST_OK pure")
        return

    os.environ[ep_place.ENV] = path
    g = torch.Generator().manual_seed(0)
    E, tp, el = 256, 8, 32
    stacks = {
        "bf16": torch.randn(E, 6, 10, generator=g).to(torch.bfloat16),
        "f32_1d": torch.randn(E, generator=g),
        "f32_scale": torch.randn(E, 6, 1, generator=g),
    }
    try:
        stacks["fp8"] = torch.randn(E, 6, 10, generator=g).to(torch.float8_e4m3fn)
    except Exception as e:
        print(f"fp8 stack not built ({type(e).__name__}: {e})")
    fp4 = getattr(torch, "float4_e2m1fn_x2", None)
    if fp4 is not None:
        try:
            raw = torch.randint(0, 256, (E, 6, 5), generator=g, dtype=torch.uint8)
            stacks["fp4"] = raw.view(fp4)
        except Exception as e:
            print(f"fp4 stack not built ({type(e).__name__}: {e})")
    for l in range(5):
        for r in range(tp):
            ids = ep_place.experts_of(l, r, 5, E, tp)
            for name, w in stacks.items():
                got = ep_place.take_experts(w, ids)
                assert got.dtype == w.dtype and tuple(got.shape) == (
                    el,
                    *w.shape[1:],
                ), name
                gb = got.contiguous().reshape(el, -1).view(torch.uint8)
                wb = w.contiguous().reshape(E, -1).view(torch.uint8)
                for s, e in enumerate(ids):
                    assert torch.equal(gb[s], wb[e]), (name, l, r, s, e)
    # the program's lookup: a pair routed to expert e goes to slot_of[e]; that slot's weights
    # on rank slot // el must be expert e's
    marker = torch.arange(E, dtype=torch.float32)[:, None].expand(E, 4).contiguous()
    for l in range(5):
        held = torch.cat(
            [
                ep_place.take_experts(marker, ep_place.experts_of(l, r, 5, E, tp))
                for r in range(tp)
            ]
        )  # [E slots, 4]: the expert id each slot holds
        ids = torch.randint(0, E, (1024, 8), generator=g)
        slots = torch.as_tensor(slot_of[l])[ids]
        assert torch.equal(held[slots][..., 0].long(), ids), l
    print(f"tensor part: {sorted(stacks)} stacks, torch {torch.__version__}")
    print("EP_PLACE_TEST_OK full")


if __name__ == "__main__":
    main()
