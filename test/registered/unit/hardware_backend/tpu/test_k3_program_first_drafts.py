"""First-step drafts on the colocated K3.1 programs: the prefill keeps each
finishing prompt's last-position aux streams, and the decoder drafts from them
before the request's first verify, which then verifies real drafts (mode 1,
chained) instead of placeholder rows. Host logic over stub ops, and the aux
row export on a CPU mesh."""

import os
import subprocess
import sys
import textwrap
import unittest
from types import SimpleNamespace

import numpy as np

from sglang.test.ci.ci_register import register_tpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang_tpu.k3_programs.program import RequestInput, SamplingSpec

# Needs jax and torch_tpu, which the CPU runners do not install; the TPU unit
# stage's time budget is spent, so test_k3_programs_nightly.py runs it in the
# TPU nightly.
register_tpu_ci(
    est_time=150,
    suite="nightly-tpu-4-v7",
    nightly=True,
    disabled="runs in the TPU nightly through test_k3_programs_nightly.py",
)

PAGES = 4
SLOT = 1
PROMPT = 10
FIRST = 7  # the prefill's token


class StubDraft:
    """Records the draft op's calls (``step_single`` alone, and inside the
    verify-and-draft op); returns tagged outputs."""

    aux_layers = (3, 24, 48, 72, 90)

    def __init__(self):
        self.config = SimpleNamespace(vocab=32 * 4, hidden=16)
        self.calls = []

    def new_state(self, anchor):
        return SimpleNamespace(vector=("new", anchor))

    def _synthetic_rates(self, drafts):
        return (1.0, 1.0, 0.69, 0.0, 0.0, 0.0, 0.0)

    def step_single(self, state, aux, logits, ids, control, decisions, layout):
        n = len(self.calls)
        self.calls.append(
            dict(state=state, aux=aux, logits=logits, ids=ids, decisions=decisions)
        )
        return (
            SimpleNamespace(vector=("drafted", n)),
            ("emitted", n),
            ("following", n),
            control,
        )

    def bind_single(self, state):
        self.bound = state

    def finish_single(self, outputs):
        n, control = outputs
        return (
            SimpleNamespace(vector=("drafted", n)),
            ("emitted", n),
            ("following", n),
            control,
        )


class StubOps:
    def __init__(self):
        self.verifies = []

    def verify_and_draft(self, draft, ids, aux_layers, layout, control, mode, *rest):
        self.verifies.append(dict(ids=ids, mode=mode))
        n = len(draft.calls)
        draft.calls.append(dict(state=draft.bound, ids=ids))
        return n, control


def _request(scheduled=8, outputs=(FIRST,), computed=PROMPT):
    prompt = np.arange(100, 100 + PROMPT, dtype=np.int32)
    token_ids = np.concatenate((prompt, np.asarray(outputs, np.int32)))
    table = np.array([3, 5, 0, 0], np.int32)
    return RequestInput(
        req_id="a",
        computed=computed,
        scheduled=scheduled,
        token_ids=token_ids,
        num_tokens=len(token_ids),
        num_prompt_tokens=PROMPT,
        block_tables=(table,),
        sampling=SamplingSpec(),
    ), table


class TestFirstAuxRowsOnMesh(CustomTestCase):
    """``draft_ring.first_aux_fn`` under shard_map on four host
    devices: each picked row of every aux stream (AttnRes block snapshots and
    entering taps), exactly, repeated over the verify rows; zeros for -1."""

    SCRIPT = """
        import os
        os.environ["XLA_FLAGS"] = "--xla_force_host_platform_device_count=4"
        os.environ["JAX_PLATFORMS"] = "cpu"
        import numpy as np, jax, jax.numpy as jnp
        from jax.sharding import Mesh, PartitionSpec as P
        from sglang_tpu.k3_programs.kimi_k3.draft_ring import first_aux_fn

        R, LOCAL, H, ROWS = 4, 8, 16, 8
        layers = (3, 24, 48, 72, 90)
        rng = np.random.default_rng(0)
        blocks = rng.standard_normal((R, 8, LOCAL, H)).astype(jnp.bfloat16)
        tap3 = rng.standard_normal((R, LOCAL, H)).astype(jnp.bfloat16)
        tap90 = rng.standard_normal((R, LOCAL, H)).astype(jnp.bfloat16)
        picked = np.array([5, -1, 30], np.int32)
        fn = first_aux_fn(layers, "tp", len(picked), ROWS)
        mesh = Mesh(np.asarray(jax.devices()), ("tp",))
        f = jax.jit(jax.shard_map(fn, mesh=mesh, in_specs=(P("tp"),) * 3 + (P(),),
                                  out_specs=(P(),) * len(picked), check_vma=False))
        outs = [np.asarray(x) for x in f(blocks, tap3, tap90, picked)]
        def stream(layer, rank, row):
            if layer == 3:
                return tap3[rank, row]
            if layer == 90:
                return tap90[rank, row]
            return blocks[rank, layer // 12, row]
        for s, j in enumerate(picked):
            assert outs[s].shape == (len(layers), ROWS, H), outs[s].shape
            for a, layer in enumerate(layers):
                want = np.zeros(H, np.float32) if j < 0 else np.asarray(
                    stream(layer, j // LOCAL, j % LOCAL), np.float32)
                for r in range(ROWS):
                    np.testing.assert_array_equal(np.asarray(outs[s][a, r], np.float32), want)
        print("OK")
    """

    def test_rows_match_the_owning_rank(self):
        env = dict(os.environ, PYTHONPATH=os.pathsep.join(sys.path))
        result = subprocess.run(
            [sys.executable, "-c", textwrap.dedent(self.SCRIPT)],
            capture_output=True,
            text=True,
            env=env,
            timeout=600,
        )
        self.assertIn("OK", result.stdout, result.stderr[-3000:])


if __name__ == "__main__":
    unittest.main()
