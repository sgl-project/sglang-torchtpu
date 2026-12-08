# SPDX-License-Identifier: Apache-2.0
"""GLM-5.3-Flash decode megakernel on a split latent cache and with 9 query rows.

Random weights and pools at the checkpoint's dimensions (one DSA layer), tp8 on 4 chips:

* split: the kernel on whole pages vs on each rank's in-page share (rank r holds offsets
  [r * P/8, (r + 1) * P/8)). Each rank writes the step's latent rows at its own offsets
  only, at its share row, byte-identical to its own whole-page copy; the logits agree to
  the merge order of the attention partials.
* head-parallel DSA (whole cache, no cross-chip merges) vs context-parallel: same latent
  rows, logits agree to the merge order of the attention partials.
* batched DSA (request-parallel when a request is long, else each chip's heads of every
  request) vs per request: same latent rows, logits agree to the attention order.
* split index keys (rank r holds the pooled records at its latent offsets) vs whole: same
  latent rows and records, logits agree to the merge order; every request's top-k at once
  (cp_batch, 2 to 6 requests, 4 record tiles per scan step) is bit-identical to one
  request at a time, also where chips' local rows straddle the cp_batch limit.
* rows: a 9-row step (MTP 8 steps) keeps the first 4 rows of a 4-row step.
* rings: the step is bit-identical at every expert / dense ring depth; a slot read before
  its transfer lands, or refilled while in use, changes the logits (random routing).
* layer loop: with distinct experts per MoE layer, the rolled period loop (each expert DMA
  picks its layer's refs at run time) is bit-identical to the unrolled one (static refs).

Usage:
    python test/registered/tpu/unit/test_glm_flash_megakernel_split.py
"""

import dataclasses
import importlib.util
import os
import sys
import unittest

from sglang.test.ci.ci_register import register_tpu_ci

register_tpu_ci(est_time=800, suite="nightly-tpu-4-v7", nightly=True, chips=4)

assert "jax" not in sys.modules
os.environ["JAX_PLATFORMS"] = "tpu"

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import Mesh, NamedSharding
from jax.sharding import PartitionSpec as P

from sglang.test.test_utils import CustomTestCase

TP, PS, MAX_LEN = 8, 128, 8192
F8 = jnp.float8_e4m3fn


def _spec():
    path = os.path.join(
        os.path.dirname(__file__),
        "../../unit/hardware_backend/tpu/test_glm_flash_megakernel_config.py",
    )
    mod_spec = importlib.util.spec_from_file_location("_mk_config_test", path)
    mod = importlib.util.module_from_spec(mod_spec)
    mod_spec.loader.exec_module(mod)
    return mod._spec()


class _Harness:
    def __init__(self, n_layers=4, distinct_moe=1, max_len=None):
        self.n_layers, self.distinct_moe = n_layers, distinct_moe
        self.max_len = MAX_LEN if max_len is None else max_len
        from sglang_tpu.megakernels.glm_flash_megakernel.build import slab_maps
        from sglang_tpu.megakernels.glm_flash_megakernel.kernel import decode as D
        from sglang_tpu.megakernels.glm_flash_megakernel.kernel import pools as PL
        from sglang_tpu.megakernels.glm_flash_megakernel.kernel import runner as R
        from sglang_tpu.megakernels.glm_flash_megakernel.layout import KernelLayout

        self.D, self.PL, self.R = D, PL, R
        self.spec = _spec()
        self.layout = KernelLayout(self.spec, TP)
        self.maps = slab_maps(self.spec)
        self.mesh = Mesh(np.array(jax.devices()[:TP]), (D.AXIS,))
        self.pages = 1 + 6 * (self.max_len // PS)
        self.pools = self._pool_values()
        self.weights = None
        self.slots = None
        self.unroll = False
        self.cp = True
        self.extra = {}

    def cfg(self, q, b, shards):
        cfg = self.D.KernelConfig(
            max_len=self.max_len,
            n_query=q,
            n_req=b,
            n_layers=self.n_layers,
            embed_2d=True,
            km_tile=256,
            context_parallel=self.cp or shards > 1,
            mla_shards=shards,
            unroll_periods=self.unroll,
            **self.extra,
        )
        if self.slots is None:
            return cfg
        return dataclasses.replace(cfg, slots=self.slots, km_slots=self.slots)

    def _pool_values(self):
        s, rng = self.spec, np.random.default_rng(1)
        kp, idh, PL = s.index_kpool, s.index_head_dim, self.PL
        n_dsa, n_kda = len(s.dsa_layers), len(s.kda_layers)
        hkda, dh, qsh = s.linear_num_heads // TP, s.linear_head_dim, s.kda_qkv_dim // TP

        def f8bytes(shape):
            v = jnp.asarray(rng.standard_normal(shape, dtype=np.float32)).astype(F8)
            return np.asarray(jax.lax.bitcast_convert_type(v, jnp.uint8))

        nope = [f8bytes((self.pages, PS, 4, 128))] * n_dsa
        raw = [
            (0.5 * rng.standard_normal((self.pages, PS, 2 * idh), np.float32)).astype(
                jnp.bfloat16
            )
        ] * n_dsa
        keys = jnp.asarray(
            rng.standard_normal((self.pages * PS // kp, idh), np.float32)
        )
        rec = np.asarray(PL.pool_records(keys, PL.record_bytes(idh)))
        rec = [rec.reshape(self.pages, PS // kp // 4, 4, PL.record_bytes(idh))] * n_dsa
        tmp = [0.05 * rng.standard_normal((40, hkda * TP, dh, dh), np.float32)] * n_kda
        cnv = [
            0.1
            * rng.standard_normal(
                (40, s.linear_conv_kernel_dim - 1, 1, 3 * qsh * TP), np.float32
            )
        ] * n_kda
        return dict(nope=nope, raw=raw, records=rec, temporal=tmp, conv=cnv)

    def _weights(self, run, cfg):
        D, R, s = self.D, self.R, self.spec
        H, tp = s.hidden_size, TP
        n_dsa, n_kda = len(s.dsa_layers), len(s.kda_layers)
        n_moe = sum(t == "sparse" for t in s.mlp_layer_types)
        nh, qsh = s.num_attention_heads // tp, s.kda_qkv_dim // tp
        hkda, dh = s.linear_num_heads // tp, s.linear_head_dim
        idh, kvl = s.index_head_dim, s.kv_lora_rank
        moesh, ffnsh = s.moe_intermediate_size // tp, s.intermediate_size // tp
        ql, qk, vd, L = s.q_lora_rank, s.qk_head_dim, s.v_head_dim, s.num_hidden_layers
        rows8, cols = 2 * H, cfg.km_cols
        sds = jax.ShapeDtypeStruct
        pk = lambda w, rows: jax.eval_shape(
            lambda: D.pack_kmajor(jnp.zeros(w.shape, w.dtype), rows, cols)
        )
        shapes = {
            "embed_tokens": sds((s.vocab_size, H // tp), jnp.bfloat16),
            "lm_head": pk(sds((1, self.layout.vocab_padded // tp, H), jnp.bfloat16), H),
            "final_norm": sds((1, H), jnp.bfloat16),
            "smalls": sds((L + 1, self.layout.small_rows(), H), jnp.bfloat16),
            "smalls_f32": sds((L + 1, 1, H), jnp.float32),
            "kda_qkv": pk(sds((n_kda, 3 * qsh, H), F8), rows8),
            "kda_o": pk(sds((n_kda, H, qsh), F8), rows8),
            "kda_fg_b": sds((n_kda, 2 * qsh, dh), jnp.bfloat16),
            "kda_dt_bias": sds((n_kda, 1, qsh), jnp.float32),
            "kda_conv": sds(
                (n_kda, s.linear_conv_kernel_dim, 1, 3 * qsh), jnp.bfloat16
            ),
            "kda_b": sds((n_kda, hkda, H), jnp.bfloat16),
            "kda_a_log": sds((n_kda, 1, hkda), jnp.float32),
            "kda_scale": sds((n_kda, 1, 3 * qsh + H), jnp.float32),
            "dsa_qakv": pk(sds((n_dsa, ql + kvl, H), F8), rows8),
            "dsa_q_b": pk(sds((n_dsa, nh * qk, ql), F8), rows8),
            "dsa_kv_b": sds((n_dsa, nh * (qk + vd), kvl), jnp.bfloat16),
            "dsa_o": pk(sds((n_dsa, H, nh * vd), F8), rows8),
            "dsa_scale": sds((n_dsa, 1, D.proj_scale_cols(s, tp)), jnp.float32),
            "indexer_wq_b": pk(
                sds((n_dsa, s.index_n_heads * idh, ql), jnp.bfloat16), H
            ),
            "moe_router": sds((n_moe, s.n_routed_experts, H), jnp.bfloat16),
            "expert_gate_up": sds((s.n_routed_experts, H, 2 * moesh), F8),
            "expert_gate_up_scale": sds(
                (n_moe * s.n_routed_experts, 2 * moesh), jnp.float32
            ),
            "expert_down": sds((s.n_routed_experts, moesh, H), F8),
            "expert_down_scale": sds((n_moe * s.n_routed_experts, H), jnp.float32),
            "shared_gate_up": sds((n_moe, H, 2 * moesh), F8),
            "shared_gate_up_scale": sds((n_moe, 2 * moesh), jnp.float32),
            "shared_down": sds((n_moe, moesh, H), F8),
            "shared_down_scale": sds((n_moe, H), jnp.float32),
            "dense_gate_up": pk(sds((3, 2 * ffnsh, H), F8), rows8),
            "dense_down": pk(sds((3, H, ffnsh), F8), rows8),
            "dense_scale": sds((3, 1, D.proj_scale_cols(s, tp)), jnp.float32),
        }
        scale = {"embed_tokens": 1.0, "smalls": 0.1, "final_norm": 1.0, "kda_conv": 0.2}

        def rand(i, name, x, spec_):
            shape = tuple(
                d * (tp if p == D.AXIS else 1)
                for d, p in zip(x.shape, tuple(spec_) + (None,) * 8)
            )
            key = jax.random.PRNGKey(i)

            def f():
                v = jax.random.normal(key, shape, jnp.float32)
                if x.dtype == F8:
                    return v.astype(F8)
                if name == "dsa_scale":
                    # q_a / kv_a is a replicated weight: its scales match on every rank,
                    # as in serving (else each rank selects from different scores).
                    wq = D.dsa_scale_widths(s, tp)[0]
                    g = v.reshape(shape[:-1] + (tp, shape[-1] // tp))
                    rep = jnp.broadcast_to(g[..., :1, :wq], g[..., :wq].shape)
                    v = g.at[..., :wq].set(rep).reshape(shape)
                if "scale" in name:
                    return (0.015 * (1 + 0.1 * v)).astype(x.dtype)
                return (scale.get(name, 0.05) * v).astype(x.dtype)

            return jax.jit(f, out_shardings=NamedSharding(self.mesh, spec_))()

        out = {}
        for i, (name, x) in enumerate(shapes.items()):
            if name in R.EXPERT_LISTS:
                # The first distinct_moe MoE layers differ; the rest repeat the last.
                d = [
                    rand(i + 1000 * j, name, x, run.wspec[name][0])
                    for j in range(self.distinct_moe)
                ]
                out[name] = d + [d[-1]] * (n_moe - len(d))
            else:
                out[name] = rand(i, name, x, run.wspec[name])
        return out

    @staticmethod
    def _shares(x, sh, devs, shards):
        sub = x.shape[1] // shards
        return jax.make_array_from_single_device_arrays(
            (x.shape[0], sub) + x.shape[2:],
            sh,
            [
                jax.device_put(np.ascontiguousarray(x[:, r * sub : (r + 1) * sub]), d)
                for r, d in enumerate(devs)
            ],
        )

    def run(self, q, b, shards, positions, tokens):
        D, R = self.D, self.R
        cfg = self.cfg(q, b, shards)
        run = R.make_decode(self.spec, self.layout, *self.maps, self.mesh, cfg)
        if self.weights is None:
            self.weights = self._weights(run, cfg)
        devs = self.mesh.devices.reshape(-1)
        pools = {}
        for n, arrs in self.pools.items():
            sh = NamedSharding(self.mesh, run.pspec[n][0])
            # Rank r holds the r-th share of every page: the latent cache, split index keys.
            if shards > 1 and (
                n == "nope" or (n == "records" and cfg.index_shards > 1)
            ):
                pools[n] = [self._shares(x, sh, devs, shards) for x in arrs]
            else:
                pools[n] = [jax.device_put(jnp.asarray(x), sh) for x in arrs]
        pps = cfg.pages_per_seq
        perm = np.random.default_rng(2).permutation(np.arange(1, self.pages))
        tab = perm[: b * pps].astype(np.int32)
        small = NamedSharding(self.mesh, P())
        scal = [
            jnp.asarray(tokens[:b, :q].reshape(-1), jnp.int32),
            jnp.asarray(positions[:b], jnp.int32),
            jnp.asarray([b] + [0] * 7, jnp.int32),
            jnp.asarray(tab),
            jnp.arange(1, b + 1, dtype=jnp.int32),
            jnp.arange(16, 16 + b * q, dtype=jnp.int32),
            jnp.full((len(self.spec.dsa_layers),), 0.5, jnp.float32),
        ]
        scal = [jax.device_put(x, small) for x in scal]
        init = jax.device_put(
            jnp.zeros(
                (cfg.rows * self.spec.hc_mult, self.spec.hidden_size), jnp.bfloat16
            ),
            NamedSharding(self.mesh, P(None, None)),
        )
        role = jax.device_put(
            jnp.arange(TP, dtype=jnp.int32), NamedSharding(self.mesh, P(D.AXIS))
        )
        out = jax.block_until_ready(
            jax.jit(run.shard)(*scal, init, self.weights, pools, role)
        )
        logits, new = out[0], out[4]
        # The kernels write the nope rows and KDA checkpoints into the input pools.
        new = {**pools, **new}
        self.last_pools = new
        nope = [
            np.asarray(s.data)
            for s in sorted(
                new["nope"][0].addressable_shards, key=lambda s: s.device.id
            )
        ]
        rows = [
            (
                int(tab.reshape(b, pps)[i, (positions[i] + j) // PS]),
                (positions[i] + j) % PS,
            )
            for i in range(b)
            for j in range(q)
        ]
        return np.asarray(logits, np.float32), nope, rows


@unittest.skipIf(len(jax.devices()) < TP, "needs 8 TPU devices")
class TestGlmFlashMegakernelSplit(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        cls.h = _Harness()
        rng = np.random.default_rng(7)
        cls.tokens = rng.integers(1000, 150000, size=(6, 16))
        # Sparse (> 2048 tokens of history); rows cross a page and a share boundary.
        cls.positions = [5000 + 70, 4093, 6014, 3010, 3555, 5501]

    def _close(self, x, y):
        rel = np.mean(np.abs(x - y)) / np.mean(np.abs(y))
        self.assertTrue(np.isfinite(x).all())
        self.assertLess(rel, 1e-2)
        self.assertGreaterEqual(np.mean(x.argmax(-1) == y.argmax(-1)), 0.99)

    def _split_case(self, q, b):
        whole, nope_w, rows = self.h.run(q, b, 1, self.positions, self.tokens)
        split, nope_s, _ = self.h.run(q, b, TP, self.positions, self.tokens)
        self._close(split, whole)
        sub = PS // TP
        for r in range(TP):
            # Rank r keeps exactly its own copy of the rows at its offsets.
            np.testing.assert_array_equal(
                nope_s[r], nope_w[r][:, r * sub : (r + 1) * sub]
            )
        owners = {off // sub for _, off in rows}
        self.assertGreater(len(owners), 1)  # the step's rows span several ranks

    def test_split_matches_whole_pages(self):
        self._split_case(4, 2)

    def test_split_with_nine_query_rows(self):
        self._split_case(9, 1)

    def test_head_parallel_matches_context_parallel(self):
        try:
            for q, b in ((4, 2), (8, 1)):
                self.h.cp = True
                cp, nope_c, _ = self.h.run(q, b, 1, self.positions, self.tokens)
                self.h.cp = False
                hp, nope_h, _ = self.h.run(q, b, 1, self.positions, self.tokens)
                self._close(hp, cp)
                for r in range(TP):
                    np.testing.assert_array_equal(nope_h[r], nope_c[r])
        finally:
            self.h.cp = True

    def test_batched_dsa_matches_per_request(self):
        # Head-parallel DSA as served (2048-token scan tiles) vs per request: one request
        # past dense_tokens makes the step request-parallel (short ones attend dense pages,
        # long ones selected blocks); all short, each chip attends its heads batched.
        hp = dict(attn_tile=2048, rec_slots=8)
        mixed, short = [5000 + 70, 900, 6014, 3010], [900, 3010]
        try:
            self.h.cp = False
            for b, positions in ((2, mixed), (4, mixed), (2, short)):
                self.h.extra = dict(hp, dense_tokens=4096)
                ref, nope_r, _ = self.h.run(4, b, 1, positions, self.tokens)
                self.h.extra = dict(hp, dense_tokens=4096, dsa_batch=True)
                out, nope_o, _ = self.h.run(4, b, 1, positions, self.tokens)
                self._close(out, ref)
                for r in range(TP):
                    np.testing.assert_array_equal(nope_o[r], nope_r[r])
        finally:
            self.h.cp, self.h.extra = True, {}

    def test_split_index_keys_match_whole(self):
        try:
            whole, nope_w, _ = self.h.run(4, 2, TP, self.positions, self.tokens)
            rec_w = np.asarray(self.h.last_pools["records"][0])
            self.h.extra = dict(index_shards=TP)
            split, nope_s, _ = self.h.run(4, 2, TP, self.positions, self.tokens)
            rec_s = self.h.last_pools["records"][0].addressable_shards
            self._close(split, whole)
            for r in range(TP):
                np.testing.assert_array_equal(nope_s[r], nope_w[r])
            # Rank r keeps the records of the pools at its offsets: the whole pool's row r.
            for sd in rec_s:
                r = sd.device.id
                np.testing.assert_array_equal(np.asarray(sd.data), rec_w[:, r : r + 1])
            # Every request's top-k at once picks the same pools in the same order, also
            # at 6 requests (24 query rows) and scanning 4 record tiles per ring slot.
            for b in (2, 4, 6):
                self.h.extra = dict(index_shards=TP)
                one, _, _ = self.h.run(4, b, TP, self.positions, self.tokens)
                self.h.extra = dict(index_shards=TP, cp_batch_rows=16)
                all_, _, _ = self.h.run(4, b, TP, self.positions, self.tokens)
                np.testing.assert_array_equal(all_, one)
        finally:
            self.h.extra = {}

    def test_cp_batch_limit_straddled_by_chips(self):
        # 8 local rows per chip end at pool 8191: a 4-query step at 32765 gives chip 0
        # a 9th row, at 32876 every chip but 7. All chips must take one path, or hang.
        h = _Harness(max_len=65536)
        for positions in ([32765, 4093], [4093, 32876]):
            h.extra = dict(index_shards=TP)
            one, _, _ = h.run(4, 2, TP, positions, self.tokens)
            h.extra = dict(index_shards=TP, cp_batch_rows=8)
            all_, _, _ = h.run(4, 2, TP, positions, self.tokens)
            np.testing.assert_array_equal(all_, one)

    def test_cp_batch_holds_every_row(self):
        # The batched refs hold every local row of max_len: a 60000-token request (15 rows,
        # past the 4-row direct exchange) selects with the others, as one at a time.
        h = _Harness(max_len=65536)
        positions = [60000, 3000, 30001]
        h.extra = dict(index_shards=TP)
        one, _, _ = h.run(4, 3, TP, positions, self.tokens)
        h.extra = dict(index_shards=TP, cp_batch_rows=1 << 20)
        all_, _, _ = h.run(4, 3, TP, positions, self.tokens)
        np.testing.assert_array_equal(all_, one)

    def test_nine_rows_keep_the_first_four(self):
        four, _, _ = self.h.run(4, 1, TP, self.positions, self.tokens)
        nine, _, _ = self.h.run(9, 1, TP, self.positions, self.tokens)
        self._close(nine[:4], four)

    def test_ring_depth_keeps_the_step(self):
        try:
            for b in (2, 4):  # one request is schedule-sensitive in the base kernel too
                out = {}
                for slots in (4, 2):
                    self.h.slots = slots
                    out[slots], _, _ = self.h.run(4, b, TP, self.positions, self.tokens)
                np.testing.assert_array_equal(out[2], out[4])
        finally:
            self.h.slots = None

    def test_rolled_periods_pick_each_layers_experts(self):
        h = _Harness(n_layers=11, distinct_moe=8)  # 2 periods: 3 dense + 8 MoE layers
        for b in (2,):  # the harness's deep rings fit VMEM up to 8 rows
            out = {}
            for unroll in (True, False):
                h.unroll = unroll
                out[unroll], _, _ = h.run(4, b, TP, self.positions, self.tokens)
            np.testing.assert_array_equal(out[False], out[True])


if __name__ == "__main__":
    unittest.main()
