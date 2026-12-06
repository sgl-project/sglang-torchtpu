"""EP8/TP4 routed experts in the sibling-steal layout (kernels/expert_steal.py),
the two cores of a chip holding different expert groups with the same TP4
quarter.

Kernel rank ``r`` must hold what stock rank ``d = expert_directory(r)`` holds:
the experts the rank loader reads (decode and EP8 prefill, from pre-shard
directory ``d``), the routes the decode router gives it (bit for bit) and the
EP8 prefill's expert offset, while its dense shards stay its own. The decode
MoE's per-rank work then equals stock rank ``d``'s (the expert stream reads no
rank), and only the routed reduction changes: lane ``l`` of each host carries
stock lane ``LANE_ORDER[l]``'s partial, so each host's eight-lane FP32 sum adds
the same BF16 partials in that order."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from sglang.test.ci.ci_register import register_tpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang_tpu.k3_programs.kimi_k3.kernels import expert_steal as es
from sglang_tpu.k3_programs.kimi_k3.kernels import rank_loader

# Needs jax and torch_tpu, which the CPU runners do not install; the TPU unit
# stage's time budget is spent, so test_k3_programs_nightly.py runs it in the
# TPU nightly.
register_tpu_ci(
    est_time=120,
    suite="nightly-tpu-4-v7",
    nightly=True,
    disabled="runs in the TPU nightly through test_k3_programs_nightly.py",
)

RANKS, LOCAL, LAYERS = 32, 112, 3
# Kernel rank 8h + l holds stock rank 8h + LANE_ORDER[l]'s experts.
LANE_ORDER = (0, 4, 1, 5, 2, 6, 3, 7)


class TestStealLayout(CustomTestCase):
    def test_chip_cores_hold_different_groups(self):
        quarters = {}
        for rank in range(RANKS):
            group, quarter = es.expert_group(rank), es.expert_quarter(rank)
            directory = es.expert_directory(rank)
            # Pre-shard directory d holds group d // 4, quarter d % 4.
            self.assertEqual((directory // 4, directory % 4), (group, quarter))
            self.assertEqual(directory, 8 * (rank // 8) + LANE_ORDER[rank % 8])
            # The chip's other core: the paired group, the same quarter.
            self.assertEqual(es.expert_group(rank ^ 1), group ^ 1)
            self.assertEqual(es.expert_quarter(rank ^ 1), quarter)
            quarters.setdefault(group, []).append(quarter)
            self.assertEqual(es.expert_group(rank, False), rank // 4)
            self.assertEqual(es.expert_quarter(rank, False), rank % 4)
        self.assertEqual(sorted(quarters), list(range(8)))
        for held in quarters.values():
            self.assertEqual(sorted(held), [0, 1, 2, 3])

    def test_owned_expert_group(self):
        for rank in range(RANKS):
            self.assertEqual(
                es.owned_expert_group(rank, 4, True), es.expert_group(rank)
            )
            self.assertEqual(es.owned_expert_group(rank, 4, False), rank // 4)
            for expert_tensor_parallel in (1, 2):  # EP32, EP16: no remap
                for steal in (False, True):
                    self.assertEqual(
                        es.owned_expert_group(rank, expert_tensor_parallel, steal),
                        rank // expert_tensor_parallel,
                    )


DENSE = (
    rank_loader.PREFILL_IO
    + rank_loader.PREFILL_COMMON
    + rank_loader.PREFILL_KDA
    + rank_loader.PREFILL_MLA
    + rank_loader.PREFILL_MOE_DENSE
)
# [MoE layers, local experts, ...], dtype, files.
EXPERTS = {
    "expert_gu": ((LAYERS - 1, LOCAL, 2, 8), np.uint32, 2),
    "expert_gus": ((LAYERS - 1, LOCAL, 1, 8), np.uint8, 1),
    "expert_down": ((LAYERS - 1, LOCAL, 1, 8), np.uint32, 2),
    "expert_ds": ((LAYERS - 1, LOCAL, 1, 8), np.uint8, 1),
}
CACHE = (
    "latent_down",
    "latent_up",
    "shared_gu_0",
    "shared_gu_1",
    "shared_down_0",
    "shared_down_1",
)


def _tags(group, quarter):
    """[MoE layers, local experts] uint32: global expert id, TP4 quarter and
    MoE layer, packed."""
    ids = np.arange(LOCAL, dtype=np.uint32) + LOCAL * group
    layers = np.arange(LAYERS - 1, dtype=np.uint32)[:, None]
    return ids[None] << 8 | np.uint32(quarter) << 4 | layers


def _write_preshard(root):
    """32 pre-shard rank directories (directory d: experts of group d // 4,
    quarter d % 4; dense values naming d) and a projection cache."""
    rng = np.random.default_rng(0)
    for directory in range(RANKS):
        path = root / f"rank{directory:02d}"
        path.mkdir()
        families, offset = {}, 0
        with open(path / "dense.bin", "wb") as dense:
            for i, name in enumerate(DENSE):
                width = 768 if name in ("k_o", "m_o") else 4
                value = np.full((2, width), 1000 * directory + i, np.float32)
                dense.write(value.tobytes())
                families[name] = {
                    "file": "dense.bin",
                    "offset": offset,
                    "shape": list(value.shape),
                    "dtype": "float32",
                }
                offset += value.nbytes
        for name, (shape, dtype, files) in EXPERTS.items():
            if dtype == np.uint32:
                tags = _tags(directory // 4, directory % 4)
                value = np.broadcast_to(tags[:, :, None, None], shape) + (
                    name == "expert_down"
                )
            else:
                value = rng.integers(0, 256, shape, dtype=np.uint8)
            spans = [
                (k * shape[0] // files, (k + 1) * shape[0] // files)
                for k in range(files)
            ]
            names = (
                [f"{name}_{k}.bin" for k in range(files)]
                if files > 1
                else [f"{name}.bin"]
            )
            for filename, (lo, hi) in zip(names, spans):
                np.ascontiguousarray(value[lo:hi]).tofile(path / filename)
            families[name] = {
                "files": names,
                "layer_ranges": [list(span) for span in spans],
                "shape": list(shape),
                "dtype": np.dtype(dtype).name,
            }
        (path / "index.json").write_text(
            json.dumps({"rank": directory, "layers": LAYERS, "families": families})
        )
    cache = root / "prefill-sp-cache"
    cache.mkdir()
    layout = {}
    for i, name in enumerate(CACHE):
        np.full((2, 4), i, np.float32).tofile(cache / f"{name}.bin")
        layout[name] = {"file": f"{name}.bin", "shape": [2, 4], "dtype": "float32"}
    (cache / "layout.json").write_text(
        json.dumps({"layers": LAYERS, "families": layout})
    )


def _arrays(iterator):
    """``{(group, family): array}`` from a rank-loader iterator, per-file
    expert parts (``family@index/count``) joined in layer order."""
    arrays, parts = {}, {}
    for group, name, array in iterator:
        family, _, part = name.partition("@")
        if part:
            parts.setdefault((group, family), {})[int(part.split("/")[0])] = array
        else:
            arrays[(group, family)] = np.asarray(array)
    for key, pieces in parts.items():
        arrays[key] = np.concatenate([pieces[i] for i in sorted(pieces)])
    return arrays


class TestLoaderAgreesWithOwnership(CustomTestCase):
    """The rank loader's expert jobs (``rank_loader._experts_at``) on a small
    pre-shard: every rank's experts are those of pre-shard directory
    ``expert_directory(rank)`` (the group the decode router assigns the rank,
    and its quarter)."""

    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls._tmp.name)
        _write_preshard(cls.root)

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def test_loader_and_ownership_agree_for_every_rank(self):
        for rank in range(RANKS):
            case = dict(rank=rank)
            rank_dir = rank_loader.RankDir(self.root, rank, LAYERS)
            moved = _arrays(
                ("decode", label, read())
                for label, _, read in rank_loader._experts_at(
                    self.root, rank, LAYERS, rank_dir, 8, True
                )
            )
            group_name = "decode"
            group = es.owned_expert_group(rank, 4, True)
            self.assertEqual(es.expert_directory(rank) // 4, group, case)
            tags = _tags(group, es.expert_quarter(rank))
            gate_up = moved[(group_name, "expert_gu")]
            down = moved[(group_name, "expert_down")]
            for family, tagged in ((gate_up, tags), (down, tags + 1)):
                np.testing.assert_array_equal(
                    family,
                    np.broadcast_to(tagged[..., None, None], family.shape),
                )
            first_expert = es.owned_expert_group(rank, 32 * LOCAL // 896, True) * LOCAL
            self.assertEqual(int(gate_up[0, 0, 0, 0]) >> 8, first_expert, case)


if __name__ == "__main__":
    unittest.main()
