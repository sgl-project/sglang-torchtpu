"""SGLANG_TPU_DSV41_ENGRAM_SPLIT_CUT boot guards (CPU, no TPU): layer 0 in HBM,
the cut layer (the last Engram layer) on the host, the device history.

- check_mode / check_mode_from_env: the device history is admitted with
  SGLANG_TPU_DSV41_ENGRAM_HBM=first only with SPLIT_CUT, and still needs
  DEVICE_HASH; without SPLIT_CUT every existing refusal holds.
- release_host_tables: with SPLIT_CUT + the device history and only the last
  layer on the host, only the HBM layers' tables are released (pages freed,
  marked); the cut layer's table stays mapped, its pages resident and its
  embedding unmarked, so the split's staging can read it. Every other layout
  (SPLIT_CUT off, the history off, a host layer that is not the last one)
  still refuses before anything is released.
- engram_host._split_stages (where the history attaches) admits the cut-layer
  layout with RELEASE_HOST_TABLES on.
"""

import contextlib
import mmap
import os
import sys
from types import SimpleNamespace

import pytest
import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang_tpu.envs import envs as tpu_envs

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


class _Group:
    def __init__(self):
        self.barriers = 0

    def barrier(self):
        self.barriers += 1


def _host_table(nbytes):
    fd = os.memfd_create("engram_split_guard_test", 0)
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


def _embeddings(nbytes=1 << 20, indices=(0, 1)):
    return {i: SimpleNamespace(host_table=_host_table(nbytes)) for i in indices}


@contextlib.contextmanager
def _env(**flags):
    names = {
        "split": tpu_envs.SGLANG_TPU_DSV41_ENGRAM_SPLIT_CUT,
        "history": tpu_envs.SGLANG_TPU_DSV41_ENGRAM_HBM_DEVICE_HISTORY,
        "release": tpu_envs.SGLANG_TPU_DSV41_ENGRAM_HBM_RELEASE_HOST_TABLES,
        "device_hash": tpu_envs.SGLANG_TPU_DSV41_ENGRAM_HBM_DEVICE_HASH,
    }
    with contextlib.ExitStack() as stack:
        for key, value in flags.items():
            if key == "mode":
                stack.enter_context(
                    tpu_envs.SGLANG_TPU_DSV41_ENGRAM_HBM.override(value)
                )
            else:
                stack.enter_context(names[key].override(value))
        yield


def _resident(table) -> bool:
    return os.fstat(table.fd).st_blocks > 0


# check_mode ------------------------------------------------------------------


def test_check_mode_admits_first_with_history_only_under_split_cut():
    from sglang_tpu.models.deepseek_v41 import engram_hbm

    # Without SPLIT_CUT: unchanged refusals.
    with pytest.raises(ValueError, match="ENGRAM_HBM=all"):
        engram_hbm.check_mode(mode="first", device_hash=True, device_history=True)
    with pytest.raises(ValueError, match="ENGRAM_HBM=all"):
        engram_hbm.check_mode(
            mode="off", device_hash=True, device_history=True, split_cut=True
        )
    with pytest.raises(ValueError, match="DEVICE_HASH"):
        engram_hbm.check_mode(mode="all", device_hash=False)
    engram_hbm.check_mode(
        mode="first", device_hash=False
    )  # host-hashed first: as before
    engram_hbm.check_mode(mode="all", device_hash=True, device_history=True)
    # With SPLIT_CUT: "first" + the history is admitted, and needs DEVICE_HASH.
    engram_hbm.check_mode(
        mode="first", device_hash=True, device_history=True, split_cut=True
    )
    with pytest.raises(ValueError, match="DEVICE_HASH"):
        engram_hbm.check_mode(
            mode="first", device_hash=False, device_history=True, split_cut=True
        )
    # SPLIT_CUT alone changes nothing for "first" without the history.
    engram_hbm.check_mode(mode="first", device_hash=False, split_cut=True)


def test_check_mode_from_env_reads_split_cut():
    from sglang_tpu.models.deepseek_v41 import engram_hbm

    with _env(mode="first", history=True, device_hash=True, split=False):
        with pytest.raises(ValueError, match="ENGRAM_HBM=all"):
            engram_hbm.check_mode_from_env()
    with _env(mode="first", history=True, device_hash=True, split=True):
        assert engram_hbm.check_mode_from_env() == "first"
    with _env(mode="first", history=True, device_hash=False, split=True):
        with pytest.raises(ValueError, match="DEVICE_HASH"):
            engram_hbm.check_mode_from_env()


# release_host_tables ---------------------------------------------------------


def test_split_release_frees_only_the_hbm_layer_and_keeps_the_cut_layer():
    from sglang_tpu.models.deepseek_v41 import engram_hbm

    nbytes = 1 << 20
    embs = _embeddings(nbytes)
    with _env(release=True, history=True, split=True):
        assert engram_hbm.release_host_tables(embs, (0,)) == nbytes
    # Layer 0 (HBM): pages freed, mapping valid, marked released.
    assert embs[0].tpu_host_released is True
    assert not _resident(embs[0].host_table)
    assert embs[0].host_table.bytes[7].item() == 0
    assert embs[0].host_table.group.barriers == 1
    # Layer 1 (the cut layer): untouched, resident, readable, not marked.
    assert getattr(embs[1], "tpu_host_released", False) is False
    assert _resident(embs[1].host_table)
    assert embs[1].host_table.bytes[7].item() == 7
    assert embs[1].host_table.group.barriers == 0


@pytest.mark.parametrize(
    "flags, hbm, match",
    [
        # SPLIT_CUT off: a host layer refuses as before.
        (dict(split=False, history=True), (0,), "every Engram layer in HBM"),
        # The history off: the split layout is not admitted (refused before release).
        (dict(split=True, history=False), (0,), "every Engram layer in HBM"),
        # The host layer is not the last one.
        (dict(split=True, history=True), (1,), "every Engram layer in HBM"),
        # No HBM layer at all: two host layers.
        (dict(split=True, history=True), (), "every Engram layer in HBM"),
    ],
)
def test_split_release_refuses_other_layouts_before_releasing(flags, hbm, match):
    from sglang_tpu.models.deepseek_v41 import engram_hbm

    embs = _embeddings()
    with _env(release=True, **flags):
        with pytest.raises(ValueError, match=match):
            engram_hbm.release_host_tables(embs, hbm)
    for e in embs.values():
        assert _resident(e.host_table)
        assert getattr(e, "tpu_host_released", False) is False
        assert e.host_table.group.barriers == 0


def test_all_in_hbm_release_unchanged_with_split_cut_on():
    from sglang_tpu.models.deepseek_v41 import engram_hbm

    nbytes = 1 << 20
    embs = _embeddings(nbytes)
    with _env(release=True, history=True, split=True):
        assert engram_hbm.release_host_tables(embs, (0, 1)) == 2 * nbytes
    assert all(e.tpu_host_released is True for e in embs.values())
    assert not any(_resident(e.host_table) for e in embs.values())


def test_release_env_off_releases_nothing_in_split_layout():
    from sglang_tpu.models.deepseek_v41 import engram_hbm

    embs = _embeddings()
    with _env(release=False, history=True, split=True):
        assert engram_hbm.release_host_tables(embs, (0,)) == 0
    assert all(_resident(e.host_table) for e in embs.values())


def test_released_cut_layer_would_be_refused_by_staging_but_is_never_released():
    """The staging precondition (the cut layer's table never released) holds
    after a split release: staged_lookup on the cut layer does not raise."""
    from sglang_tpu.models.deepseek_v41 import engram_hbm

    embs = _embeddings()
    with _env(release=True, history=True, split=True):
        engram_hbm.release_host_tables(embs, (0,))
    assert not getattr(embs[max(embs)], "tpu_host_released", False)


# _split_stages ---------------------------------------------------------------


def test_split_stages_admits_the_cut_layer_with_release_on():
    from sglang_tpu.models.deepseek_v41 import engram_host

    embeddings = [(0, object()), (1, object())]
    with _env(split=True, release=True):
        assert engram_host._split_stages(frozenset({1}), embeddings)
        assert not engram_host._split_stages(frozenset({0}), embeddings)
    with _env(split=False, release=True):
        assert not engram_host._split_stages(frozenset({1}), embeddings)


# check_split_compile -----------------------------------------------------------


@pytest.mark.parametrize(
    "graph, ok",
    [
        (SimpleNamespace(enable_torch_compile=True, tpu_compile_tracer="direct"), True),
        (
            SimpleNamespace(enable_torch_compile=True, tpu_compile_tracer="dynamo"),
            False,
        ),
        (
            SimpleNamespace(enable_torch_compile=False, tpu_compile_tracer="direct"),
            False,
        ),
        (SimpleNamespace(), False),
    ],
)
def test_split_host_layer_needs_the_direct_tracer(graph, ok):
    from sglang_tpu.models.deepseek_v41 import engram_hbm

    with _env(mode="first", history=True, split=True):
        if ok:
            engram_hbm.check_split_compile(graph)
        else:
            with pytest.raises(ValueError, match="direct"):
                engram_hbm.check_split_compile(graph)


@pytest.mark.parametrize(
    "flags",
    [
        dict(mode="first", history=True, split=False),
        dict(mode="all", history=True, split=True),
        dict(mode="first", history=False, split=True),
    ],
)
def test_direct_tracer_check_only_for_the_split_host_layout(flags):
    from sglang_tpu.models.deepseek_v41 import engram_hbm

    dynamo = SimpleNamespace(enable_torch_compile=True, tpu_compile_tracer="dynamo")
    with _env(**flags):
        engram_hbm.check_split_compile(dynamo)  # no refusal outside the layout


def test_prepare_engram_hbm_refuses_dynamo_before_any_upload(monkeypatch):
    """Through the public entry: the refusal comes before _parallel_ranks /
    the upload / the release."""
    from sglang_tpu.models.deepseek_v41 import engram_hbm

    touched = []
    monkeypatch.setattr(engram_hbm, "_parallel_ranks", lambda: touched.append(1))
    import sglang.srt.runtime_context as rc

    monkeypatch.setattr(
        rc,
        "get_exec",
        lambda: SimpleNamespace(
            graph=SimpleNamespace(
                enable_torch_compile=True, tpu_compile_tracer="dynamo"
            )
        ),
    )
    with _env(mode="first", history=True, device_hash=True, split=True):
        with pytest.raises(ValueError, match="direct"):
            engram_hbm.prepare_engram_hbm(SimpleNamespace())
    assert touched == []


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
