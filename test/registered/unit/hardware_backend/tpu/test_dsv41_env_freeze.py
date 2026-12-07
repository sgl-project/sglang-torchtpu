# SPDX-License-Identifier: Apache-2.0
"""CPU tests: SGLANG_TPU_DSV41_FREEZE_ENV_READS serves EnvField reads from a memo
validated against the os.environ value object (sglang_tpu/env_freeze.py).

- off: install wraps nothing and no field gets an instance get;
- freeze point: only after the scheduler's handle_freeze_gc (post warmup);
- every field type (bool / int / float / str / tuple / JSON, aliases, callable
  and None defaults, unset, empty, malformed, set to None) returns what the
  class get returns, before and after env changes;
- every registry field equals the class get after freeze, under random values;
- runtime writers after freeze are seen: EnvField.set / override / clear,
  os.environ assignment / pop / setdefault / update, patch.dict,
  monkeypatch.setenv, a write-and-restore racing a fill, a replaced
  os.environ / mapping, class-get patches, and the non-test writers of frozen
  fields (serving_hook SGLANG_ENABLE_TORCH_COMPILE.set, tpu_platform MoE
  SparseCore .set, the K3 RELAX tuple .set, dp_replicas SGLANG_TPU_DP_SESSION_PORT
  setdefault; raiden conn's alias field SGLANG_RAIDEN_DYNAMIC_HOST_STAGING is
  excluded);
- thread-safety smoke;
- census: class-get parses per busy cycle through the real slot prepare +
  init_forward_metadata (Stage B) path and through the c4 relay-pad spec-worker
  world, off vs frozen, with identical outputs;
- a CPU microbench (``-k microbench -s``) of per-read and per-cycle cost.
"""

from __future__ import annotations

import collections
import contextlib
import os
import random
import statistics
import threading
import time
import timeit
import warnings
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from sglang.srt.environ import (
    EnvBool,
    EnvBoolWithAlias,
    EnvField,
    EnvFloat,
    EnvInt,
    EnvIntWithAlias,
    EnvJSON,
    EnvStr,
    EnvTuple,
    _DeprecatedEnvFallback,
)
from sglang.srt.environ import envs as core_envs
from sglang.test.ci.ci_register import register_tpu_ci
from sglang_tpu import env_freeze
from sglang_tpu.envs import TpuEnvs
from sglang_tpu.envs import envs as tpu_envs

register_tpu_ci(est_time=60, suite="stage-a-test-tpu-unit", chips=1)

FLAG = "SGLANG_TPU_DSV41_FREEZE_ENV_READS"


@pytest.fixture(autouse=True)
def _thawed():
    env_freeze.unfreeze()
    yield
    env_freeze.unfreeze()


_FIELD_NAMES = frozenset(TpuEnvs.names()) | frozenset(
    n for n, f in vars(type(core_envs)).items() if isinstance(f, EnvField)
)


@contextlib.contextmanager
def _counting_parses(key=lambda: None):
    """Count class-get executions (os.getenv + parse) of registry fields, by
    os.getenv calls: the frozen fast path never calls it. Patching EnvField.get
    instead would itself send every frozen read to the class get."""
    counts = collections.defaultdict(collections.Counter)
    orig = os.getenv

    def getenv(name, *args):
        if name in _FIELD_NAMES:
            counts[key()][name] += 1
        return orig(name, *args)

    with patch.object(os, "getenv", getenv):
        yield counts


# --------------------------------------------------------------------------
# Off / freeze point
# --------------------------------------------------------------------------


class _Scheduler:
    def __init__(self):
        self.seen_frozen = None

    def handle_freeze_gc(self, recv_req):
        self.seen_frozen = env_freeze.is_frozen(tpu_envs.SGLANG_TPU_DSV41_STAGEB_MEMO)
        return ("reply", recv_req)


def _fresh_scheduler_cls():
    return type("S", (_Scheduler,), {"handle_freeze_gc": _Scheduler.handle_freeze_gc})


def test_off_wraps_nothing():
    cls = _fresh_scheduler_cls()
    orig = cls.handle_freeze_gc
    with patch.dict(os.environ):
        os.environ.pop(FLAG, None)
        assert env_freeze.install(cls) is False
        with tpu_envs.SGLANG_TPU_DSV41_FREEZE_ENV_READS.override(False):
            assert env_freeze.install(cls) is False
    assert cls.handle_freeze_gc is orig
    s = cls()
    assert s.handle_freeze_gc("r") == ("reply", "r")
    assert not any(env_freeze.is_frozen(f) for f in env_freeze.frozen_fields())
    assert not any("get" in f.__dict__ for f in env_freeze.frozen_fields())


def test_freezes_only_after_handle_freeze_gc(caplog):
    cls = _fresh_scheduler_cls()
    with tpu_envs.SGLANG_TPU_DSV41_FREEZE_ENV_READS.override(True):
        assert env_freeze.install(cls) is True
        wrapped = cls.handle_freeze_gc
        assert env_freeze.install(cls) is True  # idempotent
        assert cls.handle_freeze_gc is wrapped
    # Installing (and later env reads before the freeze) freezes nothing.
    assert not any(env_freeze.is_frozen(f) for f in env_freeze.frozen_fields())
    s = cls()
    with caplog.at_level("INFO"):
        assert s.handle_freeze_gc("r") == ("reply", "r")
    assert s.seen_frozen is False  # the original ran first, unfrozen
    fields = [
        f
        for f in env_freeze.frozen_fields()
        if not isinstance(f, _DeprecatedEnvFallback)
    ]
    assert all(env_freeze.is_frozen(f) for f in fields)
    assert len(fields) > len(TpuEnvs.names()) - 5
    assert "site=env_freeze used=True why=post_warmup" in caplog.text
    # A second /freeze_gc re-freezes in place.
    s.handle_freeze_gc("r")
    assert all(env_freeze.is_frozen(f) for f in fields)
    assert env_freeze.is_frozen(core_envs.SGLANG_ENABLE_TORCH_COMPILE)


def test_apply_tpu_patches_installs_through_the_flag():
    from sglang_tpu import patches

    calls = []
    with patch.object(env_freeze, "install", lambda: calls.append(1)):
        patches._patch_env_freeze()
    assert calls == [1]


def test_unfreeze_restores_the_class_get():
    f = tpu_envs.SGLANG_TPU_DSV41_STAGEB_MEMO
    env_freeze.freeze([f])
    assert env_freeze.is_frozen(f)
    env_freeze.unfreeze()
    assert not env_freeze.is_frozen(f) and "get" not in f.__dict__


# --------------------------------------------------------------------------
# Every field type: frozen get == class get
# --------------------------------------------------------------------------


def _test_fields():
    EnvField._allow_set_name = True
    try:

        class Fields:
            RSIF6_B = EnvBool(False)
            RSIF6_B_NONE = EnvBool(None)
            RSIF6_B_CALL = EnvBool(lambda: os.getenv("RSIF6_DEP") == "x")
            RSIF6_I = EnvInt(3)
            RSIF6_I_NONE = EnvInt(None)
            RSIF6_F = EnvFloat(1.5)
            RSIF6_S = EnvStr("dflt")
            RSIF6_S_NONE = EnvStr(None)
            RSIF6_T = EnvTuple(())
            RSIF6_J = EnvJSON(None)
            RSIF6_BA = EnvBoolWithAlias(False, deprecated_name="RSIF6_BA_OLD")
            RSIF6_IA = EnvIntWithAlias(7, deprecated_name="RSIF6_IA_OLD")

    finally:
        EnvField._allow_set_name = False
    return {n: f for n, f in vars(Fields).items() if isinstance(f, EnvField)}


FIELDS = _test_fields()
VALUES = {
    "RSIF6_B": ["1", "0", "true", "No", "", "maybe", " 1"],
    "RSIF6_B_NONE": ["y", "garbage"],
    "RSIF6_B_CALL": ["1", "bad"],
    "RSIF6_I": ["42", "-1", "4.5", "", "x"],
    "RSIF6_I_NONE": ["0", "z"],
    "RSIF6_F": ["2.25", "1e3", "nan", "inf", "q", ""],
    "RSIF6_S": ["abc", "", "None", "ü-ß"],
    "RSIF6_S_NONE": ["v"],
    "RSIF6_T": ["a,b", " a , ,b ", "", ",", "('x', 'y')"],
    "RSIF6_J": ['{"a": 1}', "[1, 2]", ""],
    "RSIF6_BA": ["1", "0", "bad"],
    "RSIF6_IA": ["5", "bad"],
}
OTHER = {"RSIF6_DEP": ["x", "y"], "RSIF6_BA_OLD": ["1", "0"], "RSIF6_IA_OLD": ["9"]}


def _class_get(f):
    return type(f).get(f)


def _same(a, b):
    if isinstance(a, float) and isinstance(b, float) and a != a and b != b:
        return True  # nan
    return type(a) is type(b) and a == b


def _check_all(where):
    for name, f in FIELDS.items():
        with warnings.catch_warnings(record=True) as w_frozen:
            warnings.simplefilter("always")
            frozen = f.get()
        with warnings.catch_warnings(record=True) as w_class:
            warnings.simplefilter("always")
            expect = _class_get(f)
        assert _same(frozen, expect), (where, name, frozen, expect)
        # A malformed value keeps warning on every read, as the class get does.
        invalid = lambda ws: sum("Invalid value" in str(w.message) for w in ws)
        assert invalid(w_frozen) == invalid(w_class), (where, name)


@pytest.fixture
def _clean_test_env():
    names = list(FIELDS) + list(OTHER)
    with patch.dict(os.environ):
        for n in names:
            os.environ.pop(n, None)
        yield
    for f in FIELDS.values():
        f._set_to_none = False


def test_every_type_matches_the_class_get(_clean_test_env):
    env_freeze.freeze(FIELDS.values())
    for f in FIELDS.values():
        assert env_freeze.is_frozen(f) != isinstance(f, _DeprecatedEnvFallback)
    _check_all("unset")
    for name, values in {**VALUES, **OTHER}.items():
        for v in values:
            os.environ[name] = v
            _check_all(f"{name}={v!r}")
            _check_all(f"{name}={v!r} again")  # memo hit
        os.environ.pop(name)
        _check_all(f"{name} popped")
    # Re-freezing with values set (eager memos of set values).
    rng = random.Random(0)
    for _ in range(30):
        for name, values in {**VALUES, **OTHER}.items():
            if rng.random() < 0.3:
                os.environ.pop(name, None)
            else:
                os.environ[name] = rng.choice(values)
        env_freeze.freeze(FIELDS.values())
        _check_all("refrozen")


def test_set_none_and_clear(_clean_test_env):
    env_freeze.freeze(FIELDS.values())
    for name, f in FIELDS.items():
        f.set(None)
        assert f.get() is None and _class_get(f) is None, name
        f.clear()
        _check_all(f"{name} cleared")
        with f.override(None):
            assert f.get() is None, name
        _check_all(f"{name} after override(None)")


def test_values_kept_are_immutable(_clean_test_env):
    os.environ["RSIF6_J"] = '{"a": [1]}'
    env_freeze.freeze(FIELDS.values())
    a = FIELDS["RSIF6_J"].get()
    a["a"].append(2)  # the class get builds a new dict every call
    assert FIELDS["RSIF6_J"].get() == {"a": [1]}


def test_unknown_parser_is_never_memoized():
    calls = []

    class EnvStamp(EnvField):
        def parse(self, value):
            calls.append(value)
            return f"{value}:{len(calls)}"

    EnvField._allow_set_name = True
    try:

        class Fields:
            RSIF6_STAMP = EnvStamp("d")

    finally:
        EnvField._allow_set_name = False
    f = Fields.RSIF6_STAMP
    with patch.dict(os.environ, {"RSIF6_STAMP": "v"}):
        env_freeze.freeze([f])
        n = len(calls)
        assert [f.get() for _ in range(3)] == [f"v:{n + i}" for i in (1, 2, 3)]


def test_overridden_parse_or_default_resolution_is_never_memoized():
    class EnvFlip(EnvBool):
        def _resolve_default(self):
            return True

    EnvField._allow_set_name = True
    try:

        class Fields:
            RSIF6_FLIP = EnvFlip(False)
            RSIF6_INST = EnvInt(0)

    finally:
        EnvField._allow_set_name = False
    flip, inst = Fields.RSIF6_FLIP, Fields.RSIF6_INST
    counter = iter(range(1, 100))
    inst.parse = lambda value: next(counter)
    with patch.dict(os.environ, {"RSIF6_INST": "5"}):
        os.environ.pop("RSIF6_FLIP", None)
        env_freeze.freeze([flip, inst])
        assert flip.get() is True and flip.get() is True
        a, b = inst.get(), inst.get()
        assert b == a + 1


def test_every_registry_field_matches_after_freeze():
    fields = list(env_freeze.frozen_fields())
    samples = ["1", "0", "7", "2.5", "", "a,b", "bad", "None"]
    rng = random.Random(1)
    with patch.dict(os.environ), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        env_freeze.freeze()
        for f in fields:
            assert _same(f.get(), _class_get(f)), f.name
        for _round in range(3):
            for f in fields:
                if rng.random() < 0.5:
                    os.environ[f.name] = rng.choice(samples)
            for f in fields:
                assert _same(f.get(), _class_get(f)), (_round, f.name)


# --------------------------------------------------------------------------
# Runtime writers after freeze
# --------------------------------------------------------------------------


def test_generic_writers_after_freeze(monkeypatch):
    f = tpu_envs.SGLANG_TPU_DSV41_SLOT_TABLE_HOST_CHECK
    with patch.dict(os.environ):
        os.environ.pop(f.name, None)
        env_freeze.freeze()
        assert f.get() is False
        f.set(True)
        assert f.get() is True
        f.clear()
        assert f.get() is False
        with f.override(True):
            assert f.get() is True
            with f.override(False):
                assert f.get() is False
            assert f.get() is True
        assert f.get() is False
        os.environ[f.name] = "1"
        assert f.get() is True
        os.environ.pop(f.name)
        assert f.get() is False
        os.environ.setdefault(f.name, "yes")
        assert f.get() is True
        os.environ.update({f.name: "no"})
        assert f.get() is False
        del os.environ[f.name]
        assert f.get() is False
        with patch.dict(os.environ, {f.name: "1"}):
            assert f.get() is True
        assert f.get() is False
        os.environ[f.name] = "1"
        with patch.dict(os.environ, clear=True):
            assert f.get() is False
        assert f.get() is True
        monkeypatch.setenv(f.name, "0")
        assert f.get() is False
        monkeypatch.delenv(f.name)
        assert f.get() is False
        # Same text written again is a new value object: re-parsed, same value.
        os.environ[f.name] = "1"
        assert f.get() is True
        os.environ[f.name] = "1"
        assert f.get() is True


def test_serving_hook_torch_compile_set_after_freeze():
    """serving_hook: envs.SGLANG_ENABLE_TORCH_COMPILE.set("1"/"0")."""
    f = core_envs.SGLANG_ENABLE_TORCH_COMPILE
    with patch.dict(os.environ):
        env_freeze.freeze()
        assert env_freeze.is_frozen(f)
        for v, want in (("1", True), ("0", False), ("1", True)):
            f.set(v)
            assert f.get() is want
        with f.override(False):
            assert f.get() is False
        assert f.get() is True


def test_raiden_dynamic_host_staging_alias_after_freeze():
    """raiden conn: SGLANG_RAIDEN_DYNAMIC_HOST_STAGING (alias of
    TPU_RAIDEN_DYNAMIC_HOST_STAGING) read, .set back, and the alias written.
    Alias fields are excluded from the freeze."""
    f = tpu_envs.SGLANG_RAIDEN_DYNAMIC_HOST_STAGING
    with patch.dict(os.environ), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        os.environ.pop(f.name, None)
        os.environ.pop(f.deprecated_name, None)
        env_freeze.freeze()
        assert not env_freeze.is_frozen(f)
        default = _class_get(f)
        assert f.get() == default
        os.environ[f.deprecated_name] = "0" if default else "1"
        assert f.get() is (not default)  # the alias is honoured
        value = f.get()
        f.set(value)  # as conn.py does
        os.environ["TPU_RAIDEN_DYNAMIC_HOST_STAGING"] = "1" if value else "0"
        assert f.get() is value
        f.set(not value)
        assert f.get() is (not value)
        os.environ.pop(f.name)
        os.environ.pop(f.deprecated_name)
        assert f.get() == _class_get(f) == default


@pytest.mark.parametrize(
    "name, value",
    [
        ("SGLANG_TPU_FUSED_MOE_SC_GATHER", False),  # tpu_platform
        ("SGLANG_TPU_FORCE_MOE_GATHER_PERMUTE_WITH_SC_COMBINE", True),  # tpu_platform
        ("SGLANG_TPU_OPT_K3_MEGAKERNEL_RELAX", ("a", "b")),  # k3 server app
    ],
)
def test_platform_and_k3_set_after_freeze(name, value):
    f = getattr(tpu_envs, name)
    with patch.dict(os.environ):
        os.environ.pop(name, None)
        env_freeze.freeze()
        before = f.get()
        f.set(value)
        assert _same(f.get(), _class_get(f))
        assert f.get() != before
        f.clear()
        assert _same(f.get(), before)


def test_dp_session_port_setdefault_after_freeze():
    """dp_replicas: os.environ.setdefault / [] = str(port) for an EnvInt(None)."""
    f = tpu_envs.SGLANG_TPU_DP_SESSION_PORT
    with patch.dict(os.environ):
        os.environ.pop(f.name, None)
        env_freeze.freeze()
        assert f.get() is None
        os.environ.setdefault(f.name, "12345")
        assert f.get() == 12345
        os.environ[f.name] = "23456"
        assert f.get() == 23456


@pytest.mark.parametrize("start", [None, "0"])
def test_write_and_restore_during_a_fill_does_not_poison(start):
    """A writer sets "1" and restores the old value while a fill is between
    taking the stored value and running the class get (missing-key None and
    CPython's single-byte bytes objects are reused, so the restored value is the
    same object): the memo is derived from the value it holds."""
    f = tpu_envs.SGLANG_TPU_DSV41_SLOT_TABLE_HOST_CHECK
    orig = os.getenv
    state = {"armed": False, "raced": False}

    def restore():
        if start is None:
            os.environ.pop(f.name, None)
        else:
            os.environ[f.name] = start

    def racing_getenv(name, *args):
        if name == f.name and state["armed"] and not state["raced"]:
            state["raced"] = True
            os.environ[f.name] = "1"
            try:
                return orig(name, *args)
            finally:
                restore()
        return orig(name, *args)

    with patch.dict(os.environ), patch.object(os, "getenv", racing_getenv):
        os.environ[f.name] = "yes"
        env_freeze.freeze([f])
        restore()  # the next read misses and fills
        state["armed"] = True
        assert f.get() is True  # this read saw the writer's value
        assert state["raced"]
        assert f.get() is False and _class_get(f) is False
        assert f.get() is False


def test_replaced_environ_is_not_served_from_the_memo():
    f = tpu_envs.SGLANG_TPU_DSV41_SLOT_TABLE_HOST_CHECK
    with patch.dict(os.environ, {f.name: "0"}):
        env_freeze.freeze([f])
        assert f.get() is False
        with patch.object(os.environ, "_data", {os.environ.encodekey(f.name): b"1"}):
            assert f.get() is True
        assert f.get() is False
        with patch.object(os, "environ", {f.name: "1"}):
            assert f.get() is True
        assert f.get() is False


def test_environ_replaced_mid_fill_uses_the_captured_environ():
    """os.environ replaced by a plain dict after a read passed the guards: the
    fill derives from the environ whose mapping it validated."""
    f = tpu_envs.SGLANG_TPU_DSV41_SLOT_TABLE_HOST_CHECK
    real_derive = env_freeze._derive
    replaced = {"done": False}

    with patch.dict(os.environ, {f.name: "0"}):
        env_freeze.freeze([f])
        os.environ[f.name] = "1"  # the next read misses and fills
        stack = contextlib.ExitStack()

        def derive(field, environ, raw, flag):
            if not replaced["done"]:
                replaced["done"] = True
                stack.enter_context(patch.object(os, "environ", {f.name: "0"}))
            return real_derive(field, environ, raw, flag)

        with stack, patch.object(env_freeze, "_derive", derive):
            assert f.get() is False  # this read's class get saw the dict
        assert replaced["done"]
        assert f.get() is True and _class_get(f) is True


def test_freeze_keeps_an_instance_level_get_patch():
    f = tpu_envs.SGLANG_TPU_DSV41_SLOT_TABLE_HOST_CHECK
    with patch.dict(os.environ, {f.name: "0"}):
        with patch.object(f, "get", lambda: "mock"):
            frozen, _ = env_freeze.freeze([f])
            assert frozen == 0 and not env_freeze.is_frozen(f)
            assert f.get() == "mock"
            env_freeze.unfreeze()
            assert f.get() == "mock"
        assert "get" not in f.__dict__ and f.get() is False
        env_freeze.freeze([f])
        assert env_freeze.is_frozen(f) and f.get() is False


def test_class_get_patches_are_honoured():
    f = tpu_envs.SGLANG_TPU_DSV41_SLOT_TABLE_HOST_CHECK
    with patch.dict(os.environ, {f.name: "0"}):
        env_freeze.freeze([f])
        assert f.get() is False
        with patch.object(EnvField, "get", lambda self: "patched"):
            assert f.get() == "patched"
        assert f.get() is False  # nothing the patch returned was kept
        os.environ[f.name] = "1"
        with patch.object(EnvField, "get", lambda self: "patched"):
            assert f.get() == "patched"  # a miss under the patch keeps nothing
        assert f.get() is True


def test_alias_fields_keep_the_class_get():
    alias = tpu_envs.SGLANG_RAIDEN_DYNAMIC_HOST_STAGING
    env_freeze.freeze()
    assert not env_freeze.is_frozen(alias)
    assert all(
        env_freeze.is_frozen(f) != isinstance(f, _DeprecatedEnvFallback)
        for f in env_freeze.frozen_fields()
    )


# --------------------------------------------------------------------------
# Thread safety
# --------------------------------------------------------------------------


def test_threads_read_while_a_writer_toggles():
    hot = tpu_envs.SGLANG_TPU_DSV41_STAGEB_MEMO
    steady = tpu_envs.SGLANG_TPU_DSV41_SLOT_TABLE_CACHE
    stop = threading.Event()
    bad = []
    with patch.dict(os.environ, {hot.name: "0", steady.name: "1"}):
        env_freeze.freeze()

        def reader():
            while not stop.is_set():
                if hot.get() not in (True, False):
                    bad.append("hot")
                if steady.get() is not True:
                    bad.append("steady")

        def writer():
            for i in range(3000):
                os.environ[hot.name] = "1" if i % 2 else "0"
                if i % 100 == 0:
                    env_freeze.freeze()

        threads = [threading.Thread(target=reader) for _ in range(4)]
        for t in threads:
            t.start()
        w = threading.Thread(target=writer)
        w.start()
        w.join(timeout=60)
        stop.set()
        for t in threads:
            t.join(timeout=60)
        assert not bad
        for v in ("1", "0"):
            os.environ[hot.name] = v
            assert hot.get() is (v == "1")


# --------------------------------------------------------------------------
# Census: parses per busy cycle, real slot prepare + Stage B path
# --------------------------------------------------------------------------


@contextlib.contextmanager
def _stageb_world():
    """The Stage B memo test's c4 world, env switches in os.environ as served,
    the real compiled_op wrapper over a direct_compile stand-in."""
    import test_dsv41_stageb_memo as SB

    from sglang.srt.compilation import compiled_op as co

    graph = SimpleNamespace(graph=SimpleNamespace(tpu_compile_tracer="direct"))
    env = {k: ("1" if v else "0") for k, v in SB.C4_FLAGS.items()}
    env["SGLANG_TPU_DSV41_STAGEB_MEMO"] = "1"

    @contextlib.contextmanager
    def direct():
        with (
            patch.object(co, "is_tpu", lambda: True),
            patch.object(co, "get_exec", lambda: graph),
            patch.object(co, "direct_compile", SB._CachedDirect),
            patch.object(co, "current_warmup_queue", lambda: None),
        ):
            yield

    def cycle(pool, d, t):
        pool.advance(3, 4)
        host = torch.tensor([3])
        bound = SB._bound(pool, [3])
        # Build the batches eagerly, as on a CPU host (the Stage B memo test's
        # setting). On a TPU host their compiled helpers would otherwise read
        # the unpublished exec config. Patching is_tpu (not the compile env)
        # adds no env reads to the census; only prepare() and
        # init_forward_metadata() are measured.
        with patch.object(co, "is_tpu", lambda: False):
            fbs = {
                be: SB._spec_batch(pool, [3], w, draft=be is d)
                for be, w in ((d, SB.DRAFT_W), (t, SB.VERIFY_W))
            }
        metas, ns = [], 0
        with direct():
            for be in (d, t):
                t0 = time.perf_counter_ns()
                SB.slot_metadata.prepare(be, host, reuse=be is t, kv_len_bound=bound)
                be.init_forward_metadata(fbs[be])
                ns += time.perf_counter_ns() - t0
                metas.append(be.forward_metadata)
        return metas, ns

    def new_arm():
        pool = SB.Pool(0)
        pool.admit(3, SB.MAX_CONTEXT // 2 - 2000)
        return pool, SB._backend(pool, True), SB._backend(pool, False)

    SB._reset()
    try:
        with contextlib.ExitStack() as stack:
            stack.enter_context(patch.dict(os.environ, env))
            stack.enter_context(core_envs.SGLANG_ENABLE_TORCH_COMPILE.override(True))
            stack.enter_context(
                patch.object(SB.ab, "_compiled_rows_device", lambda fb: True)
            )
            stack.enter_context(patch.object(SB.ab, "_ROW_FIELDS_OP", None))
            yield SimpleNamespace(cycle=cycle, new_arm=new_arm, SB=SB)
    finally:
        SB._reset()


def _stageb_census(frozen, cycles=40, warm=5):
    with _stageb_world() as w:
        arm = w.new_arm()
        for _ in range(warm):
            w.cycle(*arm)
        if frozen:
            env_freeze.freeze()  # the post-warmup point
        per_cycle, metas = [], []
        with _counting_parses() as by_key:
            counts = by_key[None]
            for _ in range(cycles):
                before = sum(counts.values())
                metas.append(w.cycle(*arm)[0])
                per_cycle.append(sum(counts.values()) - before)
        hits = w.SB.ab._STAGEB_MEMO_STATS["hit"]
        return per_cycle, counts, metas, hits, w.SB


def test_census_stageb_parses_per_busy_cycle(capsys):
    off, off_names, off_metas, off_hits, SB = _stageb_census(False)
    env_freeze.unfreeze()
    on, on_names, on_metas, on_hits, _ = _stageb_census(True)
    # Same metadata, bitwise, cycle by cycle; the memo hit as often.
    assert off_hits == on_hits > 0
    for i, (a, b) in enumerate(zip(off_metas, on_metas)):
        for ma, mb in zip(a, b):
            SB._assert_same(ma, mb, where=f"cycle {i}")
    with capsys.disabled():
        print(
            f"\n[env_freeze census stageb] parses/cycle off p50 "
            f"{statistics.median(off)} (min {min(off)} max {max(off)}), "
            f"on p50 {statistics.median(on)} (max {max(on)}); "
            f"off fields {len(off_names)}: {off_names.most_common(6)}"
        )
    assert statistics.median(off) >= 30
    # Every hot read on this path is served from the memo.
    assert max(on) == 0, on_names


def test_census_relay_pad_spec_worker_step(capsys):
    """The c4 relay-pad CPU world (spec-worker host path, compiled-op wrappers):
    parses per busy step, off vs frozen from the start (the world's own env
    overrides re-parse once each); outputs identical."""
    import test_dsv41_relay_pad_c4 as RP

    def run(frozen):
        cur = {}
        orig_census = RP._census

        @contextlib.contextmanager
        def census():
            with orig_census() as c:
                cur["c"] = c
                yield c
            cur.clear()

        if frozen:
            env_freeze.freeze()
        with (
            patch.object(RP, "_census", census),
            _counting_parses(lambda: getattr(cur.get("c"), "step", None)) as counts,
        ):
            world, cen, outs = RP._run(True, step_start_rows=True)
        env_freeze.unfreeze()
        steps = RP._per_step(cen)
        busy = [
            s
            for s, ev in steps.items()
            if "extend" not in s[1]
            and "readmit" not in s[1]
            and any(e[2] == "select_step_rows_packed" for e in ev)
        ]
        return world, outs, [sum(counts[s].values()) for s in busy], counts, busy

    w_off, o_off, off, c_off, busy = run(False)
    w_on, o_on, on, c_on, busy_on = run(True)
    assert busy == busy_on and len(busy) > 50
    assert w_off.log == w_on.log
    for (h0, kv0), (h1, kv1) in zip(o_off, o_on):
        assert torch.equal(h0, h1) and torch.equal(kv0, kv1)
    agg = collections.Counter()
    for s in busy:
        agg.update(c_off[s])
    with capsys.disabled():
        print(
            f"\n[env_freeze census relay-pad] busy steps {len(busy)}; parses/step "
            f"off p50 {statistics.median(off)}, on p50 {statistics.median(on)} "
            f"(max {max(on)}); off top {agg.most_common(8)}"
        )
    assert statistics.median(off) >= 15
    # The first busy steps make the first reads after the world's overrides.
    first = [(s, dict(c_on[s])) for s in busy[:4] if c_on[s]]
    assert sum(on[4:]) == 0, first


# --------------------------------------------------------------------------
# Microbench
# --------------------------------------------------------------------------


def test_microbench_per_read_and_per_cycle(capsys):
    set_f = tpu_envs.SGLANG_TPU_DSV41_STAGEB_MEMO
    unset_f = tpu_envs.SGLANG_TPU_DSV41_SLOT_TABLE_HOST_CHECK
    core_f = core_envs.SGLANG_ENABLE_TORCH_COMPILE

    def per_read():
        out = {}
        for label, fn in (
            ("plugin set", lambda: tpu_envs.SGLANG_TPU_DSV41_STAGEB_MEMO.get()),
            (
                "plugin unset",
                lambda: tpu_envs.SGLANG_TPU_DSV41_SLOT_TABLE_HOST_CHECK.get(),
            ),
            ("core set", lambda: core_envs.SGLANG_ENABLE_TORCH_COMPILE.get()),
        ):
            out[label] = min(timeit.repeat(fn, number=20000, repeat=5)) / 20000 * 1e9
        return out

    with patch.dict(os.environ, {set_f.name: "1", core_f.name: "1"}):
        os.environ.pop(unset_f.name, None)
        off = per_read()
        env_freeze.freeze()
        on = per_read()
        env_freeze.unfreeze()

    steps = int(os.environ.get("ENV_FREEZE_BENCH_STEPS", "200"))
    times = {False: [], True: []}
    with _stageb_world() as w:
        arms = {m: w.new_arm() for m in (False, True)}
        for m in arms:
            for _ in range(5):
                w.cycle(*arms[m])
        for block in range(steps // 25):
            for m in (False, True) if block % 2 == 0 else (True, False):
                if m:
                    env_freeze.freeze()
                else:
                    env_freeze.unfreeze()
                for _ in range(25):
                    ns = w.cycle(*arms[m])[1]
                    if block:
                        times[m].append(ns)
        env_freeze.unfreeze()
    c_off, c_on = (statistics.median(times[m]) / 1e3 for m in (False, True))
    with capsys.disabled():
        for k in off:
            print(
                f"\n[env_freeze bench] read {k}: off {off[k]:.0f} ns, on {on[k]:.0f} ns"
            )
        print(
            f"[env_freeze bench] slot prepare + Stage B cycle: off {c_off:.1f} us, "
            f"on {c_on:.1f} us, saved {c_off - c_on:.1f} us"
        )


if __name__ == "__main__":
    import sys

    import pytest

    sys.exit(pytest.main([__file__, "-v", "-p", "no:cacheprovider"]))
