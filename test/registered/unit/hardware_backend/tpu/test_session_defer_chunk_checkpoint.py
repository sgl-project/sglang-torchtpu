# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for mid-prefill SWA chunk deferral on session-radix trees."""

from __future__ import annotations

import pkgutil
import unittest
from types import SimpleNamespace
from unittest.mock import Mock

from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang_tpu import hooks as tpu_hooks
from sglang_tpu.hooks import session_defer_chunk_checkpoint

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


def _make_cache(**overrides):
    attrs = dict(
        disable=False,
        supports_swa=lambda: True,
        supports_mamba=lambda: False,
        enable_session_radix_cache=True,
        session=SimpleNamespace(checkpoints_into_tree=lambda _req: True),
        advance_unpublished_req=Mock(),
    )
    attrs.update(overrides)
    return SimpleNamespace(**attrs)


def _make_req(**overrides):
    attrs = dict(
        session_id="corr-123",
        session=None,
        finished=lambda: False,
    )
    attrs.update(overrides)
    return SimpleNamespace(**attrs)


class TestSessionDeferChunkCheckpoint(CustomTestCase):
    def test_defers_header_session_radix_req_when_upstream_declines(self):
        cache = _make_cache()
        req = _make_req()

        # Upstream declines whenever req.session_id is not None.
        self.assertFalse(UnifiedRadixCache.defer_chunk_checkpoint(cache, req))
        cache.advance_unpublished_req.assert_not_called()

        deferred = session_defer_chunk_checkpoint.defer_session_radix_chunk_checkpoint(
            UnifiedRadixCache.defer_chunk_checkpoint, cache, req
        )
        self.assertTrue(deferred)
        cache.advance_unpublished_req.assert_called_once_with(req)

    def test_does_not_defer_streaming_or_disabled_or_finished_requests(self):
        cases = (
            (_make_cache(enable_session_radix_cache=False), _make_req()),
            (_make_cache(disable=True), _make_req()),
            (_make_cache(supports_swa=lambda: False), _make_req()),
            (_make_cache(supports_mamba=lambda: True), _make_req()),
            (_make_cache(), _make_req(session=object())),
            (_make_cache(), _make_req(finished=lambda: True)),
            (
                _make_cache(
                    session=SimpleNamespace(checkpoints_into_tree=lambda _req: False)
                ),
                _make_req(),
            ),
        )
        for idx, (cache, req) in enumerate(cases):
            with self.subTest(case=idx):
                deferred = (
                    session_defer_chunk_checkpoint.defer_session_radix_chunk_checkpoint(
                        UnifiedRadixCache.defer_chunk_checkpoint, cache, req
                    )
                )
                self.assertFalse(deferred)
                cache.advance_unpublished_req.assert_not_called()

    def test_delegates_to_upstream_when_session_id_is_none(self):
        cache = _make_cache(enable_session_radix_cache=False)
        req = _make_req(session_id=None)

        deferred = session_defer_chunk_checkpoint.defer_session_radix_chunk_checkpoint(
            UnifiedRadixCache.defer_chunk_checkpoint, cache, req
        )
        self.assertTrue(deferred)
        cache.advance_unpublished_req.assert_called_once_with(req)

    def test_hook_target_resolves_and_is_registered(self):
        specs = session_defer_chunk_checkpoint.hook_specs()
        self.assertEqual(len(specs), 1)
        target, fn, _hook_type = specs[0]
        obj_path, attr_name = target.rsplit(".", 1)
        obj = pkgutil.resolve_name(obj_path)
        self.assertTrue(hasattr(obj, attr_name))
        self.assertTrue(any(t == target and f is fn for t, f, _ in tpu_hooks.HOOKS))


if __name__ == "__main__":
    unittest.main()
