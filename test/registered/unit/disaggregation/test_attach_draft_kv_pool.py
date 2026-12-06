"""Which draft KV pool _init_kv_manager hands to a KV manager's attach_draft_kv_pool."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from sglang.srt.disaggregation.base import KVArgs
from sglang.srt.disaggregation.decode import DecodePreallocQueue
from sglang.srt.disaggregation.prefill import PrefillBootstrapQueue
from sglang.srt.disaggregation.utils import KVClassType, TransferBackend
from sglang.srt.runtime_context import get_context
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class _Pool:
    page_size = 16
    head_num = 4
    start_layer = 0
    end_layer = 1
    layer_num = 1
    layer_router = SimpleNamespace(wrapped_view=lambda: None)
    rows_are_dcp_collapsed = False

    def __init__(self, shard=None):
        if shard is not None:
            rank, size = shard
            self.layer_shard_enabled = True
            self.layer_shard_rank = rank
            self.layer_shard_size = size
            self.layer_shard_start = 0

    def get_contiguous_buf_infos(self):
        return [1], [2], [3]


def _manager_class(captured, with_hook=True):
    class _Manager:
        def __init__(self, *args, **kwargs):
            pass

        def attach_kv_pool(self, pool):
            captured["kv_pool"] = pool

    if with_hook:

        def attach_draft_kv_pool(self, pool):
            captured["draft_pool"] = pool

        _Manager.attach_draft_kv_pool = attach_draft_kv_pool
    return _Manager


def _get_kv_class(manager_cls):
    def get(_backend, class_type):
        return KVArgs if class_type == KVClassType.KVARGS else manager_cls

    return get


class TestPrefillAttachDraftKVPool(unittest.TestCase):
    def _run(self, target, draft, with_hook=True):
        captured = {}
        q = PrefillBootstrapQueue.__new__(PrefillBootstrapQueue)
        q.transfer_backend = TransferBackend.FAKE
        q.tp_rank = 0
        q.pp_rank = 0
        q.token_to_kv_pool = target
        q.draft_token_to_kv_pool = draft
        q.draft_kv_ring = None
        q.is_mla_backend = False
        q.metadata_buffers = SimpleNamespace(get_buf_infos=lambda: ([], [], []))
        q.scheduler = SimpleNamespace(
            rust_server=None,
            tp_worker=SimpleNamespace(
                model_runner=SimpleNamespace(kv_cache_dtype_str="bfloat16")
            ),
            model_config=SimpleNamespace(
                num_hidden_layers=1,
                hf_text_config=None,
                get_total_num_kv_heads=lambda: 4,
            ),
            req_to_token_pool=None,
            token_to_kv_pool_allocator=None,
            sliding_window_size=None,
            server_args=SimpleNamespace(),
        )
        storage = SimpleNamespace(retained_window_lengths=lambda: {})
        m = "sglang.srt.disaggregation.prefill."
        with (
            get_context().override_server_args(),
            patch(
                m + "get_kv_class",
                side_effect=_get_kv_class(_manager_class(captured, with_hook)),
            ),
            patch(m + "get_pd_kv_layout", return_value=None),
            patch(m + "_transfer_start_layer", return_value=0),
            patch(m + "kv_storage_of", return_value=storage),
            patch(m + "get_kv_transfer_buf_infos", return_value=([1], [2], [3])),
            patch(m + "build_kv_layer_ids", return_value=[0]),
            patch(m + "setup_state_kv_args"),
            patch(
                m + "get_parallel",
                return_value=SimpleNamespace(
                    dp_rank=0, pp_group=SimpleNamespace(is_last_rank=True)
                ),
            ),
        ):
            q._init_kv_manager()
        return captured

    def test_draft_pool_when_transferred(self):
        draft = _Pool()
        c = self._run(_Pool(), draft)
        self.assertIs(c["draft_pool"], draft)

    def test_none_on_non_last_layer_shard(self):
        c = self._run(_Pool(shard=(0, 2)), _Pool())
        self.assertIn("draft_pool", c)
        self.assertIsNone(c["draft_pool"])

    def test_draft_pool_on_last_layer_shard(self):
        draft = _Pool()
        c = self._run(_Pool(shard=(1, 2)), draft)
        self.assertIs(c["draft_pool"], draft)

    def test_none_without_spec(self):
        c = self._run(_Pool(), None)
        self.assertIn("draft_pool", c)
        self.assertIsNone(c["draft_pool"])

    def test_manager_without_hook_unaffected(self):
        c = self._run(_Pool(), _Pool(), with_hook=False)
        self.assertNotIn("draft_pool", c)
        self.assertIn("kv_pool", c)


class TestDecodeAttachDraftKVPool(unittest.TestCase):
    def _run(self, draft):
        captured = {}
        q = DecodePreallocQueue.__new__(DecodePreallocQueue)
        q.transfer_backend = TransferBackend.FAKE
        q.tp_rank = 0
        q.pp_rank = 0
        q.scheduler = SimpleNamespace(
            tp_worker=SimpleNamespace(
                model_runner=SimpleNamespace(kv_cache_dtype_str="bfloat16")
            ),
            enable_hisparse=False,
            sliding_window_size=None,
            model_config=SimpleNamespace(
                num_hidden_layers=2, get_total_num_kv_heads=Mock(return_value=4)
            ),
            server_args=SimpleNamespace(),
        )
        target = _Pool()
        q.token_to_kv_pool = target
        q.draft_token_to_kv_pool = draft
        q.req_to_token_pool = SimpleNamespace()
        q.token_to_kv_pool_allocator = SimpleNamespace(
            storage=None,
            state=None,
            get_kvcache=lambda: target,
            window_pool_names=lambda: (),
        )
        q.draft_kv_ring = None
        q.metadata_buffers = SimpleNamespace(
            get_buf_infos=Mock(return_value=([], [], []))
        )
        q.is_mla_backend = False
        q.enable_staging = False
        m = "sglang.srt.disaggregation.decode."
        with (
            patch(
                m + "get_parallel",
                return_value=SimpleNamespace(attn_tp_size=1, dp_rank=0),
            ),
            patch(
                m + "get_kv_class", side_effect=_get_kv_class(_manager_class(captured))
            ),
            patch(m + "setup_state_kv_args"),
            get_context().override_server_args(),
        ):
            q._init_kv_manager()
        return captured

    def test_decode_passes_its_draft_pool(self):
        draft = _Pool()
        self.assertIs(self._run(draft)["draft_pool"], draft)

    def test_decode_passes_none_without_spec(self):
        c = self._run(None)
        self.assertIn("draft_pool", c)
        self.assertIsNone(c["draft_pool"])


if __name__ == "__main__":
    unittest.main()
