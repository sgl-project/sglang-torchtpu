"""Offline regressions for GCS namespace and startup selection."""

import unittest
from unittest.mock import Mock, patch

import test_gcs_storage_backend as fixtures
import torch

from sglang.srt.mem_cache.hicache_storage import PoolName
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang_tpu.hicache.gcs import client as gcs_client

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


class TestGcsReviewStorage(CustomTestCase):
    setUp = fixtures.TestGCSHiCache.setUp
    store = fixtures.TestGCSHiCache.store

    def test_untagged_equal_size_fp8_and_layout_pools_rejected(self):
        for name in (PoolName.KV, PoolName.SWA):
            for dtype, layout in (
                (torch.float8_e4m3fn, "page_first_direct"),
                (torch.float8_e5m2, "page_first_direct"),
                (torch.float8_e4m3fn, "page_head"),
            ):
                with self.subTest(name=name, dtype=dtype, layout=layout):
                    store, _, _ = self.store()
                    from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool
                    from sglang.srt.mem_cache.pool_host.mha import MHATokenToKVPoolHost

                    device_pool = MHATokenToKVPool(
                        size=8,
                        page_size=4,
                        dtype=dtype,
                        head_num=2,
                        head_dim=8,
                        layer_num=2,
                        device="cpu",
                        enable_memory_saver=False,
                        enable_alt_stream=False,
                    )
                    pool = MHATokenToKVPoolHost(
                        device_pool.get_device_pool_infos()[0].buffer_info,
                        2,
                        0,
                        4,
                        layout,
                        pin_memory=False,
                        device_capacity_tokens=device_pool.size,
                        start_layer=device_pool.start_layer,
                        end_layer=device_pool.end_layer,
                    )
                    self.addCleanup(pool.destroy)
                    self.assertIs(device_pool.dtype, dtype)
                    self.assertIs(device_pool.store_dtype, torch.uint8)
                    self.assertEqual(pool.get_dummy_flat_data_page().numel(), 256)
                    with self.assertRaisesRegex(ValueError, "storage_format_tag"):
                        store.register_mem_host_pool_v2(pool, name)
        self.assertEqual((self.client.read_calls, self.client.write_calls), (0, 0))

    def test_clear_deletes_only_flat_owned_typed_components(self):
        store, _, _ = self.store()
        owned = {
            store._gcs_object_key(store._get_component_key("a" * 64, name))
            for name in (PoolName.KV, PoolName.SWA)
        }
        other_rank, _, _ = self.store(rank=1)
        other_layout, _, _ = self.store(pool_tag="different")
        protected = {
            "shared/weights/model.safetensors",
            "shared/logs/run.json",
            "shared/nested/" + next(iter(owned)).split("/")[-1],
            "shared/other_model_0_16.bin",
            "outside/a.bin",
            other_rank._gcs_object_key(other_rank._get_component_key("a" * 64)),
            other_layout._gcs_object_key(
                other_layout._get_component_key("a" * 64, PoolName.SWA)
            ),
        }
        self.client.objects = {key: b"payload" for key in owned | protected}
        with (
            patch.object(
                self.client,
                "list_objects",
                side_effect=lambda prefix: [
                    k for k in self.client.objects if k.startswith(prefix)
                ],
            ),
            patch.object(
                self.client,
                "batch_delete",
                side_effect=lambda keys: len(
                    [self.client.objects.pop(k) for k in keys]
                ),
                create=True,
            ),
        ):
            self.assertTrue(store.clear())
        self.assertEqual(set(self.client.objects), protected)

    def test_clear_reports_a_failed_listing_or_a_partial_delete(self):
        store, _, _ = self.store()
        key = store._gcs_object_key(store._get_component_key("a" * 64, PoolName.KV))
        self.client.objects = {key: b"payload"}
        for listing, deleted in ((RuntimeError("list failed"), 1), ([key], 0)):
            with (
                self.subTest(listing=listing),
                patch.object(
                    self.client,
                    "list_objects",
                    **(
                        {"side_effect": listing}
                        if isinstance(listing, Exception)
                        else {"return_value": listing}
                    ),
                ),
                patch.object(
                    self.client, "batch_delete", return_value=deleted, create=True
                ),
            ):
                self.assertFalse(store.clear())


class TestClientChannels(CustomTestCase):
    def test_a_stale_extension_is_rejected_before_a_client_is_built(self):
        ext = Mock(spec=["GcsClient"])
        ext.GcsClient = type("GcsClient", (), {"stats": lambda self: {}})
        with (
            patch.dict(gcs_client._CLIENTS, clear=True),
            patch.object(gcs_client, "load_gcs_client_extension", return_value=ext),
            self.assertRaisesRegex(RuntimeError, "batch_read_into_pages"),
        ):
            gcs_client.get_gcs_client("gs://bucket")


if __name__ == "__main__":
    unittest.main()
