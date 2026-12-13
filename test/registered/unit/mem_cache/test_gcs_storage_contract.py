"""Check GCS namespace rules and startup selection without a live bucket."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import gcs_test_utils as gcs_utils
import torch
from typing_extensions import override

from sglang.srt.mem_cache.hicache_storage import PoolName
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang_tpu.hicache.gcs import client as gcs_client
from sglang_tpu.hicache.gcs import rust_extension

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


class TestGcsStorageContract(gcs_utils.GcsStoreFixture, CustomTestCase):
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

    def test_clear_rejects_purge_without_listing_or_deleting_objects(self):
        store, _, _ = self.store()
        with (
            patch.object(self.client, "list_objects") as listing,
            patch.object(self.client, "batch_delete") as delete,
            self.assertRaisesRegex(NotImplementedError, "manual purge"),
        ):
            store.clear()
        listing.assert_not_called()
        delete.assert_not_called()


class TestGetGcsClient(CustomTestCase):
    def test_a_stale_extension_is_rejected_before_a_client_is_built(self):
        ext = Mock(spec=["GcsClient"])
        ext.GcsClient = type("GcsClient", (), {"stats": lambda self: {}})
        with (
            patch.dict(gcs_client._CLIENTS, clear=True),
            patch.object(rust_extension, "_EXT_MODULE", None),
            patch.object(rust_extension, "_load_extension", return_value=ext),
            self.assertRaisesRegex(RuntimeError, "batch_read_into_pages"),
        ):
            gcs_client.get_gcs_client("gs://bucket", probe_prefix="p")

    def test_incompatible_listing_shape_is_rejected_before_gc(self):
        class OldClient(gcs_utils.ObjectStore):
            LIST_ENTRY_FIELDS = None

        with self.assertRaisesRegex(RuntimeError, "three-field object listings"):
            rust_extension._validate_extension(SimpleNamespace(GcsClient=OldClient))

    def test_a_build_without_appendable_writes_is_rejected_at_validation(self):
        """Checked before the weights load; it used to fail in every rank afterwards."""

        class OldClient(gcs_utils.ObjectStore):
            def __init__(self, bucket, num_channels):
                super().__init__()

        ext = SimpleNamespace(GcsClient=OldClient)
        with (
            patch.object(rust_extension, "_EXT_MODULE", None),
            patch.object(
                rust_extension,
                "_load_extension",
                side_effect=[ext, gcs_utils.FAKE_EXTENSION],
            ) as load,
        ):
            with self.assertRaisesRegex(RuntimeError, "appendable"):
                rust_extension.load_gcs_client_extension()
            for _ in range(2):
                self.assertIs(
                    rust_extension.load_gcs_client_extension(), gcs_utils.FAKE_EXTENSION
                )
            self.assertEqual(load.call_count, 2)

    def test_a_bucket_requiring_appendable_writes_is_detected(self):
        tried = []

        class Client(gcs_utils.ObjectStore):
            def __init__(self, bucket, num_channels, *, appendable):
                super().__init__()
                self.appendable = appendable

            @override
            def put_bytes(self, key, data):
                tried.append(self.appendable)
                if not self.appendable:
                    return False
                return super().put_bytes(key, data)

        ext = SimpleNamespace(GcsClient=Client)
        with (
            patch.dict(gcs_client._CLIENTS, clear=True),
            patch.object(rust_extension, "_EXT_MODULE", None),
            patch.object(rust_extension, "_load_extension", return_value=ext),
        ):
            client = gcs_client.get_gcs_client("b", probe_prefix="p")
            self.assertTrue(client.appendable)
            self.assertEqual(client.objects, {})
            self.assertIs(gcs_client.get_gcs_client("b", probe_prefix="p"), client)
        self.assertEqual(tried, [False, True])

    def test_an_identity_that_cannot_delete_fails_startup(self):
        """GC needs delete permission; without it the bucket fills while startup
        passed, and every start leaves a probe object nothing removes."""

        class NoDelete(gcs_utils.ObjectStore):
            @override
            def batch_delete(self, names):
                return 0, "PermissionDenied"

        ext = SimpleNamespace(GcsClient=NoDelete)
        with (
            patch.dict(gcs_client._CLIENTS, clear=True),
            patch.object(rust_extension, "_EXT_MODULE", None),
            patch.object(rust_extension, "_load_extension", return_value=ext),
            self.assertRaisesRegex(RuntimeError, "object delete"),
        ):
            gcs_client.get_gcs_client("b", probe_prefix="p")

    def test_failed_probes_never_cache_a_client(self):
        class WrongKind(gcs_utils.ObjectStore):
            @override
            def put_bytes(self, key, data):
                return False

        ext = SimpleNamespace(GcsClient=WrongKind)
        with (
            patch.dict(gcs_client._CLIENTS, clear=True),
            patch.object(rust_extension, "_EXT_MODULE", None),
            patch.object(rust_extension, "_load_extension", return_value=ext),
            patch.object(gcs_client._GcsClientProbe, "_RETRY_SECS", 0),
            self.assertRaisesRegex(RuntimeError, "could not write and read back"),
        ):
            gcs_client.get_gcs_client("b", probe_prefix="p")
        self.assertEqual(gcs_client._CLIENTS, {})


if __name__ == "__main__":
    unittest.main()
