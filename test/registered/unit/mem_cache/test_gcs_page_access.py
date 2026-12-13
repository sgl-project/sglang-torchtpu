"""Access log encoding, recording and immutable uploads."""

import unittest
import zlib

import gcs_test_utils as gcs_utils
from gcs_test_utils import _I, _T0, _in_shard
from gcs_test_utils import page_hash as _H
from typing_extensions import override

from sglang.srt.mem_cache.hicache_storage import PoolName
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang_tpu.hicache.gcs.layout import window_start
from sglang_tpu.hicache.gcs.page_access import AccessLogFormat, PageAccessLog

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

encode, decode = AccessLogFormat.encode, AccessLogFormat.decode


class TestAccessLogFormat(CustomTestCase):
    def test_round_trip_keeps_full_hashes_and_damage_is_detected(self):
        hashes = {_H("a"): 1, _H("b"): 2, _H("c"): 3}
        raw = encode(hashes)
        self.assertEqual(decode(raw), hashes)
        self.assertEqual(decode(encode({})), {})
        self.assertEqual(len(raw), AccessLogFormat.HEADER.size + 3 * 68)
        self.assertIsNone(decode(encode({_H("a"): 0})))
        self.assertIsNone(decode(encode({_H("a"): 1 << 31})))
        for bad in (raw[:-1], raw + b"x", b"", b"GCS_ACCESS_LOG_V1", b"XXXX" + raw[4:]):
            self.assertIsNone(decode(bad))
        # A valid checksum cannot make a malformed page hash safe for GC.
        self.assertIsNone(decode(encode({"z" * 64: 1})))
        flipped = bytearray(raw)
        flipped[-1] ^= 1
        self.assertIsNone(decode(bytes(flipped)))

    def test_legacy_logs_budget_both_pools(self):
        h = _H("legacy")
        body = h.encode("ascii")
        header = AccessLogFormat.HEADER.pack(b"GCS_ACCESS_LOG_V1", 1, zlib.crc32(body))
        self.assertEqual(decode(header + body), {h: 3})


class TestRecorder(CustomTestCase):
    @override
    def setUp(self):
        self.client = gcs_utils.ObjectStore()
        self.now = _T0 + 10
        self.recorder = PageAccessLog(
            self.client,
            gcs_utils.gc_layout(),
            interval=_I,
            writer_id="pp0",
            now=lambda: self.now,
        )

    def patch(self, **values):
        import sglang_tpu.hicache.gcs.page_access as recorder_mod

        for name, value in values.items():
            self.addCleanup(setattr, recorder_mod, name, getattr(recorder_mod, name))
            setattr(recorder_mod, name, value)

    def logs(self):
        return sorted(k for k in self.client.objects if "/access/" in k)

    def test_hashes_go_to_the_log_of_their_window_and_shard(self):
        a, b = _in_shard(1, "01")[0], _in_shard(1, "02")[0]
        self.recorder.record(
            [(a, PoolName.KV), (b, PoolName.SWA), ("not-a-hash", PoolName.KV)]
        )
        self.recorder.record([(a, PoolName.SWA)])
        self.now += _I  # next window
        self.recorder.record([(a, PoolName.KV)])
        self.assertTrue(self.recorder._flush(before=window_start(self.now, _I)))
        names = self.logs()
        self.assertEqual(len(names), 2)  # the open window is not uploaded yet
        self.assertEqual({n.split("/")[1] for n in names}, {"01", "02"})
        self.assertTrue(all("/20270115_080000/" in n for n in names))
        by_shard = {n.split("/")[1]: decode(self.client.objects[n]) for n in names}
        self.assertEqual(by_shard, {"01": {a: 3}, "02": {b: 2}})
        self.assertTrue(self.recorder._flush(before=window_start(self.now, _I)))
        self.assertEqual(len(self.logs()), 2)  # nothing new, nothing re-uploaded
        self.recorder._flush(before=float("inf"))
        self.assertEqual(len(self.logs()), 3)

    def test_a_failed_upload_is_retried_with_the_same_name_and_bytes(self):
        h = _in_shard(1)[0]
        self.recorder.record([(h, PoolName.KV)])
        self.now += _I
        original = self.client.put_bytes
        self.client.put_bytes = lambda *a: False
        self.assertFalse(self.recorder._flush(before=window_start(self.now, _I)))
        self.assertEqual(self.logs(), [])
        (pending,) = self.recorder._failed
        self.client.put_bytes = original
        self.assertTrue(self.recorder._flush(before=window_start(self.now, _I)))
        (name,) = self.logs()
        self.assertEqual(name, pending.name)
        self.assertEqual(self.client.objects[name], pending.data)
        self.assertEqual(decode(self.client.objects[name]), {h: 1})

    def test_a_second_upload_of_a_window_gets_its_own_name(self):
        first, second = _in_shard(2)
        self.recorder.record([(first, PoolName.KV)])
        self.recorder._flush(before=float("inf"))
        self.recorder.record([(second, PoolName.KV)])
        self.recorder._flush(before=float("inf"))
        names = self.logs()
        self.assertEqual(len(names), 2)
        for name in names:
            self.assertRegex(name, r"/pp0-[0-9a-f]{32}$")
        self.assertEqual(
            sorted(next(iter(decode(self.client.objects[n]))) for n in names),
            sorted([first, second]),
        )

    def test_writer_names_never_collide_across_recorders(self):
        other = PageAccessLog(
            self.client,
            gcs_utils.gc_layout(),
            interval=_I,
            writer_id="pp0",
            now=lambda: self.now,
        )
        h = _in_shard(1)[0]
        for r in (self.recorder, other):
            r.record([(h, PoolName.KV)])
            r._flush(before=float("inf"))
        self.assertEqual(len(self.logs()), 2)


if __name__ == "__main__":
    unittest.main()
