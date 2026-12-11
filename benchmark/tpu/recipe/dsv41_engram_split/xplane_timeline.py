"""Device timeline of one TPU xplane: XLA module totals, then every module over
0.3 ms or after a gap over 300 us, with the gap before it.

    python3 xplane_timeline.py <TP-0 .xplane.pb> [dir holding xplane_pb2.py]

Split on: tt_jit_deepseek_v4_mhc_L656C0_post_torch_impl_to_copy is the head and
tt_jit_logits_processor_L1412C0__get_logits_to_copy the tail; the head-to-tail
gap is the Engram wait. Split off: the tail name is the whole forward.
xplane_pb2 comes from the tsl/xprof protos (protoc on xplane.proto), or from an
xprof install (pip install xprof).
"""

import collections
import re
import sys

if len(sys.argv) > 2:
    sys.path.insert(0, sys.argv[2])
try:
    import xplane_pb2
except ImportError:
    from xprof.protobuf import xplane_pb2  # type: ignore


def short(name: str) -> str:
    return re.sub(r"\(\d+\)$", "", name)[:90]


def main() -> None:
    xs = xplane_pb2.XSpace()
    with open(sys.argv[1], "rb") as f:
        xs.ParseFromString(f.read())
    for plane in xs.planes:
        if plane.name != "/device:TPU:0":
            continue
        md = plane.event_metadata
        line = next(x for x in plane.lines if x.name == "XLA Modules")
        events = sorted(
            (
                line.timestamp_ns * 1000 + e.offset_ps,
                e.duration_ps,
                short(md[e.metadata_id].name),
            )
            for e in line.events
        )
        t0 = events[0][0]
        totals = collections.defaultdict(lambda: [0, 0])
        for _, dur, name in events:
            totals[name][0] += 1
            totals[name][1] += dur
        print("== modules by total device time (ms)")
        for name, (n, dur) in sorted(totals.items(), key=lambda x: -x[1][1])[:25]:
            print(f"{dur / 1e9:9.2f} ms  n={n:3d}  avg={dur / n / 1e9:7.3f}  {name}")
        print("== big modules timeline (>0.3 ms) with gap before (us)")
        end = t0
        for start, dur, name in events:
            gap = (start - end) / 1e6
            if dur > 3e8 or gap > 300:
                print(
                    f"t={(start - t0) / 1e9:8.3f} ms dur={dur / 1e9:7.3f} "
                    f"gap_before={gap:8.1f} us  {name}"
                )
            end = max(end, start + dur)
        busy = sum(dur for _, dur, _ in events)
        print(f"== span {(end - t0) / 1e9:.2f} ms, module busy {busy / 1e9:.2f} ms")


if __name__ == "__main__":
    main()
