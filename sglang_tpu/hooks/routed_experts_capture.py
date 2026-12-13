# SPDX-License-Identifier: Apache-2.0
"""Trace the routed-experts capture writes on every rank.

Why: core gives only the io rank a device cache, so TPU ranks compile different
     programs and warmup hangs at TP>1 with --enable-return-routed-experts.
How: every rank gets a device cache; ranks without a host cache skip the
     readback unless pipelined.
Upstream PR or issue: not filed.
Remove when: core lets the platform choose where the device cache lives.
"""

from __future__ import annotations


def device_cache_on_every_rank(*args, **kwargs):
    return args, {**kwargs, "allocate_device_cache": True}


def skip_readback_without_host_cache(original, capturer, *args, **kwargs):
    if not capturer.has_host_cache and not capturer.is_pipelined:
        return None
    return original(capturer, *args, **kwargs)
