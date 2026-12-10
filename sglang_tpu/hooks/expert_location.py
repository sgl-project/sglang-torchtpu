# SPDX-License-Identifier: Apache-2.0
"""Build the expert-location lookup table from a host copy of the placement.

Why: core's _compute_logical_to_all_physical_map reads the placement one element
     at a time (``.item()`` on the device tensor). On TPU every read compiles and
     runs a program of its own, one per layer and expert slot.
How: AROUND sglang.srt.eplb.expert_location._compute_logical_to_all_physical_map:
     the original runs on a host copy of the placement, and its result moves to
     the device the placement is on.
Upstream PR or issue: not filed.
Remove when: core reads the placement once on the host.
"""


def compute_logical_to_all_physical_map_on_host(original, *args, **kwargs):
    if args:
        placement, args = args[0], args[1:]
    else:
        placement = kwargs.pop("physical_to_logical_map")
    return original(placement.cpu(), *args, **kwargs).to(placement.device)


def hook_specs():
    from sglang.srt.plugins.hook_registry import HookType

    return [
        (
            "sglang.srt.eplb.expert_location._compute_logical_to_all_physical_map",
            compute_logical_to_all_physical_map_on_host,
            HookType.AROUND,
        ),
    ]
