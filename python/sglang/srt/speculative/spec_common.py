"""Stateless speculative-decoding helpers that spec workers share.

Each helper is defined next to the upstream code it was extracted from, so an
upstream change to it lands, and conflicts, in that file; this module only
names them for out-of-tree workers.
"""

from sglang.srt.speculative.eagle_utils import adjust_verify_logits

__all__ = [
    "adjust_verify_logits",
]
