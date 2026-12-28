"""Stateless speculative-decoding helpers that spec workers share.

Each helper is defined next to the upstream code it was extracted from, so an
upstream change to it lands, and conflicts, in that file; this module only
names them for out-of-tree workers.
"""

from sglang.srt.speculative import eagle_utils
from sglang.srt.speculative.eagle_utils import adjust_verify_logits

# Public names for eagle_sample's verify coins, which keep their upstream names.
seeded_verify_coins = eagle_utils._seeded_verify_coins
verify_coins = eagle_utils._verify_coins

__all__ = [
    "adjust_verify_logits",
    "seeded_verify_coins",
    "verify_coins",
]
