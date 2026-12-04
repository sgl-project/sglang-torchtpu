# SPDX-License-Identifier: Apache-2.0
"""Layout constants the kernel, its reference and the torch-side packer share.

This module imports neither JAX nor torch, so ``pack`` (torch) and
``reference`` / ``kernel`` (JAX) read one copy.
"""

# A token's AdaLN row is a one-hot of this many lanes times a table, so the
# lookup is one exact bf16 matmul.
TABLE_LANES = 128
# Table rows are stored padded to a bf16 sublane tile.
TABLE_ROW_TILE = 16
# The packed weights, in the kernel's operand order.
WEIGHT_ORDER = ("norm1", "norm2", "q_norm", "k_norm", "wqkv", "wo", "w13", "w2")
