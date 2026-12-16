# SPDX-License-Identifier: Apache-2.0
"""Fused Pallas megakernel package for Muse Spark DFlash2 speculative drafting."""

from sglang_tpu.megakernels.dflash_megakernel.config import (
    DFLASH_DRAFT_COLLECTIVE_ID,
    DFLASH_KV_WRITER_COLLECTIVE_ID,
    DFLASH_SMALL,
    DFLASH_SMALL_ROWS,
    DFlashMKConfig,
    dflash_vmem_budget_bytes,
)
from sglang_tpu.megakernels.dflash_megakernel.ops import (
    DFlashDraftMegakernel,
    dflash_draft_block,
    dflash_draft_block_ref,
)
from sglang_tpu.megakernels.dflash_megakernel.weights import (
    DFlashPackedWeights,
    dflash_layer_tiles,
    pack_dflash_smalls,
    pack_dflash_weights,
)

__all__ = [
    "DFLASH_DRAFT_COLLECTIVE_ID",
    "DFLASH_KV_WRITER_COLLECTIVE_ID",
    "DFLASH_SMALL",
    "DFLASH_SMALL_ROWS",
    "DFlashDraftMegakernel",
    "DFlashMKConfig",
    "DFlashPackedWeights",
    "dflash_draft_block",
    "dflash_draft_block_ref",
    "dflash_layer_tiles",
    "dflash_vmem_budget_bytes",
    "pack_dflash_smalls",
    "pack_dflash_weights",
]
