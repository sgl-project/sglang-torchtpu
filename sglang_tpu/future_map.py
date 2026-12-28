# SPDX-License-Identifier: Apache-2.0
"""The TPU overlap relay: dynamic-index storage and the per-instance direct handoff."""

from sglang.srt.managers.overlap_utils import FutureMap
from sglang_tpu.experimental import is_experimental_chain
from sglang_tpu.overlap_utils_tpu import (
    defers_publish_tpu,
    device_accept_resolved_tpu,
    flush_direct_handoff_tpu,
    publish_tpu,
    resolve_device_accept_seq_lens_tpu,
    stash_tpu,
)


class TpuFutureMap(FutureMap):
    """Routes stash/publish through the TPU direct handoff, so an unchanged
    EAGLE3 top-k-1 or experimental spec (chain/block) decode batch skips the
    store/gather round trip (experimental spec workers also defer their
    seq_lens store)."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.tpu_direct_handoff = None
        self.tpu_published_seq_lens = None
        self.tpu_handed_off_draft = None
        self.tpu_defer_seq_lens_store = False

    def _store(self, buf, indices, values):
        # A deferred publish stores its lengths at the stash or flush instead.
        if self.tpu_defer_seq_lens_store and buf is self.new_seq_lens_buf:
            return
        # torch_tpu bakes a setitem's scatter position into the graph, which would
        # recompile the store each overlap step; index_copy_ keeps the rows as data.
        values = values.to(device=buf.device, dtype=buf.dtype, non_blocking=True)
        buf.index_copy_(0, indices.to(buf.device, non_blocking=True), values)

    def prepare_prefill_inputs(self, batch):
        if any(batch.multimodal_inputs or ()):
            # The TPU multimodal embedding reads the prompt from the host copy.
            batch.mm_input_ids_cpu = batch.prefill_input_ids_cpu

    def _record_indices_stream(self, indices):
        # One queue orders every relay read and write.
        pass

    def _resolve_spec_extras(self, batch):
        # resolve_seq_lens_cpu may already have routed this batch on device.
        if not device_accept_resolved_tpu(self, batch):
            super()._resolve_spec_extras(batch)

    def _resolve_device_seq_lens(self, batch):
        return resolve_device_accept_seq_lens_tpu(self, batch)

    def _keep_committed_seq_lens(self, batch):
        # DFLASH pre-gathered its verify window from the committed base, so the
        # host mirror prepare_for_decode seeded must survive: reading the
        # published length back would reintroduce the sync this avoids.
        return (
            self.spec_algo.is_dflash_family()
            and batch.spec_info.tpu_host_seq_lens_is_committed
        )

    def stash(self, future_indices, payload):
        if is_experimental_chain(self.spec_algo):
            # The chain drafter keeps its DSA seeds in a req-pool-indexed table. A PD
            # prefill's draft input holds them at the extend cap only for core to ship.
            payload.dsa_topk_indices = None
        if not stash_tpu(self, future_indices, payload):
            super().stash(future_indices, payload)

    def publish(self, future_indices, new_seq_lens, confidence=None):
        deferred = defers_publish_tpu(self, future_indices)
        self.tpu_defer_seq_lens_store = deferred
        try:
            super().publish(future_indices, new_seq_lens, confidence)
        finally:
            self.tpu_defer_seq_lens_store = False
        publish_tpu(self, future_indices, new_seq_lens, stored=not deferred)

    # Every other buffer reader or writer must see the pending rows stored first.
    def stash_bonus_tokens(self, indices, bonus_tokens):
        flush_direct_handoff_tpu(self)
        super().stash_bonus_tokens(indices, bonus_tokens)

    def resolve_mixed_spec_tails(self, batch):
        # The mixed input resolve reads output_tokens_buf right after this.
        flush_direct_handoff_tpu(self)
        super().resolve_mixed_spec_tails(batch)
