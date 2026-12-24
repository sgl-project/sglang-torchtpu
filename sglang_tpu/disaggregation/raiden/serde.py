"""Raiden wire messages and auxiliary-buffer serialization.

Each typed Raiden message uses the shared ``[TAG, JSON payload]`` framing.
Pipeline messages and ``ABORT`` retain their positional layouts.
"""

from __future__ import annotations

import ctypes
import enum
import struct
from typing import ClassVar, List, Optional

import msgspec

from sglang_tpu.disaggregation.wire import WireMessage, require_non_negative


class MessageTag(bytes, enum.Enum):
    """Identify the message type in the first ZMQ frame.

    The bytes-valued members can be sent directly and compared with the first
    frame received from a per-rank PULL socket.
    """

    # Symmetric-TP pull path (decode TP == prefill TP).
    PULL_REQ = b"RAIDEN_PULL_REQ"  # decode -> prefill: "send me room R's blocks"
    BLOCKS = b"RAIDEN_BLOCKS"  # prefill -> decode: block-ids + endpoint + aux
    CHUNK = b"RAIDEN_CHUNK"  # prefill -> decode: one chunk's pages, mid-prefill

    PIPELINE_REQ = b"RAIDEN_PIPELINE_REQ"
    PIPELINE_READY = b"RAIDEN_PIPELINE_READY"
    PIPELINE_RELEASE = b"RAIDEN_PIPELINE_RELEASE"

    # Asymmetric-TP push-resharding path (decode TP < prefill TP).
    RESHARD_REQ = b"RAIDEN_RESHARD_REQ"  # decode -> prefill: endpoint + blocks + tp
    RESHARD_BLOCKS = b"RAIDEN_RESHARD_BLOCKS"  # prefill -> decode: blocks + rank + aux
    RESHARD_READY = b"RAIDEN_RESHARD_READY"  # decode -> prefill: registered, push now
    RESHARD_CHUNK = (
        b"RAIDEN_RESHARD_CHUNK"  # prefill -> decode: one chunk's pages, mid-prefill
    )
    RESHARD_CHUNK_READY = (
        b"RAIDEN_RESHARD_CHUNK_READY"  # decode -> prefill: chunk registered, push it
    )

    ROOM_FAILED = b"RAIDEN_ROOM_FAILED"  # prefill -> decode: room already failed

    # Decode-held prefix pull: the prefill reuses KV the decode already holds
    # in RAM. PULL_REQ names the pages the decode offers.
    PREFIX_PULL = b"RAIDEN_PREFIX_PULL"  # prefill -> decode: register this page range
    PREFIX_READY = b"RAIDEN_PREFIX_READY"  # decode -> prefill: registered, pull now
    # prefill -> decode: no read will start, release the registration. A decode
    # from before it drops the unknown tag; its registration then expires.
    PREFIX_DROP = b"RAIDEN_PREFIX_DROP"

    # Victim push: the prefill hands a session it is about to evict to the decode
    # that served it (decode_dram_offload/prefill_dram_victim_pusher.py).
    VICTIM_PUSH = b"RAIDEN_VICTIM_PUSH"  # prefill -> decode: host pages offered
    VICTIM_ACK = b"RAIDEN_VICTIM_ACK"  # decode -> prefill: stored, or declined
    # prefill -> decode: only the pages after a prefix the decode holds. A
    # decode from before it drops the unknown tag; the push times out there.
    VICTIM_TAIL_PUSH = b"RAIDEN_VICTIM_TAIL_PUSH"

    # L2 extension into decode DRAM (disaggregation/l2_extension/): the
    # prefill owns every page's metadata, the decode only lends a slab.
    L2EXT_GRANT_REQ = b"RAIDEN_L2EXT_GRANT_REQ"  # prefill -> decode: share, heartbeat
    L2EXT_GRANT = b"RAIDEN_L2EXT_GRANT"  # decode -> prefill: the share, or why not
    L2EXT_SPILL = b"RAIDEN_L2EXT_SPILL"  # prefill -> decode: read my pages into slots
    L2EXT_SPILL_DONE = b"RAIDEN_L2EXT_SPILL_DONE"  # decode -> prefill: read settled
    L2EXT_FILL = b"RAIDEN_L2EXT_FILL"  # prefill -> decode: register slots for my read
    L2EXT_FILL_READY = b"RAIDEN_L2EXT_FILL_READY"  # decode -> prefill: registered
    L2EXT_RELEASE = b"RAIDEN_L2EXT_RELEASE"  # prefill -> decode: drop my share

    # CommonKVReceiver owns this backend-independent positional message.
    ABORT = b"ABORT"  # decode -> prefill: room, decode ip, decode port


# KV layout tags. A peer of the other layout registers rows of another size,
# so a decode refuses a prefill whose tag differs from its own.
PER_LAYER_KV_LAYOUT = "per-layer"
BLOCK_MAJOR_KV_LAYOUT = "block-major"
UNIFIED_SWA_KV_LAYOUT = "unified-swa"


def _require_port(port: int) -> None:
    if not 1 <= port <= 65535:
        raise ValueError(f"invalid decode_port: expected 1..65535, got {port}")


class PullReq(WireMessage, omit_defaults=True):
    """Ask a prefill rank to publish one room's KV blocks."""

    TAG: ClassVar[bytes] = MessageTag.PULL_REQ
    room: int
    decode_ip: str
    decode_port: int
    decode_pages: int
    # Window pages the decode allocated for the room; the sender registers
    # only the window blocks it will read.
    decode_swa_pages: int = 0
    # Host page ids of the prompt prefix the decode holds in RAM and offers
    # the prefill for recall, in prompt order; empty offers nothing.
    prefix_blocks: list[int] = msgspec.field(default_factory=list)
    # Hybrid sliding-window models: the decode's host pages of the sliding
    # window that ends where prefix_blocks end; empty on full-only models.
    prefix_swa_blocks: list[int] = msgspec.field(default_factory=list)
    # Whether the decode runs with the KV offload to decode DRAM switched on.
    # The prefill fails the room when its own switch differs. Defaults are
    # omitted on the wire, so a prefill from before these fields accepts a
    # decode with the switch off.
    kv_offload: bool = False
    # Whether the decode runs with the L2 extension switched on; as
    # kv_offload, for SGLANG_ENABLE_PREFILL_L2_EXTENSION.
    l2_extension: bool = False

    def __post_init__(self) -> None:
        require_non_negative(self.room, "room")
        require_non_negative(self.decode_pages, "decode_pages")
        require_non_negative(self.decode_swa_pages, "decode_swa_pages")
        _require_port(self.decode_port)


class PrefixPull(WireMessage):
    """Ask the decode to register offered pages [first_page, first_page + num_pages),
    and with them the whole offered window of a hybrid model."""

    TAG: ClassVar[bytes] = MessageTag.PREFIX_PULL
    room: int
    first_page: int
    num_pages: int

    def __post_init__(self) -> None:
        require_non_negative(self.room, "room")
        require_non_negative(self.first_page, "first_page")
        if self.num_pages < 1:
            raise ValueError(f"invalid num_pages: expected >= 1, got {self.num_pages}")


class PrefixReady(WireMessage, omit_defaults=True):
    """Confirm the requested prefix pages are registered for the prefill's read.
    Defaults stay off the wire: a full-only model's reply reads on a prefill
    from before the window fields."""

    TAG: ClassVar[bytes] = MessageTag.PREFIX_READY
    room: int
    # uuid 0 is a refusal: the prefill computes the prompt.
    uuid: int
    endpoint: str
    # The window pages' registration on the decode's SWA host pool; uuid 0 on
    # full-only models and on a refusal.
    swa_uuid: int = 0
    swa_endpoint: str = ""
    page_metadata: list[bytes] = msgspec.field(default_factory=list)
    swa_page_metadata: list[bytes] = msgspec.field(default_factory=list)

    def __post_init__(self) -> None:
        require_non_negative(self.room, "room")
        require_non_negative(self.uuid, "uuid")
        require_non_negative(self.swa_uuid, "swa_uuid")


class PrefixDrop(WireMessage):
    """The prefill gave up a recall after the decode registered its pages:
    it starts no read of the window pages, nor of the full pages with
    ``full`` (False when that read already started)."""

    TAG: ClassVar[bytes] = MessageTag.PREFIX_DROP
    room: int
    full: bool

    def __post_init__(self) -> None:
        require_non_negative(self.room, "room")


class VictimPush(WireMessage, omit_defaults=True):
    """A host-resident session the prefill is about to evict. Defaults stay off
    the wire: a full-only model's push reads on a decode from before the
    window fields.

    ``tokens`` are the session's first ``(first_page + len(blocks)) *
    page_size`` token ids and ``blocks`` the host page ids holding the full KV
    of all but their first ``first_page`` pages on this rank; ``prefill`` and
    ``seq`` are the same on every rank of the prefill engine. A push with
    ``first_page`` is sent as a VictimTailPush only.
    """

    TAG: ClassVar[bytes] = MessageTag.VICTIM_PUSH
    prefill: str
    seq: int
    ack_endpoint: str
    tokens: list[int]
    blocks: list[int]
    # The registered producer UUID and the control endpoint of its host pool.
    uuid: int = 0
    address: str = ""
    # Hybrid sliding-window models: the page-aligned trailing SWA window in
    # the producer's SWA host pool, registered under the same UUID there.
    swa_blocks: list[int] = msgspec.field(default_factory=list)
    swa_address: str = ""
    extra_key: Optional[str] = None
    cache_salt: Optional[str] = None
    page_metadata: list[bytes] = msgspec.field(default_factory=list)
    swa_page_metadata: list[bytes] = msgspec.field(default_factory=list)
    # Pages of ``tokens`` the decode already holds and ``blocks`` leave out.
    first_page: int = 0

    def __post_init__(self) -> None:
        require_non_negative(self.first_page, "first_page")


class VictimTailPush(VictimPush, omit_defaults=True):
    """A VictimPush that leaves out a prefix the decode is known to hold
    (``first_page`` > 0); its own tag keeps it off decodes from before it."""

    TAG: ClassVar[bytes] = MessageTag.VICTIM_TAIL_PUSH

    def __post_init__(self) -> None:
        if self.first_page < 1:
            raise ValueError(
                f"invalid first_page: expected >= 1, got {self.first_page}"
            )


class VictimAck(WireMessage, omit_defaults=True):
    """Whether every decode rank read the pushed pages and inserted the
    session (``stored``), sent once the push is settled or declined.
    ``prefix_missing``: a tail push was declined because some decode rank no
    longer holds the prefix it leaves out. Defaults stay off the wire."""

    TAG: ClassVar[bytes] = MessageTag.VICTIM_ACK
    seq: int
    stored: bool
    prefix_missing: bool = False


def _require_slots(name: str, slots: list[int], pages: list[int]) -> None:
    if len(slots) != len(pages):
        raise ValueError(
            f"invalid {name}: {len(slots)} slots for {len(pages)} source pages"
        )


class L2ExtGrantReq(WireMessage):
    """A prefill rank asks its peer decode rank for a share of the slab, and
    renews it (every heartbeat repeats the request). ``prefill_epoch`` is the
    prefill's incarnation, the same on all its ranks; a new epoch from the
    same ``reply_endpoint`` fences the old one. ``format_tag`` names the model
    and the page layout, which must match the decode's."""

    TAG: ClassVar[bytes] = MessageTag.L2EXT_GRANT_REQ
    prefill_epoch: int
    reply_endpoint: str
    format_tag: str

    def __post_init__(self) -> None:
        require_non_negative(self.prefill_epoch, "prefill_epoch")


class L2ExtGrant(WireMessage, omit_defaults=True):
    """The decode rank's share for the prefill rank: slab pages
    [first_page, first_page + num_pages) of its full pool, and of its SWA pool
    on a hybrid model. ``decode_epoch`` is the decode's incarnation, the same
    on all its ranks; ``grant_epoch`` changes whenever this rank issues the
    share anew, which invalidates what the prefill stored in it. A non-empty
    ``refused`` gives no share. ``pd_in_flight`` reports the decode rank's P/D
    receives in flight, for placement. ``decode_endpoint`` is the decode
    rank's listener, which the request went to."""

    TAG: ClassVar[bytes] = MessageTag.L2EXT_GRANT
    prefill_epoch: int
    decode_epoch: int
    decode_endpoint: str
    grant_epoch: int = 0
    refused: str = ""
    endpoint: str = ""
    first_page: int = 0
    num_pages: int = 0
    swa_endpoint: str = ""
    swa_first_page: int = 0
    swa_num_pages: int = 0
    pd_in_flight: int = 0

    def __post_init__(self) -> None:
        for name in (
            "decode_epoch",
            "first_page",
            "num_pages",
            "swa_first_page",
            "swa_num_pages",
        ):
            require_non_negative(getattr(self, name), name)


class L2ExtSpill(WireMessage, omit_defaults=True):
    """Read the prefill rank's registered host ``pages`` (registered under
    ``uuid`` on the host pool at ``endpoint``) into the slab ``slots`` of its
    share; with the window pages of a hybrid model under the same uuid on the
    SWA host pool. Answered at ``reply_endpoint`` with L2ExtSpillDone once the
    read settled, or at once when the decode cannot take it."""

    TAG: ClassVar[bytes] = MessageTag.L2EXT_SPILL
    prefill_epoch: int
    grant_epoch: int
    reply_endpoint: str
    seq: int
    uuid: int
    endpoint: str
    pages: list[int]
    slots: list[int]
    swa_endpoint: str = ""
    swa_pages: list[int] = msgspec.field(default_factory=list)
    swa_slots: list[int] = msgspec.field(default_factory=list)

    def __post_init__(self) -> None:
        require_non_negative(self.seq, "seq")
        require_non_negative(self.uuid, "uuid")
        _require_slots("slots", self.slots, self.pages)
        _require_slots("swa_slots", self.swa_slots, self.swa_pages)
        if not self.slots:
            raise ValueError("invalid L2ExtSpill: no pages")


class L2ExtSpillDone(WireMessage, omit_defaults=True):
    """Whether the decode rank read the spilled pages into its slots. A
    ``deferred`` spill was never started (pacing kept it queued past its
    deadline): its slots were not written."""

    TAG: ClassVar[bytes] = MessageTag.L2EXT_SPILL_DONE
    seq: int
    ok: bool
    deferred: bool = False


class L2ExtFill(WireMessage, omit_defaults=True):
    """Register the slab ``slots`` (and ``swa_slots`` on the SWA pool, under
    ``swa_uuid``) of the prefill rank's share as the source of its read; always
    answered at ``reply_endpoint``."""

    TAG: ClassVar[bytes] = MessageTag.L2EXT_FILL
    prefill_epoch: int
    grant_epoch: int
    reply_endpoint: str
    seq: int
    uuid: int
    slots: list[int]
    swa_uuid: int = 0
    swa_slots: list[int] = msgspec.field(default_factory=list)

    def __post_init__(self) -> None:
        require_non_negative(self.seq, "seq")
        require_non_negative(self.uuid, "uuid")
        require_non_negative(self.swa_uuid, "swa_uuid")
        if not self.slots:
            raise ValueError("invalid L2ExtFill: no slots")
        if bool(self.swa_slots) != bool(self.swa_uuid):
            raise ValueError("invalid L2ExtFill: swa_slots need a swa_uuid")


class L2ExtFillReady(WireMessage, omit_defaults=True):
    """Whether the decode rank registered the slots of fill ``seq``."""

    TAG: ClassVar[bytes] = MessageTag.L2EXT_FILL_READY
    seq: int
    ok: bool


class L2ExtRelease(WireMessage):
    """The prefill rank gives its share back (its incarnation ends)."""

    TAG: ClassVar[bytes] = MessageTag.L2EXT_RELEASE
    prefill_epoch: int
    reply_endpoint: str


class Blocks(WireMessage, omit_defaults=True):
    """Return symmetric-TP KV block locations and auxiliary data."""

    TAG: ClassVar[bytes] = MessageTag.BLOCKS
    room: int
    blocks: list[int]
    endpoint: str
    swa_blocks: list[int]
    swa_endpoint: str
    aux_blob: bytes
    # The prefill's committed state blocks and its state engine endpoint.
    state_blocks: list[int] = msgspec.field(default_factory=list)
    state_endpoint: str = ""
    # Optional opaque host state metadata (e.g., DSV4 ring shifts).
    state_meta: bytes = b""
    kv_layout: str = PER_LAYER_KV_LAYOUT
    # Optional unified-target speculative draft endpoint and compact SWA page ids.
    draft_endpoint: str = ""
    draft_swa_blocks: list[int] = msgspec.field(default_factory=list)
    # Optional per-page tags from a registered page tag source (e.g. a KV checker):
    # one fixed-size record per page of ``blocks``, then per page of
    # ``swa_blocks``, which start at request page ``swa_page_tags_first``.
    # omit_defaults leaves them off the wire when empty, so an older decode
    # still reads a message without tags.
    page_tags: bytes = b""
    swa_page_tags: bytes = b""
    swa_page_tags_first: int = 0

    def __post_init__(self) -> None:
        require_non_negative(self.room, "room")
        require_non_negative(self.swa_page_tags_first, "swa_page_tags_first")


class Chunk(WireMessage):
    """Publish one chunk of a symmetric-TP prefill transfer."""

    TAG: ClassVar[bytes] = MessageTag.CHUNK
    room: int
    req_id: str
    uuid: int
    start: int
    total_pages: int
    blocks: list[int]
    endpoint: str
    kv_layout: str = PER_LAYER_KV_LAYOUT

    def __post_init__(self) -> None:
        require_non_negative(self.room, "room")
        require_non_negative(self.uuid, "uuid")
        require_non_negative(self.start, "start")
        require_non_negative(self.total_pages, "total_pages")


class ReshardReq(WireMessage, omit_defaults=True):
    """Request a push transfer into an asymmetric-TP decode layout."""

    TAG: ClassVar[bytes] = MessageTag.RESHARD_REQ
    room: int
    decode_ip: str
    decode_port: int
    push_endpoint: str
    decode_blocks: list[int]
    dst_attn_tp: int
    decode_swa_blocks: list[int]
    swa_push_endpoint: str
    # Whether the decode runs with the KV offload to decode DRAM switched on;
    # the prefill fails the room when the switch is on on either side.
    kv_offload: bool = False
    # As kv_offload, for the L2 extension.
    l2_extension: bool = False

    def __post_init__(self) -> None:
        require_non_negative(self.room, "room")
        _require_port(self.decode_port)
        if self.dst_attn_tp < 1:
            raise ValueError(
                f"invalid dst_attn_tp: expected >= 1, got {self.dst_attn_tp}"
            )


class ReshardBlocks(WireMessage):
    """Publish source blocks for a complete resharded transfer."""

    TAG: ClassVar[bytes] = MessageTag.RESHARD_BLOCKS
    room: int
    prefill_blocks: list[int]
    src_rank: int
    aux_blob: bytes
    prefill_swa_blocks: list[int]
    kv_layout: str = PER_LAYER_KV_LAYOUT

    def __post_init__(self) -> None:
        require_non_negative(self.room, "room")
        require_non_negative(self.src_rank, "src_rank")


class ReshardReady(WireMessage):
    """Confirm that decode registered the destination reshard plan."""

    TAG: ClassVar[bytes] = MessageTag.RESHARD_READY
    room: int
    pages: list[int] = msgspec.field(default_factory=list)

    def __post_init__(self) -> None:
        require_non_negative(self.room, "room")


class ReshardChunk(WireMessage):
    """Publish source blocks for one chunk of a resharded transfer."""

    TAG: ClassVar[bytes] = MessageTag.RESHARD_CHUNK
    room: int
    index: int
    start: int
    total_pages: int
    blocks: list[int]
    src_rank: int
    kv_layout: str = PER_LAYER_KV_LAYOUT

    def __post_init__(self) -> None:
        require_non_negative(self.room, "room")
        require_non_negative(self.index, "index")
        require_non_negative(self.start, "start")
        require_non_negative(self.total_pages, "total_pages")
        require_non_negative(self.src_rank, "src_rank")


class ReshardChunkReady(WireMessage):
    """Confirm that decode registered one chunk's reshard plan."""

    TAG: ClassVar[bytes] = MessageTag.RESHARD_CHUNK_READY
    room: int
    index: int
    uuid: int

    def __post_init__(self) -> None:
        require_non_negative(self.room, "room")
        require_non_negative(self.index, "index")
        require_non_negative(self.uuid, "uuid")


class RoomFailed(WireMessage):
    """Tell a decode rank that the prefill rank has already failed a room.

    The prefill sends it when a request for the room's KV (PULL_REQ,
    RESHARD_REQ or PIPELINE_REQ) finds the room tombstoned. It is the mirror
    of ABORT.
    """

    TAG: ClassVar[bytes] = MessageTag.ROOM_FAILED
    room: int
    reason: str

    def __post_init__(self) -> None:
        require_non_negative(self.room, "room")


def decode_text(frame: bytes, field: str) -> str:
    """Decode a named ASCII frame from the legacy ABORT message."""
    try:
        return frame.decode("ascii")
    except UnicodeDecodeError as exc:
        raise ValueError(f"invalid {field}: expected ASCII text") from exc


def read_aux_blob(
    aux_data_ptrs: List[int], aux_item_lens: List[int], aux_index: int
) -> bytes:
    """Serialize every aux buffer's slot at ``aux_index`` into one blob.

    Aux buffers (first sampled token, logprobs, bootstrap_room, ...) live on
    host (CPU) memory, so the slots are read directly via their data pointers.
    """
    parts: List[bytes] = []
    for ptr, item_len in zip(aux_data_ptrs, aux_item_lens):
        addr = ptr + item_len * aux_index
        parts.append(bytes((ctypes.c_byte * item_len).from_address(addr)))
    out = struct.pack("<I", len(parts))
    for p in parts:
        out += struct.pack("<I", len(p)) + p
    return out


def write_aux_blob(
    aux_data_ptrs: List[int], aux_item_lens: List[int], aux_index: int, blob: bytes
) -> None:
    """Inverse of ``read_aux_blob``: scatter the blob into local aux slots."""
    off = 0
    (count,) = struct.unpack_from("<I", blob, off)
    off += 4
    for i in range(count):
        (ln,) = struct.unpack_from("<I", blob, off)
        off += 4
        data = blob[off : off + ln]
        off += ln
        addr = aux_data_ptrs[i] + aux_item_lens[i] * aux_index
        dst = (ctypes.c_byte * ln).from_address(addr)
        dst[:] = data
