"""Runtime policy of the DeepSeek-V4.1 TP8 layout (attention TP8, no DP attention).

Every rank of the layout's one attention-TP group runs the same requests on
replicated rows, so nothing needs the request or row counts aligned to the
attention-TP size. Alignment would make a single request's verify run as
several (a 6-row verify padded to 8 rows).

Every caller that used ``attn_tp_size`` as an alignment multiple asks
``attn_tp_request_align()`` instead: 1 under the TP8 layout, else the
attention-TP size.
"""

from __future__ import annotations

from typing import Optional

from sglang_tpu.envs import envs

_DSV41_ARCH = "DeepseekV4ForCausalLM"


def _parallel():
    from sglang.srt.runtime_context import get_parallel

    return get_parallel()


# (published server args, answer): one process can re-publish a new engine's
# args (last-publish-wins), so the answer is only reused for the same object.
_SERVES_DSV41: Optional[tuple] = None


def _serves_dsv41() -> bool:
    """The served (target) model is DeepSeek-V4.1 (the TP8 layout policy must
    not leak to other models that run attention TP8 with the switch set).

    Cached per published server-args object. A lookup that fails (no published
    server args yet, or an unloaded config) is not cached: an early False must
    not switch the policy off."""
    global _SERVES_DSV41
    from sglang.srt.arg_groups.model_override_base import model_config_of
    from sglang.srt.runtime_context import get_server_args

    try:
        server_args = get_server_args()
    except Exception:  # no server args published (yet): not enabled, not cached
        return False
    if _SERVES_DSV41 is not None and _SERVES_DSV41[0] is server_args:
        return _SERVES_DSV41[1]
    try:
        hf_config = model_config_of(server_args).hf_config
    except Exception:  # an unreadable config: not enabled, not cached
        return False
    if hf_config is None:  # a config not loaded yet: not enabled, not cached
        return False
    answer = _is_dsv41(hf_config)
    _SERVES_DSV41 = (server_args, answer)
    return answer


def _serves_dsv41_cache_clear() -> None:
    global _SERVES_DSV41
    _SERVES_DSV41 = None


_serves_dsv41.cache_clear = _serves_dsv41_cache_clear


def _is_dsv41(hf_config) -> bool:
    # DeepSeek-V4.0 shares the DeepseekV4ForCausalLM architecture; only the
    # model_type tells V4.1 apart.
    archs = getattr(hf_config, "architectures", None) or []
    return (
        _DSV41_ARCH in archs
        and getattr(hf_config, "model_type", None) == "deepseek_v41"
    )


# TP8 layout's attention side: attention TP over the whole host, no DP attention.
TP8_LAYOUT_ATTN_TP = 8


def dsv41_tp8_layout_enabled() -> bool:
    """SGLANG_TPU_DSV41_TP8_LAYOUT is set, the served model is DeepSeek-V4.1 and
    the layout is plain TP8 attention: attn_tp == tp == 8, attention DP 1 and DP 1
    (no DP attention), no PP."""
    if not envs.SGLANG_TPU_DSV41_TP8_LAYOUT.get():
        return False
    parallel = _parallel()
    return (
        parallel.attn_tp_size == TP8_LAYOUT_ATTN_TP
        and parallel.tp_size == TP8_LAYOUT_ATTN_TP
        and parallel.attn_dp_size == 1
        and getattr(parallel, "dp_size", 1) == 1
        and not getattr(parallel, "attn_dp_enabled", False)
        and getattr(parallel, "pp_size", 1) == 1
        and _serves_dsv41()
    )


def attn_tp_request_align(attn_tp_size: Optional[int] = None) -> int:
    """Multiple that request/row counts are aligned to under attention TP, at
    runtime (reads the published parallel namespace). Callers at argument
    resolution align to the attention-TP size: the TP8 layout is decided at
    runtime."""
    if attn_tp_size is None:
        attn_tp_size = _parallel().attn_tp_size
    # The TP8 layout replicates every row on all 8 ranks.
    if attn_tp_size == TP8_LAYOUT_ATTN_TP and dsv41_tp8_layout_enabled():
        return 1
    return attn_tp_size
