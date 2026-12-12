from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Dict, List, Optional

import torch

from sglang.srt.arg_groups.model_override_base import resolving_view
from sglang.srt.arg_groups.overrides import declare_resolution
from sglang.srt.dllm.algorithm.base import DllmAlgorithm, DllmRunOutput
from sglang.srt.dllm.config import DllmConfig
from sglang.srt.model_executor.cuda_graph_config import Backend, Phase, with_phase
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.model_runner import ModelRunner
from sglang.srt.sampling.sampling_params import REQUEST_REASONING_END_TOKEN_IDS_KEY

if TYPE_CHECKING:
    from sglang.srt.managers.schedule_batch import Req
    from sglang.srt.server_args import ServerArgs


# The request penalties of Clover's generation_config, declared like #46927.
PREFERRED_SAMPLING_PARAMS: Dict[str, float] = {
    "presence_penalty": 0.9,
    "repetition_penalty": 1.05,
}

PENALTY_DEFAULTS: Dict[str, Any] = {
    "presence_penalty": 0.0,
    "frequency_penalty": 0.0,
    "repetition_penalty": 1.0,
    "dllm_length_penalty": 0.0,
    "dllm_length_penalty_start": 8192,
    "dllm_length_penalty_window": 8192,
    "dllm_think_end_bias": 0.0,
    "dllm_think_end_start": 4096,
    "dllm_think_end_window": 4096,
    "dllm_think_end_token_id": None,
}

# Settings read from generation_config, the algorithm YAML and custom_params.
# The other three penalties are regular sampling params.
_DLLM_SETTING_KEYS = (
    "dllm_length_penalty",
    "dllm_length_penalty_start",
    "dllm_length_penalty_window",
    "dllm_think_end_bias",
    "dllm_think_end_start",
    "dllm_think_end_window",
    "dllm_think_end_token_id",
)

_ALGORITHM_CONFIG_KEYS = frozenset(
    {"block_size", "threshold", "seed", *_DLLM_SETTING_KEYS}
)

_CUSTOM_PARAM_KEYS = frozenset(
    {
        "threshold",
        "pad_token_id",
        *_DLLM_SETTING_KEYS,
        "__req__",
        REQUEST_REASONING_END_TOKEN_IDS_KEY,
    }
)


def _validate_clover_settings(
    settings: Dict[str, Any],
    vocab_size: Optional[int] = None,
    require_think_end_token: bool = True,
) -> Optional[str]:
    threshold = settings.get("threshold", 0.95)
    if (
        isinstance(threshold, bool)
        or not isinstance(threshold, (int, float))
        or not math.isfinite(threshold)
        or not 0.0 <= float(threshold) <= 1.0
    ):
        return "threshold must be finite and in [0, 1]"

    for name in ("presence_penalty", "frequency_penalty"):
        val = settings.get(name, PENALTY_DEFAULTS[name])
        if (
            isinstance(val, bool)
            or not isinstance(val, (int, float))
            or not math.isfinite(val)
            or not -2.0 <= float(val) <= 2.0
        ):
            return f"{name} must be finite and in [-2, 2]"

    rep = settings.get("repetition_penalty", 1.0)
    if (
        isinstance(rep, bool)
        or not isinstance(rep, (int, float))
        or not math.isfinite(rep)
        or not 0.0 < float(rep) <= 2.0
    ):
        return "repetition_penalty must be finite and in (0, 2]"

    for prefix, strength_key in (
        ("dllm_length_penalty", "dllm_length_penalty"),
        ("dllm_think_end", "dllm_think_end_bias"),
    ):
        strength = settings.get(strength_key, PENALTY_DEFAULTS[strength_key])
        if (
            isinstance(strength, bool)
            or not isinstance(strength, (int, float))
            or not math.isfinite(strength)
            or float(strength) < 0.0
        ):
            return f"{strength_key} must be finite and nonnegative"
        for suffix, minimum in (("start", 0), ("window", 1)):
            key = f"{prefix}_{suffix}"
            val = settings.get(key, PENALTY_DEFAULTS[key])
            if isinstance(val, bool) or not isinstance(val, int) or val < minimum:
                return f"{key} must be an integer >= {minimum}"

    close = settings.get("dllm_think_end_token_id")
    if close is not None and not _is_token_id(close, vocab_size):
        return "dllm_think_end_token_id must be a valid token ID"
    if (
        require_think_end_token
        and float(settings.get("dllm_think_end_bias", 0.0)) > 0.0
        and close is None
    ):
        return "dllm_think_end_bias requires dllm_think_end_token_id"

    return None


def _is_token_id(value: Any, vocab_size: Optional[int]) -> bool:
    return (
        not isinstance(value, bool)
        and isinstance(value, int)
        and value >= 0
        and (vocab_size is None or value < vocab_size)
    )


def _penalties_active(settings: Dict[str, Any]) -> bool:
    return (
        float(settings["frequency_penalty"]) != 0.0
        or float(settings["presence_penalty"]) != 0.0
        or float(settings["repetition_penalty"]) != 1.0
        or float(settings["dllm_length_penalty"]) > 0.0
        or float(settings["dllm_think_end_bias"]) > 0.0
    )


def apply_clover_penalties(
    row_logits: torch.Tensor,
    block: torch.Tensor,
    mask_id: int,
    counts: Optional[torch.Tensor],
    committed_len: int,
    settings: Dict[str, Any],
    stop_ids: Optional[torch.Tensor],
) -> torch.Tensor:
    """Apply Clover's response-only penalties and ramps to [block, vocab] FP32 logits.

    Matches the operation order and FP32 rounding of HF's
    ``CloverPenaltyState.apply``. A ramp that is still zero for the whole block
    is skipped, which leaves the logits bit-identical.
    """
    if not _penalties_active(settings):
        return row_logits

    freq_pen = float(settings["frequency_penalty"])
    pres_pen = float(settings["presence_penalty"])
    rep_pen = float(settings["repetition_penalty"])
    len_pen = float(settings["dllm_length_penalty"])
    think_bias = float(settings["dllm_think_end_bias"])
    seen = counts > 0

    if freq_pen != 0.0:
        row_logits.sub_(counts.to(torch.float32) * freq_pen)
    if pres_pen != 0.0:
        row_logits.sub_(seen.to(torch.float32) * pres_pen)
    if rep_pen != 1.0:
        scaled_rep = torch.where(
            row_logits < 0.0,
            row_logits * rep_pen,
            row_logits / rep_pen,
        )
        row_logits.copy_(torch.where(seen.unsqueeze(0), scaled_rep, row_logits))

    last_position = committed_len + row_logits.shape[0]
    positions = committed_len + torch.arange(
        1, row_logits.shape[0] + 1, device=row_logits.device, dtype=torch.float32
    )

    length_start = settings["dllm_length_penalty_start"]
    if len_pen > 0.0 and stop_ids is not None and last_position > length_start:
        len_ramp = (
            (positions - float(length_start))
            / float(settings["dllm_length_penalty_window"])
        ).clamp(0.0, 1.0) * len_pen
        row_logits[:, stop_ids] = row_logits[:, stop_ids] + len_ramp[:, None]

    think_start = settings["dllm_think_end_start"]
    if think_bias > 0.0 and last_position > think_start:
        close = int(settings["dllm_think_end_token_id"])
        # The whole block gets the bias until a close token is committed or visible.
        visible_close = bool(((block != mask_id) & (block == close)).any())
        if not (bool(seen[close]) or visible_close):
            think_ramp = (
                (positions - float(think_start))
                / float(settings["dllm_think_end_window"])
            ).clamp(0.0, 1.0) * think_bias
            row_logits[:, close] = row_logits[:, close] + think_ramp

    return row_logits


def predict_with_confidence(
    row_logits: torch.Tensor,
    temperature: float,
    top_k: int,
    top_p: float,
    generator: Optional[torch.Generator] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pick one token per row. Confidence is its post-penalty T=1 probability.

    sglang encodes greedy as top_k == 1. That takes the argmax, so exact ties
    resolve to the lowest token ID, as in HF.
    """
    if top_k == 1:
        prediction = row_logits.argmax(dim=-1)
    else:
        scaled = row_logits / temperature
        if 0 < top_k < scaled.shape[-1]:
            cutoff = scaled.topk(top_k, dim=-1).values[:, -1:]
            scaled = scaled.masked_fill(scaled < cutoff, -float("inf"))
        if top_p < 1.0:
            sorted_logits, order = scaled.sort(dim=-1, descending=True)
            probs = sorted_logits.softmax(dim=-1)
            remove = (probs.cumsum(dim=-1) - probs) > top_p
            sorted_logits = sorted_logits.masked_fill(remove, -float("inf"))
            scaled = torch.empty_like(scaled).scatter(-1, order, sorted_logits)
        # One draw per row from a seeded host generator, so every TP rank picks
        # the same token. With u below the row total, the first cdf > u is never
        # a zero-probability token.
        cdf = scaled.softmax(dim=-1).cumsum(dim=-1)
        u = torch.rand((cdf.shape[0], 1), generator=generator, dtype=cdf.dtype).to(
            cdf.device
        )
        prediction = (cdf > u * cdf[:, -1:]).to(torch.int32).argmax(dim=-1)

    confidence = row_logits.softmax(dim=-1).gather(-1, prediction[:, None]).squeeze(-1)
    return prediction, confidence


@dataclass
class _BlockState:
    """One request's denoising state for the current block, kept on the host."""

    current: torch.Tensor  # [block] token IDs, mask_id where still pending
    pending: torch.Tensor  # [block] bool
    counts: Optional[torch.Tensor]  # [vocab] committed response counts
    committed_len: int
    settings: Dict[str, Any]
    stop_ids: Optional[torch.Tensor]
    temperature: float
    top_k: int
    top_p: float
    generator: Optional[torch.Generator]
    steps: int = 0


class CloverLowConfidence(DllmAlgorithm):
    """Block LowConfidence sampler for CloverMoeModelLM with clean-state commit."""

    supported_architectures = ("CloverMoeModelLM",)
    requires_separate_context_encoding = True
    required_attention_backend = None

    @classmethod
    def configure_server_args(cls, server_args: ServerArgs) -> None:
        cfg = resolving_view(server_args)
        preferred = cfg.preferred_sampling_params or {}
        if isinstance(preferred, str):
            preferred = json.loads(preferred)
        declare_resolution(
            server_args,
            cls.__name__,
            disable_radix_cache=True,
            cuda_graph_config=with_phase(
                cfg.cuda_graph_config,
                Phase.PREFILL,
                backend=Backend.DISABLED,
            ),
            preferred_sampling_params={**PREFERRED_SAMPLING_PARAMS, **preferred},
        )

    @classmethod
    def validate_request(cls, req: Req) -> Optional[str]:
        sp = req.sampling_params
        unsupported = [
            name
            for name, value in (
                ("min_new_tokens", sp.min_new_tokens != 0),
                ("min_p", sp.min_p != 0.0),
                ("n", sp.n != 1),
                ("beam_width", sp.beam_width not in (None, 1)),
                ("logit_bias", sp.logit_bias),
                ("json_schema", sp.json_schema is not None),
                ("regex", sp.regex is not None),
                ("ebnf", sp.ebnf is not None),
                ("structural_tag", sp.structural_tag is not None),
                ("return_logprob", req.return_logprob),
                ("top_logprobs_num", req.logprob.top_logprobs_num),
                ("token_ids_logprob", req.logprob.token_ids_logprob),
                ("return_flat_raw_top_logprobs", req.return_flat_raw_top_logprobs),
                ("custom_logit_processor", req.custom_logit_processor),
                ("return_sampling_mask", req.return_sampling_mask),
            )
            if value
        ]
        if unsupported:
            return (
                "CloverMoeModelLM with CloverLowConfidence does not support "
                + ", ".join(unsupported)
            )

        if not math.isfinite(sp.temperature) or sp.temperature < 0.0:
            return "temperature must be finite and >= 0"
        if not math.isfinite(sp.top_p) or not 0.0 < sp.top_p <= 1.0:
            return "top_p must be in (0, 1]"

        custom = sp.custom_params or {}
        if not isinstance(custom, dict):
            return "custom_params must be a dictionary"
        if "thinking_budget" in custom:
            return (
                "CloverLowConfidence does not support thinking_budget. Use the "
                "dllm_think_end_* custom_params to bias the end of thinking"
            )
        unknown_keys = sorted(set(custom) - _CUSTOM_PARAM_KEYS)
        if unknown_keys:
            return f"Unsupported Clover custom_params: {', '.join(unknown_keys)}"
        pad = custom.get("pad_token_id")
        if pad is not None and not _is_token_id(pad, req.vocab_size):
            return "pad_token_id must be a valid token ID"

        trial = {
            **PENALTY_DEFAULTS,
            "presence_penalty": sp.presence_penalty,
            "frequency_penalty": sp.frequency_penalty,
            "repetition_penalty": sp.repetition_penalty,
            **{
                key: custom[key]
                for key in ("threshold", *_DLLM_SETTING_KEYS)
                if custom.get(key) is not None
            },
        }
        # Without a request token ID, generation_config must supply it, which
        # _load_model_defaults checks.
        return _validate_clover_settings(
            trial,
            vocab_size=req.vocab_size,
            require_think_end_token="dllm_think_end_token_id" in custom,
        )

    def __init__(self, config: DllmConfig):
        super().__init__(config)
        self.algorithm_config = dict(config.algorithm_config)
        unknown_keys = sorted(set(self.algorithm_config) - _ALGORITHM_CONFIG_KEYS)
        if unknown_keys:
            raise ValueError(
                f"Unsupported CloverLowConfidence config keys: {', '.join(unknown_keys)}"
            )
        self.seed = self.algorithm_config.get("seed")
        if self.seed is not None and (
            isinstance(self.seed, bool) or not isinstance(self.seed, int)
        ):
            raise ValueError("seed must be an integer")

        self.vocab_size: Optional[int] = None
        self._model_defaults: Optional[Dict[str, Any]] = None
        self._model_pad_id: Optional[int] = None

    def _load_model_defaults(self, model_runner: ModelRunner) -> None:
        """Resolve settings from the HF config, generation_config, then the YAML."""
        model_config = model_runner.model_config
        hf_config = model_config.hf_config
        if self.block_size <= 0 or hf_config.block_size % self.block_size:
            raise ValueError(
                f"The dLLM block_size {self.block_size} must divide Clover's "
                f"configured block_size {hf_config.block_size}"
            )

        defaults = {
            **PENALTY_DEFAULTS,
            "threshold": hf_config.denoising_config["threshold"],
        }
        pad_id = hf_config.pad_token_id
        generation = model_config.hf_generation_config
        if generation is not None:
            generation_values = generation.to_dict()
            for key in _DLLM_SETTING_KEYS:
                if generation_values.get(key) is not None:
                    defaults[key] = generation_values[key]
            if generation.pad_token_id is not None:
                pad_id = generation.pad_token_id
        for key in ("threshold", *_DLLM_SETTING_KEYS):
            if self.algorithm_config.get(key) is not None:
                defaults[key] = self.algorithm_config[key]

        err = _validate_clover_settings(defaults, vocab_size=hf_config.vocab_size)
        if err is not None:
            raise ValueError(f"Invalid Clover model or algorithm config: {err}")

        self.vocab_size = hf_config.vocab_size
        self._model_defaults = defaults
        self._model_pad_id = pad_id

    def run(
        self,
        model_runner: ModelRunner,
        forward_batch: ForwardBatch,
        algo_states: Optional[List[Any]] = None,
    ) -> DllmRunOutput:
        if not forward_batch.forward_mode.is_dllm_extend():
            if forward_batch.input_ids.numel() == 0:
                return None, [], None, None, False
            out = model_runner.forward(forward_batch, pp_proxy_tensors=None)
            return out.logits_output, [], None, None, out.can_run_graph

        if self._model_defaults is None:
            self._load_model_defaults(model_runner)
        return super().run(model_runner, forward_batch, algo_states)

    def _block_start_list(self, forward_batch: ForwardBatch) -> List[int]:
        return [0] * forward_batch.batch_size

    def max_steps(self, block_size: int) -> int:
        return block_size

    def _block_logits(
        self, forward_batch: ForwardBatch, full_logits: torch.Tensor
    ) -> torch.Tensor:
        # step() copies the padded rows and slices on the host. Slicing on the
        # device compiles a TPU program per batch size.
        return full_logits

    def _batch_reqs(self, forward_batch: ForwardBatch) -> List[Req]:
        # dLLM batches run without forward isolation, so the orchestrator still
        # points at the ScheduleBatch.
        orchestrator = forward_batch.sampling_info.penalizer_orchestrator
        if orchestrator is None:
            raise RuntimeError(
                "CloverLowConfidence reads requests through the penalizer orchestrator"
            )
        reqs = orchestrator.reqs()
        if len(reqs) != forward_batch.batch_size:
            raise RuntimeError(
                f"Expected {forward_batch.batch_size} requests, got {len(reqs)}"
            )
        return reqs

    def _request_seed(self, req: Req, committed_len: int) -> int:
        seed = req.sampling_params.sampling_seed
        if seed is None:
            seed = self.seed
        key = req.rid if seed is None else int(seed)
        digest = hashlib.blake2b(f"{key}:{committed_len}".encode(), digest_size=8)
        return int.from_bytes(digest.digest(), "little") & ((1 << 63) - 1)

    def _request_settings(self, req: Req) -> Dict[str, Any]:
        sp = req.sampling_params
        custom = sp.custom_params or {}
        settings = {
            **self._model_defaults,
            "presence_penalty": sp.presence_penalty,
            "frequency_penalty": sp.frequency_penalty,
            "repetition_penalty": sp.repetition_penalty,
        }
        for key in ("threshold", *_DLLM_SETTING_KEYS):
            if custom.get(key) is not None:
                settings[key] = custom[key]
        err = _validate_clover_settings(settings, vocab_size=self.vocab_size)
        if err is not None:
            raise ValueError(err)
        return settings

    def _length_penalty_stop_ids(
        self, req: Req, settings: Dict[str, Any]
    ) -> Optional[torch.Tensor]:
        """The EOS, stop and pad IDs that the length ramp raises, as in HF."""
        if float(settings["dllm_length_penalty"]) <= 0.0:
            return None
        sp = req.sampling_params
        stop = set(req.eos_token_ids or ()) | set(sp.stop_token_ids or ())
        pad_id = (sp.custom_params or {}).get("pad_token_id")
        if pad_id is None:
            pad_id = self._model_pad_id
        if pad_id is None:
            pad_id = min(stop, default=0)
        stop.add(pad_id)
        stop_ids = sorted(i for i in stop if 0 <= i < self.vocab_size)
        return torch.tensor(stop_ids, dtype=torch.long) if stop_ids else None

    def _committed_counts(
        self, req: Req, settings: Dict[str, Any]
    ) -> Optional[torch.Tensor]:
        """Token counts of the committed response. Prompt tokens never count."""
        if not _penalties_active(settings):
            return None
        history = torch.tensor(req.output_ids, dtype=torch.long)
        history = history[(history >= 0) & (history < self.vocab_size)]
        return torch.bincount(history, minlength=self.vocab_size)

    def _new_block_state(self, req: Req) -> _BlockState:
        sp = req.sampling_params
        settings = self._request_settings(req)
        committed_len = len(req.output_ids)
        generator = None
        if sp.top_k != 1:
            generator = torch.Generator(device="cpu")
            generator.manual_seed(self._request_seed(req, committed_len))
        return _BlockState(
            current=torch.full((self.block_size,), self.mask_id, dtype=torch.long),
            pending=torch.ones((self.block_size,), dtype=torch.bool),
            counts=self._committed_counts(req, settings),
            committed_len=committed_len,
            settings=settings,
            stop_ids=self._length_penalty_stop_ids(req, settings),
            temperature=sp.temperature,
            top_k=sp.top_k,
            top_p=sp.top_p,
            generator=generator,
        )

    def init_step_state(self, forward_batch: ForwardBatch) -> List[_BlockState]:
        return [self._new_block_state(req) for req in self._batch_reqs(forward_batch)]

    def prepare_inputs(
        self,
        model_runner: ModelRunner,
        forward_batch: ForwardBatch,
        states: List[_BlockState],
    ) -> None:
        self._write_input_ids(forward_batch, states)

    def _write_input_ids(
        self, forward_batch: ForwardBatch, states: List[_BlockState]
    ) -> None:
        flat = torch.cat([state.current for state in states])
        target = forward_batch.input_ids
        if target.device.type == "cpu":
            target.copy_(flat)
        else:
            forward_batch.input_ids = flat.to(device=target.device, dtype=target.dtype)

    def step(
        self,
        forward_batch: ForwardBatch,
        full_logits: torch.Tensor,
        states: List[_BlockState],
    ) -> List[bool]:
        # Copy in the device dtype and upcast on the host. copy=True keeps CPU
        # logits unaliased.
        rows = forward_batch.batch_size * self.block_size
        logits = full_logits.detach().to("cpu", copy=True)[:rows].float()
        logits = logits.reshape(forward_batch.batch_size, self.block_size, -1)
        done = [
            self._step_block(row_logits, state)
            for row_logits, state in zip(logits, states)
        ]
        self._write_input_ids(forward_batch, states)
        return done

    def _step_block(self, row_logits: torch.Tensor, state: _BlockState) -> bool:
        # A finished block waits for the rest of the batch unchanged.
        if not bool(state.pending.any()):
            return True

        row_logits[:, self.mask_id] = -float("inf")
        apply_clover_penalties(
            row_logits=row_logits,
            block=state.current,
            mask_id=self.mask_id,
            counts=state.counts,
            committed_len=state.committed_len,
            settings=state.settings,
            stop_ids=state.stop_ids,
        )
        prediction, confidence = predict_with_confidence(
            row_logits,
            temperature=state.temperature,
            top_k=state.top_k,
            top_p=state.top_p,
            generator=state.generator,
        )

        confidence = confidence.masked_fill(~state.pending, -float("inf"))
        transfer = (confidence > float(state.settings["threshold"])) & state.pending
        if not bool(transfer.any()):
            transfer[confidence.argmax()] = True
        state.current = torch.where(transfer, prediction, state.current)
        state.pending &= ~transfer
        state.steps += 1

        still_pending = bool(state.pending.any())
        if still_pending and state.steps >= self.max_steps(self.block_size):
            raise RuntimeError("Denoising step limit reached with unresolved masks")
        return not still_pending


Algorithm = CloverLowConfidence
