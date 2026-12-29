"""One-chip probe of the spec request features' serving-time compiles (~15 min).

Warms as the chain spec worker does (warmup_request_features,
DevicePenaltyTable.warmup, warmup_penalized_verify), then runs the two paths the
2026-11-26 SLICE re-validation saw compile, counting torch_tpu cache misses (new
programs) per stretch. Every count after the warmup should be 0.

1. Logprobs prefill: the featured-prefill hook (sample_host_padded_grammar) at
   every live request count 1..CAP, logits as a view of the extend-cap buffer, a
   plain argmax standing in for the sampler. Misses are attributed to the hook's
   recompilation points ("featured prefill: uploads", "adjust + logprob matrix",
   "sampler", "token sync + token logprobs"); at temperature 0.7 and 0 (all greedy).
2. First penalized decode: a batch of one frequency-penalized and plain requests
   at each bucket; table sync (row writes), update_penalties, the verify's
   gathers and the modifier programs at each verify width.
3. Slot writes: a whole row to every slot, then entry writes of 1-3 tokens per
   request, as joins and decode steps issue them.

Run pinned to one chip with PYTHONPATH at the spec tree (as f24_onechip_probe.py):

    python3 benchmark/tpu/glm_loop/request_features_probe.py [--vocab 154880] \\
        [--cap 64] [--buckets 1,2,4,8,16,32,48,64] [--widths 6,1] [--json out.json]

--device cpu dry-runs the logic on the host (misses always 0).
"""

from __future__ import annotations

import argparse
import contextlib
import json
from types import SimpleNamespace
from unittest.mock import patch

import torch


class _Req:
    """A request the device table can hold weakly, with core's penalizer fields."""

    def __init__(self, rid: str, sampling_params):
        self.rid = rid
        self.sampling_params = sampling_params
        self.eos_token_ids = {1}
        self.tokenizer = SimpleNamespace(additional_stop_token_ids=None, eos_token_id=1)
        self.output_ids: list[int] = []


class _Batch:
    """The orchestrator's weakly referenced batch."""

    def __init__(self, reqs):
        self.reqs, self.device = reqs, "cpu"


def _misses_fn(device: torch.device):
    if device.type == "cpu":
        return lambda: 0

    def misses() -> int:
        torch.accelerator.synchronize()
        return torch.tpu._get_cache_misses()

    return misses


def _bucket(buckets: list[int], n: int) -> int:
    return next(b for b in buckets if b >= n)


def _host_info(*, live: int, bucket: int, vocab: int, device, temperature: float):
    """Host-padded params; temperature 0 is an all-greedy batch (top_k 1, T 1)."""
    greedy = temperature == 0
    from sglang_tpu.experimental.sampling.sampling_batch_info import (
        HostPaddedSamplingInfo,
    )

    info = HostPaddedSamplingInfo(
        temperatures=torch.full((live, 1), 1.0 if greedy else temperature),
        top_ps=torch.ones(live),
        top_ks=torch.full((live,), 1 if greedy else 1 << 30, dtype=torch.int32),
        min_ps=torch.zeros(live),
        is_all_greedy=greedy,
        is_any_greedy=greedy,
        need_top_p_sampling=False,
        need_top_k_sampling=False,
        need_min_p_sampling=False,
        vocab_size=vocab,
        device=device,
        host_pad_bs=lambda bs: bucket,
        real_batch_size=live,
    )
    info._store_host_params(info._live_host_params(), live)
    return info


def probe_logprob_prefill(args, device, misses, out, *, temperature: float) -> None:
    """Stretch -> new programs per live count of a logprobs prefill."""
    from sglang.srt.layers.logits_processor import LogitsProcessorOutput
    from sglang.srt.model_executor.forward_batch_info import ForwardMode
    from sglang_tpu.envs import envs as tpu_envs
    from sglang_tpu.hooks import experimental_spec

    seen = {}
    last = [misses()]

    def point(label: str) -> None:
        now = misses()
        if now != last[0]:
            seen[label] = seen.get(label, 0) + now - last[0]
        last[0] = now

    def sampler(runner, logits_output, forward_batch):
        return torch.argmax(logits_output.next_token_logits, dim=-1)

    # The argmax at each bucket, outside the counted window: the real sampler is
    # warmed by the worker's extend warmup.
    for bucket in args.buckets:
        torch.argmax(torch.zeros((args.cap, args.vocab), device=device)[:bucket], -1)
    report = {}
    with (
        tpu_envs.SGLANG_TPU_SPEC_REQUEST_FEATURES.override(True),
        patch.object(experimental_spec, "recompilation_point", point),
    ):
        for live in range(1, args.cap + 1):
            bucket = _bucket(args.buckets, live)
            info = _host_info(
                live=live,
                bucket=bucket,
                vocab=args.vocab,
                device=device,
                temperature=temperature,
            )
            buffer = torch.randn((args.cap, args.vocab)).to(device) + 0
            logits = buffer if bucket == args.cap else buffer[:bucket]
            del buffer
            logits_output = LogitsProcessorOutput(next_token_logits=logits)
            del logits
            forward_batch = SimpleNamespace(
                sampling_info=info,
                forward_mode=ForwardMode.EXTEND,
                return_logprob=True,
                top_logprobs_nums=[5] * live,
                token_ids_logprobs=None,
            )
            seen.clear()
            last[0] = misses()
            experimental_spec.sample_host_padded_grammar(
                sampler, None, logits_output, forward_batch
            )
            logits_output.next_token_logprobs.cpu()
            point("after the hook")
            report[live] = dict(seen)
    out[f"logprob_prefill_new_programs_by_live_count_T{temperature}"] = report


def probe_penalized_decode(args, device, misses, out) -> None:
    """Stage -> new programs of the first penalized decode at each bucket and width."""
    from sglang.srt.sampling import penaltylib
    from sglang.srt.sampling.sampling_params import SamplingParams
    from sglang_tpu.envs import envs as tpu_envs
    from sglang_tpu.experimental.sampling import sampling_batch_info
    from sglang_tpu.experimental.speculative.request_feature_ops import (
        VerifyLogitModifiers,
        apply_logit_modifiers,
    )

    report = {}
    with (
        tpu_envs.SGLANG_TPU_SPEC_REQUEST_FEATURES.override(True),
        patch.object(sampling_batch_info, "device_penalty_table", lambda: args.table),
    ):
        for bucket in args.buckets:
            live = bucket
            # One request with both penalty kinds, the rest plain.
            reqs = [
                _Req(
                    f"r{bucket}-0",
                    SamplingParams(frequency_penalty=0.5, repetition_penalty=1.2),
                )
            ]
            reqs += [_Req(f"r{bucket}-{i}", SamplingParams()) for i in range(1, live)]
            batch = _Batch(reqs)
            orchestrator = penaltylib.BatchedPenalizerOrchestrator(
                vocab_size=args.vocab,
                batch=batch,
                device="cpu",
                penalizers={
                    penaltylib.BatchedFrequencyPenalizer,
                    penaltylib.BatchedMinNewTokensPenalizer,
                    penaltylib.BatchedPresencePenalizer,
                    penaltylib.BatchedRepetitionPenalizer,
                },
            )
            info = _host_info(
                live=live,
                bucket=bucket,
                vocab=args.vocab,
                device=device,
                temperature=1.0,
            )
            info.penalizer_orchestrator = orchestrator
            info.penalty_output_lens = [0] * live
            info.decoding = True
            slots = [1 + (i % (args.table.additive.shape[0] - 1)) for i in range(live)]
            for req in reqs:
                req.output_ids = [5, 7, 5]
            stages = {}
            m0 = misses()
            info.cumulate_output_tokens(
                [req.output_ids for req in reqs], reqs=reqs, slots=slots
            )
            m1 = misses()
            stages["table sync (row writes)"] = m1 - m0
            info.update_penalties()
            slot_tensor = torch.tensor(slots, dtype=torch.int64).to(device)
            m2 = misses()
            for width in args.widths:
                additive, scaling = info.device_penalties(bucket, slot_tensor)
                logits = torch.zeros((bucket * width, args.vocab)).to(device)
                for modifiers in (
                    VerifyLogitModifiers(additive=additive),
                    VerifyLogitModifiers(scaling=scaling),
                ):
                    apply_logit_modifiers(logits, modifiers, width).cpu()
            m3 = misses()
            stages["verify gathers + modifiers (all widths)"] = m3 - m2
            for req in reqs:
                req.output_ids += [9, 11]
            info.cumulate_output_tokens(
                [req.output_ids for req in reqs], reqs=reqs, slots=slots
            )
            stages["next step (entry writes)"] = misses() - m3
            report[bucket] = stages
    out["penalized_decode_new_programs_by_bucket"] = report


def probe_slot_writes(args, device, misses, out) -> None:
    """New programs of whole-row and entry writes to every slot, one request each."""
    from sglang.srt.sampling import penaltylib
    from sglang.srt.sampling.sampling_params import SamplingParams
    from sglang_tpu.experimental.sampling.host_penalties import cumulate_token_rows

    table = args.table
    slots = list(range(1, table.additive.shape[0]))
    reqs = [
        _Req(f"w{slot}", SamplingParams(frequency_penalty=0.5, presence_penalty=0.3))
        for slot in slots
    ]
    orchestrator = penaltylib.BatchedPenalizerOrchestrator(
        vocab_size=args.vocab,
        batch=_Batch(reqs),
        device="cpu",
        penalizers={
            penaltylib.BatchedFrequencyPenalizer,
            penaltylib.BatchedPresencePenalizer,
        },
    )
    rows = list(range(len(reqs)))
    m0 = misses()
    # Each slot gets its whole row once (the requests are new to the table).
    table.sync(
        orchestrator=orchestrator,
        reqs=reqs,
        slots=slots,
        new_tokens={},
        crossed_min=set(),
    )
    m1 = misses()
    # Then entry writes of 1, 2 and 3 tokens per request.
    for count in (1, 2, 3):
        tokens = [[(100 + count + i) % args.vocab for i in range(count)] for _ in rows]
        cumulate_token_rows(orchestrator, rows=rows, tokens=tokens)
        table.sync(
            orchestrator=orchestrator,
            reqs=reqs,
            slots=slots,
            new_tokens=dict(zip(rows, tokens)),
            crossed_min=set(),
        )
    table.additive.cpu()
    out["slot_writes_new_programs"] = {
        f"row writes, slots 1..{slots[-1]}": m1 - m0,
        "entry writes (3 steps)": misses() - m1,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="tpu")
    parser.add_argument("--vocab", type=int, default=154880)
    parser.add_argument("--cap", type=int, default=64)
    parser.add_argument("--buckets", default="1,2,4,8,16,32,48,64")
    parser.add_argument("--widths", default="6,1")
    parser.add_argument("--json")
    args = parser.parse_args()
    args.buckets = [int(b) for b in args.buckets.split(",")]
    args.widths = [int(w) for w in args.widths.split(",")]
    device = torch.device(args.device)
    if device.type == "tpu":
        import torch_tpu  # noqa: F401
    misses = _misses_fn(device)

    from sglang.srt.environ import envs
    from sglang.srt.runtime_context import get_context
    from sglang_tpu.experimental.sampling.device_penalties import DevicePenaltyTable
    from sglang_tpu.experimental.speculative.request_features import (
        warmup_penalized_verify,
        warmup_request_features,
    )

    compiled = contextlib.ExitStack()
    if device.type == "cpu":
        # The host backend has no streams to join.
        from sglang_tpu.experimental.speculative import request_features

        @contextlib.contextmanager
        def no_join():
            yield lambda value: None

        compiled.enter_context(patch.object(request_features, "eager_warmup", no_join))
    else:
        compiled.enter_context(
            get_context().override_server_args(tpu_compile_tracer="direct")
        )
        compiled.enter_context(envs.SGLANG_ENABLE_TORCH_COMPILE.override(True))
        compiled.enter_context(envs.SGLANG_DIRECT_COMPILE_ASYNC.override(False))
    out = {}
    with compiled, torch.no_grad():
        verify_cases = [(w, b) for b in args.buckets for w in args.widths]
        m = misses()
        warmup_request_features(
            device=device,
            vocab_size=args.vocab,
            verify_cases=verify_cases,
            extend_rows=sorted(set(args.buckets) | {args.cap}),
            extend_cap=args.cap,
            grammar=False,
            sync_tokens=lambda tokens: None,
        )
        args.table = DevicePenaltyTable(
            num_slots=args.cap + 1, vocab_size=args.vocab, device=device
        )
        args.table.warmup(buckets=args.buckets)
        warmup_penalized_verify(
            table=args.table, device=device, verify_cases=verify_cases
        )
        out["warmup_new_programs"] = misses() - m
        for temperature in (0.7, 0.0):
            probe_logprob_prefill(args, device, misses, out, temperature=temperature)
        probe_penalized_decode(args, device, misses, out)
        probe_slot_writes(args, device, misses, out)
    text = json.dumps(out, indent=1, sort_keys=True)
    print(text)
    if args.json:
        with open(args.json, "w") as f:
            f.write(text)


if __name__ == "__main__":
    main()
