"""Requantize an MXFP8 GLM LoopLM checkpoint to 128x128 block FP8 (the layout the glm_loop TPU path loads).

TPU MoE has no native MXFP8. Each FP8 E4M3 weight with UE8M0 1x32 scales is dequantized to f32 and
quantized again per 128x128 block: ``<name>.weight`` (F8_E4M3) + ``<name>.weight_scale_inv`` (F32,
[ceil(N/128), ceil(K/128)]), as GLM-5-1028-Provider stores it. Every other tensor is copied unchanged.
Shards keep their names; the index and config.json (quantization_config fp8 / e4m3 / [128, 128]) are
rewritten; other files are copied. Shard by shard, one tensor at a time, shards in parallel.

    python3 benchmark/tpu/glm_loop/convert_mxfp8_to_block_fp8.py --src <mxfp8 dir> --dst <out dir> \\
        [--workers 16] [--outlier 0.05] [--min-free-gb 60] [--follow]

Per converted tensor, ``<dst>/convert_report.jsonl`` holds the relative error of the block-FP8 result
against the MXFP8 dequantization (rel_l2 = ||a-b|| / ||b|| over the tensor, rel_max = max|a-b| / max|b|);
tensors with rel_l2 above --outlier are listed at the end of the run.

Finished shards are appended to ``<dst>/convert_progress.jsonl``; a rerun skips them. A shard is
converted only once its file (and every shard holding one of its scales) is complete on disk, so
--follow can run beside a download. No shard starts unless --min-free-gb stays free on dst after it;
otherwise the run stops after the shards in flight (exit 2) and can be resumed.
"""

import argparse
import json
import math
import os
import shutil
import struct
import sys
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait

BLOCK = 128
GROUP = 32
SCALE_SUFFIXES = ("weight_scale_inv", "weight_scale", "scale")


def _dequant_mxfp8(weight, scale):
    """FP8 E4M3 [..., N, K] with UE8M0 scales [..., N, ceil(K/32)] -> f32 [..., N, K]."""
    import torch

    k = weight.shape[-1]
    factor = torch.exp2(scale.view(torch.uint8).to(torch.float32) - 127.0)
    factor = factor.repeat_interleave(GROUP, dim=-1)[..., :k]
    return weight.to(torch.float32) * factor


def _quant_block_fp8(w):
    """f32 [N, K] -> (FP8 E4M3 [N, K], f32 scale_inv [ceil(N/128), ceil(K/128)]); edge blocks padded."""
    import torch

    n, k = w.shape
    bn, bk = math.ceil(n / BLOCK), math.ceil(k / BLOCK)
    padded = torch.zeros((bn * BLOCK, bk * BLOCK), dtype=torch.float32)
    padded[:n, :k] = w
    blocks = padded.reshape(bn, BLOCK, bk, BLOCK)
    scale = (
        blocks.abs().amax(dim=(1, 3)).clamp(min=1e-12)
        / torch.finfo(torch.float8_e4m3fn).max
    )
    q = (blocks / scale[:, None, :, None]).to(torch.float8_e4m3fn)
    return q.reshape(bn * BLOCK, bk * BLOCK)[:n, :k].contiguous(), scale


def _dequant_block(q, scale):
    import torch

    n, k = q.shape
    s = scale.repeat_interleave(BLOCK, 0).repeat_interleave(BLOCK, 1)[:n, :k]
    return q.to(torch.float32) * s


def _scale_name(name, names):
    stem = name[: -len("weight")]
    return next((stem + s for s in SCALE_SUFFIXES if stem + s in names), None)


def _is_mx_scale(scale):
    """UE8M0 exponents (uint8 or e8m0); block-FP8 scale_inv tensors are f32."""
    import torch

    return scale.dtype in (torch.uint8, torch.float8_e8m0fnu)


def _scale_of(name, weight_map):
    """The weight a scale tensor belongs to, or None."""
    for suffix in SCALE_SUFFIXES:
        if (
            name.endswith("." + suffix)
            and name[: -len(suffix)] + "weight" in weight_map
        ):
            return name[: -len(suffix)] + "weight"
    return None


def _convert(weight, scale, name, outlier):
    """MXFP8 weight + UE8M0 scales -> (block FP8 weight, f32 scale_inv, report row)."""
    import torch

    if weight.dtype == torch.uint8:
        weight = weight.view(torch.float8_e4m3fn)
    ref = _dequant_mxfp8(weight, scale)
    q, scale_inv = _quant_block_fp8(ref)
    diff = _dequant_block(q, scale_inv) - ref
    row = {
        "tensor": name,
        "shape": list(weight.shape),
        "rel_l2": float(diff.norm() / ref.norm().clamp(min=1e-30)),
        "rel_max": float(diff.abs().max() / ref.abs().max().clamp(min=1e-30)),
    }
    row["outlier"] = not (row["rel_l2"] <= outlier)
    return q, scale_inv, row


def convert_shard(src, dst, shard, weight_map, outlier):
    """Convert one shard; returns (report rows, {tensor name: shard}) for the new index."""
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file

    torch.set_num_threads(max(1, os.cpu_count() // 32))
    handles = {}

    def tensor(name):
        f = weight_map[name]
        if f not in handles:
            handles[f] = safe_open(os.path.join(src, f), framework="pt")
        return handles[f].get_tensor(name)

    with safe_open(os.path.join(src, shard), framework="pt") as h:
        names = list(h.keys())
    out, report = {}, []
    for name in names:
        t = tensor(name)
        if _scale_of(name, weight_map) is not None and _is_mx_scale(t):
            continue  # written with its weight
        sname = _scale_name(name, weight_map) if name.endswith("weight") else None
        scale = tensor(sname) if sname is not None else None
        if scale is not None and _is_mx_scale(scale):
            if t.dim() != 2:
                raise ValueError(
                    f"{name}: MXFP8 weight of shape {tuple(t.shape)}, want 2-D"
                )
            q, scale_inv, row = _convert(t, scale, name, outlier)
            report.append(row)
            out[name] = q
            out[name[: -len("weight")] + "weight_scale_inv"] = scale_inv
        else:
            out[name] = t
    tmp = os.path.join(dst, shard + ".partial")
    save_file(out, tmp, metadata={"format": "pt"})
    os.replace(tmp, os.path.join(dst, shard))
    return report, sorted(out)


def _config(src_config, dst_names):
    cfg = json.load(open(src_config))
    fp8_modules = {
        n[: -len(".weight")] for n, dtype in dst_names.items() if dtype == "fp8"
    }
    not_converted = sorted(
        {n.rsplit(".", 1)[0] for n, dtype in dst_names.items() if dtype != "fp8"}
        - fp8_modules
    )
    cfg["quantization_config"] = {
        "activation_scheme": "dynamic",
        "fmt": "e4m3",
        "modules_to_not_convert": not_converted,
        "quant_method": "fp8",
        "weight_block_size": [BLOCK, BLOCK],
    }
    tc = cfg.get("text_config")
    if isinstance(tc, dict):
        tc.pop("quantization_config", None)
    return cfg


def _shard_complete(path):
    """True once a safetensors file holds its whole header and every tensor's bytes."""
    try:
        size = os.path.getsize(path)
        with open(path, "rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            if size < 8 + n:
                return False
            header = json.loads(f.read(n))
    except (OSError, ValueError, struct.error):
        return False
    end = max(
        (v["data_offsets"][1] for k, v in header.items() if k != "__metadata__"),
        default=0,
    )
    return size >= 8 + n + end


def _shard_deps(weight_map):
    """shard -> shards it reads: itself and those holding its weights' scales."""
    deps = {s: {s} for s in weight_map.values()}
    for name, shard in weight_map.items():
        if name.endswith("weight"):
            sname = _scale_name(name, weight_map)
            if sname is not None:
                deps[shard].add(weight_map[sname])
    return deps


def _load_progress(path):
    """(done shards, {tensor: shard}, report rows) from earlier runs."""
    done, new_map, report = set(), {}, []
    if os.path.exists(path):
        for line in open(path):
            row = json.loads(line)
            done.add(row["shard"])
            new_map.update({k: row["shard"] for k in row["tensors"]})
            report += row["rows"]
    return done, new_map, report


def _free_gb(path):
    return shutil.disk_usage(path).free / 2**30


def _convert_all(args, shards, weight_map):
    """Convert pending shards in parallel, resumable; returns
    ({tensor name: shard}, report rows, stopped for disk space)."""
    progress = os.path.join(args.dst, "convert_progress.jsonl")
    done, new_map, report = _load_progress(progress)
    pending = [s for s in shards if s not in done]
    deps = _shard_deps(weight_map)
    size_gb = {}
    t0, stopped, running = time.time(), False, {}
    print(f"{len(done)} shards done earlier, {len(pending)} to convert", flush=True)
    with ProcessPoolExecutor(args.workers) as pool:
        while pending or running:
            ready = [
                s
                for s in pending
                if all(_shard_complete(os.path.join(args.src, d)) for d in deps[s])
            ]
            for shard in ready:
                if stopped or len(running) >= args.workers:
                    break
                size_gb[shard] = os.path.getsize(os.path.join(args.src, shard)) / 2**30
                inflight = sum(size_gb[s] for s in running.values())
                free = _free_gb(args.dst)
                if free - inflight - size_gb[shard] < args.min_free_gb:
                    print(
                        f"STOP: {free:.0f} GB free on dst, {inflight:.0f} GB in flight",
                        flush=True,
                    )
                    stopped = True
                    break
                fut = pool.submit(
                    convert_shard, args.src, args.dst, shard, weight_map, args.outlier
                )
                running[fut] = shard
                pending.remove(shard)
            if stopped:
                pending = []
            if not running:
                if not pending:
                    break
                if not args.follow:
                    raise SystemExit(f"incomplete source shards, e.g. {pending[:3]}")
                time.sleep(args.poll)
                continue
            finished, _ = wait(running, timeout=args.poll, return_when=FIRST_COMPLETED)
            for fut in finished:
                shard = running.pop(fut)
                rows, names = fut.result()
                with open(progress, "a") as f:
                    f.write(
                        json.dumps({"shard": shard, "tensors": names, "rows": rows})
                        + "\n"
                    )
                report += rows
                new_map.update({k: shard for k in names})
                done.add(shard)
                bad = sum(r["outlier"] for r in rows)
                print(
                    f"[{len(done)}/{len(shards)}] {shard}: {len(rows)} converted, "
                    f"{bad} outliers, {time.time() - t0:.0f} s, "
                    f"{_free_gb(args.dst):.0f} GB free",
                    flush=True,
                )
    return new_map, report, stopped


def _weight_dtypes(dst, shards):
    from safetensors import safe_open

    dtypes = {}
    for s in shards:
        with safe_open(os.path.join(dst, s), framework="pt") as h:
            for k in h.keys():
                if k.endswith(".weight"):
                    dtype = h.get_slice(k).get_dtype()
                    dtypes[k] = "fp8" if dtype == "F8_E4M3" else dtype
    return dtypes


def _write_metadata(src, dst, index, shards, new_map):
    """Index, rewritten config.json, and every non-shard file of src."""
    with open(os.path.join(dst, "model.safetensors.index.json"), "w") as f:
        weight_map = dict(sorted(new_map.items()))
        json.dump(
            {"metadata": index.get("metadata", {}), "weight_map": weight_map},
            f,
            indent=2,
        )
    cfg = _config(os.path.join(src, "config.json"), _weight_dtypes(dst, shards))
    with open(os.path.join(dst, "config.json"), "w") as f:
        json.dump(cfg, f, indent=2)
    skip = ("model.safetensors.index.json", "config.json")
    for name in os.listdir(src):
        path = os.path.join(src, name)
        if (
            not name.endswith(".safetensors")
            and name not in skip
            and os.path.isfile(path)
        ):
            shutil.copy2(path, os.path.join(dst, name))


def _summarize(report, seconds):
    """Prints the error summary and outliers; returns the outlier count."""
    outliers = [r for r in report if r["outlier"]]
    l2 = sorted(r["rel_l2"] for r in report)
    summary = {
        "converted": len(report),
        "outliers": len(outliers),
        "rel_l2_median": l2[len(l2) // 2] if l2 else None,
        "rel_l2_max": l2[-1] if l2 else None,
        "seconds": round(seconds),
    }
    print(json.dumps(summary))
    for r in outliers[:50]:
        print("OUTLIER", json.dumps(r))
    return len(outliers)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", required=True)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--outlier", type=float, default=0.05)
    ap.add_argument("--min-free-gb", type=float, default=60)
    ap.add_argument(
        "--follow", action="store_true", help="wait for shards still downloading"
    )
    ap.add_argument("--poll", type=float, default=60, help="seconds between checks")
    ap.add_argument(
        "--shards", default="", help="comma list: convert only these (smoke test)"
    )
    args = ap.parse_args()
    os.makedirs(args.dst, exist_ok=True)
    t0 = time.time()
    index_path = os.path.join(args.src, "model.safetensors.index.json")
    while args.follow and not os.path.exists(index_path):
        time.sleep(args.poll)
    index = json.load(open(index_path))
    shards = sorted(set(index["weight_map"].values()))
    if args.shards:
        shards = [s for s in shards if s in args.shards.split(",")]
    new_map, report, stopped = _convert_all(args, shards, index["weight_map"])
    with open(os.path.join(args.dst, "convert_report.jsonl"), "w") as f:
        for r in sorted(report, key=lambda r: r["tensor"]):
            f.write(json.dumps(r) + "\n")
    if stopped:
        sys.exit(2)
    if not args.shards:
        _write_metadata(args.src, args.dst, index, shards, new_map)
    sys.exit(1 if _summarize(report, time.time() - t0) else 0)


if __name__ == "__main__":
    main()
