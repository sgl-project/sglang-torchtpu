"""decode90k client: c requests of a 89,984-token cached prefix + 16 new tokens, 1,024 out.

Follows the reference client (bench_dsa_cache_hit.py, longbench-code inputs, unique
prefixes): the first c rows of a frozen token matrix, a prefix round after
/flush_cache, a 64-token decode warmup and the measured batch, both admitted at once
behind /pause_generation; TPOT p50 / p90 as (last - first output) / (output_len - 1).
Fails, never lowers c, when a prefix is not cached or a request stops short.

Prepare the inputs once, CPU only (downloads LongBench-v2 data.json unless --data):

    python3 benchmark/tpu/glm_loop/bench_decode90k.py prepare \\
        --model-path <checkpoint> --data-dir <data> [--data <data.json>]

Same output as the reference prepare_decode90k.py: Code Repository Understanding
documents sorted by _id, non-overlapping 90,000-token windows (at most 16 per
document) taken round-robin, deduplicated, pairwise common prefix < 64 tokens; the
c128 matrix, its first-64-row c64 derivation, their manifests and the tokenizer file
hashes. It also writes the extend10k extension matrix (below). It prints each matrix
sha256 and whether it matches the GLM-next one. ``prepare --self-check`` runs the
windowing on synthetic text.

Run against a server with radix cache on, one run per concurrency:

    python3 benchmark/tpu/glm_loop/bench_decode90k.py \\
        --prefix-file <data>/longbench-code-c128-p89984-e16.npy \\
        --concurrency 64 --server-log '<run>/server-*.log' --output cc64.json

--server-log adds the admitted batch size and the MTP accept length from the
scheduler's decode lines.

extend10k: the same c rows' 89,984-token prefixes, cached by an uncached prefix round
after /flush_cache, then c requests of prefix + a 10,000-token extension and 1 output
token, admitted at once behind /pause_generation; TTFT p50 / max from the release.
Each extension is a 10,000-token slice of the windows the round-robin cut would pick
after the matrix's 128 (9 per window), so no extension shares a token range with any
prefix or another extension. The server needs a context of >= 99,985 tokens:

    python3 benchmark/tpu/glm_loop/bench_decode90k.py extend10k \\
        --prefix-file <data>/longbench-code-c128-p89984-e16.npy \\
        --extension-file <data>/longbench-code-c128-p89984-x10000.npy \\
        --concurrency 64 --server-log '<run>/server-*.log' --output cc64.json

--server-log adds the scheduler's prefill batches in the measured window (with
SGLANG_LOG_MS=1 on the server, also their token rate).
"""

import argparse
import array
import concurrent.futures
import datetime
import fcntl
import glob
import hashlib
import json
import os
import re
import statistics
import sys
import tempfile
import time
import urllib.request
import uuid
from pathlib import Path

import requests

DECODE_LINE = re.compile(
    r"^\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)[^\]]*\] Decode batch, #running-req: (\d+),"
)
ACCEPT = re.compile(r"accept len: ([\d.]+)")
PREFILL_LINE = re.compile(
    r"^\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)(\.\d{3})?[^\]]*\] Prefill batch(?: \[\d+\])?, "
    r"#new-seq: (\d+), #new-token: (\d+), #cached-token: (\d+),"
)
QUEUE = re.compile(r"#queue-req: (\d+)")
INPUT_RATE = re.compile(r"input throughput \(token/s\): ([\d.]+)")

# Reference corpus (sglang-jax-private PR #49).
LONGBENCH_URL = (
    "https://huggingface.co/datasets/zai-org/LongBench-v2/resolve/main/data.json"
)
LONGBENCH_SHA256 = "15d61c22d92c96900b3c4948b6aeea218d3214b676a65df48e7b8555604c7fe2"
DOMAIN = "Code Repository Understanding"
MAX_WINDOWS_PER_DOC = 16
# Per-document character cap = windows * window tokens * this.
CHARS_PER_TOKEN_UPPER = 5.0
# Max pairwise common prefix, the reference's cache-hit tolerance.
LCP_TOLERANCE = 64
# Manifest field dp32_same_doc_ranks (diversity only).
DIVERSITY_DP = 32
TOKENIZER_FILES = (
    "tokenizer*",
    "*vocab*",
    "*merges*",
    "special_tokens_map.json",
    "config.json",
)
# Matrix sha256 with the GLM-next tokenizer (tokenizer.json sha256 19e77364...).
KNOWN_NPY_SHA256 = {
    "longbench-code-c128-p89984-e16.npy": "25fa180c615737e183500eb542ff66026258245015635fe16063e2401e83f183",
    "longbench-code-c64-p89984-e16.npy": "686ad9424b217dd06f512c1d10d9fe6c141f975baeca1e6e79f376c0f96cf4a4",
    "longbench-code-c128-p89984-x10000.npy": "04f3e59122180e3a3d204406f93847769b514b8a6c3e1dc611add90456ab6b3e",
}
# extend10k: new tokens per request.
EXTENSION_LEN = 10000


def percentile(values, quantile):
    """Nearest rank, no interpolation (the reference's)."""
    ordered = sorted(values)
    if not ordered:
        return 0.0
    return ordered[min(round((len(ordered) - 1) * quantile), len(ordered) - 1)]


def peak_token_throughput(stamps, window_s=1.0):
    if not stamps:
        return 0.0, 0
    ordered = sorted(stamps)
    left = peak = 0
    for right, ts in enumerate(ordered):
        while ts - ordered[left] >= window_s:
            left += 1
        peak = max(peak, right - left + 1)
    return peak / window_s, peak


def load_inputs(prefix_file, concurrency, prefix_len, extend_len):
    import numpy as np

    manifest_path = prefix_file.with_suffix(".manifest.json")
    manifest = json.loads(manifest_path.read_text())
    matrix = np.load(prefix_file)
    if matrix.ndim != 2 or matrix.shape[1] != prefix_len + extend_len:
        raise ValueError(
            f"matrix shape {matrix.shape}, expected (*, {prefix_len + extend_len})"
        )
    if matrix.shape[0] < concurrency:
        raise ValueError(f"matrix holds {matrix.shape[0]} requests, need {concurrency}")
    if (manifest.get("prefix_len"), manifest.get("extend_len")) != (
        prefix_len,
        extend_len,
    ):
        raise ValueError("manifest disagrees with the requested shape")
    digest = hashlib.sha256(prefix_file.read_bytes()).hexdigest()
    if manifest.get("npy_sha256") not in (None, digest):
        raise ValueError("matrix does not match its manifest")
    rows = [[int(t) for t in matrix[i]] for i in range(concurrency)]
    prefixes = [r[:prefix_len] for r in rows]
    extended = [p + r[prefix_len:] for p, r in zip(prefixes, rows)]
    ext_digests = [
        hashlib.sha256(array.array("I", e[prefix_len:]).tobytes()).hexdigest()
        for e in extended
    ]
    by_index = {r["index"]: r for r in manifest.get("requests", [])}
    evidence = {
        "input_source": "longbench-v2",
        "prefix_file": str(prefix_file),
        "prefix_file_sha256": digest,
        "manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
        "manifest_domain": manifest.get("domain"),
        "source_sha256": manifest.get("source_sha256"),
        "tokenizer": manifest.get("tokenizer"),
        "doc_ids": [by_index[i]["doc_id"] for i in range(concurrency) if i in by_index],
        "prefix_tokens": prefix_len,
        "extension_tokens": extend_len,
        "unique_extensions": len(set(ext_digests)),
    }
    return prefixes, extended, evidence, int(manifest["vocab_size"])


def load_extensions(extension_file, concurrency, prefix_file_sha256, offset=0):
    """extend10k: c rows (from ``offset``) of the extension matrix cut for this prefix matrix."""
    import numpy as np

    manifest_path = extension_file.with_suffix(".manifest.json")
    manifest = json.loads(manifest_path.read_text())
    matrix = np.load(extension_file)
    digest = file_sha256(extension_file)
    if manifest.get("npy_sha256") != digest:
        raise ValueError("extension matrix does not match its manifest")
    if manifest.get("prefix_npy_sha256") != prefix_file_sha256:
        raise ValueError("extension matrix was cut for another prefix matrix")
    if matrix.ndim != 2 or matrix.shape[0] < offset + concurrency:
        raise ValueError(
            f"extension matrix {matrix.shape}, need rows {offset}..{offset + concurrency}"
        )
    rows = [[int(t) for t in matrix[offset + i]] for i in range(concurrency)]
    evidence = {
        "extension_file": str(extension_file),
        "extension_file_sha256": digest,
        "extension_manifest_sha256": hashlib.sha256(
            manifest_path.read_bytes()
        ).hexdigest(),
        "extension_construction": manifest.get("construction"),
        "extension_tokens": matrix.shape[1],
        "extension_row_offset": offset,
        "unique_extensions": len({token_sha256(r) for r in rows}),
    }
    return rows, evidence


def run_native_batch(base, input_ids, output_len, label, timing=None):
    """One streamed /generate call for every row; per-row token arrival times."""
    body = json.dumps(
        {
            "rid": [f"{label}-{i}" for i in range(len(input_ids))],
            "input_ids": input_ids,
            "sampling_params": {
                "temperature": 0.0,
                "max_new_tokens": output_len,
                "ignore_eos": True,
                "stream_interval": 1,
            },
            "stream": True,
        }
    ).encode()
    req = urllib.request.Request(
        f"{base}/generate", data=body, headers={"Content-Type": "application/json"}
    )
    first, finished, meta_final, seen = {}, {}, {}, {}
    stamps = {i: [] for i in range(len(input_ids))}
    started = time.perf_counter()
    resp = urllib.request.urlopen(req, timeout=7200)
    # Buffered readline: a byte-wise read fell behind the server at 8 streams.
    for raw_bytes in resp:
        now = time.perf_counter()
        raw = raw_bytes.decode().strip()
        if not raw or not raw.startswith("data:"):
            continue
        payload = raw[5:].strip()
        if payload == "[DONE]":
            break
        ev = json.loads(payload)
        if "error" in ev:
            raise RuntimeError(f"{label} request failed: {ev['error']}")
        i = int(ev["index"])
        meta = ev["meta_info"]
        n = int(meta.get("completion_tokens", 0))
        prev = seen.get(i, 0)
        if n < prev:
            raise RuntimeError(f"{label} completion count regressed for {i}")
        if n > prev:
            stamps[i].extend([now] * (n - prev))
            seen[i] = n
        if n >= 1 and i not in first:
            first[i] = now
        if meta.get("finish_reason") is not None:
            finished[i] = now
            meta_final[i] = meta
    resp.close()
    ended = time.perf_counter()
    idx = range(len(input_ids))
    if set(meta_final) != set(idx) or set(first) != set(idx):
        raise RuntimeError(f"{label} incomplete: final={sorted(meta_final)}")
    origin = started
    if timing is not None and "release" in timing:
        origin = timing["release"]
    return {
        "wall_s": ended - origin,
        "http_wall_s": ended - started,
        "admission_wait_s": origin - started,
        "ttft_s": [first[i] - origin for i in idx],
        "decode_s": [finished[i] - first[i] for i in idx],
        "decode_batch_wall_s": max(finished.values()) - min(first.values()),
        "cached_tokens": [int(meta_final[i].get("cached_tokens", 0)) for i in idx],
        "completion_tokens": [
            int(meta_final[i].get("completion_tokens", 0)) for i in idx
        ],
        "stamps": [stamps[i] for i in idx],
        "origin": origin,
    }


def run_with_barrier(base, input_ids, output_len, label, settle_s):
    """The batch held behind /pause_generation, then released at once."""
    timing = {}
    pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    paused = False
    try:
        requests.post(
            f"{base}/pause_generation", json={"mode": "in_place"}, timeout=60
        ).raise_for_status()
        paused = True
        fut = pool.submit(run_native_batch, base, input_ids, output_len, label, timing)
        time.sleep(settle_s)
        if fut.done():
            fut.result()
            raise RuntimeError("native batch finished while generation was paused")
        timing["release"] = time.perf_counter()
        timing["release_clock"] = datetime.datetime.now()
        requests.post(
            f"{base}/continue_generation", json={}, timeout=60
        ).raise_for_status()
        paused = False
        res = fut.result()
    finally:
        if paused:
            requests.post(f"{base}/continue_generation", json={}, timeout=60)
        pool.shutdown(wait=True)
    res["release_clock"] = timing["release_clock"]
    return res


def warm_branch(measured_first_tokens, vocab):
    """The first vocab id that starts no measured extension."""
    return next(t for t in range(vocab) if t not in measured_first_tokens)


def run_prefix_round(base, prefixes, branch, ns):
    """/flush_cache, then every prefix + the warm branch token in one batch: the
    uncached prefill at this concurrency; it leaves the prefixes in the radix cache."""
    requests.post(f"{base}/flush_cache", timeout=60).raise_for_status()
    warm_prefix = [p + [branch] for p in prefixes]
    t = time.perf_counter()
    prep = run_native_batch(base, warm_prefix, 1, f"{ns}-warm-prefix")
    prep_wall = time.perf_counter() - t
    prep_ttft = prep["ttft_s"]
    return warm_prefix, {
        "wall_s": prep_wall,
        "ttft_p50_s": statistics.median(prep_ttft),
        "ttft_max_s": max(prep_ttft),
        "prefill_tok_s_total": sum(map(len, warm_prefix)) / max(prep_ttft),
    }


def reused_prefix_round(prefixes, branch):
    """--reuse-prefixes: no /flush_cache and no prefix round; the prefixes must already
    be cached (an earlier run at >= this concurrency). The cache-hit checks still apply."""
    nan = float("nan")
    warm_prefix = [p + [branch] for p in prefixes]
    return warm_prefix, {
        "reused": True,
        "wall_s": 0.0,
        "ttft_p50_s": nan,
        "ttft_max_s": nan,
        "prefill_tok_s_total": nan,
    }


def pad_round_robin(base, sent, dp_size, branch, label):
    """Tiny requests up to the next multiple of dp_size: keeps round-robin DP routing aligned, so row i
    reaches the same attention-DP rank (and its cached prefix) in every batch."""
    n = (dp_size - sent % dp_size) % dp_size if dp_size > 1 else 0
    if n:
        run_native_batch(base, [[branch]] * n, 1, f"{label}-pad")


def steady(stamps):
    """TPOT over the window where every stream is past its first token and none finished."""
    t0 = max(s[0] for s in stamps)
    t1 = min(s[-1] for s in stamps)
    if t1 <= t0:
        return None, None, 0.0
    win = [[t for t in s if t0 <= t <= t1] for s in stamps]
    per = [(w[-1] - w[0]) / (len(w) - 1) for w in win if len(w) > 1]
    return 1e3 * statistics.median(per), sum(len(w) for w in win) / (t1 - t0), t1 - t0


def scheduler_window(log_glob, lo, hi):
    """Admitted batch size and MTP accept length from the decode log lines in [lo, hi]."""
    lo = lo.replace(microsecond=0) - datetime.timedelta(seconds=1)
    hi = hi + datetime.timedelta(seconds=1)
    running, acc = [], []
    for path in sorted(glob.glob(log_glob)):
        with open(path, errors="replace") as f:
            for line in f:
                m = DECODE_LINE.match(line)
                if not m:
                    continue
                ts = datetime.datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S")
                if lo <= ts <= hi:
                    running.append(int(m.group(2)))
                    a = ACCEPT.search(line)
                    if a:
                        acc.append((int(m.group(2)), float(a.group(1))))
    out = {"decode_lines": len(running)}
    if running:
        out.update(
            running_req_max=max(running), running_req_median=statistics.median(running)
        )
    if acc:
        w = sum(r for r, _ in acc)
        out["accept_len_mean"] = sum(r * a for r, a in acc) / w
    return out


def prefill_window(log_glob, lo, hi):
    """The scheduler's prefill lines in [lo, hi]: batches, tokens and token rate.

    The scheduler logs a prefill batch once its result is processed, with the rate
    of its tokens over the time since the previous prefill line."""
    # Second-resolution stamps truncate; the settle keeps earlier rounds out of lo's second.
    lo = lo.replace(microsecond=0)
    hi = hi + datetime.timedelta(seconds=1)
    lines = []
    for path in sorted(glob.glob(log_glob)):
        with open(path, errors="replace") as f:
            for line in f:
                m = PREFILL_LINE.match(line)
                if not m:
                    continue
                ts = datetime.datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S")
                if m.group(2):
                    ts += datetime.timedelta(milliseconds=int(m.group(2)[1:]))
                if not lo <= ts <= hi:
                    continue
                queue, rate = QUEUE.search(line), INPUT_RATE.search(line)
                lines.append(
                    {
                        "ts": ts,
                        "ms": m.group(2) is not None,
                        "seqs": int(m.group(3)),
                        "new": int(m.group(4)),
                        "cached": int(m.group(5)),
                        "queue": int(queue.group(1)) if queue else None,
                        "rate": float(rate.group(1)) if rate else None,
                    }
                )
    lines.sort(key=lambda x: x["ts"])
    out = {"prefill_batches": len(lines)}
    if not lines:
        return out
    first, last = lines[0], lines[-1]
    out.update(
        new_seqs=sum(x["seqs"] for x in lines),
        new_tokens=sum(x["new"] for x in lines),
        cached_tokens=sum(x["cached"] for x in lines),
        first_batch_new_seqs=first["seqs"],
        first_batch_queue_req=first["queue"],
        log_ms=all(x["ms"] for x in lines),
    )
    # The first line's rate spans the paused gap; each later one spans its own batch.
    rates = [x["rate"] for x in lines[1:] if x["rate"] is not None]
    if rates:
        out["logged_input_tok_s_median"] = statistics.median(rates)
    span = (last["ts"] - first["ts"]).total_seconds()
    # Lines are stamped as batches finish: every batch but the first ran in the span.
    if out["log_ms"] and span > 0:
        out["prefill_tok_s_between_batches"] = (out["new_tokens"] - first["new"]) / span
    return out


def server_summary(base):
    info = requests.get(f"{base}/get_server_info", timeout=60).json()
    keep = (
        "tp_size",
        "dp_size",
        "ep_size",
        "page_size",
        "context_length",
        "max_running_requests",
        "chunked_prefill_size",
        "kv_cache_dtype",
        "speculative_algorithm",
        "speculative_num_steps",
        "speculative_eagle_topk",
        "speculative_num_draft_tokens",
        "disable_radix_cache",
    )
    server = {k: info.get(k) for k in keep}
    state = (info.get("internal_states") or [{}])[0]
    server["max_total_num_tokens"] = state.get(
        "max_total_num_tokens", info.get("max_total_num_tokens")
    )
    return server


def file_sha256(file):
    sha = hashlib.sha256()
    with open(file, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            sha.update(chunk)
    return sha.hexdigest()


def token_sha256(tokens):
    """sha256 of the ids as native uint32, the reference's array("I") bytes."""
    import numpy as np

    return hashlib.sha256(np.asarray(tokens, dtype=np.uint32).tobytes()).hexdigest()


def max_pairwise_lcp(matrix, prefix_len):
    import numpy as np

    best, pair = 0, None
    for i in range(matrix.shape[0] - 1):
        equal = matrix[i + 1 :, :prefix_len] == matrix[i, :prefix_len]
        for k, row in enumerate(equal):
            lcp = prefix_len if row.all() else int(np.argmin(row))
            if lcp > best:
                best, pair = lcp, (i, i + 1 + k)
    return best, pair


def fetch_longbench(data, root):
    """--data, or data.json downloaded into root; sha256-checked against the reference."""
    raw = data.resolve() if data else root / "data.json"
    if not raw.exists():
        if data:
            raise FileNotFoundError(raw)
        print(f"downloading {LONGBENCH_URL}", flush=True)
        with tempfile.TemporaryDirectory(dir=root) as tmp:
            download = Path(tmp) / "data.json"
            with (
                urllib.request.urlopen(LONGBENCH_URL, timeout=120) as resp,
                download.open("wb") as out,
            ):
                while chunk := resp.read(1 << 20):
                    out.write(chunk)
            if file_sha256(download) != LONGBENCH_SHA256:
                raise ValueError("downloaded data.json differs from the reference")
            os.replace(download, raw)
    if file_sha256(raw) != LONGBENCH_SHA256:
        raise ValueError(f"{raw} sha256 differs from the reference {LONGBENCH_SHA256}")
    return raw


def load_docs(raw):
    samples = json.loads(raw.read_text(encoding="utf-8"))
    docs = sorted(
        (s for s in samples if s.get("domain") == DOMAIN), key=lambda s: s["_id"]
    )
    print(f"  {len(samples)} samples total, {len(docs)} in {DOMAIN}", flush=True)
    if not docs:
        raise ValueError(f"no {DOMAIN!r} sample in {raw}")
    return docs


def load_tokenizer(model_path):
    from transformers import AutoTokenizer

    # The server's get_tokenizer kwargs.
    return AutoTokenizer.from_pretrained(
        model_path,
        trust_remote_code=True,
        use_fast=True,
        clean_up_tokenization_spaces=False,
    )


def tokenizer_file_hashes(model):
    files = sorted(
        {p for pattern in TOKENIZER_FILES for p in model.glob(pattern) if p.is_file()}
    )
    if not any(p.name.startswith("tokenizer") for p in files):
        raise ValueError(f"--model-path {model} holds no local tokenizer files")
    return {p.name: file_sha256(p) for p in files}


def tokenize_windows(*, docs, tokenize, window):
    """Each document's non-overlapping windows of window tokens (at most 16)."""
    import numpy as np

    budget = int(MAX_WINDOWS_PER_DOC * window * CHARS_PER_TOKEN_UPPER)
    doc_windows = []
    for n, doc in enumerate(docs):
        text = doc["context"][:budget]
        ids = np.asarray(tokenize(text), dtype=np.int32)
        k = min(len(ids) // window, MAX_WINDOWS_PER_DOC)
        doc_windows.append([ids[w * window : (w + 1) * window] for w in range(k)])
        print(
            f"  [{n + 1:2d}/{len(docs)}] {doc['_id'][:12]} "
            f"context {len(doc['context']):>11,} chars -> first {len(text):>9,} "
            f"= {len(ids):>9,} tok -> {k} window(s)",
            flush=True,
        )
    return doc_windows


def pick_windows(*, docs, doc_windows, count, prefix_len):
    """count windows taken round-robin over docs, deduped by prefix sha256."""
    total = sum(len(w) for w in doc_windows)
    print(f"{total} windows available, need {count}", flush=True)
    if total < count:
        raise ValueError(f"only {total} windows, need {count}")
    picked, digests, dropped = [], {}, []
    for w in range(MAX_WINDOWS_PER_DOC):
        for d, wins in enumerate(doc_windows):
            if len(picked) == count:
                break
            if w >= len(wins):
                continue
            sha = token_sha256(wins[w][:prefix_len])
            if sha in digests:
                od, ow = digests[sha]
                dropped.append(
                    f"{docs[d]['_id']}#w{w} has the same prefix as "
                    f"{docs[od]['_id']}#w{ow} ({sha[:12]}), dropped"
                )
                continue
            digests[sha] = (d, w)
            picked.append((d, w))
    for line in dropped:
        print(f"  dedup: {line}", flush=True)
    if len(picked) < count:
        raise ValueError(f"only {len(picked)} unique windows, need {count}")
    return picked, dropped


def build_matrix(*, docs, doc_windows, picked, prefix_len):
    import numpy as np

    mat = np.stack([doc_windows[d][w] for d, w in picked]).astype(np.int32)
    records = [
        {
            "index": i,
            "doc_id": docs[d]["_id"],
            "sub_domain": docs[d].get("sub_domain"),
            "difficulty": docs[d].get("difficulty"),
            "window_index": w,
            "token_offset": w * mat.shape[1],
            "prefix_sha256": token_sha256(mat[i, :prefix_len]),
            "extension_sha256": token_sha256(mat[i, prefix_len:]),
        }
        for i, (d, w) in enumerate(picked)
    ]
    return mat, records


def same_doc_ranks(records):
    """Ranks whose requests (i % DIVERSITY_DP) share a document; diversity only."""
    n = len(records)
    return sum(
        1
        for dp in range(DIVERSITY_DP)
        if len({records[i]["doc_id"] for i in range(dp, n, DIVERSITY_DP)})
        != len(range(dp, n, DIVERSITY_DP))
    )


def write_manifest(npy, manifest):
    npy.with_suffix(".manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


def write_matrix(
    *,
    out,
    final_npy,
    docs,
    doc_windows,
    source,
    tokenizer,
    vocab_size,
    count,
    prefix_len,
    extend_len,
):
    """The reference make_longbench_prefixes.py: matrix and manifest."""
    import numpy as np

    picked, dropped = pick_windows(
        docs=docs, doc_windows=doc_windows, count=count, prefix_len=prefix_len
    )
    mat, records = build_matrix(
        docs=docs, doc_windows=doc_windows, picked=picked, prefix_len=prefix_len
    )
    lcp, pair = max_pairwise_lcp(mat, prefix_len)
    print(f"pairwise longest common prefix {lcp} tokens (pair {pair})", flush=True)
    if lcp >= LCP_TOLERANCE:
        raise ValueError(f"two prefixes share {lcp} >= {LCP_TOLERANCE} leading tokens")
    np.save(out, mat)
    manifest = {
        "source": str(source),
        "source_sha256": file_sha256(source),
        "source_url": LONGBENCH_URL,
        "domain": DOMAIN,
        "domain_samples": len(docs),
        "tokenizer": tokenizer,
        "add_special_tokens": False,
        "count": count,
        "prefix_len": prefix_len,
        "extend_len": extend_len,
        "window_tokens": prefix_len + extend_len,
        "max_windows_per_doc": MAX_WINDOWS_PER_DOC,
        "documents_used": len({r["doc_id"] for r in records}),
        "unique_prefixes": len({r["prefix_sha256"] for r in records}),
        "dropped_duplicate_windows": dropped,
        "dp32_same_doc_ranks": same_doc_ranks(records),
        "max_pairwise_common_prefix_tokens": lcp,
        "vocab_size": vocab_size,
        "npy": str(final_npy),
        "npy_sha256": file_sha256(out),
        "requests": records,
    }
    write_manifest(out, manifest)


def derive_matrix(*, source, out, final_npy, count):
    """The reference derive_longbench_prefixes.py: the first count rows of source."""
    import numpy as np

    src = json.loads(source.with_suffix(".manifest.json").read_text())
    source_digest = file_sha256(source)
    if src["npy_sha256"] != source_digest:
        raise ValueError(f"{source} does not match its manifest")
    prefix_len = src["prefix_len"]
    mat = np.ascontiguousarray(np.load(source)[:count])
    records = [
        {
            **src["requests"][i],
            "index": i,
            "prefix_sha256": token_sha256(mat[i, :prefix_len]),
            "extension_sha256": token_sha256(mat[i, prefix_len:]),
        }
        for i in range(count)
    ]
    lcp, pair = max_pairwise_lcp(mat, prefix_len)
    if lcp >= LCP_TOLERANCE:
        raise ValueError(f"two prefixes share {lcp} >= {LCP_TOLERANCE} leading tokens")
    np.save(out, mat)
    rederived = {
        "prefix_len",
        "extend_len",
        "window_tokens",
        "count",
        "documents_used",
        "unique_prefixes",
        "max_pairwise_common_prefix_tokens",
        "npy",
        "npy_sha256",
        "requests",
    }
    manifest = {k: v for k, v in src.items() if k not in rederived}
    manifest.update(
        count=count,
        prefix_len=prefix_len,
        extend_len=src["extend_len"],
        window_tokens=mat.shape[1],
        documents_used=len({r["doc_id"] for r in records}),
        unique_prefixes=len({r["prefix_sha256"] for r in records}),
        max_pairwise_common_prefix_tokens=lcp,
        max_pairwise_common_prefix_pair=pair,
        derived_from=str(source),
        derived_from_npy_sha256=source_digest,
        derivation="leading contiguous token slice of each frozen source row",
        npy=str(final_npy),
        npy_sha256=file_sha256(out),
        requests=records,
    )
    write_manifest(out, manifest)


def write_extensions(
    *, out, final_npy, docs, doc_windows, prefix_npy, source, tokenizer, extension_len
):
    """extend10k extensions: extension_len-token slices of the windows the round-robin
    picks after prefix_npy's rows, so they share no token range with any row."""
    import numpy as np

    prefix_mat = np.load(prefix_npy)
    src = json.loads(prefix_npy.with_suffix(".manifest.json").read_text())
    count, window = prefix_mat.shape
    per_window = window // extension_len
    picked, _ = pick_windows(
        docs=docs,
        doc_windows=doc_windows,
        count=count + -(-count // per_window),
        prefix_len=src["prefix_len"],
    )
    rows = np.stack([doc_windows[d][w] for d, w in picked[:count]])
    if not np.array_equal(rows, prefix_mat):
        raise ValueError(f"the round-robin cut does not reproduce {prefix_npy}")
    slices = [(d, w, k) for d, w in picked[count:] for k in range(per_window)][:count]
    mat = np.stack(
        [
            doc_windows[d][w][k * extension_len : (k + 1) * extension_len]
            for d, w, k in slices
        ]
    ).astype(np.int32)
    records = [
        {
            "index": i,
            "doc_id": docs[d]["_id"],
            "window_index": w,
            "token_offset": w * window + k * extension_len,
            "extension_sha256": token_sha256(mat[i]),
        }
        for i, (d, w, k) in enumerate(slices)
    ]
    if len({r["extension_sha256"] for r in records}) != count:
        raise ValueError("two extensions are the same tokens")
    np.save(out, mat)
    manifest = {
        "source": str(source),
        "source_sha256": file_sha256(source),
        "domain": DOMAIN,
        "tokenizer": tokenizer,
        "add_special_tokens": False,
        "construction": f"{extension_len}-token slices, {per_window} per window, of "
        f"the windows the round-robin cut picks after the {count} prefix rows",
        "count": count,
        "extension_len": extension_len,
        "prefix_npy": str(prefix_npy),
        "prefix_npy_sha256": file_sha256(prefix_npy),
        "prefix_len": src["prefix_len"],
        "prefix_matrix_extend_len": src["extend_len"],
        "npy": str(final_npy),
        "npy_sha256": file_sha256(out),
        "requests": records,
    }
    write_manifest(out, manifest)


def validate_extensions(npy, *, prefix_npy, count, extension_len):
    import numpy as np

    manifest = json.loads(npy.with_suffix(".manifest.json").read_text())
    matrix = np.load(npy, mmap_mode="r", allow_pickle=False)
    if (
        matrix.shape != (count, extension_len)
        or matrix.dtype != np.int32
        or manifest.get("source_sha256") != LONGBENCH_SHA256
        or manifest.get("prefix_npy_sha256") != file_sha256(prefix_npy)
        or manifest.get("npy_sha256") != file_sha256(npy)
    ):
        raise ValueError(f"{npy} failed validation; use a fresh --data-dir")


def validate_matrix(npy, *, count, prefix_len, extend_len):
    import numpy as np

    manifest = json.loads(npy.with_suffix(".manifest.json").read_text())
    matrix = np.load(npy, mmap_mode="r", allow_pickle=False)
    if (
        matrix.shape != (count, prefix_len + extend_len)
        or matrix.dtype != np.int32
        or manifest.get("count") != count
        or manifest.get("prefix_len") != prefix_len
        or manifest.get("extend_len") != extend_len
        or manifest.get("source_sha256") != LONGBENCH_SHA256
        or manifest.get("npy_sha256") != file_sha256(npy)
    ):
        raise ValueError(f"{npy} failed validation; use a fresh --data-dir")


def publish(generated, final):
    os.replace(
        generated.with_suffix(".manifest.json"), final.with_suffix(".manifest.json")
    )
    os.replace(generated, final)


def check_provenance(identity, tokenizer_hashes, paths):
    if identity.exists() and json.loads(identity.read_text()) != tokenizer_hashes:
        raise ValueError("tokenizer changed; use a fresh --data-dir")
    if not identity.exists() and any(p.exists() for p in paths):
        raise ValueError("matrix without tokenizer provenance; use a fresh --data-dir")


def report_hashes(paths):
    for npy in paths:
        digest = file_sha256(npy)
        known = KNOWN_NPY_SHA256.get(npy.name)
        if known is None:
            verdict = "no GLM-next reference for this shape"
        elif digest == known:
            verdict = "matches the GLM-next matrix"
        else:
            verdict = f"DIFFERS from the GLM-next matrix {known}"
        print(f"{npy}\n  sha256 {digest}: {verdict}", flush=True)


def expect(ok, what):
    if not ok:
        raise AssertionError(f"self-check failed: {what}")


def self_check():
    """Windowing, dedup, LCP, the c64-style derivation, the extend10k extensions,
    load_inputs and the prefill log parser on synthetic text."""
    import numpy as np

    docs = [
        {"_id": "1", "context": "ABCDEFGHIJKLMNOPQRSTUVWXYZ012345"},
        {"_id": "2", "context": "ABCDEFGHIJKLMNOPQRSTUVWX"},
        {"_id": "3", "context": "abcdefghijklmnop"},
        {"_id": "4", "context": "xyz"},
    ]
    expect(
        token_sha256([1, 2**31 - 1])
        == hashlib.sha256(array.array("I", [1, 2**31 - 1]).tobytes()).hexdigest(),
        "token hash bytes",
    )
    expect(
        max_pairwise_lcp(np.array([[1, 2, 3, 9], [1, 2, 4, 9]]), 4) == (2, (0, 1)),
        "pairwise lcp",
    )
    doc_windows = tokenize_windows(
        docs=docs, tokenize=lambda text: [ord(c) for c in text], window=8
    )
    with tempfile.TemporaryDirectory() as tmp:
        source = Path(tmp) / "data.json"
        source.write_text(json.dumps(docs))
        c4, c2, x4 = (Path(tmp) / f"{n}.npy" for n in ("c4", "c2", "x4"))
        write_matrix(
            out=c4,
            final_npy=c4,
            docs=docs,
            doc_windows=doc_windows,
            source=source,
            tokenizer="chars",
            vocab_size=128,
            count=4,
            prefix_len=6,
            extend_len=2,
        )
        rows = ["".join(map(chr, row)) for row in np.load(c4)]
        expect(rows == ["ABCDEFGH", "abcdefgh", "IJKLMNOP", "ijklmnop"], rows)
        manifest = json.loads(c4.with_suffix(".manifest.json").read_text())
        expect(len(manifest["dropped_duplicate_windows"]) == 2, "dedup")
        derive_matrix(source=c4, out=c2, final_npy=c2, count=2)
        _, extended, _, _ = load_inputs(c2, 2, 6, 2)
        expect(extended == [[ord(c) for c in r] for r in rows[:2]], "derived rows")
        # Windows 5 and 6 of the round-robin (doc 2's third is a duplicate), 2 each.
        write_extensions(
            out=x4,
            final_npy=x4,
            docs=docs,
            doc_windows=doc_windows,
            prefix_npy=c4,
            source=source,
            tokenizer="chars",
            extension_len=4,
        )
        ext = ["".join(map(chr, row)) for row in np.load(x4)]
        expect(ext == ["QRST", "UVWX", "YZ01", "2345"], ext)
        _, _, evidence, _ = load_inputs(c4, 4, 6, 2)
        loaded, ext_evidence = load_extensions(x4, 3, evidence["prefix_file_sha256"])
        expect(loaded == [[ord(c) for c in r] for r in ext[:3]], "extension rows")
        expect(ext_evidence["unique_extensions"] == 3, "unique extensions")
        try:
            load_extensions(x4, 2, "0" * 64)
            expect(False, "an extension matrix of another prefix matrix loaded")
        except ValueError:
            pass
        log = Path(tmp) / "server-0.log"
        log.write_text(
            "[2026-11-19 10:00:00.100 TP0] Prefill batch, #new-seq: 1, #new-token: 8192, "
            "#cached-token: 89856, token usage: 0.80, #running-req: 0, #queue-req: 1, "
            "#pending-token: 0, cuda graph: False, input throughput (token/s): 10.00\n"
            "[2026-11-19 10:00:01.600 TP0] Prefill batch, #new-seq: 2, #new-token: 8192, "
            "#cached-token: 89856, token usage: 0.81, #running-req: 0, #queue-req: 0, "
            "#pending-token: 0, cuda graph: False, input throughput (token/s): 5461.33\n"
            "[2026-11-19 10:00:02.000 TP0] Prefill batch, #new-seq: 1, #new-token: 1, "
            "#cached-token: 0, token usage: 0.81, #running-req: 0, #queue-req: 0, "
            "#pending-token: 0, cuda graph: False, input throughput (token/s): 0.00\n"
        )
        at = datetime.datetime(2026, 11, 19, 10, 0, 0, 500000)
        sched = prefill_window(str(log), at, at + datetime.timedelta(seconds=1))
        expect(
            sched["prefill_batches"] == 3
            and sched["new_tokens"] == 16385
            and sched["cached_tokens"] == 179712
            and sched["first_batch_queue_req"] == 1
            and sched["logged_input_tok_s_median"] == 5461.33 / 2
            and abs(sched["prefill_tok_s_between_batches"] - 8193 / 1.9) < 1e-6,
            sched,
        )
    print("prepare self-check passed", flush=True)


def prepare(argv):
    """The reference prepare_decode90k.py (c128 matrix, c64 derivation, manifests),
    then the extend10k extension matrix."""
    ap = argparse.ArgumentParser(
        prog="bench_decode90k.py prepare",
        description="Build the decode90k / extend10k LongBench-v2 inputs (CPU only).",
    )
    ap.add_argument("--model-path", help="local checkpoint or tokenizer directory")
    ap.add_argument("--data-dir", type=Path, help="output directory, reused if valid")
    ap.add_argument("--data", type=Path, help="local data.json (default: download)")
    ap.add_argument("--prefix-len", type=int, default=89984)
    ap.add_argument("--extend-len", type=int, default=16)
    ap.add_argument("--extension-len", type=int, default=EXTENSION_LEN)
    ap.add_argument("--self-check", action="store_true", help="synthetic check only")
    args = ap.parse_args(argv)
    if args.self_check:
        return self_check()
    if not (args.model_path and args.data_dir):
        ap.error("--model-path and --data-dir are required")
    shape = dict(prefix_len=args.prefix_len, extend_len=args.extend_len)
    model = Path(args.model_path).resolve()
    tokenizer_hashes = tokenizer_file_hashes(model)
    root = args.data_dir.resolve()
    root.mkdir(parents=True, exist_ok=True)
    paths = {
        n: root / f"longbench-code-c{n}-p{args.prefix_len}-e{args.extend_len}.npy"
        for n in (128, 64)
    }
    ext_path = (
        root / f"longbench-code-c128-p{args.prefix_len}-x{args.extension_len}.npy"
    )
    corpus = {}

    def tokenized():
        """data.json, its documents and their windows, tokenized on first use."""
        if not corpus:
            raw = fetch_longbench(args.data, root)
            docs = load_docs(raw)
            tok = load_tokenizer(str(model))
            corpus.update(
                raw=raw,
                docs=docs,
                vocab_size=int(tok.vocab_size),
                doc_windows=tokenize_windows(
                    docs=docs,
                    tokenize=lambda text: tok(
                        text, add_special_tokens=False, truncation=False
                    )["input_ids"],
                    window=args.prefix_len + args.extend_len,
                ),
            )
        return corpus

    # Serialize concurrent invocations; never expose a partial matrix.
    with (root / ".prepare.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        identity = root / "tokenizer-sha256.json"
        check_provenance(identity, tokenizer_hashes, [*paths.values(), ext_path])
        if not paths[128].exists():
            with tempfile.TemporaryDirectory(dir=root) as tmp:
                generated = Path(tmp) / paths[128].name
                write_matrix(
                    out=generated,
                    final_npy=paths[128],
                    docs=tokenized()["docs"],
                    doc_windows=tokenized()["doc_windows"],
                    source=tokenized()["raw"],
                    tokenizer=str(model),
                    vocab_size=tokenized()["vocab_size"],
                    count=128,
                    **shape,
                )
                validate_matrix(generated, count=128, **shape)
                identity.write_text(json.dumps(tokenizer_hashes, indent=2) + "\n")
                publish(generated, paths[128])
        validate_matrix(paths[128], count=128, **shape)
        if not paths[64].exists():
            with tempfile.TemporaryDirectory(dir=root) as tmp:
                generated = Path(tmp) / paths[64].name
                derive_matrix(
                    source=paths[128], out=generated, final_npy=paths[64], count=64
                )
                validate_matrix(generated, count=64, **shape)
                publish(generated, paths[64])
        validate_matrix(paths[64], count=64, **shape)
        ext_shape = dict(
            prefix_npy=paths[128], count=128, extension_len=args.extension_len
        )
        if not ext_path.exists():
            with tempfile.TemporaryDirectory(dir=root) as tmp:
                generated = Path(tmp) / ext_path.name
                write_extensions(
                    out=generated,
                    final_npy=ext_path,
                    docs=tokenized()["docs"],
                    doc_windows=tokenized()["doc_windows"],
                    source=tokenized()["raw"],
                    tokenizer=str(model),
                    prefix_npy=paths[128],
                    extension_len=args.extension_len,
                )
                validate_extensions(generated, **ext_shape)
                publish(generated, ext_path)
        validate_extensions(ext_path, **ext_shape)
    report_hashes([*paths.values(), ext_path])


def extend10k(argv):
    """c requests of a cached prefix + a unique extension, 1 output token: TTFT."""
    ap = argparse.ArgumentParser(
        prog="bench_decode90k.py extend10k",
        description="TTFT of c extensions on cached prefixes, admitted at once.",
    )
    ap.add_argument("--base-url", default="http://127.0.0.1:30000")
    ap.add_argument("--prefix-file", type=Path, required=True)
    ap.add_argument("--extension-file", type=Path, required=True)
    ap.add_argument("--concurrency", type=int, required=True)
    # Page 128, and NEXTN's bigram radix keys cache one page less than the prefix.
    ap.add_argument("--cache-hit-tolerance", type=int, default=128)
    ap.add_argument(
        "--settle-s",
        type=float,
        default=0.0,
        help="paused wait before the release; 0 = 3 s + 0.15 s per request",
    )
    ap.add_argument(
        "--reuse-prefixes",
        action="store_true",
        help="skip /flush_cache and the prefix round (prefixes already cached)",
    )
    ap.add_argument(
        "--extension-offset",
        type=int,
        default=0,
        help="extension rows offset..offset+c pair with prefix rows 0..c",
    )
    ap.add_argument("--server-log", default=None, help="glob of the server logs")
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args(argv)
    base = args.base_url.rstrip("/")
    c = args.concurrency
    settle = args.settle_s or 3.0 + 0.15 * c
    ext_manifest = json.loads(
        args.extension_file.with_suffix(".manifest.json").read_text()
    )
    prefix_len = ext_manifest["prefix_len"]
    prefixes, _, evidence, vocab = load_inputs(
        args.prefix_file, c, prefix_len, ext_manifest["prefix_matrix_extend_len"]
    )
    extensions, ext_evidence = load_extensions(
        args.extension_file, c, evidence["prefix_file_sha256"], args.extension_offset
    )
    evidence.update(ext_evidence)
    inputs = [p + x for p, x in zip(prefixes, extensions)]
    branch = warm_branch({x[0] for x in extensions}, vocab)
    ns = uuid.uuid4().hex
    server = server_summary(base)
    if args.reuse_prefixes:
        _, prefix_round = reused_prefix_round(prefixes, branch)
    else:
        _, prefix_round = run_prefix_round(base, prefixes, branch, ns)
    m = run_with_barrier(base, inputs, 1, f"{ns}-cache-hit-extend10k", settle)
    end_clock = datetime.datetime.now()
    cached = m["cached_tokens"]
    min_hit = prefix_len - args.cache_hit_tolerance
    if min(cached) < min_hit or max(cached) > prefix_len:
        raise RuntimeError(
            f"cache-hit invariant failed: cached {min(cached)}..{max(cached)}, "
            f"expected {min_hit}..{prefix_len}"
        )
    if m["completion_tokens"] != [1] * c:
        raise RuntimeError(f"completion invariant failed: {m['completion_tokens']}")
    new_tokens = sum(len(x) for x in inputs) - sum(cached)
    ttft = m["ttft_s"]
    sched = (
        prefill_window(args.server_log, m["release_clock"], end_clock)
        if args.server_log
        else None
    )
    result = {
        "workload": "extend10k",
        "primary_latency_metric": "ttft_p50_s",
        "timing_scope": "client: release of the admission barrier to each first token",
        "concurrency": c,
        "prefix_len": prefix_len,
        "extension_len": len(extensions[0]),
        "output_len": 1,
        "cache_hit_tolerance": args.cache_hit_tolerance,
        "warm_branch_token": branch,
        "settle_s": settle,
        "input_evidence": evidence,
        "server": server,
        "ttft_p50_s": statistics.median(ttft),
        "ttft_p90_s": percentile(ttft, 0.90),
        "ttft_max_s": max(ttft),
        "ttft_min_s": min(ttft),
        "ttft_mean_s": statistics.fmean(ttft),
        "ttft_s": ttft,
        "new_tokens_total": new_tokens,
        "prefill_tok_s_total": new_tokens / max(ttft),
        "prefill_tok_s_scope": "uncached tokens of every request / max TTFT",
        "admission_wait_s": m["admission_wait_s"],
        "wall_s": m["wall_s"],
        "cached_tokens_min": min(cached),
        "cached_tokens_max": max(cached),
        "completed_requests": c,
        "uncached_prefix_round": prefix_round,
        "scheduler": sched,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=1) + "\n")
    s = sched or {}
    print(
        f"[extend10k c={c}] TTFT p50 {result['ttft_p50_s']:.2f} "
        f"max {result['ttft_max_s']:.2f} s | prefill "
        f"{result['prefill_tok_s_total']:.0f} tok/s (client), "
        f"{s.get('prefill_tok_s_between_batches')} (server log) | prefix round "
        f"TTFT p50 {prefix_round['ttft_p50_s']:.1f} max "
        f"{prefix_round['ttft_max_s']:.1f} s | cached {min(cached)}..{max(cached)}",
        flush=True,
    )


def main():
    if sys.argv[1:2] == ["prepare"]:
        prepare(sys.argv[2:])
        return
    if sys.argv[1:2] == ["extend10k"]:
        extend10k(sys.argv[2:])
        return
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--base-url", default="http://127.0.0.1:30000")
    ap.add_argument("--prefix-file", type=Path, required=True)
    ap.add_argument("--concurrency", type=int, required=True)
    ap.add_argument("--prefix-len", type=int, default=89984)
    ap.add_argument("--extend-len", type=int, default=16)
    ap.add_argument("--output-len", type=int, default=1024)
    ap.add_argument("--decode-warmup-output-len", type=int, default=64)
    # Page 128, and NEXTN's bigram radix keys cache one page less than the prefix.
    ap.add_argument("--cache-hit-tolerance", type=int, default=128)
    ap.add_argument(
        "--settle-s",
        type=float,
        default=0.0,
        help="paused wait before the release; 0 = 3 s + 0.15 s per request",
    )
    ap.add_argument(
        "--reuse-prefixes",
        action="store_true",
        help="skip /flush_cache and the prefix round (prefixes already cached)",
    )
    ap.add_argument(
        "--dp-pad",
        type=int,
        default=1,
        help="round-robin attention-DP size: pad every batch to a multiple of it (1 = off)",
    )
    ap.add_argument("--server-log", default=None, help="glob of the server logs")
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    base = args.base_url.rstrip("/")
    c = args.concurrency
    settle = args.settle_s or 3.0 + 0.15 * c
    prefixes, extended, evidence, vocab = load_inputs(
        args.prefix_file, c, args.prefix_len, args.extend_len
    )
    branch = warm_branch({e[args.prefix_len] for e in extended}, vocab)
    ns = uuid.uuid4().hex
    server = server_summary(base)
    if args.reuse_prefixes:
        warm_prefix, prefix_round = reused_prefix_round(prefixes, branch)
    else:
        warm_prefix, prefix_round = run_prefix_round(base, prefixes, branch, ns)
        pad_round_robin(base, c, args.dp_pad, branch, f"{ns}-warm-prefix")
    min_hit = args.prefix_len - args.cache_hit_tolerance
    dw = None
    if args.decode_warmup_output_len:
        dw_inputs = [
            w + e[len(p) + 1 :] for w, e, p in zip(warm_prefix, extended, prefixes)
        ]
        dw = run_with_barrier(
            base,
            dw_inputs,
            args.decode_warmup_output_len,
            f"{ns}-decode-warmup",
            settle,
        )
        pad_round_robin(base, c, args.dp_pad, branch, f"{ns}-decode-warmup")
        if min(dw["cached_tokens"]) < min_hit:
            raise RuntimeError(
                f"decode warmup did not reuse every prefix: {min(dw['cached_tokens'])}"
            )
        if dw["completion_tokens"] != [args.decode_warmup_output_len] * c:
            raise RuntimeError("decode warmup completion invariant failed")
    m = run_with_barrier(
        base, extended, args.output_len, f"{ns}-cache-hit-extend-decode", settle
    )
    end_clock = datetime.datetime.now()
    pad_round_robin(base, c, args.dp_pad, branch, f"{ns}-cache-hit-extend-decode")
    if min(m["cached_tokens"]) < min_hit:
        raise RuntimeError(
            f"cache-hit invariant failed: min={min(m['cached_tokens'])}, "
            f"expected>={min_hit}"
        )
    if m["completion_tokens"] != [args.output_len] * c:
        raise RuntimeError(f"completion invariant failed: {m['completion_tokens']}")
    tpots = [d * 1000 / max(args.output_len - 1, 1) for d in m["decode_s"]]
    dec_tokens = sum(max(n - 1, 0) for n in m["completion_tokens"])
    all_stamps = [x for s in m["stamps"] for x in s]
    peak, peak_n = peak_token_throughput(all_stamps)
    st_tpot, st_tok, st_win = steady(m["stamps"])
    sched = (
        scheduler_window(args.server_log, m["release_clock"], end_clock)
        if args.server_log
        else None
    )
    result = {
        "primary_latency_metric": "tpot_p50_ms",
        "timing_scope": "client first-to-last output / (output tokens - 1)",
        "concurrency": c,
        "prefix_len": args.prefix_len,
        "extend_len": args.extend_len,
        "output_len": args.output_len,
        "decode_warmup_output_len": args.decode_warmup_output_len,
        "cache_hit_tolerance": args.cache_hit_tolerance,
        "warm_branch_token": branch,
        "settle_s": settle,
        "input_evidence": evidence,
        "server": server,
        "tpot_p50_ms": statistics.median(tpots),
        "tpot_p90_ms": percentile(tpots, 0.90),
        "tpot_mean_ms": statistics.fmean(tpots),
        "tpot_max_ms": max(tpots),
        "ttft_p50_s": statistics.median(m["ttft_s"]),
        "ttft_p90_s": percentile(m["ttft_s"], 0.90),
        "ttft_max_s": max(m["ttft_s"]),
        "e2e_output_throughput_tok_s": sum(m["completion_tokens"]) / m["wall_s"],
        "decode_throughput_tok_s": dec_tokens / m["decode_batch_wall_s"],
        "decode_throughput_scope": "earliest first token to last completion, "
        "excluding each request's first token",
        "peak_output_throughput_tok_s": peak,
        "peak_output_tokens_in_window": peak_n,
        "steady_tpot_p50_ms": st_tpot,
        "steady_decode_tok_s_total": st_tok,
        "steady_window_s": st_win,
        "admission_wait_s": m["admission_wait_s"],
        "wall_s": m["wall_s"],
        "cached_tokens_min": min(m["cached_tokens"]),
        "cached_tokens_max": max(m["cached_tokens"]),
        "completed_requests": sum(n == args.output_len for n in m["completion_tokens"]),
        "uncached_prefix_round": prefix_round,
        "decode_warmup_wall_s": dw["wall_s"] if dw else 0,
        "scheduler": sched,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=1) + "\n")
    s = sched or {}
    steady_ms = None if st_tpot is None else round(st_tpot, 2)
    steady_tok = None if st_tok is None else round(st_tok, 1)
    print(
        f"[decode90k c={c}] tpot p50 {result['tpot_p50_ms']:.2f} "
        f"p90 {result['tpot_p90_ms']:.2f} ms | steady TPOT {steady_ms} ms, "
        f"{steady_tok} tok/s | decode {result['decode_throughput_tok_s']:.1f} tok/s | "
        f"cached TTFT p50 {result['ttft_p50_s']:.2f} s | prefix round TTFT p50 "
        f"{prefix_round['ttft_p50_s']:.1f} max {prefix_round['ttft_max_s']:.1f} s, "
        f"{prefix_round['prefill_tok_s_total']:.0f} tok/s | admitted max "
        f"{s.get('running_req_max')} accept {s.get('accept_len_mean')} | "
        f"cached min {result['cached_tokens_min']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
