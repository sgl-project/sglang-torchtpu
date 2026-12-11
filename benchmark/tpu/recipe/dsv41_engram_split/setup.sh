#!/usr/bin/env bash
# In-pod setup for the Engram split A/B (SPLIT=0 vs SPLIT=1). Idempotent;
# writes /tmp/tpu_logs/engram_split/setup.ok.
#   BRANCH (default agentx/dsv41-fp8-engram-mixed) is fetched from GitHub;
#   BUNDLE=/path/to.bundle uses a git bundle instead (no network to GitHub).
#   HEAD pins a commit (default: the branch tip).
set -Eeuo pipefail
OUT=/tmp/tpu_logs/engram_split; mkdir -p "$OUT" /tmp/tpu_logs/tmp
export TMPDIR=/tmp/tpu_logs/tmp PIP_CACHE_DIR=/tmp/tpu_logs/pip-cache
exec > >(tee -a "$OUT/setup.log") 2>&1
SRC=/sgl-workspace/sglang-split
BRANCH=${BRANCH:-agentx/dsv41-fp8-engram-mixed}
BASE=876d1037b11de7a41681e4237dd4413d3b7848b3

# 1. Source: the session's base checkout plus the branch.
if [ ! -d "$SRC/.git" ]; then
  git clone -q /sgl-workspace/sglang-base "$SRC"
fi
if [ -n "${BUNDLE:-}" ]; then
  git -C "$SRC" fetch -q "$BUNDLE" "+refs/heads/*:refs/remotes/bundle/*"
  HEAD=${HEAD:-$(git -C "$SRC" rev-parse "bundle/$BRANCH")}
else
  git -C "$SRC" fetch -q https://github.com/sgl-project/sglang-torchtpu.git "$BRANCH"
  HEAD=${HEAD:-$(git -C "$SRC" rev-parse FETCH_HEAD)}
fi
git -C "$SRC" checkout -q "$HEAD"
[ "$(git -C "$SRC" rev-parse HEAD)" = "$HEAD" ]
git -C "$SRC" merge-base --is-ancestor "$BASE" HEAD
echo "source ok $HEAD"

# 2. Checkpoint identity vs HF revision 314113f8 (2026-10-16/17 "1017").
python3 - <<'PY' | tee "$OUT/checkpoint.json"
import hashlib, json, os
root = "/models/DeepSeek-V4.1-Flash"
want = {  # git blob sha1 from the HF tree at 314113f8a7dadb388215396ba5fbee2c610a04d6
  "config.json": "09917a9139b22d5bf8be52132787f435147b1020",
  "model.safetensors.index.json": "54c85064dd92c8550471302e9ae59bedbbf96ca4",
  "tokenizer.json": "6a15814dd25c934028034531da744c689f87ff21",
  "tokenizer_config.json": "f3dad388a2bbfd6a8605bd02754acd86d9ca5112",
}
sizes = {"model-00047-of-00048.safetensors": 101535150936,
         "model-00048-of-00048.safetensors": 101537926640}
res = {"root": root, "files": {}}
for name, oid in want.items():
    p = os.path.join(root, name)
    if not os.path.exists(p):
        res["files"][name] = "missing"; continue
    data = open(p, "rb").read()
    got = hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()
    res["files"][name] = {"match": got == oid, "got": got}
for name, size in sizes.items():
    p = os.path.join(root, name)
    res["files"][name] = {"size_match": os.path.exists(p) and os.path.getsize(p) == size}
n = len([f for f in os.listdir(root) if f.endswith(".safetensors")])
res["safetensors_count"] = n
ok = lambda v: isinstance(v, dict) and all(x for k, x in v.items() if k != "got")
res["all_match"] = n == 48 and all(ok(v) for v in res["files"].values())
print(json.dumps(res, indent=1))
PY

# 3. Install (pinned stack, staged torch_tpu wheel), like exp-xlgmzafw9t.
cd "$SRC"
WHL=/wheels/torch-tpu/torch_tpu-0.2.1.dev20261028201649-cp312-cp312-manylinux_2_31_x86_64.whl
echo "6e12816e92f9a5d9649358541f332f06583ccdfee5b6a74434dbf2141757fd82  $WHL" | sha256sum -c -
if [ ! -f "$OUT/install.ok" ]; then
  cp python/pyproject_tpu.toml python/pyproject.toml
  printf '%s\n' 'torch==2.11.0+cpu' 'libtpu==0.0.50' "$WHL" > "$TMPDIR/constraints.txt"
  python3 -m pip install -q --no-deps "$WHL"
  idx=$(python3 - <<'PY'
import tomllib, urllib.request
out = []
for i in tomllib.load(open('python/pyproject.toml', 'rb')).get('tool', {}).get('uv', {}).get('index', []):
    try:
        urllib.request.urlopen(i['url'], timeout=20).close(); out += ['--extra-index-url', i['url']]
    except Exception:
        pass  # unreachable (e.g. the private torch-tpu registry); torch_tpu comes from the staged wheel
print(' '.join(out))
PY
)
  echo "indexes: $idx"
  PIP_NO_INPUT=1 PIP_CONSTRAINT="$TMPDIR/constraints.txt" python3 -m pip install -q $idx -e "python/[runai]"
  python3 -m pip install -q --no-deps -e .
  git checkout -q python/pyproject.toml 2>/dev/null || rm -f python/pyproject.toml
  touch "$OUT/install.ok"
fi
python3 - <<'PY' | tee "$OUT/versions.txt"
from importlib.metadata import version
for p in ("torch", "torch-tpu", "libtpu", "jax", "jaxlib", "sglang", "sglang-tpu"):
    try: print(p, version(p))
    except Exception as e: print(p, "?", e)
PY

export PATH="$HOME/.cargo/bin:$PATH"
# 4. Rust TreeCore (recipes require it).
if ! python3 -c "import importlib; importlib.import_module('sglang.srt.mem_cache.rust_tree_core.mem_cache')" 2>/dev/null; then
  if ! command -v cargo >/dev/null; then
    curl -sSf https://sh.rustup.rs | sh -s -- -y -q --profile minimal --default-toolchain 1.92
  fi
  export PATH="$HOME/.cargo/bin:$PATH"
  python3 scripts/tpu/build_rust_tree_core.py
fi
python3 -c "import importlib; importlib.import_module('sglang.srt.mem_cache.rust_tree_core.mem_cache'); print('treecore ok')"

# 5. Resolve both recipes (dry run) with the mount path.
cd "$SRC"
for r in ${RECIPES:-deepseek_v41_flash_dspark_fp8_engram_mixed_083_c256 deepseek_v41_flash_dspark_fp8_engram_split_c256}; do
  MODEL=/models/DeepSeek-V4.1-Flash python3 -m benchmark.tpu.launch_server --dry-run \
    --config "recipe/configs/deepseek_v41_flash_agx/$r.py" > "$OUT/dryrun_$r.txt" 2>&1
done
grep -E "^(MemTotal|MemAvailable):" /proc/meminfo | tee "$OUT/free.txt"; df -h /dev/shm | tee -a "$OUT/free.txt"; nproc | tee -a "$OUT/free.txt"
touch "$OUT/setup.ok"
echo SETUP_OK
