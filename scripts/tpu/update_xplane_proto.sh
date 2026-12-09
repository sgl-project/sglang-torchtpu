#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
#
# Refresh the vendored XSpace schema and regenerate its Python bindings.
#
#   ./scripts/tpu/update_xplane_proto.sh            # regenerate from the local .proto
#   ./scripts/tpu/update_xplane_proto.sh --fetch    # pull upstream first, then regenerate
#
# Run this after changing sglang_tpu/tools/xplane.proto.
#
# The generator is pinned on purpose. Protobuf refuses to load gencode newer
# than the runtime, and the runtime differs per environment -- CI images may
# ship protobuf 6.33.x while a local venv resolves 7.x. libprotoc 25.1 predates
# the version gate, so its output stamps no runtime floor at all and loads under
# every runtime we build against. Regenerating with a newer protoc bakes in a
# floor and breaks CI; the check at the end of this script catches that before
# it is committed.
set -euo pipefail

PROTOC_TOOLCHAIN="grpcio-tools==1.62.3"  # bundles libprotoc 25.1
PROTOC_PYTHON="3.12"                     # newest interpreter with wheels for it

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PROTO_REL="sglang_tpu/tools/xplane.proto"
PROTO_PATH="$REPO_DIR/$PROTO_REL"
UPSTREAM_RAW="https://raw.githubusercontent.com/openxla/xla/main/third_party/tsl/tsl/profiler/protobuf/xplane.proto"
UPSTREAM_API="https://api.github.com/repos/openxla/xla/commits?path=third_party/tsl/tsl/profiler/protobuf/xplane.proto&per_page=1"

if [[ "${1:-}" == "--fetch" ]]; then
    echo "Fetching upstream xplane.proto..."
    rev="$(curl -fsSL "$UPSTREAM_API" |
        python3 -c 'import json,sys; print(json.load(sys.stdin)[0]["sha"])')"
    if [[ -z "$rev" ]]; then
        echo "ERROR: failed to resolve upstream xplane.proto revision." >&2
        exit 1
    fi
    body="$(curl -fsSL "$UPSTREAM_RAW" |
        sed 's/^package tensorflow\.profiler;/package sglang_tpu.tools.xplane;/')"
    # Keep our provenance header (everything above the blank line preceding the
    # upstream copyright banner) and preserve the blank separator line so
    # repeated --fetch invocations stay idempotent.
    header="$(sed -n '1,/^$/p' "$PROTO_PATH" | sed "s/^\/\/ Revision: .*/\/\/ Revision: $rev/")"
    printf '%s\n\n%s\n' "$header" "$body" >"$PROTO_PATH"
    echo "Updated to revision $rev"
fi

# protoc is invoked with -I "$REPO_DIR" (descriptor key
# `sglang_tpu/tools/xplane.proto`) and the schema uses a private package name
# (`sglang_tpu.tools.xplane`, wire-identical to `tensorflow.profiler`) so both
# the file key and every message symbol avoid default descriptor-pool collisions
# with tensorflow, xprof, or any other library loaded in the same process.
if ! command -v uv >/dev/null; then
    echo "uv is required to run the pinned generator." >&2
    exit 1
fi

echo "Generating bindings with $PROTOC_TOOLCHAIN..."
uv run --no-project --python "$PROTOC_PYTHON" --with "$PROTOC_TOOLCHAIN" \
    python -m grpc_tools.protoc \
    -I "$REPO_DIR" \
    --python_out="$REPO_DIR" \
    "$PROTO_REL"

GENERATED="$REPO_DIR/sglang_tpu/tools/xplane_pb2.py"
if grep -q ValidateProtobufRuntimeVersion "$GENERATED"; then
    echo "ERROR: the generated bindings carry a protobuf runtime floor, which" >&2
    echo "will fail on any environment with an older runtime. Regenerate with" >&2
    echo "$PROTOC_TOOLCHAIN rather than a newer protoc." >&2
    exit 1
fi

echo "Wrote $PROTO_REL -> sglang_tpu/tools/xplane_pb2.py (no runtime floor)"
