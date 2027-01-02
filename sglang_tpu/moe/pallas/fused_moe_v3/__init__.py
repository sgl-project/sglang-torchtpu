# Adapted from vllm-project/vllm-torchtpu (Apache-2.0), commit 6055553101.
# Source: src/vllm_torchtpu/kernels/fused_moe/v3/__init__.py
# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""The fused expert-parallel MoE kernel for Muse's SP prefill: shard_moe_fn
(the per-shard layer inside the caller's shard_map) and its Config."""

from .config import Config
from .layer import shard_moe_fn

__all__ = ["Config", "shard_moe_fn"]
