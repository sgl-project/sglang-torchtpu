# DeepSeek-V4.1 static expert placements

Per-layer expert permutations for `SGLANG_TPU_DSV41_FUSED_EP_LAYOUT`, loaded by
`models/deepseek_v41/expert_layout.py`. The env takes a path or the file name of
one of the layouts packaged here. Format:

    {"experts": 384, "shards": 8, "slots": 48,
     "layers": {"<layer id>": [[48 logical expert ids of rank 0], ..., [rank 7]]}}

Physical slot `r * slots + j` of a listed layer holds logical expert
`layers[l][r][j]`; unlisted layers keep the contiguous order. An optional `meta`
object is not read by the loader.

- `dsv41_flash_dp8_c32_visit.json`, `..._c128_visit.json`: DP8 / EP8
  (8 shards of 48 experts), placed by per-expert visit counts.
- `dsv41_flash_dp8_c256_extend_decode.json`: DP8 / EP8, placed by extend and
  decode routing.
- `dsv41_flash_ep4_c4_covisit.json`: the TP8 layout (EP4 local MoE,
  4 shards of 96 experts), placed by expert co-visit counts.

## Replica hot sets

For `SGLANG_TPU_DSV41_L2_MK_REPLICAS` (`models/deepseek_v41/l2_mk_replicas.py`):
per layer, each EP rank's flexible experts, which the next EP rank also holds.
The ids are logical and map to local slots through the active layout above;
`k` order is the order the verify megakernel's plan moves them in.

    {"per_rank": 4, "ep": 4, "slots": 96,
     "layers": {"<layer id>": [[4 logical expert ids of EP rank 0], ..., [EP rank 3]]}}

- `dsv41_flash_ep4_c4_replicas_r4.json`: the 4 experts per EP rank most often
  among an AgentX c4 verify's distinct picks (Perf Lab T-375 routing dump, under
  `dsv41_flash_ep4_c4_covisit.json`), layers 2-39, in visit order.
