# rung 1b CPU check results

## Lowering for TPU (jax.export, platform tpu, 8 CPU devices)

| case | variant ok | variant kernels | baseline kernels | rung-1b calls (name, collective id, scoped VMEM) |
|---|---|---|---|---|
| r6-L1 | True | 8 | 10 | dsv41_l2_moe_seam_mk_t6_d3_noseam (id 20, 50.6 MiB) |
| r6-L2 | True | 12 | 18 | dsv41_l2_moe_seam_mk_t6_d3 (id 20, 53.7 MiB), dsv41_l2_moe_seam_mk_t6_d3_noseam (id 20, 50.6 MiB) |
| r12-L1 | True | 8 | 10 | dsv41_l2_moe_seam_mk_t12_d3_noseam (id 20, 51.4 MiB) |
| r12-L2 | True | 12 | 18 | dsv41_l2_moe_seam_mk_t12_d3 (id 20, 54.6 MiB), dsv41_l2_moe_seam_mk_t12_d3_noseam (id 20, 51.4 MiB) |
| r24-L1 | True | 8 | 10 | dsv41_l2_moe_seam_mk_t24_d3_noseam (id 20, 53.2 MiB) |
| r24-L2 | True | 12 | 18 | dsv41_l2_moe_seam_mk_t24_d3 (id 20, 59.1 MiB), dsv41_l2_moe_seam_mk_t24_d3_noseam (id 20, 53.2 MiB) |
| r6-L4-ratio2-uniform | True | 20 |  |  |
| r24-L5-ratio2-random | True | 24 |  |  |
| r24-L8-ratio1-random | True | 36 |  |  |
| r12-L8-ratio1-uniform | True | 36 |  |  |
| r24-L2 {"mk_shared": 0} | True | 12 |  |  |
| r24-L2 {"mk_strided": 0} | True | 12 |  |  |
| r24-L2 {"expert_loop_depth": 4} | True | 12 |  |  |
| r24-L2 {"expert_loop_depth": 2} | True | 12 |  |  |

VMEM budget (declared scratch + VMEM operands, MiB; limit asked):

- rows 6: seam 37.7 (limit 53.7, SMEM 11.8 KiB); no seam 34.6
- rows 12: seam 38.6 (limit 54.6, SMEM 22.8 KiB); no seam 35.4
- rows 24: seam 43.1 (limit 59.1, SMEM 33.8 KiB); no seam 37.2

## Numerics vs the unfused span (interpret mode, 8 CPU devices, 12 experts/device)

| case | distinct experts per EP rank | outputs outside TOLERANCE | worst rel L2 (output) | max cross-rank spread | races |
|---|---|---|---|---|---|
| r6-uniform | [9, 9, 9, 9] | 0 | 1.26e-04 (residual) | 0 | None |
| r6-skewed | [10, 5, 4, 5] | 0 | 6.45e-05 (residual) | 0 | None |
| r6-empty | [9, 9, 8, 0] | 0 | 1.12e-03 (kv) | 0 | None |
| r12-uniform | [12, 12, 12, 12] | 0 | 7.96e-05 (residual) | 0 | None |
| r12-skewed | [11, 6, 8, 7] | 0 | 3.01e-03 (q_lora) | 0 | None |
| r12-empty | [12, 10, 11, 0] | 0 | 6.65e-04 (kv) | 0 | None |
| r24-uniform | [12, 12, 12, 12] | 0 | 1.35e-03 (kv) | 0 | None |
| r24-skewed | [12, 12, 12, 11] | 0 | 2.35e-03 (kv) | 0 | None |
| r24-empty | [12, 12, 12, 0] | 0 | 5.61e-04 (kv) | 0 | None |
| r24-uniform-noseam | [12, 12, 12, 12] | 0 | 1.33e-04 (y) | 0 | None |
| r6-empty-noseam | [9, 9, 8, 0] | 0 | 5.44e-05 (y) | 0 | None |
| r12-few | [4, 4, 2, 2] | 0 | 1.10e-03 (kv) | 0 | None |
| r12-skewed {"mk_shared": 0} | [11, 6, 8, 7] | 0 | 3.01e-03 (q_lora) | 0 | None |
| r12-skewed {"mk_strided": 0} | [11, 6, 8, 7] | 0 | 3.01e-03 (q_lora) | 0 | None |
| r24-skewed {"expert_loop_depth": 4} | [12, 12, 12, 11] | 0 | 2.35e-03 (kv) | 0 | None |
| r12-empty races | [12, 10, 11, 0] | 0 | 6.65e-04 (kv) | 0 | False |
| r24-skewed {"expert_loop_depth": 2} | [12, 12, 12, 11] | 0 | 2.35e-03 (kv) | 0 | None |
| r18-skewed | [12, 10, 11, 9] | 0 | 1.40e-04 (residual) | 0 | None |

Race-detector control: {'racy': True, 'clean': False}

