# Rung 1 / rung 2 CPU check results

jax 0.11.2, 8 CPU devices, tree /Users/haolin.fu/work/sglang-torchtpu-mk-rung2 @ 6ecc520071, XLA_FLAGS `--xla_force_host_platform_device_count=8 --xla_allow_excess_precision=false`

## Lowering for tpu7x (the lab's export stage; in-process export for the Mosaic calls)

| case | rung 1: ok / Mosaic calls | rung 2: ok / Mosaic calls | baseline Mosaic calls | rung-2 call (collective id, scoped VMEM, body KB) |
|---|---|---|---|---|
| r6-L1 | True / 1 | True / 1 | 10 | id 21, 52.5 MiB, 508 KB |
| r6-L2 | True / 2 | True / 1 |  | id 21, 52.5 MiB, 579 KB |
| r6-L3 | True / 3 | True / 1 | 26 | id 21, 52.6 MiB, 610 KB |
| r6-L5 | True / 5 | True / 1 |  | id 21, 52.6 MiB, 672 KB |
| r12-L1 | True / 1 | True / 1 | 10 | id 21, 53.4 MiB, 555 KB |
| r12-L2 | True / 2 | True / 1 |  | id 21, 53.4 MiB, 628 KB |
| r12-L3 | True / 3 | True / 1 | 26 | id 21, 53.5 MiB, 663 KB |
| r12-L5 | True / 5 | True / 1 |  | id 21, 53.5 MiB, 733 KB |
| r24-L1 | True / 1 | True / 1 | 10 | id 21, 58.3 MiB, 598 KB |
| r24-L2 | True / 2 | True / 1 |  | id 21, 58.4 MiB, 672 KB |
| r24-L3 | True / 3 | True / 1 | 26 | id 21, 58.4 MiB, 707 KB |
| r24-L5 | True / 5 | True / 1 |  | id 21, 58.5 MiB, 776 KB |
| r24-L8-ratio1-random {} |  | True / 1 |  | id 21, 58.6 MiB, 884 KB |
| r6-L4-ratio2-uniform {} |  | True / 1 |  | id 21, 52.6 MiB, 641 KB |
| r24-L5-ratio2-random {"mk_prefetch": 0} |  | True / 1 |  | id 21, 58.5 MiB, 734 KB |
| r24-L5-ratio2-random {"mk_prefetch": 2} |  | True / 1 |  | id 21, 58.5 MiB, 776 KB |
| r24-L5-ratio2-random {"mk_layer_loop": 0} |  | True / 1 |  | id 21, 58.5 MiB, 2736 KB |
| r24-L5-ratio2-random {"mk_strided": 0} |  | True / 1 |  | id 21, 58.5 MiB, 937 KB |
| r24-L5-ratio2-random {"expert_loop_depth": 2} |  | True / 1 |  | id 21, 58.5 MiB, 776 KB |
| r24-L5-ratio2-random {"expert_loop_depth": 4} |  | True / 1 |  | id 21, 62.0 MiB, 776 KB |
| r24-L8-ratio2-random {"mk_segment": 5} |  | True / 2 |  | id 21, 58.5 MiB, 776 KB |

VMEM budget (L = 5):

- rows 6: declared 40.59 MiB (ring + mix buffer 33.12), limit 52.59 MiB, SMEM 11.9 KiB; largest {'w1r': 18.75, 'w2r': 8.44, 'mixb': 5.0, 'rmix': 1.25, 'rec': 0.75, 'res': 0.62, 'swin': 0.5, 's1r': 0.47}
- rows 12: declared 41.48 MiB (ring + mix buffer 33.12), limit 53.48 MiB, SMEM 23.0 KiB; largest {'w1r': 18.75, 'w2r': 8.44, 'mixb': 5.0, 'rmix': 1.25, 'rec': 0.75, 'res': 0.62, 'swin': 0.5, 's1r': 0.47}
- rows 18: declared 46.46 MiB (ring + mix buffer 33.12), limit 58.46 MiB, SMEM 34.1 KiB; largest {'w1r': 18.75, 'w2r': 8.44, 'mixb': 5.0, 'rmix': 2.5, 'res': 1.25, 'rec': 0.75, 'ynat': 0.62, 'rstage': 0.62}
- rows 24: declared 46.46 MiB (ring + mix buffer 33.12), limit 58.46 MiB, SMEM 34.1 KiB; largest {'w1r': 18.75, 'w2r': 8.44, 'mixb': 5.0, 'rmix': 2.5, 'res': 1.25, 'rec': 0.75, 'ynat': 0.62, 'rstage': 0.62}
- rows 30: declared 47.35 MiB (ring + mix buffer 33.12), limit 59.35 MiB, SMEM 45.2 KiB; largest {'w1r': 18.75, 'w2r': 8.44, 'mixb': 5.0, 'rmix': 2.5, 'res': 1.25, 'rec': 0.75, 'ynat': 0.62, 'rstage': 0.62}

## csa2 XLA model vs the repository's dense float64 reference

- r6-ctx700: rel L2 2.30e-03, max abs 0.0488 (reference |max| 9.71)
- r6-swa-only (main counts 0, sink x4 + 2): rel L2 1.84e-03; the model with a deliberate error: sink dropped 1.03e-02, positions + 1 8.34e-02, minimum visible moved 2.52e-01
- r24-ctx32768: rel L2 2.37e-03, max abs 0.0501 (reference |max| 10.9)

## Numerics (Pallas TPU interpret mode, 8 CPU devices, 12 experts / device)

Columns: rel L2 / elements outside the pack TOLERANCE (rtol = atol = 5e-2). Stage cases: one layer, rung 1, the reference chain's intermediates included (q_lora, roped q, attention output, K-10 residual, MoE input x). Segment cases: rung 2 (one call) vs the reference chain, and rung 2 vs rung 1 (L calls) bit for bit.

| case | n_u per EP rank | q_lora | q | attention | K-10 residual | x | y | residual | post / comb / pre | kv | ranks identical | rung 2 == rung 1 | races |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| stage r6-L1-ratio2-uniform | [9, 9, 9, 9] | 0.0e+00 / 0 | 0.0e+00 / 0 | 1.6e-05 / 0 | 5.0e-04 / 0 | 6.4e-04 / 0 | 1.0e-02 / 52 | 5.0e-04 / 0 | 8e-05 ; 2e-04 ; 8e-05 | 4.4e-06 / 0 | True |  |  |
| stage r6-L1-ratio2-skewed | [10, 6, 6, 5] | 0.0e+00 / 0 | 0.0e+00 / 0 | 7.0e-06 / 0 | 8.7e-04 / 0 | 1.0e-03 / 0 | 1.3e-02 / 109 | 8.7e-04 / 0 | 3e-04 ; 2e-04 ; 2e-04 | 0.0e+00 / 0 | True |  |  |
| stage r6-L1-ratio2-empty | [7, 9, 7, 0] | 0.0e+00 / 0 | 0.0e+00 / 0 | 1.4e-05 / 0 | 7.1e-04 / 0 | 7.9e-04 / 0 | 1.6e-02 / 96 | 7.1e-04 / 0 | 2e-04 ; 2e-04 ; 2e-04 | 0.0e+00 / 0 | True |  |  |
| stage r12-L1-ratio2-uniform | [12, 12, 12, 12] | 0.0e+00 / 0 | 0.0e+00 / 0 | 1.3e-05 / 0 | 8.0e-04 / 0 | 8.5e-04 / 0 | 1.2e-02 / 277 | 8.0e-04 / 0 | 2e-04 ; 2e-04 ; 3e-04 | 7.6e-10 / 0 | True |  |  |
| stage r12-L1-ratio2-skewed | [11, 8, 7, 7] | 5.8e-05 / 0 | 7.3e-04 / 0 | 1.5e-03 / 0 | 4.0e-03 / 0 | 4.5e-03 / 1 | 2.3e-02 / 1430 | 4.0e-03 / 0 | 1e-03 ; 1e-03 ; 1e-03 | 2.5e-05 / 0 | True |  |  |
| stage r12-L1-ratio2-empty | [10, 11, 10, 0] | 9.6e-10 / 0 | 0.0e+00 / 0 | 4.2e-05 / 0 | 1.3e-03 / 0 | 1.4e-03 / 0 | 2.0e-02 / 963 | 1.3e-03 / 0 | 2e-04 ; 3e-04 ; 3e-04 | 6.2e-06 / 0 | True |  |  |
| stage r24-L1-ratio2-uniform | [12, 12, 12, 12] | 5.5e-06 / 0 | 0.0e+00 / 0 | 3.2e-05 / 0 | 8.1e-04 / 0 | 9.1e-04 / 0 | 1.4e-02 / 724 | 8.1e-04 / 0 | 2e-04 ; 2e-04 ; 2e-04 | 0.0e+00 / 0 | True |  |  |
| stage r24-L1-ratio2-skewed | [12, 12, 11, 9] | 0.0e+00 / 0 | 0.0e+00 / 0 | 2.1e-05 / 0 | 7.3e-04 / 0 | 8.3e-04 / 0 | 1.4e-02 / 563 | 7.3e-04 / 0 | 1e-04 ; 2e-04 ; 1e-04 | 4.4e-06 / 0 | True |  |  |
| stage r24-L1-ratio2-empty | [12, 12, 12, 0] | 4.1e-04 / 0 | 2.0e-03 / 0 | 2.9e-03 / 0 | 3.8e-03 / 8 | 4.7e-03 / 16 | 1.8e-02 / 1629 | 3.8e-03 / 8 | 1e-03 ; 1e-03 ; 7e-04 | 5.0e-04 / 0 | True |  |  |
| stage r12-L1-ratio1-skewed-derivedcounts-ctx700 | [11, 8, 7, 7] | 5.8e-05 / 0 | 7.3e-04 / 0 | 1.8e-03 / 0 | 3.4e-03 / 0 | 4.1e-03 / 0 | 1.7e-02 / 918 | 3.4e-03 / 0 | 5e-04 ; 7e-04 ; 8e-04 | 2.5e-05 / 0 | True |  |  |
| stage r12-L1-ratio2-skewed-derivedcounts-ctx700 | [11, 8, 7, 7] | 5.8e-05 / 0 | 7.3e-04 / 0 | 1.8e-03 / 0 | 4.1e-03 / 0 | 4.7e-03 / 0 | 2.3e-02 / 1274 | 4.1e-03 / 0 | 1e-03 ; 1e-03 ; 9e-04 | 2.5e-05 / 0 | True |  |  |
| stage r12-L1-ratio2-skewed-overlay | [11, 8, 7, 7] | 5.8e-05 / 0 | 7.3e-04 / 0 | 1.6e-03 / 0 | 4.0e-03 / 0 | 4.6e-03 / 0 | 2.1e-02 / 1295 | 4.0e-03 / 0 | 2e-03 ; 8e-04 ; 1e-03 | 2.5e-05 / 0 | True |  |  |
| stage r24-L1-ratio2-skewed-overlay | [12, 12, 11, 9] | 0.0e+00 / 0 | 0.0e+00 / 0 | 1.5e-05 / 0 | 4.2e-04 / 0 | 4.9e-04 / 0 | 9.6e-03 / 220 | 4.2e-04 / 0 | 1e-04 ; 1e-04 ; 1e-04 | 4.4e-06 / 0 | True |  |  |
| stage r12-L1-ratio2-skewed-enter_residual | [11, 8, 7, 7] | 0.0e+00 / 0 | 0.0e+00 / 0 | 5.2e-05 / 0 | 1.4e-03 / 0 | 1.4e-03 / 0 | 1.6e-02 / 419 | 1.4e-03 / 0 | 3e-04 ; 4e-04 ; 4e-04 | 0.0e+00 / 0 | True |  |  |
| stage r24-L1-ratio2-skewed-gateT | [12, 12, 11, 9] | 0.0e+00 / 0 | 0.0e+00 / 0 | 2.1e-05 / 0 | 7.3e-04 / 0 | 8.3e-04 / 0 | 1.4e-02 / 563 | 7.3e-04 / 0 | 1e-04 ; 2e-04 ; 1e-04 | 4.4e-06 / 0 | True |  |  |
| stage r24-L1-ratio2-uniform-padreq1 | [12, 12, 12, 12] | 5.5e-06 / 0 | 0.0e+00 / 0 | 3.0e-05 / 0 | 7.8e-04 / 0 | 8.3e-04 / 0 | 1.4e-02 / 605 | 7.8e-04 / 0 | 2e-04 ; 2e-04 ; 2e-04 | 0.0e+00 / 0 | True |  |  |
| segment r6-L3-ratio1-uniform-derivedcounts-ctx700 | [9, 9, 9, 9] |  |  |  |  |  | 9.2e-02 / 11285 | 4.9e-02 / 25752 | 9e-03 ; 2e-02 ; 9e-03 | 3.2e-02 / 417 | True | True |  |
| segment r12-L3-ratio1-uniform-derivedcounts-ctx700 | [12, 12, 12, 12] |  |  |  |  |  | 8.2e-02 / 19731 | 4.0e-02 / 38515 | 8e-03 ; 1e-02 ; 8e-03 | 2.9e-02 / 667 | True | True |  |
| segment r24-L3-ratio1-uniform-derivedcounts-ctx700 | [12, 12, 12, 12] |  |  |  |  |  | 8.8e-02 / 45610 | 4.4e-02 / 104590 | 9e-03 ; 1e-02 ; 1e-02 | 3.3e-02 / 1742 | True | True |  |
| segment r6-L5-ratio2-skewed | [10, 4, 5, 5] |  |  |  |  |  | 1.2e-01 / 14442 | 6.5e-02 / 51099 | 1e-02 ; 2e-02 ; 2e-02 | 4.9e-02 / 1615 | True | True |  |
| segment r12-L5-ratio2-skewed | [11, 7, 6, 9] |  |  |  |  |  | 1.1e-01 / 28405 | 6.3e-02 / 102535 | 2e-02 ; 2e-02 ; 1e-02 | 5.0e-02 / 3526 | True | True |  |
| segment r24-L5-ratio2-skewed | [12, 10, 11, 9] |  |  |  |  |  | 1.1e-01 / 57168 | 6.4e-02 / 201569 | 2e-02 ; 2e-02 ; 2e-02 | 4.8e-02 / 6473 | True | True |  |
| segment r24-L3-ratio2-empty | [12, 12, 12, 0] |  |  |  |  |  | 9.2e-02 / 46747 | 4.7e-02 / 112686 | 8e-03 ; 1e-02 ; 1e-02 | 3.2e-02 / 1615 | True | True |  |
| segment r12-L2-ratio2-uniform-overlay | [12, 12, 12, 12] |  |  |  |  |  | 6.7e-02 / 14014 | 2.9e-02 / 13811 | 4e-03 ; 8e-03 ; 8e-03 | 1.6e-02 / 99 | True | True |  |
| segment r12-L3-ratio2+1-skewed-derivedcounts-ctx700 | [11, 9, 8, 8] |  |  |  |  |  | 9.9e-02 / 25160 | 5.3e-02 / 61802 | 1e-02 ; 2e-02 ; 1e-02 | 3.7e-02 / 1071 | True | True |  |
| segment r12-L3-ratio2-skewed-enter_residual-gateT | [11, 9, 8, 8] |  |  |  |  |  | 9.8e-02 / 23879 | 5.4e-02 / 56663 | 2e-02 ; 2e-02 ; 1e-02 | 3.6e-02 / 1014 | True | True |  |
| races r12-L2-ratio2-skewed | [11, 8, 8, 8] |  |  |  |  |  |  |  |  |  |  |  | False |
| races r6-L3-ratio2-empty | [8, 8, 6, 0] |  |  |  |  |  |  |  |  |  |  |  | False |
| segment r6-L2-ratio2-uniform-stackedexperts | [9, 9, 9, 9] |  |  |  |  |  | 6.4e-02 / 6397 | 2.5e-02 / 5195 | 4e-03 ; 7e-03 ; 7e-03 | 1.9e-02 / 72 | True | True |  |

Schedule independence on `segment r6-L3-ratio1-uniform-derivedcounts-ctx700` (bit-identical to the default):

- hoisted step / slab / raw gates, 3 layer(s) per call: True
- hoisted step / slab / raw gates, 1 layer(s) per call: True
- {"mk_prefetch": 0}: True
- {"mk_prefetch": 1}: True
- {"mk_layer_loop": 0}: True
- {"mk_strided": 0}: True
- {"expert_loop_depth": 2}: True
- {"expert_loop_depth": 4}: True

Control (stage r6-L1-ratio2-uniform): reference with one bf16 ulp on residual[2, 7] vs reference: comb 1.4e-05 / 0, kv 0.0e+00 / 0, post 5.1e-06 / 0, pre 4.0e-06 / 0, residual 3.7e-05 / 0, y 3.4e-03 / 0

Race-detector control kernel: {'racy': True, 'clean': False}

Note: main run: working tree of 91649dad91 (HEAD recorded 6ecc520071, edits committed as 91649dad91 during the run); the SWA-overlay cases (stage r12/r24 overlay, segment r12-L2 overlay), the stacked-expert case and the knob set are reruns at 9b1f09378b (overlay fix) + the stacked-stride change
