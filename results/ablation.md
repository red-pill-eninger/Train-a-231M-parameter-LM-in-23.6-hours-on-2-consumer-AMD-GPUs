| name | arch | params(M) | ctx | MFU% | loss_final | loss@1B | tok/s | VRAM(GB) | wall_to_L* | gpu_h | valid | killed | source | config_hash | harness_commit |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| dense_baseline | L24 d1536 f4096 gqa/kv8 swiglu | 680 | 1024 | 42.1 | 4.3482 | - | 10K | 13.18 | 70.1m | 2.04 | PASS | no | run | 68545eda22a8 | 975bdc30 |
| d1024_L16_muon | L16 d1024 f2816 gqa/kv4 swiglu | 231 | 1024 | 40.4 | 4.8060 | - | 27K | 4.33 | 23.2m | 0.39 | PASS | no | run | df3ff3d90a39 | 8fc6cf58 |
| d1024_L16 | L16 d1024 f2816 gqa/kv4 swiglu | 231 | 1024 | 41.0 | 4.8243 | - | 27K | 5.75 | 28.6m | 0.48 | PASS | no | run | df3ff3d90a39 | 63a99619 |
| d1024_L16_ctx2048 | L16 d1024 f2816 gqa/kv4 swiglu | 231 | 2048 | 37.7 | 4.8032 | - | 24K | 7.80 | 38.3m | 0.64 | PASS | no | run | 186355ba39c0 | 392cd8ed |
| d1536_L16 | L16 d1536 f4096 gqa/kv8 swiglu | 478 | 1024 | 39.9 | 4.8086 | - | 13K | 9.81 | 53.4m | 0.89 | PASS | no | run | a0d1d8533b92 | 5f7bd259 |
| d1024_L32 | L32 d1024 f2816 gqa/kv4 swiglu | 411 | 1024 | 39.7 | 4.8161 | - | 15K | 8.94 | 54.0m | 0.90 | PASS | no | run | 5235e5482016 | d1630b3c |
| d1536_L24_swiglu_narrow | L24 d1536 f2560 gqa/kv8 swiglu | 510 | 1024 | 43.2 | 4.8068 | - | 13K | 10.65 | 56.6m | 0.94 | PASS | no | run | 89f0cffe922c | e8c66a0e |
| d1280_L28 | L28 d1280 f4352 gqa/kv4 swiglu | 641 | 1024 | 39.6 | 4.8254 | - | 10K | 12.39 | 72.9m | 1.21 | PASS | no | run | 71d4af5f4d98 | ab62a6a4 |
| d1536_L24_kv4 | L24 d1536 f4096 gqa/kv4 swiglu | 661 | 1024 | 39.3 | 4.8122 | - | 9K | 12.90 | 75.9m | 1.27 | PASS | no | run | b9a150454a16 | 1b4e25c3 |
| d1536_L24_dense | L24 d1536 f6144 gqa/kv8 dense | 680 | 1024 | 50.2 | 4.8100 | - | 12K | 13.14 | 79.1m | 1.32 | PASS | no | run | e263cf14d036 | afdcd5c3 |
| d1536_L24_kv2 | L24 d1536 f4096 gqa/kv2 swiglu | 651 | 1024 | 39.1 | 4.8300 | - | 9K | 12.76 | 79.4m | 1.32 | PASS | no | run | 2c7da13c9a58 | 9e1e4df9 |
| d2048_L18 | L18 d2048 f4096 gqa/kv8 swiglu | 742 | 1024 | 42.2 | 4.7558 | - | 9K | 14.39 | 83.0m | 1.38 | PASS | no | run | 8312cdb12024 | 2474747a |
| d1536_L24_ctx2048 | L24 d1536 f4096 gqa/kv8 swiglu | 680 | 2048 | 36.3 | 4.7705 | - | 8K | 13.16 | 101.1m | 1.68 | PASS | no | run | 61a838414952 | dd6177ef |
| d1536_L24_ctx4096 | L24 d1536 f4096 gqa/kv8 swiglu | 680 | 4096 | 31.0 | 4.9423 | - | 6K | 14.40 | - | 2.11 | PASS | no | run | 38de9dd2be48 | a1e8ef7c |
| d1536_L24_mha | L24 d1536 f4096 mha swiglu | 0 | 1024 | 40.7 | 9.7222 | - | 8K | 14.51 | - | 0.17 | FAIL | yes | run | - | - |
| d1536_L24_swiglu_wide | L24 d1536 f5632 gqa/kv8 swiglu | 0 | 1024 | 0.0 | - | - | 0K | 0.00 | - | 0.01 | OOM | no | run | - | - |
| d1536_L32 | L32 d1536 f4096 gqa/kv8 swiglu | 0 | 1024 | 0.0 | - | - | 0K | 0.00 | - | 0.01 | OOM | no | run | - | - |
| d2048_L24 | L24 d2048 f5632 gqa/kv8 swiglu | 1183 | 1024 | 0.0 | - | - | 0K | OOM | - | 0.00 | FAIL | no | probe | f37717cf6a7f | - |
| d1536_L24_dense_big | L24 d1536 f14336 gqa/kv8 dense | 1284 | 1024 | 0.0 | - | - | 0K | OOM | - | 0.00 | FAIL | no | probe | de05bb0a794f | - |

Baseline loss @ 1.0B tokens: 4.3482; kill threshold = 4.6482
