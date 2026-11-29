# Environment settings

Flags that name a device, segments, or parallelism take precedence over their environment defaults. Malformed registered settings are reported at startup when the corresponding scope is active.

The [Inkling 2 Mini recipes](https://github.com/Maxrio9/inkling-2-mini-exl3-recipes) document practical context and memory settings. Use `tensorfold-native capabilities --json` to read the served switches.

## Inkling 2 Mini

| Setting | Accepted values |
| --- | --- |
| `TF_INKLING2_PREFILL_ROWS` | 2048 or 4096 rows per Mini EXL3 CUDA prompt pass (default 2048) |
| `TF_INKLING2_PFDENSE` | 0 or 1 (default 1 on Blackwell; tiled Mini EXL3 dense prefill) |
| `TF_INKLING2_LAST_LOOP_KV` | 0 or 1 (default 0; share looped-layer KV across passes) |
| `TF_INKLING2_HOST_EMBED` | 0 or 1 (default 1 on discrete GPUs, 0 on unified memory; map Mini's embedding from pinned host memory) |
| `TF_INKLING2_PREFILL_SLIDE` | 0 or 1 (fused Mini EXL3 sliding prompt attention) |
| `TF_INKLING2_PREFILL_PROJECTIONS` | 0 or 1 (1 enables paired Mini EXL3 prompt projections) |
| `TF_INKLING2_PREFILL_EXPERTS` | 0 or 1 (1 enables 128-member Mini EXL3 prompt expert blocks) |
| `TF_INKLING2_TOPK_WARP` | 0 or 1 (1 uses the Mini warp router) |
| `TF_INKLING2_LAZY_HEAD` | 0 or 1 (1 prunes certified losers in Mini greedy decode) |
| `TF_INKLING2_ATTN_FP8_PREFETCH` | 0 or 1 (1 prefetches Mini FP8 KV in decode) |
| `TF_INKLING2_VERIFY_GRAPHS` | 0 or 1 (1 gives Mini shared verify its own graph cache) |
| `TF_INKLING2_DRAFT_FP8_LAYERS` | 0 or 1 (FP8 Mini draft projections; default 1 for DFlash2 on Blackwell) |
| `TF_INKLING2_DRAFT_FP8_HEAD` | 0 or 1 (FP8 Mini draft head weights; default 1 for DFlash2 on Blackwell) |
| `TF_INKLING2_DFLASH2_DIR` | a local Mini DFlash2 checkpoint directory |
| `TF_INKLING2_DFLASH2_TRIM_SELECTOR` | 0 or 1 (default 1 stores only Mini's real tokenizer rows in both DFlash2 selector codebooks) |
| `TF_INKLING2_DFLASH2_SHARED` | 0, 2, 4, 8 or 16 (maximum active streams for Mini DFlash2 shared pricing; default 16) |

## Shared settings

The startup parser and the complete set of validated defaults are in [environment.zig](../zig/src/platform/environment.zig). `TENSORFOLD_MEMORY_RESERVE_GIB`, `TF_CUDA_DEVICE`, and `TENSORFOLD_PARALLEL` are the usual CUDA server settings. `TF_KV_SHARE` opts into keeping prompt states in KV pool pages.

## Existing lenient switches

- `TF_GRAPH_CACHE` accepts `0` or case-insensitive `off` to disable CUDA graphs. Other values use the engine default.
