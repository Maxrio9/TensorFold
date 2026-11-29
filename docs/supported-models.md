# Supported model

This TensorFold fork serves **Inkling 2 Mini** (`model_type: inkling2_loop`).

| Backend | Checkpoint format | Serving |
| --- | --- | --- |
| CUDA | EXL3 or ModelOpt mixed precision | Text and optional image input, with DSpark or DFlash2 when configured |
| Metal | ModelOpt NVFP4 | Text with the checkpoint's DSpark head when configured |

CUDA builds cover the RTX 30/40 series (`sm_86`, `sm_89`), RTX 50 and RTX PRO Blackwell (`sm_120`), and DGX Spark (`sm_121`). The HIP build includes Mini's attention contract.

The [Inkling 2 Mini EXL3 recipes](https://github.com/Maxrio9/inkling-2-mini-exl3-recipes) include checkpoint downloads, drafter packages, memory presets, and the commands to plan a context window and start the server. Run `tensorfold-native capabilities --json` to see which backend, checkpoint formats, and CUDA architectures your binary advertises.
