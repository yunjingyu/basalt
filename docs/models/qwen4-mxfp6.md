# Qwen4 MXFP6 packs (branch `qwen4-mxfp6`)

This branch is `main` at 72a73de plus the kernels and loader changes that the QB2 MXFP6 packs need:
[BaireDon/Qwen4-35B-A3B-Unbound-QB2-Basalt](https://huggingface.co/BaireDon/Qwen4-35B-A3B-Unbound-QB2-Basalt).
A release build of `main` does not know the pack's `mxfp6` section (tensor types 1006 = E2M3 and 1007 = E3M2), so the
pack loads and reaches the published speeds only with a build of this branch:

```sh
git clone -b qwen4-mxfp6 https://github.com/yunjingyu/basalt && cd basalt
cmake --preset release -DBASALT_MODELS=qwen4exp && cmake --build --preset release
```

Measured with CUDA 13.2 on an RTX 5060 Ti 16 GB (SM120), Windows, Visual Studio 2022.

## What the files do

| Files | Change |
|---|---|
| `include/basalt/kernels/mxfp6.hpp`, `src/kernels/cuda/mxfp6.cu` | The MXFP6 format: 6-bit FP codes (4 codes in 3 bytes) with one UE8M0 scale per 32 values; rows of the token embedding read straight to FP32 |
| `src/kernels/cuda/mxfp6_prompt.cuh` | Prefill GEMM for linear attention: QKV and gate in one grid, TMA feeds of weights and FP8 input, K64 double buffer, persistent blocks, block-scaled MMA |
| `src/kernels/cuda/mxfp6_bulk.cuh` | Decode GEMM for linear attention (QKV + gate, output projection) and the load-time re-tiling of the weights |
| `src/kernels/cuda/mxfp6_head.cuh` | Output head and draft head on MXFP6 rows |
| `src/kernels/cuda/mx_activation.cuh`, `src/kernels/cuda/gdn_prompt.cu`, `gdn_window.cu` | The normalization writes E4M3 codes and scales directly, no BF16 round trip |
| `src/kernels/cuda/native_mmvq.cu`, `iq_kernels.cu`, `src/models/qwen4exp/prefill/*` | Per-tensor choice of the row-INT8, FP8 or block path in prefill, so a pack may mix formats; Q6_K linear attention through MMQ |
| `src/models/qwen4exp/decode/*` | Loading the `mxfp6`, `dense_i8` and `hc_fp8` sections, the joined verify projection, the PLE key path, the draft head indexing the main head |
| `src/models/qwen4exp/serve/*` | Finished expert-swap steps are applied during MTP instead of at the next round |
| `tools/convert/*` | The converter takes a QB2 GGUF whose routed experts are NVFP4 (GGUF type 40 with per-expert scales) and, with `--sections-from`, rebuilds the MTP hyper-connection rows in BF16 from the base pack's FP8 section |
