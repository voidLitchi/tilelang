# Lightning Indexer Sparse Backward (Ascend 950 / `dav-3510`)

TileLang Ascend implementation of `lightning_indexer_sparse_bwd` for DeepSeek-V4.1-Flash CSA2 / DSA sparse training backward propagation:

- **Static compile-time dimensions**: `H = 32`, `D = 128`, `K = 512`, `BK = 128`
- **Multi-SKU core support**: `num_cores in {28, 32, 36}` (**default `32` AIC / 64 AIV**; also supports 28 AIC / 56 AIV and 36 AIC / 72 AIV)
- **Dynamic runtime dimensions (zero JIT recompile)**: `B`, `S_q`, `S_k` (supports `S_q != S_k`, non-aligned tails, and packed THD via `B = 1`), runtime `scale`
- **Dtypes**: `q / k / dq / dk: bfloat16`; `w / dw / dI: float32`; `indices: int32` (valid in `[0, S_k)` or `-1` sentinel)

## Module Layout

The implementation is split into two self-contained target kernel modules locked to their optimal configurations, plus a thin dispatcher and pure-SIMD auxiliary kernels:

| File | Role |
| :--- | :--- |
| `kernel_v7.py` | **Default (`variant="v7"`)**: Pure-AIV 5-stage pipeline (`BK=128`, 64 rows per AIV). Optimal for contiguous/windowed attention and general workloads across 950DT & 950PR. |
| `kernel_v9_coop.py` | **Cooperative (`variant="v9_coop"`)**: 3-way cooperative gather (`32 AIC + 48 AIV0 + 48 AIV1`, `BK=128`). Offloads 25% of `K` gather onto AIC `MTE2` (`GM -> L1` ND2NZ) to relieve AIV scalar/scatter-DMA pressure on mixed/random/scattered index distributions. |
| `kernel.py` | Public dispatcher (`lightning_indexer_sparse_bwd`, `build_lightning_indexer_sparse_bwd_kernel`), compile cache, and pure-SIMD auxiliary kernels (`zero_fp32`, `cast_fp32_to_bf16`) with zero `aclnn` OPP dependency. |
| `reference.py` | CPU FP32/FP64 reference implementation, analytical backward, and accuracy thresholds. |
| `test_lightning_indexer_bwd.py` | `pytest` suite covering CPU reference/gradcheck, offline CANN compilation + CCE codegen audits for both `v7` and `v9_coop` across `{28, 32, 36}` AIC, and optional NPU accuracy tests. |
| `verify_lightning_indexer_bwd.py` | Standalone CLI for `--mode cpu-ref`, `--mode compile`, `--mode npu`, `--mode profile`, and `--mode generalize` (16-case spectrum & bottleneck roofline suite). |

## Architecture Summary

### Target Kernel 1: `v7` (`kernel_v7.py` — Default)
- **L2 Cache Control**: `NORMAL_FV` pins `K` (4.2 MB) and `dK_fp32` (8.4 MB) inside the 128 MB L2 cache (also pre-warmed by `zero_fp32`), paired with `NOTALLOC_DROP` on streaming inputs (`Q`, `W`, `Indices`, `dI`) and `NOTALLOC_CI` on streaming outputs (`dQ`, `dW`).
- **5-Stage Flattened Cross-Query Pipeline (`T.Pipelined(q_count * 4, num_stages=5)`)**:
  - **Stage 0**: Prefetch `Q` (`GM -> L1`, 2 stages ahead of `GEMM1`), load `Indices` / `dI`, and run fused 256B SIMD validity + contiguity + 2-row pair-pack analysis (`meta_ub[0..8]` + packed `uint64` `pair_ub[0:32]`).
  - **Stage 1**: Pure-`MTE2` AIV `K` gather (`64` rows/AIV) dispatching to 1-burst contiguous (`64` rows), 2-burst `sink4 + contiguous` (`4 + 60` rows), 8-pair SSA-Bind inline-strided DMA (`pair_ub` packed `uint64`), or O(1) zero-skip.
  - **Stage 2**: `K_ub -> K_l1` transfer + `GEMM1` (`Q @ K^T`) + `W` prefetch (`w_ub: 2` keeps `V_MTE2` flags `<= 8`, zero `asc_lock` spill).
  - **Stage 3**: 256B SIMD activation/gradient (`ReLU`, `dS`, `dW`) + `GEMM3` (`dS @ K -> dQ` via direct AIC FixPipe `FP32 -> BF16`) + `GEMM2` (`dS^T @ Q -> dK_l0c -> UB`).
  - **Stage 4**: Scoped `T.set_atomic("add", fp32)` `MTE3` scatter of `dK_fp32` matching Stage 1's dispatch path + `dW` store.

### Target Kernel 2: `v9_coop` (`kernel_v9_coop.py` — 3-Way Cooperative Gather)
- Partitions each `BK=128` tile across **3 engines**: `AIC` gathers rows `[0..31]` directly from `GM -> L1` (ND2NZ, 1-burst contiguous / 2-burst `sink4+28` / 16-pair inline-strided DMA), while `AIV0` and `AIV1` gather `48` rows each (`[32..79]` and `[80..127]`) into `UB` and transfer via `K_ub -> K_l1`.
- Stage 0 adds `2x T.asc_datacache_preload` on `Indices_u64` (AIC) and `NORMAL_FV` on AIV `Indices` to feed AIC scalar dispatch without stalling on HBM; `meta_ub[0..11]` and `pair_ub[0:128]` carry separate descriptors for Stage 1 (48-row gather) and Stage 4 (64-row atomic scatter).
- All `T.StridedTensor` gathers/scatters use SSA-bound `uint64` pair unpacking with inline stride expressions (zero `st` variable mutation hazard under `AutoSchedule`).

## Verified Real-Hardware Performance (`B=1, S_q=32768, S_k=16384, H=32, D=128, K=512`, `BK=128`)

| Device & Cores | Variant | Pattern | Main Kernel | Full Op | Cube MFU (Main / Full) | Notes |
| :--- | :--- | :--- | :---: | :---: | :---: | :--- |
| **Ascend 950DT (32 AIC)** | `v7` | `window_sink4` | `2.554 ms` | `2.911 ms` | `38.5% / 32.8%` | `MTE3=97.1%`, `MTE2=91.2%` (`91.4%` flr) |
| **Ascend 950DT (32 AIC)** | `v7` | `mixed` / `random` / `scattered` | `4.19 / 4.17 / 4.19 ms` | `4.17 / 4.15 / 4.16 ms` | `22.8–22.9%` | Scalar/Scatter-DMA bound |
| **Ascend 950DT (32 AIC)** | `v9_coop` | `window_sink4` | **`2.492 ms`** | **`2.825 ms`** | **`38.3% / 33.8%`** | `5.44 TB/s` (`90.5%` flr) |
| **Ascend 950DT (32 AIC)** | `v9_coop` | `mixed` / `random` / `scattered` | **`3.514 / 3.655 / 3.650 ms`** | `3.914 / 4.140 / 4.137 ms` | **`26.1–27.2%`** | `-12.3% to -16.1%` vs `v7` |
| **Ascend 950PR (28 AIC)** | `v7` | `window_sink4` | **`3.130 ms`** | **`3.167 ms`** | **`34.9% / 34.4%`** | `MTE3=96.8%` (`85.3%` flr) |
| **Ascend 950PR (28 AIC)** | `v7` | `mixed` / `random` / `scattered` | `5.012 / 4.786 / 4.784 ms` | `5.019 / 4.799 / 4.795 ms` | `21.8–22.8%` | All 16/16 cases PASS |
| **Ascend 950PR (28 AIC)** | `v9_coop` | `window_sink4` | `3.327 ms` | `3.347 ms` | `32.8% / 32.6%` | `MTE3=81.4%` (`77.5%` flr) |
| **Ascend 950PR (28 AIC)** | `v9_coop` | `mixed` / `random` / `scattered` | **`4.377 / 4.627 / 4.636 ms`** | **`4.394 / 4.637 / 4.641 ms`** | **`23.5–24.9%`** | `-12.7%` on `mixed`, `-3.3%` on `random` |

## Usage

```bash
# 1. CPU reference & FP64 gradcheck (no NPU required)
python examples/ascend/lightning_indexer/verify_lightning_indexer_bwd.py --mode cpu-ref

# 2. Offline CANN compilation to .o + CCE audit (both v7 & v9_coop across 28 / 32 / 36 AIC)
TORCH_DEVICE_BACKEND_AUTOLOAD=0 python examples/ascend/lightning_indexer/verify_lightning_indexer_bwd.py \
  --mode compile --compile-cores 28 32 36 --variant all

#    Or via pytest (CPU reference + 6 Ascend kernel compiles & CCE audits):
TORCH_DEVICE_BACKEND_AUTOLOAD=0 pytest -v examples/ascend/lightning_indexer/test_lightning_indexer_bwd.py

# 3. Full Ascend NPU accuracy suite (wrap in npu-guard on shared devices)
python examples/ascend/lightning_indexer/verify_lightning_indexer_bwd.py --mode npu --num-cores 32 --variant v7
python examples/ascend/lightning_indexer/verify_lightning_indexer_bwd.py --mode npu --num-cores 28 --variant v9_coop

# 4. NPU accuracy + AB/BA paired benchmark (v7 vs v9_coop)
python examples/ascend/lightning_indexer/verify_lightning_indexer_bwd.py --mode npu --num-cores 32 --variant v7 --bench

# 5. Generalization & bottleneck profiling suite (16 built-in spectrum/boundary cases or custom --case)
python examples/ascend/lightning_indexer/verify_lightning_indexer_bwd.py \
  --mode generalize --num-cores 28 --variant v7 --csv-out ./generalize_v7.csv
python examples/ascend/lightning_indexer/verify_lightning_indexer_bwd.py \
  --mode generalize --num-cores 28 --variant v9_coop --csv-out ./generalize_v9_coop.csv

#    Quick 8-case spectrum run or custom shapes ([name:]B,S_q,S_k[,pattern[,sink[,scale[,valid_ratio]]]]):
python examples/ascend/lightning_indexer/verify_lightning_indexer_bwd.py \
  --mode generalize --num-cores 28 --variant v7 --suite quick
python examples/ascend/lightning_indexer/verify_lightning_indexer_bwd.py \
  --mode generalize --num-cores 28 --variant v9_coop \
  --case rand_32k:1,32768,16384,random,0 --case mixed_32k:1,32768,16384,mixed_spans,4

# 6. Single-operator run-only mode for msprof op pipeline capture
msprof op --output=./msprof_li_bwd \
  --application="python examples/ascend/lightning_indexer/verify_lightning_indexer_bwd.py --mode profile --num-cores 28 --variant v7 --only-main-kernel --warmup 2 --repeat 1"
```
