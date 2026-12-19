# TileLang Ascend Mega-MoE (`Ascend950DT_9582`, 8-Card / 64-Card EP64 — Stage 4 Manual-Schedule Single Mega-Kernel)

High-performance TileLang implementation of `deep_gemm::fp8_fp4_mega_moe` on **Ascend 950DT** (`Ascend950DT_9582`, 32 AIC / 64 AIV per card, CANN 9.3.0 + HCCL UBMEM `SymmBuffer` + 2-lane HCOMM URMA).

> **快速文檔導航（`feat/mega-moe` 開發與驗證分支）**：
> - **驗證、泛化測試與指令級流水採集指南（推薦優先閱讀）**：[`TESTING_AND_PROFILING_GUIDE.md`](./TESTING_AND_PROFILING_GUIDE.md)
> - **8 機 64 卡 EP64 極簡實測指南**：[`EP64_RUN_GUIDE.md`](./EP64_RUN_GUIDE.md)
> - **EP64 Decode 優化歷程與交接文檔**：[`docs/HANDOFF_MEGA_MOE_STAGE4.md`](./docs/HANDOFF_MEGA_MOE_STAGE4.md)
> - **算子流程圖（Prefill / Decode）**：[`docs/mega_moe_stage4_flowchart.md`](./docs/mega_moe_stage4_flowchart.md)
> - **框架接入最小精簡分支**：`feat/mega-moe-stage4-clean`（僅含執行期核心檔、`demo_stage4.py` 與接入說明）

## Architecture Confirmation & Directory Layout

- **Stage 4 Single Fused End-to-End Mega-Kernel (`tilelang_mega_moe_stage4.py` → `build_mega_moe_stage4`)**: **100% 单一完全融合的 Persistent `T.Kernel(32)`（`1 launch / rank`）**，采用 TileLang 手排流水（`tl.enable_auto_schedule=False` + 显式硬件 flag）结合 `mega_moe_stage4_comm.hpp`，在 `T=4096 / 8192` 上实现与 AscendC `DeepGEMM-Ascend` **`1.0017× / 1.0021×` 完全拉齐（`95.58% / 97.34%` Cube MFU）**：
  - **512-Thread SIMT 元数据预计算 + 无波次屏障 `take_linear_task`**：移除全芯片 wave barrier，AIC / AIV0 / AIV1 通过共享 `take_linear_task` 与 2-Domain N 切分以 M-block 粒度交错推进 `SharedLinear1 → RoutedLinear1/Linear2 → SharedLinear2`。
  - **48-Block Ring Buffer + 4 分片硬件 MTE3 原子进度**：使用 `48` 个 Ring M-block 与 `kNumProgressShards=4` 硬件 MTE3 原子进度标志（`kDispatched`, `kLinear1Ready`, `kLinear2Ready`, `kCombineSent`）。
  - **双形状 Cube 流水（`MAD_M=128, MAD_K=256` & `MAD_M=256, MAD_K=128`）+ Pure TileLang `T.SimdVF`**：`valid_m <= 128` 自动走 `MAD_M=128, MAD_K=256` 单 K 子步快路径；AIV0 4× 展开 `T.SimdVF` FP4→FP8 Dequant，AIV1 复用 UB 执行去重 `T.SimdVF` 原地 SwiGLU+Quant。
  - **核内流式 Combine Reduce + RMSNorm**：计算与 Combine Push 间隙流式触发 `aiv0_early_reduce` 与 `aiv1_tick_comm` 进行增量 Reduce + RMSNorm，消除串行 Epilogue 长尾。
- **Stage 3d / 3b 历史兼容**：保留 `tilelang_mega_moe_stage2.py` 与 `stage3_8card_smoke_and_bench.py`，便于消融对标。

```text
mega_moe/
├── tilelang_mega_moe_stage4.py        # Stage 4 單一完全融合 Mega-Kernel (Prefill & Decode, URMA + E2)
├── TESTING_AND_PROFILING_GUIDE.md     # 驗證、泛化測試與指令級流水採集完整指南（推薦入口）
├── EP64_RUN_GUIDE.md                  # 8 機 64 卡 EP64 一鍵測試極簡指南
├── run_ep64_node.sh                   # 8 機單節點入口（含 --check / --precompile）
├── launch_ep64_cluster.sh             # 免密 SSH 8 機一鍵拉起腳本
├── bench_ep64_stage4.py               # 真實 64 卡 EP64 全套基準（21 組變體 + 5 階段 trace）
├── calibrate_proxy_from_ep64.py       # 離線從 ep64_results.json 生成 ep64_summary.md
├── run_inst_prof.sh                   # v4 指令級流水採集入口（--sync-mode 0/1）
├── bench_ep64_inst_prof.py            # 8 卡 / 64 卡指令級硬體時間戳採集腳本
├── analyze_mega_moe_inst_profile.py   # 離線流水分析（輸出 summary.txt / 4 CSV / Perfetto JSON）
├── test_stage4_glm_sglang_parity.py   # GLM soft_clamp / SGLang post_scale / masked -1 專項回歸
├── stage4_ep64_proxy_bench.py         # 單機 8 卡 EP64 代理建模基準
├── stage4_8card_smoke_and_bench.py    # 單機 8 卡通用 Shape 泛化冒煙與 Prefill/Decode 基準
├── tilelang_mega_moe_stage2.py        # Stage 3d 歷史對照
├── tl_mega_comm.hpp                   # Stage 2/3 歷史通信頭文件
├── stage3_8card_smoke_and_bench.py    # Stage 3b/3d 歷史測試腳本
├── README.md                          # 架構概述、數學單元流程圖與單機歷史基準
├── docs/                              # 交接文檔、流程圖、容器遷移指南與 64 卡校準報告
└── standalone_ops/
    ├── mega_moe_stage4_comm.hpp       # Stage 4 Device 端通算融合 / URMA / Sentinel 頭文件
    ├── mega_moe_stage4_prof.hpp       # v4 指令級硬體時間戳插樁頭文件
    ├── tl_urma_channels.cpp           # Host 端 2-lane HCOMM UBC_CTP (URMA) 通道封裝
    ├── fp8_fp4_grouped_gemm.py        # 獨立 FP8×FP4 M-Grouped GEMM
    ├── tilelang_moe_ffn.py            # 獨立 2-kernel Routed MoE FFN
    ├── shared_expert_ffn.py           # 獨立 Shared Expert FFN (FP8×FP8)
    ├── combine_reduce_rmsnorm.py      # 獨立 64-AIV Combine Reduce (+ RMSNorm)
    └── mega_moe_sync_hooks.hpp        # Stage 2/3 歷史核內 Hook
```

---

## 流程图 1：Mega-MoE 宏观计算模块图

```mermaid
flowchart LR
    classDef io fill:#FFFFFF,stroke:#555555,color:#1F1F1F,stroke-width:1.5px
    classDef comm fill:#F9C0C0,stroke:#C43B3B,color:#1F1F1F,stroke-width:1.5px
    classDef comp fill:#FFE4B5,stroke:#C98A00,color:#1F1F1F,stroke-width:1.5px
    classDef vec fill:#C9D8FB,stroke:#3B62C4,color:#1F1F1F,stroke-width:1.5px

    X(["Input per Rank\nx_fp8 (T, H) FP8\nx_sf (H/64, T) INT16\ntopk_idx, topk_w (T, K)"]):::io

    subgraph DISP["Phase 0: 8-Card All-to-All Dispatch"]
        D["Dispatch Push + SF Transpose\n(64 AIV, HCCS/UB_MEM P2P)\nOut: routed_x (M_r, H) FP8\nrouted_x_sf (H/64, M_r) INT16"]:::comm
    end

    subgraph COMPUTE["Phase 1 + Phase 2: Single Persistent MixedKernel (32 AIC + 64 AIV)"]
        subgraph SHARED["Shared Expert Branch (FP8 x FP8)"]
            SH["SharedGEMM1 -> Clamp+SwiGLU -> MXFP8 Quant\n-> SharedGEMM2\nOut: shared_out (T, H) BF16"]:::comp
        end
        subgraph ROUTED["Routed Expert Branch (FP8 x Packed FP4, Ring Buffer)"]
            RT["FP4->FP8 NZ Dequant -> GroupedGEMM1\n-> Clamp+SwiGLU*topk_w -> MXFP8 Quant (RingBuf)\n-> GroupedGEMM2\nOut: routed_out (M_r, H) BF16"]:::comp
        end
    end

    subgraph COMB["Phase 3: 8-Card All-to-All Combine + Epilogue"]
        C1["Combine Push + Peer Barrier\n(64 AIV, HCCS/UB_MEM P2P)\nOut: combine_in (K, T, H) BF16"]:::comm
        C2["Combine Reduce (FP32) + Optional RMSNorm\n(64 AIV Vector Compute)\nOut: final_out (T, H) BF16"]:::vec
        C1 --> C2
    end

    OUT(["Final Output per Rank\nfinal_out (T, H) BF16"]):::io

    X --> D
    X --> SH
    D --> RT
    RT --> C1
    SH --> C2
    C2 --> OUT
```

---

## 流程图 2：完整数学单元级算子调用流程图（区分 AIC / AIV 计算 / AIV 通信）

**图例（颜色区分）**：
- **浅黄色（AIC Cube 计算）**：矩阵乘 `GEMM` / `GroupedGEMM`（32 AIC）
- **浅蓝色（AIV Vector 计算）**：`FP4→FP8 Dequant`、`Clamp + SwiGLU`、`Mul(topk_w)`、`MXFP8 Quant`、`Reduce Sum`、`RMSNorm`（64 AIV）
- **浅红色（AIV 通信与同步）**：8 卡 `Dispatch Push`、`SF Transpose`、`AIV/Peer Barrier`、`Combine Push`、`ProgressStage` 发布/等待（64 AIV）
- **白色（输入/权重/输出张量）**：HBM 输入、权重与最终输出（图中符号对应 `T=2048/4096, H=5120, I=2304, SI=2304, E_l=48, K=6, M_r=12288/24576, R=8192`）

```mermaid
flowchart LR
    classDef tensor fill:#FFFFFF,stroke:#555555,color:#1F1F1F,stroke-width:1.2px
    classDef aic fill:#FFE4B5,stroke:#C98A00,color:#1F1F1F,stroke-width:1.5px
    classDef aivComp fill:#C9D8FB,stroke:#3B62C4,color:#1F1F1F,stroke-width:1.5px
    classDef aivComm fill:#F9C0C0,stroke:#C43B3B,color:#1F1F1F,stroke-width:1.5px

    %% Global Inputs per Rank
    IN_X(["x_fp8\n(T, H) FP8\nx_sf (H/64, T) INT16"]):::tensor
    IN_ROUTE(["push_dst_rank/row\n(T, K) INT32"]):::tensor

    %% Phase 0: 8-Card Dispatch
    subgraph P0["Phase 0: 8-Card Dispatch (AIV Comm, HCCL UBMEM)"]
        D_PUSH["24-Stage asc_lock Dispatch Push\nZero-Copy SymmBuffer rx (M_r, H) FP8\nrsf_rm (M_r, H/64) INT16"]:::aivComm
        D_SYNC["AIV Barrier + 8-Card Peer Signal/Wait\nslot_offset=0, peer_flags (64,) INT32"]:::aivComm
        D_STAGE["Hardware asc_transto5hd_b16 SF Transpose\nrouted_x (Zero-Copy) + routed_x_sf (H/64, M_r) INT16"]:::aivComm
        D_PUB["Publish kDispatched(0) for Wave Slots\nprogress (M_blk*4*32,) INT32"]:::aivComm
        D_PUSH --> D_SYNC --> D_STAGE --> D_PUB
    end

    %% Phase 1: Shared Expert FFN
    subgraph P1["Phase 1: Shared Expert FFN (Inside Persistent MixedKernel)"]
        W_SH1[("sh_w1 (2*SI, H) FP8\nsh_w1_sf (H/64, 2*SI) INT16")]:::tensor
        SH_G1["Shared GEMM1 (FP8xFP8)\nL0C -> UB gate, up\n(128, 128)x2 BF16"]:::aic
        SH_ACT["Clamp + SwiGLU\n(128, 128) FP32"]:::aivComp
        SH_Q["1x32 MXFP8 Quant\nshared_l2_x (T, SI) FP8\nshared_l2_sf (SI/64, T) INT16"]:::aivComp
        W_SH2[("sh_w2 (H, SI) FP8\nsh_w2_sf (SI/64, H) INT16")]:::tensor
        SH_G2["Shared GEMM2 (FP8xFP8)\nshared_out (T, H) BF16"]:::aic

        W_SH1 --> SH_G1
        SH_G1 --> SH_ACT --> SH_Q --> SH_G2
        W_SH2 --> SH_G2
    end

    %% Phase 2: Routed Expert FFN
    subgraph P2["Phase 2: Routed Expert FFN (Inside Persistent MixedKernel, Ring Buffer Waves)"]
        W_R1[("w1_nz (E_l, I/128, H/256, 32768) INT8\nw1_sf (E_l, H/64, 2*I) INT16")]:::tensor
        R_DQ1["AIV0 FP4->FP8 NZ Dequant\n+ ub2l1 -> l1b (256, 256) FP8"]:::aivComp
        R_G1["Grouped GEMM1 (FP8xFP8)\nWait kDispatched(0)\nL0C -> UB gate, up (128, 128)x2 BF16"]:::aic
        R_ACT["Clamp + SwiGLU\n(128, 128) FP32"]:::aivComp
        IN_TW(["routed_topk_w\n(M_r,) FP32"]):::tensor
        R_MUL["Mul (topk_w)\n(128, 128) FP32"]:::aivComp
        R_Q["1x32 MXFP8 Quant -> RingBuf\nring_l2_x (R, I) FP8\nring_l2_sf (I/64, R) INT16\nPublish kLinear1Ready(1)"]:::aivComp
        W_R2[("w2_nz (E_l, H/256, I/256, 32768) INT8\nw2_sf (E_l, I/64, H) INT16")]:::tensor
        R_DQ2["AIV0 FP4->FP8 NZ Dequant\n+ ub2l1 -> l1b (256, 256) FP8"]:::aivComp
        R_G2["Grouped GEMM2 (FP8xFP8, 2-Domain L2)\nWait Wave kLinear1Ready(1)\nrouted_out (M_r, H) BF16\nPublish Wave kLinear2Ready(2)"]:::aic
        R_OVL["In-Kernel AIV1 Wave Combine Push\n(8-Stage asc_lock UBMEM, parallel w/ R_G2)\nPushes Wave w-1 BF16 -> peer combine_in"]:::aivComm

        W_R1 --> R_DQ1 --> R_G1
        R_G1 --> R_ACT --> R_MUL
        IN_TW --> R_MUL
        R_MUL --> R_Q --> R_G2
        R_Q --> R_OVL
        W_R2 --> R_DQ2 --> R_G2
    end

    %% Phase 3: 8-Card Combine + Reduce + RMSNorm
    subgraph P3["Phase 3: 8-Card Combine Tail & Epilogue (AIV Comm + AIV Compute)"]
        C_PUSH["16-Stage asc_lock Tail Combine Push\nZero-Copy SymmBuffer combine_in (K, T, H) BF16"]:::aivComm
        C_SYNC["AIV Barrier + 8-Card Peer Signal/Wait\n(Zero Local Copy, Direct SymmBuffer Read)"]:::aivComm
        C_RED["Combine Reduce (Sum K+1)\nFP32 Accum in UB\n(T, H) FP32"]:::aivComp
        W_RMS[("rms_w\n(H,) BF16")]:::tensor
        C_RMS["Resident-Weight UB RMSNorm + Cast\nfinal_out (T, H) BF16"]:::aivComp

        C_PUSH --> C_SYNC --> C_RED --> C_RMS
        W_RMS --> C_RMS
    end

    OUT_FINAL(["final_out\n(T, H) BF16"]):::tensor

    %% Cross-phase edges
    IN_X --> D_PUSH
    IN_ROUTE --> D_PUSH
    IN_X --> SH_G1
    D_PUB --> R_G1
    D_STAGE --> R_G1
    R_G2 --> C_PUSH
    SH_G2 --> C_RED
    C_RMS --> OUT_FINAL
```

---

## 完整输入输出规格（Parameter Definitions & Shapes）

### 符号约定（典型 Prefill 配置）
| 符号 | 含义 | 典型值（8 卡 Prefill） |
| :--- | :--- | :--- |
| `W` | 通信域卡数（`world_size`） | `8` |
| `T` | 单卡输入 Token 数（`num_tokens`，动态） | `2048` / `4096`（全局 `16384` / `32768`） |
| `H` | 隐藏层维度（`hidden`，256 对齐） | `5120`（或 `7168`） |
| `I` | Routed Expert 中间维度（`intermediate_hidden`，256 对齐） | `2304`（或 `3072`） |
| `SI` | Shared Expert 中间维度（`shared_intermediate`，256 对齐） | `2304`（或 `3072`） |
| `E_l` | 单卡本地 Routed Expert 数（`num_groups = E_total / W`） | `48`（总专家 `E_total = 384`） |
| `K` | 每个 Token 激活的 Top-K 专家数（`num_topk`） | `6` |
| `M_r` | 单卡接收到的总路由行数（按专家 256 对齐填充，`total_routed_m`） | `12288`（`T=2048`）/ `24576`（`T=4096`） |
| `M_blk` | 单卡 M-Block 总数（`num_shared_m_blocks + num_routed_m_blocks`，`block_m=256`） | `8 + 48 = 56` / `16 + 96 = 112` |
| `R` | Ring Buffer 总行数（`num_ring_blocks * block_m`，`num_ring_blocks=32`） | `8192` |
| `B` | AI Cube 核数（`num_blocks`，`total_aivs = 2 * B = 64`） | `32` |

---

### A. 8 卡端到端 Mega-MoE 逻辑输入 / 输出（每张卡 `r ∈ 0..7`）

| 参数名称 | 方向 | Shape | Dtype | 定义与排布说明 |
| :--- | :---: | :--- | :---: | :--- |
| `x` (`gm_shared_x`) | **Input** | `(T, H)` | `float8_e4m3fn` | 本卡输入激活张量（Row-Major，1×32 MXFP8 量化） |
| `x_sf` (`gm_shared_x_sf`) | **Input** | `(H // 64, T)` | `int16` | 本卡输入激活 UE8M0 缩放因子（Col-Major，每 2 个相邻 `uint8` 打包为 1 个 `int16`） |
| `x_sf_rm` | **Input** | `(T, H // 64)` | `int16` | `x_sf.T.contiguous()`，用于 Dispatch 阶段 32B 对齐行级 UB DMA 推送 |
| `topk_idx` | **Input** | `(T, K)` | `int32` | 全局路由专家 ID（范围 `[0, W * E_l)`），用于生成 `push_dst_*` 与 `pull_src_*` 路由表 |
| `topk_w` | **Input** | `(T, K)` | `float32` | Top-K 路由门控权重，在 Routed Linear1 SwiGLU 后逐行相乘 |
| `w1_nz` (`gm_w1_nz`) | **Input** | `(E_l, I // 128, H // 256, 32768)` | `int8` | Routed Linear1 Packed FP4 权重（Gate/Up 交错 + NZ 分块，`32768 = 256 * 256 / 2`） |
| `w1_sf` (`gm_w1_sf`) | **Input** | `(E_l, H // 64, 2 * I)` | `int16` | Routed Linear1 权重 UE8M0 SF（已做离线 `+6` 指数补偿与 Gate/Up 交错） |
| `w2_nz` (`gm_w2_nz`) | **Input** | `(E_l, H // 256, I // 256, 32768)` | `int8` | Routed Linear2 Packed FP4 权重（NZ 分块） |
| `w2_sf` (`gm_w2_sf`) | **Input** | `(E_l, I // 64, H)` | `int16` | Routed Linear2 权重 UE8M0 SF（已做离线 `+6` 指数补偿） |
| `sh_w1` (`gm_shared_w1`) | **Input** | `(2 * SI, H)` | `float8_e4m3fn` | Shared Expert Linear1 FP8 权重（Gate/Up 按 `block_n=256` 交错，可选） |
| `sh_w1_sf` (`gm_shared_w1_sf`) | **Input** | `(H // 64, 2 * SI)` | `int16` | Shared Expert Linear1 UE8M0 SF（可选） |
| `sh_w2` (`gm_shared_w2`) | **Input** | `(H, SI)` | `float8_e4m3fn` | Shared Expert Linear2 FP8 权重（可选） |
| `sh_w2_sf` (`gm_shared_w2_sf`) | **Input** | `(SI // 64, H)` | `int16` | Shared Expert Linear2 UE8M0 SF（可选） |
| `rms_w` (`gm_rms_w`) | **Input** | `(H,)` | `bfloat16` | 尾部融合 RMSNorm 权重（`enable_rmsnorm=True` 时生效） |
| `final_out` (`gm_final_out`) | **Output** | `(T, H)` | `bfloat16` | 本卡最终 MoE 输出：`RMSNorm(sum_{k=0..K-1} routed_k + shared_out)` |

---

### B. 8 卡通信路由表、对称 P2P 缓冲区与中间 Workspace 参数

| 参数名称 | 所属阶段 | Shape | Dtype | 定义与说明 |
| :--- | :---: | :--- | :---: | :--- |
| `gm_peer_rx_ptrs` | Phase 0 | `(W,)` | `int64` | 8 卡对称 `SymmBuffer`（HCCL UBMEM）指针表，零拷贝直指各卡 `routed_x (M_r, H) FP8` |
| `gm_peer_rsf_rm_ptrs` | Phase 0 | `(W,)` | `int64` | 8 卡对称 `SymmBuffer` 指针表，指向各卡 `rsf_rm (M_r, H // 64) INT16` |
| `gm_peer_combine_ptrs` | Phase 2 / 3 | `(W,)` | `int64` | 8 卡对称 `SymmBuffer` 指针表，零拷贝直指各卡 `combine_in (K, T, H) BF16` |
| `gm_peer_flag_ptrs` | Phase 0 / 3 | `(W,)` | `int64` | 8 卡对称 `SymmBuffer` 指针表，指向各卡 `peer_flags (64,) INT32`（`slot=0` Dispatch，`slot=16` Combine） |
| `gm_comm_ctx` | Phase 2 | `(8,)` | `int64` | 核内 AIV1 Wave Combine Push 上下文指针表（`[mode, routed_out, peer_comb, src_rank, src_tok, src_k, T<<32\|H, rows_per_wave<<32\|W]`） |
| `gm_local_src_ptrs` | Phase 0 | `(2,)` | `int64` | 本地源指针 `[&x_fp8, &x_sf_rm]` |
| `gm_local_ws_ptrs` | Phase 0 / 3 | `(5,)` | `int64` | 本地 Workspace 指针 `[&routed_x, &routed_x_sf, &routed_out, 0, &combine_in]` |
| `gm_local_aiv_flags` | Phase 0 / 3 | `(2 * B,)` | `int32` | 64-AIV 核间无锁屏障标志数组（随 `epoch` 单调递增） |
| `gm_push_dst_rank` / `gm_push_dst_row` | Phase 0 | `(T, K)` | `int32` | Dispatch Push 目标卡号与目标行号（`-1` 表示跳过） |
| `gm_pull_src_rank` / `gm_pull_src_tok` / `gm_pull_src_k` | Phase 3 | `(M_r,)` | `int32` | Combine Push 回传目标卡号、原始 Token 索引与 Top-K 槽位（padding 行为 `-1`） |
| `gm_block_group` / `gm_block_m_start` / `gm_block_actual_m` | Phase 2 | `(num_routed_m_blocks,)` | `int32` | Routed M-Block 元数据：所属本地专家 ID、起始行、有效行数（`1..256`） |
| `gm_routed_x` / `gm_routed_x_sf` | Phase 0 → 2 | `(M_r, H)` / `(H // 64, M_r)` | `FP8` / `INT16` | Dispatch 落盘后的本地路由激活与列主序 SF |
| `gm_ring_l2_x` / `gm_ring_l2_sf` | Phase 2 | `(R, I)` / `(I // 64, R)` | `FP8` / `INT16` | Routed Linear1→Linear2 复用型 Ring Buffer（`R = 32 * 256 = 8192`） |
| `gm_shared_l2_x` / `gm_shared_l2_sf` | Phase 1 | `(T, SI)` / `(SI // 64, T)` | `FP8` / `INT16` | Shared Linear1→Linear2 中间量化激活与 SF |
| `gm_shared_out` / `gm_routed_out` | Phase 1 / 2 → 3 | `(T, H)` / `(M_r, H)` | `bfloat16` | Shared Expert 与 Routed Expert Linear2 输出 |
| `gm_combine_in` | Phase 3 | `(K, T, H)` | `bfloat16` | 8 卡 Combine Push 汇聚到本地的 K 路专家输出 |
| `gm_progress` | Phase 0 → 2 | `(M_blk * 4 * B,)` | `int32` | Per-core sharded `ProgressStage` 状态表（4 个阶段 × 32 核分片，无锁 dcache-bypass 同步） |
| `my_rank` / `epoch` | Phase 0 / 3 | Scalar | `int32` | 当前卡号 `r ∈ [0, 7]` 与单调递增的通信轮次号 |

---

## 实测精度与性能总结（`8× Ascend950DT_9582`）

### 1. Stage 4 Single Mega-Kernel vs AscendC (`DeepGEMM-Ascend`) 8 卡端到端对比与 MFU（`H=7168, I=3072, SI=3072, E=384, K=6`, Shared=1, RMSNorm=1, `bench_msprof`）
> **MFU 口径**：`Ascend 950DT`（32 AIC/card）单卡 Cube 峰值 `FP8 / MXFP8 = 865 TFLOPS`（8 卡 `6,920 TFLOPS`；参考 `MXFP4 = 1,730 TFLOPS/card`）；有效 Cube 运算量 `F_useful = 1.8941 / 3.7882 / 7.5763 TFLOPs/card`（对应 `T=2048 / 4096 / 8192`）。

| Prefill Shape (8-Card, `H=7168, I=3072`) | 实现版本 | Launches / Rank | 8 卡确定性与 FP32 精度 (`det_neq` / `cos` / `rel_l2`) | **E2E max (us)** (`mean / min`) | **E2E 吞吐 (TFLOPS/card \| 8卡)** | **Cube MFU (@FP8 865T)** | 参考 MFU (@FP4 1730T) | **相对 AscendC (TL/AC)** |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`T=2048/rank`** (`Global 16,384`) | TileLang Stage 3d-v5 | 1 | `0` / — | `3,310.03` (p50) | `572.2` \| `4,577.8` | `66.15%` | `33.08%` | `1.391×` |
| **`T=2048/rank`** (`Global 16,384`) | **TileLang Stage 4 (`S4_OPT2` Final)** | **1** | **`0` / `0.999995` / `3.15e-3`** | **`2,569.40`** (`2,564.30 / 2,561.72`) | **`737.2` \| `5,897.4`** | **`85.22%`** | **`42.61%`** | **`1.0799×`** |
| **`T=2048/rank`** (`Global 16,384`) | **AscendC `DeepGEMM-Ascend` (RMS=ON)** | **1** | — | **`2,379.33`** | **`796.1` \| `6,368.5`** | **`92.03%`** | `46.02%` | `1.0000×` |
| **`T=4096/rank`** (`Global 32,768`) | TileLang Stage 3d-v5 | 1 | `0` / — | `5,877.34` (p50) | `644.5` \| `5,156.3` | `74.51%` | `37.26%` | `1.285×` |
| **`T=4096/rank`** (`Global 32,768`) | **TileLang Stage 4 (`S4_OPT2` Final)** | **1** | **`0` / `0.999995` / `3.10e-3`** | **`4,581.67`** (`4,578.45 / 4,573.27`) | **`826.8` \| `6,614.5`** | **`95.58%`** | **`47.79%`** | **`1.0017×`** |
| **`T=4096/rank`** (`Global 32,768`) | **AscendC `DeepGEMM-Ascend` (RMS=ON)** | **1** | — | **`4,574.12`** | **`828.2` \| `6,625.4`** | **`95.75%`** | `47.87%` | `1.0000×` |
| **`T=8192/rank`** (`Global 65,536`) | TileLang Stage 3d-v5 | 1 | `0` / — | `11,549.95` (p50) | `656.0` \| `5,247.7` | `75.83%` | `37.92%` | `1.286×` |
| **`T=8192/rank`** (`Global 65,536`) | **TileLang Stage 4 (`S4_OPT2` Final)** | **1** | **`0` / `0.999995` / `3.10e-3`** | **`8,997.99`** (`8,978.73 / 8,967.01`) | **`842.0` \| `6,736.0`** | **`97.34%`** | **`48.67%`** | **`1.0021×`** |
| **`T=8192/rank`** (`Global 65,536`) | **AscendC `DeepGEMM-Ascend` (RMS=ON)** | **1** | — | **`8,979.43`** | **`843.8` \| `6,750.0`** | **`97.55%`** | `48.77%` | `1.0000×` |

> **关键优化结论**（详见 Prefill 报告 [`report/mega_moe_stage4_perf_report.md`](report/mega_moe_stage4_perf_report.md) 与 Decode 报告 [`report/mega_moe_stage4_decode_perf_report.md`](report/mega_moe_stage4_decode_perf_report.md)）：
> - **Prefill 端到端与 AscendC 拉齐**：Stage 4 在 `T=4096` 与 `T=8192` 上分别达到 **`1.0016×`（`95.59%` MFU）** 与 **`1.0021×`（`97.34%` MFU，8 卡 `6,736.0 TFLOPS`）**，`T=2048` 达 **`1.0799×`（`85.22%` MFU）**。
> - **Decode（`low_latency=True`, `E=576, K=8`）全面追平 AscendC 并保持逐 Bit 零误差**：通过恢复 Decode AIV0 满血 4-stage FP4 + 2-stage NZ 流水线、消除 AIC `M128` 24 路分支膨胀与标量寄存器化，**`bs = 4 / 16 / 128`（`T = 24 / 96 / 768`）分别达到 AscendC 的 `99.78%`（`897.32 us`）、`99.89%`（`926.44 us`）与 `100.24%`（`1,284.22 us`，反超 AscendC）**，且全部用例与 AscendC 逐 bit 完全一致（`neq=0, cos=1.000000`）。

### 2. Stage 4 Decode（`low_latency=True`）8 卡端到端与硬件 BWU 对比（`E=576, K=8, H=7168, I=3072, Shared=1, RMSNorm=1`, `verify_tokens=6, accept_tokens=3.5`）

| Decode Shape (`bs = T/6`) | TileLang Stage 4 (`max / mean / min us`) | AscendC `low_latency=True` (`max us`) | **TL / AC (`% of AC`)** | 8 卡吞吐 (`TFLOPS`) | **Cube MFU (`@FP8`)** | **真实 HBM BW (`msprof`)** | **BWU (`@4000 / @4096`)** | Decode 有效吞吐 (`tok/s/card`) | **对拍 AscendC (`neq` / `cos`)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`T=24`** (`bs=4`) | **`897.32` / `894.26` / `893.60`** | `895.30` | **`1.0022×` (`99.78%`)** | `254.4` | `3.68%` | **`2,838.8 GB/s`** | **`70.97%` / `69.31%`** | `15,602` | **`0` / `1.000000`** |
| **`T=96`** (`bs=16`) | **`926.44` / `925.97` / `925.69`** | `925.40` | **`1.0011×` (`99.89%`)** | `985.7` | `14.25%` | **`3,174.9 GB/s`** | **`79.37%` / `77.51%`** | `60,447` | **`0` / `1.000000`** |
| **`T=768`** (`bs=128`) | **`1,284.22` / `1,273.57` / `1,264.99`** | `1,287.36` | **`0.9976×` (`100.24%`)** | **`5,688.9`** | **`82.21%`** | **`4,079.4 GB/s`** | **`101.98%` / `99.59%`** | **`348,850`** | **`0` / `1.000000`** |
| *`T=3072`* (*`bs=512`, 历史基线*) | *`4,556.78` / `4,534.31` / `4,513.01`* | *`4,543.41`* | *`1.0029×` (`99.71%`)* | *`6,413.1`* | *`92.67%`* | — | — | *`393,261`* | *`0` / `1.000000`* |

### 3. 硬件 `msprof --aic-metrics=Memory` HBM 流量与 BWU 明细（`T = 24 / 96 / 768`）

> **BWU 核算口径**：通过 `msprof --task-time=on --ai-core=on --aic-mode=task-based --aic-metrics=Memory` 采集硬件 `0x422 (Main Read) + 0x423 (Main Write)` 事件（每事件 `128 B`），汇总 8 卡 × 20 稳态轮次每卡均值流量（十进制 `GB`），除以 8 卡最慢 `msprof` 稳态耗时计算真实 HBM 带宽，并分别按 `4,000 GB/s`（十进制 `4 TB/s`）与 `4,096 GB/s`（二进制 `4 TiB/s`）计算 BWU。

| Decode 配置 (`low_latency=True, H=7168, I=3072, S=1`) | 后端 | 硬件流量 (`Read + Write = Total GB`) | `msprof` 稳态 Max (`us`) | **真实 HBM 带宽 (`GB/s`)** | **BWU (`@4,000 / @4,096 GB/s`)** |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **`E=576, K=8, T=24`** (`bs=4×6`) | **TileLang Stage 4** | `2.5355 + 0.0104 = 2.5459 GB` | `896.82` | **`2,838.76`** | **`70.97%` / `69.31%`** |
| **`E=576, K=8, T=24`** (`bs=4×6`) | AscendC `DeepGEMM` | `2.5387 + 0.0104 = 2.5491 GB` | `896.29` | `2,844.04` | `71.10%` / `69.43%` |
| **`E=576, K=8, T=96`** (`bs=16×6`) | **TileLang Stage 4** | `2.9076 + 0.0357 = 2.9433 GB` | `927.03` | **`3,174.92`** | **`79.37%` / `77.51%`** |
| **`E=576, K=8, T=96`** (`bs=16×6`) | AscendC `DeepGEMM` | `2.9109 + 0.0357 = 2.9466 GB` | `925.98` | `3,182.11` | `79.55%` / `77.69%` |
| **`E=576, K=8, T=768`** (`bs=128×6`) | **TileLang Stage 4** | `4.9591 + 0.2713 = 5.2303 GB` | `1,282.13` | **`4,079.40`** | **`101.98%` / `99.59%`** |
| **`E=576, K=8, T=768`** (`bs=128×6`) | AscendC `DeepGEMM` | `4.9633 + 0.2712 = 5.2345 GB` | `1,279.74` | `4,090.29` | `102.26%` / `99.86%` |
| *`E=384, K=6, T=24`* (*`bs=4×6`, DeepSeek 原生*) | *AscendC `DeepGEMM`* | *`1.755 GB` (最紧 Rank)* | *`612.10`* | *`2,961.6`* | *`74.04%` / `72.30%`* |

---

## 运行环境配置与快速运行

> **重要说明（是否需要进入 Docker）**：不同测试服务器的部署方式不同，其他同学连接服务器后请按对应机器执行：
> - **`195.121.22.6`**：**宿主机裸机直接运行，无需进入 Docker**，SSH 登录后直接 `source` 环境变量并运行即可。
> - **`195.161.17.33`**：**需要先进入已部署好的 Docker 容器 `dyw_megamoe`**（镜像 `sglang:cann9.3.0-950-test-arm64`，宿主机 `/home/dyw` 已挂载至容器 `/home/dyw`），再在容器内 `source` 环境变量。

### 方式 A：在 `195.121.22.6`（宿主机直接运行，无需 Docker）

```bash
# 1) 加载 CANN 9.3.0、GCC 14 运行时与 Python 路径
source /mnt/share/l30058153/cann/cann-9.3.0/set_env.sh
export LD_LIBRARY_PATH=/opt/openEuler/gcc-toolset-14/root/usr/lib64:$LD_LIBRARY_PATH
export HCCL_NPU_SOCKET_PORT_RANGE=20000-20063
export PYTHONPATH=/home/dyw/DeepGEMM-Ascend:/home/dyw/tilelang:/home/dyw/Private-ascend/mega_moe:/home/dyw/Private-ascend/mega_moe/standalone_ops:$PYTHONPATH

# 2) 运行前检查 8 卡是否空闲
npu-smi info
```

### 方式 B：在 `195.161.17.33`（需先进入 Docker 容器 `dyw_megamoe`）

```bash
# 1) 进入已配置好 CANN 9.3.0 / TileLang / DeepGEMM 的容器
docker exec -it dyw_megamoe bash

# 2) 容器内加载环境变量
source /mnt/share/l30058153/cann/cann-9.3.0/set_env.sh
export HCCL_NPU_SOCKET_PORT_RANGE=20000-20063
export PYTHONPATH=/home/dyw/DeepGEMM-Ascend:/home/dyw/tilelang:/home/dyw/Private-ascend/mega_moe:/home/dyw/Private-ascend/mega_moe/standalone_ops:$PYTHONPATH
```

> **提示**：在 `195.161.17.33` 上若默认 Clos 拓扑下 `SymmBuffer` 出现 `HcclChannelAcquire timeout`，需使用 Direct-Mesh 拓扑配置；`195.121.22.6` 可直接使用默认配置。

### 核心验证与测试命令

```bash
# 1) Stage 4 Decode (low_latency=True, E=576, K=8, bs=4/16/128 -> T=24/96/768) 精度校验与 AscendC 对比
python3 /home/dyw/Private-ascend/mega_moe/stage4_8card_smoke_and_bench.py \
  --experts 576 --topk 8 --shapes 24 96 768 --routing uniform \
  --low-latency --check-ll-parity --verify-fp32 --compare-ascendc --warmups 5 --iters 20

# 2) Stage 4 Prefill (low_latency=False, E=384, K=6, T=2048/4096/8192) 端到端测试
python3 /home/dyw/Private-ascend/mega_moe/stage4_8card_smoke_and_bench.py \
  --shapes 2048 4096 8192 --routing uniform --verify-fp32 --warmups 5 --iters 20
```
