# GLM Mega-MoE (TileLang Stage 4, EP64 E2 + B3 Default)

当前目录为面向 GLM-5 EP64 Decode / Prefill 场景的 TileLang Stage 4 Mega-MoE 融合算子交付版本（单 Kernel Launch 融合 Metadata、Dispatch、Routed/Shared 4-GEMM、SwiGLU+MXFP8 Quant、Combine 与 RMSNorm）。

当前版本已合入最新两项核心通信与调度优化，并全部支持**编译期按需开关**：
- **E2 选择性 Dispatch URMA Write**（`dispatch_urma=True, dispatch_urma_experts=2`）
- **B3 运行期自适应头部协同 Dispatch + Scalar `kDispatched` 发布**（`opt_b3_head_coop=True`，**默认开启**，按 `T` 自动门控 `16:48` 协同窗口）

> 实测数据说明：下文性能表基于 8 机 64 卡 EP64（`32 AIC / 64 AIV`，`E=576, K=8, SH=1, H=7168, I=3072, RMSNorm=True, uniform, warmups=5, tests=16`）完整 10-Shape 实测结果更新；同集群实测中容器内 `AscendC` 基线当前仍为 MTE 路径（URMA 路径待补测），表中同步标注。

---

## 一、目录结构

| 文件 | 说明 |
| :--- | :--- |
| `tilelang_mega_moe_stage4.py` | Stage 4 手排流水主算子、对称 Workspace 布局 (`Stage4WorkspaceLayout`)、权重转换 (`transform_weights_stage4`) 与 URMA 通道管理 (`UrmaChannelManager`) |
| `test_mega_moe_stage4.py` | 通用单机/多机精度验证与性能基准脚本（支持 EP8/EP16/EP32/EP64、任意 Shape 列表、确定性/FP32/B0/AscendC 对拍与 32-AIC Roofline `MFU%/BWU%`） |
| `run_test.sh` | 通用启动脚本（自动探测 CANN 与 `bisheng` C++20 头文件兼容、隔离本地缓存，支持 `--check` / `--precompile` / 单机 / 多机一键启动） |
| `standalone_ops/mega_moe_stage4_comm.hpp` | 设备端 AIC / AIV0 / AIV1 通信、反量化、调度与归约核心实现（含 E2 Dispatch URMA、B3 16:48 首波协同与 Scalar `kDispatched`、V4 Metadata/Dispatch/PreReduce 优化、2-lane URMA Combine + 双缓冲 Sentinel） |
| `standalone_ops/mega_moe_stage4_prof.hpp` | 可选编译期指令级 `get_sys_cnt()` 流水采集头（`enable_inst_prof=False` 时零开销完全裁剪） |
| `standalone_ops/tl_urma_channels.cpp` | 零 PyTorch 依赖的独立 C++17 HCOMM UBC_CTP (URMA) 通道初始化动态库源码（首次调用自动编译并缓存） |
| `glm_mega_moe_stage4_flow.mmd` | 源码对齐的 GLM Mega-MoE Stage 4 完整算子数据流与计算通信流程图（Mermaid 源文件，显式标注输入/中间/通信数据节点与核内角色分工） |

---

## 二、最新核心优化说明

### 1. E2 选择性 Dispatch URMA Write（`dispatch_urma=True, dispatch_urma_experts=2`）
- **背景瓶颈**：在 EP64 8 机 64 卡 Decode 场景下，原版所有 9 个本地专家（`E0..E8`）都需先等 `build_metadata_vf` 完成，再由 `AIV1` 发起跨机 UBMEM MTE Pull，导致首波 `Routed L1` 存在显著的跨机拉取等待（`aic_wait_input`）。但如果对全部 9 个专家都发 URMA Write，后段大量 WQE 会与 `Combine URMA Push` 争抢网卡队列和带宽。
- **优化设计（E2）**：
  - 在 `aiv1_init` 结束后（`t ≈ 2 us`），**不等 metadata 交互完成**，`AIV1` 直接扫描本卡 `topk_idx`，仅挑选目标为远端节点前 2 个本地专家（`local_expert_idx < 2`，即首波 `E0, E1`）的 token；
  - 将每条 token 的 FP8 激活（`7168 B`）与 UE8M0 Scale Factor（`224 B`）打包为 512B 对齐行（`7680 B`），通过 HCOMM UBC_CTP URMA Write 提前异步推送至目标卡 3-bank 轮转的 `dispatch_urma_recv[disp_bank]`；
  - 接收端 `E0/E1` 元数据前缀就绪后，只需检查本地 512B chunk sentinel 并做片内解包重排写入 `r_l1_x / r_l1_sf`，无需跨机 MTE Pull；其余 `E2..E8` 仍保持 UBMEM MTE Pull，与前段计算完全掩盖，避免后段 URMA 队列拥塞。

### 2. B3 运行期自适应头部协同 Dispatch + Scalar `kDispatched`（`opt_b3_head_coop=True`，默认开启）
在 E2 基础上针对头部首波与全阶段块完成发布新增两项零精度损失优化（全 10 组 Shape 与原版及 AscendC 均保持 **100% bit-exact：`det=0, nan=0, neq=0`**）：
1. **全阶段 Scalar `kDispatched` 发布（`TL_S4_OPT_SCALAR_DISP_PUB=1`，全 Shape 常开）**：
   - 原版每个 M-block 完成 dispatch 后，通过 `asc_sync_pipe(PIPE_MTE3)` + `PIPE_MTE3` DMA `atomic_add` 发布完成计数，会阻塞后续 `AIV1` 的 `MTE3` 流水（v4 流水统计 `aiv1_disp_publish_blk` 约占 `7 us`）。
   - 优化后改为轻量 `notify/wait<PIPE_MTE3, PIPE_S>(kCommDone)` + `DSB_DDR` + 标量 `asc_atomic_add`，对全部 `E0..E8` 与全部 `T` 生效，无负面开销。
2. **运行期自适应 `16:48` 首波借核协同（`TL_S4_OPT_COOP_DISP_AIV0=16`）**：
   - 在 `build_metadata_vf` 中，只有 `AIV0 Core 0..8` 负责接收 64 卡 `expert_recv_count` 并计算前缀和，原版 `Core 9..31` 在发完自己的 `count + fast_src_metadata` 后处于空等状态。
   - 当激活 `16:48` 协同时，将 32 个 `AIV0` 在首波（`Blk 0 (E0)` & `Blk 1 (E1)`）一分为二：
     - **`AIV0 Core 16..31`（16 核）**：提前退出 `build_metadata_vf`，用单次 512B `copy_gm_to_ub` DMA 载入 `urma_peer_mask`，与 32 个 `AIV1` 组成 **48 核协同池（`row_stride = 48`）** 共同消化 `E0/E1` 的 E2 本地解包重排与机内 MTE Pull（URMA 与 MTE 两条路径统一按 `7680 B` 双缓冲 UB 排布，彻底零重叠），并在行循环间隙触发 `try_notify_meta()` 尽早唤醒 `AIC Core 16..31`。
     - **`AIV0 Core 0..15`（16 核）**：继续专责收 `count` + 算前缀和，9 个专家就绪后第一时间唤醒 `AIC Core 0..15` 并立即开始 FP4→FP8 反量化预填 `L1B[0..2]`，杜绝全核借出导致的 `L1B` 权重断粮。
   - **运行期按 `T` 自动门控（单次编译、动态适配、零死锁风险）**：
     - 同一份编译好的 `cap=96/128` 算子在运行期根据每卡 `num_tokens`（本地三角色 `AIC / AIV0 / AIV1` 严格一致，支持各 rank 异构 `T`）自动判断预期单专家 token 数 $\bar{m} = T \cdot K / E_{\text{local}}$ 是否落在 **2 波甜点窗口 $(32, 96]$** 内：
       - **自动下界** `min_tokens = 32 * E_local / K + 1`（GLM EP64 下为 **`T >= 37`**）：当 $T \le 36$（如 `T=4..32`，$\bar{m} \le 28 \le 32$）时，32 个 `AIV1` 仅需 1 波即可处理完所有行，借出的 16 个 `AIV0`（`disp_id=32..47`）实际分到 0 行却要付空轮询与 DMA 开销，因此自动旁路回 `32:32 + Scalar kDispatched`。
       - **甜点区间** `37 <= T <= 108`（如 **`T = 48, 64, 96`**，$\bar{m} \in [43, 85]$）：48 核协同将首波 dispatch 波数从 2~3 波压缩至 1~2 波，实测稳定获得 **`-1.15 ~ -5.02 us`** 收益（`T=96` 达 `204.44 us` max / `200.79 us` mean，`MAD%` 提升 `+2.3%`）。
       - **自动上界** `max_tokens = 2 * (32 + coop) * E_local / K`（GLM EP64 下为 **`T <= 108`**）：当 $T \ge 128$（$\bar{m} \ge 114 > 96$）时，算子已进入强 Compute-Bound（`Shared L1` 已大幅掩盖首波 dispatch），而每个借出 `AIV0` 需连续处理 `3+3=6` 行反而延后 `AIC Core 24..31` 的 `L1B` 权重喂数，因此自动旁路回 `32:32 + Scalar kDispatched`。

### 3. 基础 V4 优化（默认保持开启）
- **`opt_meta=True`（`TL_S4_OPT_META`）**：`build_metadata_vf` 使用纯 UB 紧凑命中表 `ub_hit_pack` 消除 GM 往返；将 `token_dst_metadata` 写分摊到 `core 9..31`；`recv_count` 前缀和升级为 2-Warp（64 线程）并发。
- **`opt_disp=True`（`TL_S4_OPT_DISP`）**：延迟每行 `store_route` 标量写到块尾与 DMA 重叠；首波 Block 0 完成后直通续拉 Block 1 并收紧 `backoff(16)`。
- **`opt_aiv0_prereduce=True`（`TL_S4_OPT_AIV0_PREREDUCE`）**：RMSNorm 模式下采用非对称静态映射，等待 `Shared L2` 期间由 `AIV0` 提前将已到齐 token 的 8 路 Routed Combine 结果预归约到 UB。

---

## 三、完整算子流程图（源码对齐）

完整 Mermaid 源文件见 [`glm_mega_moe_stage4_flow.mmd`](glm_mega_moe_stage4_flow.mmd)。

**图例（颜色与形状区分）**：
- **浅黄色矩形（AIC Cube 计算）**：`32 AIC` 手排流水 4-GEMM（`Shared GEMM1/2`、`Routed Grouped GEMM1/2`）
- **浅蓝色矩形（AIV Vector 计算）**：`32 AIV0` + `32 AIV1` 向量计算（SIMT 元数据、FP4→FP8 NZ 反量化、Clamp/SwiGLU+MXFP8 量化、Pre-Reduce、Final Reduce、RMSNorm / SGLang Post-Scale）
- **浅红色矩形（AIV 跨卡通信）**：E2 选择性 Dispatch URMA Write、B3 自适应 `16:48` 首波协同 Dispatch Pull、2-Lane Combine URMA Write / UBMEM MTE Push
- **浅青色双边矩形（核心数据缓冲与传输节点）**：对称 `ws_u8` 内的关键数据流节点（`fast_src_metadata`、`dispatch_urma_recv`、`r_l1_x/sf`、`sh_l2_x/sf`、`sh_out`、`r_l2_x/sf`、`r_out`、`comb_in`）
- **浅灰色圆柱（静态权重）**：HBM 权重张量（`w1_nz/sf`, `w2_nz/sf`, `sh_w1_nz/sf`, `sh_w2_nz/sf`, `rms_weight`）
- **浅褐色虚线六边形（无锁同步与清理）**：4 分片 `Scalar kDispatched` 发布、`aic_cleanup` 与 Epoch 推进
- **白色 / 浅绿色圆角矩形**：外部逻辑输入与最终输出张量

```mermaid
flowchart TB
    subgraph INPUT["INPUT · Per-Rank Symmetric Workspace (ws_u8) & External Args"]
        direction LR
        IN_X(["Local Input Activation · ws_u8<br/>in_x [T_max, H] FP8 E4M3<br/>in_x_sf [T_max, H/64] UINT16 (Row-Major)"])
        IN_TK(["Router Top-K · ws_u8<br/>topk_idx [T_max, K] INT64<br/>topk_weights [T_max, K] FP32"])
        IN_COMM(["Comm & Runtime Controls<br/>peer_offsets [R] INT64 · urma_channels_addr INT64<br/>num_tokens(T), rank_idx, activation_clamp, rms_eps"])
    end

    subgraph DISPATCH["0 · Metadata Exchange + E2 Selective Dispatch URMA + B3 Adaptive 16:48 Dispatch"]
        direction TB

        subgraph DISP_UPPER["0A · Parallel Front-End: SIMT Metadata (AIV0) & Zero-Wait E2 URMA Send (AIV1)"]
            direction LR

            subgraph META_LANE["AIV0 · 512-Thread SIMT Metadata"]
                direction TB
                M_BUILD["AIV0 · build_metadata_vf (V4)<br/>UB compact hit table ub_hit_pack<br/>Peer store expert_recv_count + fast_src_metadata<br/>2-Warp prefix sum → expert_src_m_end"]
                BUF_META[["Dispatch Metadata & Stats · ws_u8<br/>fast_src_metadata [2, E, fast_slots] UINT64<br/>expert_src_m_end [E_local, R] UINT32<br/>routed_m_block_count [1] UINT32 · cum_stats [E_local] INT32"]]
                M_BUILD --> BUF_META
            end

            subgraph E2_LANE["AIV1 · E2 Early Dispatch URMA (Zero Metadata Wait)"]
                direction TB
                D_URMA_TX["AIV1 COMM · E2 Selective Dispatch URMA Write<br/>Scans local topk_idx at t≈2us for remote E0/E1 (local_expert = 0, 1)<br/>Packs in_x(7168B) + in_x_sf(224B) → 7680B row<br/>2-Lane HCOMM UBC_CTP async write"]
                BUF_DISP_URMA[["Dispatch URMA Recv Buffer · Peer ws_u8<br/>dispatch_urma_recv [3 banks, R, T_max, 7680B] UINT8<br/>512B-chunk 0xFF7F Alternating FP8 NaN Sentinel"]]
                D_URMA_TX --> BUF_DISP_URMA
            end
        end

        D_PULL["AIV1 COMM (+ B3 Coop AIV0 16:48 on Blk 0..1 when 37 ≤ T ≤ 108)<br/>Remote E0/E1: local unpack from dispatch_urma_recv (zero cross-node pull)<br/>E2..E8 & Intra-Node: UBMEM MTE Pull from peer in_x / in_x_sf<br/>Deferred routed_topk_w & routed_src_meta staging"]

        BUF_R_L1[["Dispatch Output · Routed L1 Ring Buffer (ws_u8)<br/>r_l1_x [RING_ROWS, H] FP8 E4M3 · r_l1_sf [RING_ROWS, H/64] UINT16<br/>routed_topk_w [N_full] FP32 · routed_src_meta [N_full] UINT32"]]

        SIG_DISP{{"Sync · Scalar kDispatched (B3)<br/>progress.blocks[kDispatched] 4-shard atomic<br/>PIPE_MTE3→PIPE_S + DSB_DDR + asc_atomic_add"}}

        BUF_META --> D_PULL
        BUF_DISP_URMA --> D_PULL
        D_PULL --> BUF_R_L1 --> SIG_DISP
    end

    subgraph MK["1–2 · Persistent MixedKernel (32 AIC + 64 AIV, Zero Wave Barrier, take_linear_task)"]
        direction LR

        subgraph SHARED["1 · Shared Expert Branch (Local Path · Zero Dispatch Wait)"]
            direction TB
            W_SH1[("Shared W1 Weights · HBM<br/>sh_w1_nz [SH_N1_blks, 256, H] FP8<br/>sh_w1_sf [SH_N1_blks, H/64, 256] UINT16")]
            SH_G1["AIC · Shared GEMM1 (FP8 × FP8)<br/>in_x × sh_w1_nz (M128/M256 dual-shape)<br/>L0C → AIV1 ub_accum [2, 128, 256] BF16"]
            SH_EPI["AIV1 · Shared L1 Epilogue (T.SimdVF)<br/>Hard/Soft Clamp → SwiGLU → 1×32 MXFP8 Quant<br/>(in-place UB, 4-way pipelined SFU)"]
            BUF_SH_L2[["Shared L1→L2 Intermediate · ws_u8<br/>sh_l2_x [T_pad, SI] FP8 E4M3<br/>sh_l2_sf [SH_M_blks, SI/64, 256] UINT16<br/>Publish kLinear1Ready"]]
            W_SH2[("Shared W2 Weights · HBM<br/>sh_w2_nz [N2_blks, 256, SI] FP8<br/>sh_w2_sf [N2_blks, SI/64, 256] UINT16")]
            SH_G2["AIC · Shared GEMM2 (FP8 × FP8)<br/>Waits kLinear1Ready · sh_l2_x × sh_w2_nz<br/>L0C → GM (NORMAL_FV)"]
            BUF_SH_OUT[["Shared Expert Output · ws_u8<br/>sh_out [T_max, H] BF16<br/>Publish Shared kLinear2Ready"]]

            W_SH1 --> SH_G1 --> SH_EPI --> BUF_SH_L2 --> SH_G2 --> BUF_SH_OUT
            W_SH2 --> SH_G2
        end

        subgraph ROUTED["2 · Routed Expert Branch (Grouped M-Blocks + 48-Block Ring Reuse)"]
            direction TB
            W_R1[("Routed W1 Packed FP4 · HBM<br/>w1_nz [E_local·N1_blks, 256, H/2] INT8<br/>w1_sf [E_local·N1_blks, H/64, 256] UINT16")]
            R_DQ1["AIV0 · FP4→FP8 NZ Dequant (L1)<br/>4-stage FP4 GM→UB + 2-stage NZ UB→l1b<br/>(offline +6 UE8M0 SF compensation)"]
            R_G1["AIC · Routed Grouped GEMM1<br/>Prefetch SF/L1B → Wait kDispatched<br/>r_l1_x × l1b → AIV1 ub_accum BF16"]
            R_EPI["AIV1 · Routed L1 Epilogue (T.SimdVF)<br/>Hard/Soft Clamp → SwiGLU<br/>→ mul routed_topk_w (if non-SGLang)<br/>→ 1×32 MXFP8 Quant (in-place UB)"]
            BUF_R_L2[["Routed L1→L2 Ring Buffer · ws_u8<br/>r_l2_x [RING_ROWS, I] FP8 E4M3<br/>r_l2_sf [RING_BLKS, I/64, 256] UINT16<br/>Publish kLinear1Ready"]]
            W_R2[("Routed W2 Packed FP4 · HBM<br/>w2_nz [E_local·N2_blks, 256, I/2] INT8<br/>w2_sf [E_local·N2_blks, I/64, 256] UINT16")]
            R_DQ2["AIV0 · FP4→FP8 NZ Dequant (L2)<br/>4-stage FP4 GM→UB + 2-stage NZ UB→l1b"]
            R_G2["AIC · Routed Grouped GEMM2<br/>Wait kLinear1Ready + Ring Out Credit<br/>r_l2_x × l1b → GM (NORMAL_FV)"]
            BUF_R_OUT[["Routed L2 Output Ring · ws_u8<br/>r_out [RING_ROWS, H] BF16<br/>Publish kLinear2Ready (AIV1 MTE3)"]]

            W_R1 --> R_DQ1 --> R_G1 --> R_EPI --> BUF_R_L2 --> R_G2 --> BUF_R_OUT
            W_R2 --> R_DQ2 --> R_G2
        end
    end

    subgraph COMBINE["3 · 2-Lane URMA Combine + Dual-Bank Sentinel + Pre-Reduce & Epilogue"]
        direction TB
        C_PUSH["AIV1 COMM · Combine Push (Overlapped with GEMM2)<br/>Reads r_out + routed_src_meta → target (dst_rank, tok, k)<br/>Inter-Node: 2-Lane HCOMM UBC_CTP URMA Write<br/>Intra-Node: UBMEM MTE Push · publishes kCombineSent & urma_rows"]

        BUF_COMB_IN[["Combine Recv Buffer · Dual-Bank Sentinel (Source ws_u8)<br/>comb_in [2 banks, K, T_max, H] BF16<br/>Active bank = epoch & 1 · Zero-barrier 0xFF81 (-sNaN) Sentinel arrival"]]

        C_PRE["AIV0 · V4 Pre-Reduce (Optional, RMSNorm)<br/>While waiting for sh_out, pre-sums arrived K routed rows in UB"]

        C_RED["AIV0 / AIV1 · Final Combine Reduce (FP32)<br/>Polls 0xFF81 Sentinel clear on comb_in[bank] + waits sh_out<br/>FP32 accumulate: sum(K routed) + sh_out<br/>Resets previous bank comb_in[bank^1] to 0xFF81"]

        W_RMS[("RMSNorm Weight · HBM<br/>rms_weight [H] BF16")]

        C_RMS["AIV0 / AIV1 · Fused RMSNorm + BF16 Cast<br/>has_rms_norm=True (GLM Decode Default)<br/>Uses rms_weight [H] & rms_eps"]

        C_SGL["AIV0 / AIV1 · SGLang Post-Scale + BF16 Cast<br/>has_rms_norm=False<br/>Deferred topk_weights & shared_routed_post_scale"]

        CLEAN{{"AIC · aic_cleanup & Epoch Retire<br/>Wait AIV0/AIV1 kCleanupReady + inter-core sync<br/>Zero progress.blocks / routed_m_block_count · advance retired.epoch"}}

        C_PUSH --> BUF_COMB_IN
        BUF_COMB_IN -->|"ready K rows while waiting sh_out"| C_PRE --> C_RED
        BUF_COMB_IN -->|"all K rows arrived"| C_RED
        C_RED -->|"has_rms_norm=True"| C_RMS
        W_RMS --> C_RMS
        C_RED -->|"has_rms_norm=False"| C_SGL
        C_RMS -.->|"kCleanupReady"| CLEAN
        C_SGL -.->|"kCleanupReady"| CLEAN
    end

    subgraph OUTPUT["OUTPUT · Per-Rank Final Tensors"]
        direction LR
        OUT_Y(["Final MoE Output<br/>output [T_max, H] BF16<br/>(valid slice: output[:T])"])
        OUT_STAT(["Runtime Statistics<br/>cum_stats [E_local] INT32<br/>urma_rows [32] INT32 (URMA mode)"])
    end

    IN_TK --> M_BUILD
    IN_TK --> D_URMA_TX
    IN_X --> D_URMA_TX
    IN_X -.->|"Peer UBMEM MTE Pull (E2..E8 / Intra-Node)"| D_PULL
    IN_X -->|"Local Direct Read (Zero Dispatch Wait)"| SH_G1
    IN_COMM -.->|"peer_offsets & URMA Jetties"| D_URMA_TX
    IN_COMM -.->|"peer_offsets"| D_PULL
    IN_COMM -.->|"peer_offsets & URMA Jetties"| C_PUSH

    BUF_R_L1 --> R_G1
    BUF_R_L1 -.->|"routed_topk_w [N_full] FP32"| R_EPI
    BUF_R_L1 -.->|"routed_src_meta [N_full] UINT32"| C_PUSH
    SIG_DISP -.->|"wait kDispatched"| R_G1

    BUF_R_OUT --> C_PUSH
    BUF_SH_OUT -->|"wait Shared kLinear2Ready"| C_RED

    C_RMS --> OUT_Y
    C_SGL --> OUT_Y
    BUF_META -.->|"E_local recv prefix"| OUT_STAT
    C_PUSH -.->|"per-core URMA count"| OUT_STAT

    SIG_DISP ~~~ W_SH1
    SIG_DISP ~~~ W_R1

    classDef io fill:#FFFFFF,stroke:#475569,stroke-width:1.6px,color:#0F172A
    classDef data fill:#EFF8FF,stroke:#0284C7,stroke-width:1.6px,color:#0C4A6E
    classDef comm fill:#FDE8E8,stroke:#DC2626,stroke-width:1.7px,color:#7F1D1D
    classDef aic fill:#FFF1D6,stroke:#D97706,stroke-width:1.7px,color:#78350F
    classDef aiv fill:#E8F0FF,stroke:#2563EB,stroke-width:1.5px,color:#1E3A8A
    classDef weight fill:#F8FAFC,stroke:#64748B,stroke-width:1.3px,color:#334155
    classDef sync fill:#F5F5F4,stroke:#78716C,stroke-width:1.4px,stroke-dasharray: 4 3,color:#44403C
    classDef output fill:#F0FDF4,stroke:#16A34A,stroke-width:1.6px,color:#14532D

    class IN_X,IN_TK,IN_COMM io
    class BUF_META,BUF_DISP_URMA,BUF_R_L1,BUF_SH_L2,BUF_SH_OUT,BUF_R_L2,BUF_R_OUT,BUF_COMB_IN data
    class D_URMA_TX,D_PULL,C_PUSH comm
    class SH_G1,SH_G2,R_G1,R_G2 aic
    class M_BUILD,SH_EPI,R_DQ1,R_EPI,R_DQ2,C_PRE,C_RED,C_RMS,C_SGL aiv
    class W_SH1,W_SH2,W_R1,W_R2,W_RMS weight
    class SIG_DISP,CLEAN sync
    class OUT_Y,OUT_STAT output

    style INPUT fill:#F8FAFC,stroke:#CBD5E1,stroke-width:1.2px
    style DISPATCH fill:#FFF8F8,stroke:#FCA5A5,stroke-width:1.2px
    style DISP_UPPER fill:#FFFFFF,stroke:#E2E8F0,stroke-width:1px
    style META_LANE fill:#F8FAFF,stroke:#BFDBFE,stroke-width:1px
    style E2_LANE fill:#FFF5F5,stroke:#FECACA,stroke-width:1px
    style MK fill:#FFFFFF,stroke:#CBD5E1,stroke-width:1.4px
    style SHARED fill:#F8FAFF,stroke:#93C5FD,stroke-width:1.1px
    style ROUTED fill:#FFFBEB,stroke:#FCD34D,stroke-width:1.1px
    style COMBINE fill:#FFF8F8,stroke:#FCA5A5,stroke-width:1.2px
    style OUTPUT fill:#F0FDF4,stroke:#86EFAC,stroke-width:1.2px
```

---

## 四、完整输入输出规格（Parameter Definitions & Shapes）

### 符号约定（以 GLM-5 EP64 Decode 典型配置为例）

| 符号 | 代码变量名 | 含义 | 典型值（EP64 `cap=96`） |
| :--- | :--- | :--- | :--- |
| `R` | `num_ranks` | EP 通信域总卡数（支持 `8 / 16 / 32 / 64`） | `64`（8 机 × 8 卡） |
| `T` | `num_tokens` | 运行期本卡实际有效 Token 数（支持各 rank 异构，`1 ≤ T ≤ T_max`） | `4 ~ 96`（`T=96` 主规格） |
| `T_max` | `num_max_tokens_per_rank` | 编译期单卡最大 Token 容量 `cap`（`low_latency=True` 时 `≤ 4096`） | `96`（或 `128`） |
| `T_pad` | `PADDED_SH_ROWS` | Shared L2 激活对齐行数：`max(align(T_max, 256), 256)` | `256` |
| `H` | `hidden` | 隐藏层维度（256 对齐） | `7168` |
| `I` | `intermediate_hidden` | 单 Routed Expert 中间维度（Gate+Up 为 `2·I`，256 对齐） | `3072` |
| `S` | `num_shared_experts` | 共享专家数量（支持 `0` 或 `≥ 1`） | `1` |
| `SI` | `shared_intermediate_hidden` | 共享专家总中间维度 `S · I`（`S=0` 时占位取 `I`） | `3072` |
| `E` / `E_local` | `num_experts` / `E_local` | 全局 / 单卡本地 Routed Expert 数（`E_local = E / R`） | `576` / `9` |
| `K` | `num_topk` | 每 Token 激活的 Top-K 专家数 | `8` |
| `BLOCK_M / N / K` | `BLOCK_M / N / K` | 硬件分块尺寸（`MAD_N = 128`, `STORE_BLOCK_M = 128`） | `256 / 256 / 256` |
| `SF_H / SF_I / SF_SI` | `SF_H / SF_I / SF_SI` | MXFP8 UE8M0 缩放因子对数（`H/64`, `I/64`, `SI/64`，2 个 `uint8` 打包为 1 个 `uint16`） | `112 / 48 / 48` |
| `N1_blks / N2_blks / SH_N1_blks` | `N1_BLKS / N2_BLKS / SH_N1_BLKS` | N 维分块数：`I/128`, `H/256`, `SI/128` | `24 / 28 / 24` |
| `SH_M_blks` | `SH_M_BLKS` | Shared M-Block 数：`max(cdiv(T_max, 256), 1)` | `1` |
| `RING_BLKS / RING_ROWS` | `RING_BLKS / RING_ROWS` | Routed Ring Buffer 块数与行数（`RING_ROWS = RING_BLKS * 256`） | `48` / `12288` |
| `N_full` | `num_full_pool_rows` | 路由元数据最大行池（`num_max_m_blocks * 256`） | `393 × 256 = 100608` |
| `B` | `K_NUM_AI_CORES` | 单卡 AI Core 核数（`32 AIC + 32 AIV0 + 32 AIV1`） | `32` |

---

### A. 端到端 Kernel 逻辑输入 / 输出参数表（每张卡 `r ∈ [0, R-1]`）

> **说明**：
> 1. 所有输入/输出参数名均与 `tilelang_mega_moe_stage4.py` 中的 `kern(...)` 签名及 `Stage4WorkspaceLayout.slice_views(ws_u8)` 视图名保持 **1:1 源码对齐**。
> 2. `topk_idx` 与 `topk_weights` 由调用方在发射前直接写入对称缓冲区视图 `views["topk_idx"]` / `views["topk_weights"]`（位于 `ws_u8` 内部，不作为独立位置参数传入 `kern`）；`in_x` / `in_x_sf` 同样驻留在 `ws_u8` 内，同时以零拷贝视图参数传入 `kern`。
> 3. 权重张量由 `transform_weights_stage4((w1_raw, w1_sf_raw), (w2_raw, w2_sf_raw))` 离线预处理生成：原始逻辑形状为 Routed `w1_raw [E_local, 2I, H/2] int8` + `w1_sf_raw [E_local, 2I, SF_H] uint16`、`w2_raw [E_local, H, I/2] int8` + `w2_sf_raw [E_local, H, SF_I] uint16`；Shared `sh_w1_raw [2SI, H] fp8` + `sh_w1_sf_raw [2SI, SF_H] uint16`、`sh_w2_raw [H, SI] fp8` + `sh_w2_sf_raw [H, SF_SI] uint16`。

| 参数名称 | 方向 | 传参方式 | Shape | Dtype | 定义与排布说明 |
| :--- | :---: | :---: | :--- | :---: | :--- |
| `in_x` | **Input** | `kern` 参数（`ws_u8` 视图） | `(T_max, H)` | `float8_e4m3fn` | 本卡输入激活张量（Row-Major，1×32 MXFP8 量化，有效前 `T` 行） |
| `in_x_sf` | **Input** | `kern` 参数（`ws_u8` 视图） | `(T_max, SF_H)` | `uint16` | 本卡输入激活 UE8M0 缩放因子（**原生 Row-Major `Major::K`**，零 SF 转置） |
| `topk_idx` | **Input** | `ws_u8` 内部视图 | `(T_max, K)` | `int64` | 全局路由专家 ID（范围 `[0, E)`；`build_metadata_vf` 与 E2 Dispatch URMA 直接读取） |
| `topk_weights` | **Input** | `ws_u8` 内部视图 | `(T_max, K)` | `float32` | Top-K 路由门控权重（默认在 Routed L1 SwiGLU 后乘；SGLang 模式下延后至 Combine 乘） |
| `w1_nz` | **Input** | `kern` 参数 | `(E_local * N1_blks, 256, H // 2)` | `int8` | Routed Linear1 Packed FP4 权重（Gate/Up 按 `128` 交错 + NZ 分形，每字节 2 个 FP4） |
| `w1_sf` | **Input** | `kern` 参数 | `(E_local * N1_blks, SF_H, 256)` | `uint16` | Routed Linear1 UE8M0 缩放因子（Gate/Up 交错 + 离线 `+6` 指数补偿） |
| `w2_nz` | **Input** | `kern` 参数 | `(E_local * N2_blks, 256, I // 2)` | `int8` | Routed Linear2 Packed FP4 权重（NZ 分形） |
| `w2_sf` | **Input** | `kern` 参数 | `(E_local * N2_blks, SF_I, 256)` | `uint16` | Routed Linear2 UE8M0 缩放因子（离线 `+6` 指数补偿） |
| `sh_w1_nz` | **Input** | `kern` 参数 | `(SH_N1_blks, 256, H)` | `float8_e4m3fn` | Shared Expert Linear1 FP8 权重（Gate/Up 交错 + NZ 分形；`S=0` 时传占位张量） |
| `sh_w1_sf` | **Input** | `kern` 参数 | `(SH_N1_blks, SF_H, 256)` | `uint16` | Shared Expert Linear1 UE8M0 缩放因子 |
| `sh_w2_nz` | **Input** | `kern` 参数 | `(N2_blks, 256, SI)` | `float8_e4m3fn` | Shared Expert Linear2 FP8 权重（NZ 分形） |
| `sh_w2_sf` | **Input** | `kern` 参数 | `(N2_blks, SF_SI, 256)` | `uint16` | Shared Expert Linear2 UE8M0 缩放因子 |
| `rms_weight` | **Input** | `kern` 参数 | `(H,)` | `bfloat16` | 尾部融合 RMSNorm 权重（`has_rms_norm=True` 时生效；关闭时传占位张量） |
| `num_tokens` | **Input** | Scalar | `Scalar` | `int32` | 运行期本卡有效 Token 数 `T`（`1 ≤ T ≤ T_max`），同时驱动 B3 `16:48` 运行期自适应门控 |
| `rank_idx` | **Input** | Scalar | `Scalar` | `int32` | 当前卡全局编号 `r ∈ [0, R-1]` |
| `activation_clamp` | **Input** | Scalar | `Scalar` | `float32` | 激活限幅阈值 `L`（`soft_clamp=True` 时须为有限正数，执行 `L·tanh(x/L)`） |
| `rms_eps` | **Input** | Scalar | `Scalar` | `float32` | RMSNorm 数值稳定项 `ε`（如 `1e-6`） |
| `output` | **Output** | `kern` 参数 | `(T_max, H)` | `bfloat16` | 本卡最终 MoE 输出（有效切片 `output[:T]`）：默认 `RMSNorm(∑ routed_k + sh_out)`，或 SGLang `post_scale` 语义 |
| `cum_stats` | **Output** | `kern` 参数 | `(E_local,)` | `int32` | 本卡各本地专家累计接收 Token 数前缀统计（`build_metadata_vf` 写出） |
| `urma_rows` | **Output** | `kern` 参数（仅 `combine_urma=True`） | `(32,)` | `int32` | 各 `AIV1` 核经 URMA 通道实际发送的 Combine 行数统计（用于验证跨机 URMA 流量） |

---

### B. 对称 Workspace (`ws_u8`)、跨卡通信缓冲区与内部中间视图参数表

| 参数 / 区域名称 | 所属阶段 | 形态 | Shape / 大小 | Dtype | 定义与通信协议说明 |
| :--- | :---: | :---: | :--- | :---: | :--- |
| `ws_u8` | 全阶段 | `kern` 参数（HCCL `SymmBuffer`） | `(WS_BYTES,)` | `uint8` | 单卡对称 HBM 缓冲区（2 MB 对齐；EP64 `cap=96`: E0=`339.7 MB`, E2=`482.3 MB`） |
| `peer_offsets` | Phase 0 / 3 | `kern` 参数 | `(R,)` | `int64` | 指向全部 `R` 张卡对称 `ws_u8` 的地址偏移表，用于 UBMEM P2P 跨卡访存 |
| `urma_channels_addr` | Phase 0 / 3 | Scalar（仅 `combine_urma=True`） | `Scalar` | `int64` | 设备侧 2-Lane HCOMM UBC_CTP (URMA) 通道句柄表地址（由 `UrmaChannelManager` 创建） |
| `dispatch_urma_send` / `dispatch_urma_recv` | Phase 0（E2） | `ws_u8` 内部区域（`dispatch_urma=True`） | `(T_max, 7680B)` / `(3, R, T_max, 7680B)` | `uint8` | E2 选择性 Dispatch URMA 发送打包区与 **3-Bank 轮转接收区**；每行 `512B` 对齐打包 `in_x(7168B)+in_x_sf(224B)`，采用 512B chunk `0xFF` Sentinel 检测到达 |
| `fast_src_metadata` / `expert_src_m_end` | Phase 0 | `ws_u8` 内部区域 | `(2, E, fast_slots)` / `(E_local, R_pad)` | `uint64` / `uint32` | 双缓冲源端路由元数据与各本地专家按源 Rank 累加的接收前缀和 |
| `r_l1_x` / `r_l1_sf` | Phase 0 → 2 | `kern` 参数（`ws_u8` 视图） | `(RING_ROWS, H)` / `(RING_ROWS, SF_H)` | `FP8` / `uint16` | Dispatch 落盘后的 Routed Linear1 输入 Ring Buffer（48 个 256 行 M-Block 复用） |
| `routed_topk_w` / `routed_src_meta` | Phase 0 → 2 / 3 | `ws_u8` 内部区域 | `(N_full,)` / `(N_full,)` | `float32` / `uint32` | 与 Routed 路由行一一对应的门控权重与回传目标 `(dst_rank << 24 \| combine_m_idx)` |
| `r_l2_x` / `r_l2_sf` | Phase 2 | `kern` 参数（`ws_u8` 视图） | `(RING_ROWS, I)` / `(RING_BLKS, SF_I, 256)` | `FP8` / `uint16` | Routed Linear1 SwiGLU+Quant 输出的中间激活与分块列主序 SF Ring Buffer |
| `r_out` | Phase 2 → 3 | `kern` 参数（`ws_u8` 视图） | `(RING_ROWS, H)` | `bfloat16` | Routed Linear2 输出 Ring Buffer（`AIV1` 直接作为 URMA/MTE Combine Push 源数据） |
| `sh_l2_x` / `sh_l2_sf` | Phase 1 | `kern` 参数（`ws_u8` 视图） | `(T_pad, SI)` / `(SH_M_blks, SF_SI, 256)` | `FP8` / `uint16` | Shared Linear1 SwiGLU+Quant 输出的中间激活与 SF |
| `sh_out` | Phase 1 → 3 | `kern` 参数（`ws_u8` 视图） | `(T_max, H)` | `bfloat16` | Shared Linear2 输出缓冲（独立于 `comb_in`，供 Final Combine Reduce 累加） |
| `comb_in` | Phase 3 | `ws_u8` 内部视图 | `(2, K, T_max, H)` | `bfloat16` | **双缓冲 Combine 接收区**（按 `epoch & 1` 交替使用）；`use_sentinel_combine=True` 时通过 `0xFF81`（BF16 `-sNaN`）Sentinel 实现零跨卡屏障的逐行就绪检测，并在归约后将上一 bank 复位为 `0xFF81` |
| `progress.blocks` / `retired` | 全阶段 | `ws_u8` 内部控制区 | `4 × M_blk_max × 4 × 128B` | `uint32` / `uint64` | 4 阶段（`kDispatched / kLinear1Ready / kLinear2Ready / kCombineSent`）× 4 分片无锁原子进度表与 `epoch` 状态；尾段由 `aic_cleanup` 清零复位 |
| `prof_buf` | 可选诊断 | `ws_u8` 尾部附加（`enable_inst_prof=True`） | `prof_bytes`（默认 `~6.29 MB`） | `uint8` | 指令级 `get_sys_cnt()` v3/v4 16B 双写流水采集缓冲区（关闭时 0 字节开销） |

---

## 五、核心 Python 接口与编译选项说明

### 1. 编译入口：`build_mega_moe_stage4(...)`

```python
from tilelang_mega_moe_stage4 import (
    Stage4WorkspaceLayout,
    UrmaChannelManager,
    build_mega_moe_stage4,
    ensure_urma_lib,
    transform_weights_stage4,
)

kern, layout = build_mega_moe_stage4(
    num_ranks=64,                  # EP 并行度 (EP8 / EP16 / EP32 / EP64)
    num_experts=576,               # 全局路由专家总数 (E_local = num_experts // num_ranks)
    num_shared_experts=1,          # 共享专家数 (SH=1)
    num_max_tokens_per_rank=96,    # 编译期 workspace 容量 cap (运行期支持任意 T <= cap)
    num_topk=8,                    # 每 token 激活专家数 K
    hidden=7168,                   # 隐藏层维度 H
    intermediate_hidden=3072,      # 单专家中间维度 I (Gate+Up 为 2*I)
    has_rms_norm=True,             # True: 融合 RMSNorm (默认 GLM Decode); False: 关闭 RMSNorm
    low_latency=True,              # True: Decode 低延迟路径; False: Prefill 路径
    soft_clamp=False,              # True: 启用平滑 L*tanh(x/L) clamp (SGLang GLM)
    shared_routed_post_scale=None, # 浮点值(如 2.5)启用 SGLang post_scale 语义 (需 has_rms_norm=False)
    combine_urma=True,             # 开启 2-lane HCOMM UBC_CTP (URMA) Combine Push
    use_sentinel_combine=True,     # 开启双缓冲 0xFF81 (-sNaN) Combine Sentinel 协议 (combine_urma=True 时必开)
    dispatch_urma=True,            # 开启 E2 选择性 Dispatch URMA Write
    dispatch_urma_experts=2,       # 提前 URMA Write 的本地专家数 (推荐 2，即 E<2; 0=全部专家)
    # --- 编译期优化开关 ---
    opt_b3_head_coop=True,         # ★ B3 一键开关（默认 True）：Scalar kDispatched (全 T) + 自适应 16:48 首波协同
                                   #   设为 False 即可在编译期完全关闭 B3，退回纯净 32:32 E2 基线 (B0)
    opt_scalar_disp_pub=None,      # 可选细粒度覆盖 (None=跟随 opt_b3_head_coop; True/False 显式覆盖)
    opt_coop_disp_aiv0=None,       # 可选细粒度覆盖 (None=跟随 opt_b3_head_coop -> 16/0; 可设 0/16/32)
    opt_coop_disp_blks=0,          # AIV0 协同的首波 block 数 (0=全部首波块 Blk0..1; 1=仅协同 Blk0)
    opt_coop_disp_min_tokens=-1,   # 16:48 协同运行期下界 (-1=自动 32*E_local/K+1 即 37; 0=无下界; >0=显式值)
    opt_coop_disp_max_tokens=-1,   # 16:48 协同运行期上界 (-1=自动 2*48*E_local/K 即 108; 0=无上界; >0=显式值)
    opt_meta=True,                 # V4 Metadata UB 命中表 + 2-Warp 前缀和
    opt_disp=True,                 # V4 首波 Dispatch 延后写路由 + 续拉
    opt_aiv0_prereduce=True,       # V4 RMSNorm 等 Shared L2 期间 AIV0 预归约
    enable_inst_prof=False,        # True: 编译期开启 v4 指令级 get_sys_cnt() 流水打点
)
```

#### B3 编译期开关组合速查

| 目标模式 | `build_mega_moe_stage4` 参数 | 等效 C++ 编译宏 |
| :--- | :--- | :--- |
| **E2 + 自适应 B3（默认推荐）** | `opt_b3_head_coop=True`（默认） | `SCALAR_DISP_PUB=1`, `COOP_DISP_AIV0=16`, `MIN/MAX=-1`（自动 `[37..108]`） |
| **无条件强制全 T B3** | `opt_b3_head_coop=True, opt_coop_disp_min_tokens=0, opt_coop_disp_max_tokens=0` | `SCALAR_DISP_PUB=1`, `COOP_DISP_AIV0=16`, `MIN=0`, `MAX=0` |
| **关闭 B3（纯净 E2 B0 基线）** | `opt_b3_head_coop=False` | `SCALAR_DISP_PUB=0`, `COOP_DISP_AIV0=0` |
| **仅开 Scalar `kDispatched`（B1）** | `opt_b3_head_coop=False, opt_scalar_disp_pub=True` | `SCALAR_DISP_PUB=1`, `COOP_DISP_AIV0=0` |
| **仅协同 `Blk 0`（B3b）** | `opt_b3_head_coop=True, opt_coop_disp_blks=1` | `SCALAR_DISP_PUB=1`, `COOP_DISP_AIV0=16`, `COOP_DISP_BLKS=1` |

### 2. 辅助工具与调用流程

1. **权重预处理：`transform_weights_stage4(w1_raw, w2_raw)`**
   - 将路由专家 MXFP4 权重（`[E_local, 2I, H]` / `[E_local, H, I]`）及共享专家 MXFP8 权重转为 Stage 4 所需的 NZ 分形与 SF 排布。
2. **对称 Workspace 布局：`Stage4WorkspaceLayout(...)`**
   - `layout.num_aligned_bytes`：单卡所需对称 HBM 字节数（`EP64, cap=96`: `E0 = 339.7 MB`, `E2 = 482.3 MB`）。
   - `layout.init_workspace(ws_u8, use_sentinel=True)`：初始化双缓冲 Combine Sentinel 及 3-bank Dispatch URMA Sentinel。
   - `layout.slice_views(ws_u8)`：返回 `in_x`, `in_x_sf`, `topk_idx`, `topk_weights`, `r_l1_x/sf`, `r_l2_x/sf`, `r_out`, `sh_l2_x/sf`, `sh_out` 等零拷贝张量视图。
3. **URMA 通道初始化：`UrmaChannelManager(...)`**
   - 调用 `ensure_urma_lib()` 编译/加载 `libtl_urma_channels.so`，在现有 HCCL `SymmBuffer` 上建立 2-lane HCOMM UBC_CTP 通道并暴露 `urma_mgr.device_channels_addr` 与 `urma_mgr.urma_rows`。
4. **Kernel 发射签名（`combine_urma=True`）**：
   ```python
   kern(
       ws_u8, peer_offsets,
       views["in_x"], views["in_x_sf"],
       views["r_l1_x"], views["r_l1_sf"],
       views["r_l2_x"], views["r_l2_sf"], views["r_out"],
       views["sh_l2_x"], views["sh_l2_sf"], views["sh_out"],
       w1_nz, w1_sf, w2_nz, w2_sf,
       sh1_nz, sh1_sf, sh2_nz, sh2_sf,
       rms_weight, output, cum_stats,
       T, rank_idx, activation_clamp, rms_eps,
       urma_mgr.device_channels_addr, urma_mgr.urma_rows,
   )
   ```
   > 注意：`output` 静态形状为 `(cap, H)`（BF16），当运行期 `T < cap` 时取 `output[:T]`；`has_rms_norm=False` 或 `num_shared_experts=0` 时仍需传入对应占位张量。

---

## 六、通用测试与验证方法

目录内已内置完全自包含、不绑定具体集群/IP 的通用测试脚本 `test_mega_moe_stage4.py` 与启动封装 `run_test.sh`，同时支持**单机 8 卡（EP8）**与**多机多卡（如 8 机 64 卡 EP64）**验证。

### 1. 环境自检（CPU-only，不占 NPU）

在目标容器内进入 `mega_moe/glm-mega-moe` 目录后先执行自检（若 `tilelang` 或 `deep_gemm` 不在系统默认路径，可通过 `TILELANG_PATH` / `DEEP_GEMM_PATH` 指定）：

```bash
bash run_test.sh --check
```

确认 `torch` / `torch_npu` / `deep_gemm` / `tilelang`、`bisheng C++20` 与 `URMA helper` 均显示 `[OK]`。

### 2. 单机 8 卡（EP8）快速功能与精度验证

默认 `NNODES=1, LOCAL_WORLD_SIZE=8, MASTER_ADDR=127.0.0.1, SHAPES=96`，自动关闭跨机 URMA、自动设置 `E=72 (E_local=9)`，执行确定性校验（`det=0, nan=0`）、FP32 参考对齐（`cos >= 0.999`）与性能测试：

```bash
# 默认 RMSNorm Decode 验证（T=96）
bash run_test.sh

# 仅精度验证（跳过耗时 benchmark）并检查 B3 vs B0 逐 bit 一致
EXTRA_ARGS="--skip-bench --check-b0-parity" bash run_test.sh

# 多 Shape 覆盖验证 + 与容器内 deep_gemm AscendC 对比
SHAPES="4,16,48,96" EXTRA_ARGS="--compare-ascendc" bash run_test.sh

# SGLang + GLM 模式（soft_clamp=True, post_scale=2.5, has_rms_norm=False）
MODE=sglang bash run_test.sh
```

### 3. 多机多卡（如 8 机 64 卡 EP64）性能与精度测试

多机下（`NNODES >= 2`）脚本自动开启 `combine_urma=True` 与 `dispatch_urma=True (E<2)`，默认 `E = 9 * NNODES * LOCAL_WORLD_SIZE`（EP64 即 `E=576`）。

**(1) 可选：各节点先 CPU 离线预编译（不占 NPU，缩短多机联跑等待）**

```bash
NNODES=8 SHAPES="4,8,12,16,24,32,48,64,96,128" bash run_test.sh --precompile
```

**(2) 在全部节点同时启动（仅 `NODE_RANK=0..N-1` 不同，`<NODE0_IP>` 替换为 Node 0 可达 IP）**

```bash
# 单 Shape (T=96) 快速验证
NNODES=8 NODE_RANK=<0..7> MASTER_ADDR=<NODE0_IP> bash run_test.sh

# 完整 10-Shape 性能矩阵（含 32-AIC MFU% / BWU%）
NNODES=8 NODE_RANK=<0..7> MASTER_ADDR=<NODE0_IP> \
  SHAPES="4,8,12,16,24,32,48,64,96,128" WARMUPS=5 TESTS=16 bash run_test.sh

# 同时校验 B3 vs B0 逐 bit 一致性与 AscendC 对比
NNODES=8 NODE_RANK=<0..7> MASTER_ADDR=<NODE0_IP> \
  SHAPES="96" EXTRA_ARGS="--check-b0-parity --compare-ascendc" bash run_test.sh
```

> 若容器多网卡环境需要显式绑定通信网卡，可在命令前追加：`HCCL_SOCKET_IFNAME=<网卡名> GLOO_SOCKET_IFNAME=<网卡名>`。

### 4. 常用配置参数与产物说明

| 环境变量 / 参数 | 默认值 | 说明 |
| :--- | :--- | :--- |
| `NNODES` / `LOCAL_WORLD_SIZE` | `1` / `8` | 节点数与每节点卡数（`NNODES=1` 自动走单机非 URMA，`>=2` 自动开 E2 URMA） |
| `NODE_RANK` / `MASTER_ADDR` / `MASTER_PORT` | `0` / `127.0.0.1` / `29863` | 多机节点编号与 Node 0 通信地址（亦自动读取 `RUN_NODE_ID`） |
| `SHAPES` | `96` | 逗号分隔的运行期 `T` 列表，如 `"4,8,12,16,24,32,48,64,96,128"` |
| `MODE` | `rmsnorm` | `rmsnorm`（默认 GLM Decode 融合 RMSNorm）或 `sglang`（SGLang soft_clamp + post_scale） |
| `B3_MODE` | `auto` | `auto`（默认运行期自适应门控）、`off`（关闭 B3 退回 B0）、`force`（全 `T` 强制开启 B3） |
| `ROUTING` | `uniform` | `uniform`（均匀路由）或 `skew`（偏斜热专家路由） |
| `WARMUPS` / `TESTS` | `3` / `8` | 性能测试热身与重复次数 |
| `TILELANG_PATH` / `DEEP_GEMM_PATH` | `<系统默认>` | 可选覆盖 TileLang 或 DeepGEMM-Ascend 路径 |
| `EXTRA_ARGS` | `""` | 透传给 `test_mega_moe_stage4.py`（如 `--check-b0-parity`、`--compare-ascendc`、`--skip-bench`、`--prefill`、`--verify-fp32-all`） |

- **输出产物**（保存在 Node 0 的 `OUT_DIR`，默认 `./test_out/`）：
  - `test_summary.md`：Markdown 汇总表（Max/Mean/Min、MAD%、MFU%、BWU%、精度状态）
  - `test_results.csv` / `test_results.json`：结构化逐项数据
  - `test_node<rank>.log`：各节点完整运行日志
- **异常中断清理**（如多机运行中途退出，在各节点执行清理残留进程）：
  ```bash
  pkill -9 -f "test_mega_moe_stage4\.py|run_test\.sh|msprof" || true
  ```

---

## 七、精度、确定性与关键缺陷修复记录

### 1. 精度与确定性保证

- **比特级确定性**：64 卡双缓冲 Sentinel 多次运行 `det=0, nan=0, inf=0`；
- **B3 零精度漂移**：开启/关闭 `opt_b3_head_coop`（B3 vs B0）在 `RMSNorm` 与 `SGLang_GLM` 双模式下均满足 **100% bit-exact（`neq=0`）**；
- **FP32 参考对齐**：`RMSNorm` 路径与 `SGLang_GLM` 路径均已对齐纯 FP32 融合参考，单机 EP8 实测 **`cos = 1.000000`、`rel_l2 = 2.95e-5`（RMSNorm，误差降低 96×）** 与 **`cos = 1.000000`（SGLang）**。

### 2. 近期关键缺陷修复（已通过 EP8 专项复现 + EP64 真机验证）

#### 修复一：Combine Push MTE2 脏 L2 行丢失导致旧数据读取（`BUG-01`，commit `9628267`）
- **问题现象与根因**：在 `standalone_ops/mega_moe_stage4_comm.hpp` 的 `aiv1_advance_combine_push` 中，MTE Combine Push 路径（EP8 100%、Prefill 100%、EP64 本机同节点路由 12.5% 命中）读取 AIC 刚以 `NORMAL_FIRST_VICTIM` 写入 L2 脏行的 `kWs.routed.output` 时误用了 `asc_load_l2_cache_mode::NOTALLOC_DROP`。在 Ascend 950DT（DAV_3510）上，`NOTALLOC_DROP` 命中奇数 512B 脏 L2 行时会直接丢弃脏行且不回写 HBM，导致该次读穿透返回 HBM 中的陈旧垃圾数据。
- **修复措施**：将 `aiv1_advance_combine_push` 中的缓存模式改为 `asc_load_l2_cache_mode::NOTALLOC_KEEP`（与全文件其余 MTE2 读取保持一致，全文件 0 处 `NOTALLOC_DROP`）。
- **验证结果**：
  - **EP8 专项压力验证**（100% 命中该路径）：`r_out` 主动投毒 `100.0` 并刷穿 L2（Decode `T=96`）、16-Layer 连续流式不清空 `r_out`、Prefill `T=2048` Ring Buffer 绕回投毒全部通过（`det=0, nan=0, cos=0.999996, min_tok_cos=0.999993`）；
  - **EP64 真机验证**：精度 `det=0, nan=0, cos=0.999996`，性能零回退。

#### 修复二：SGLang 精度损失与 Combine Sentinel `-qNaN` 撞码（`BUG-15`，commit `b417227`）
- **问题现象与根因**：
  1. **`BUG-15a`（乘 `2.5×` 前多余 BF16 舍入）**：`vf_combine_reduce_sglang` 与 `combine_reduce_sentinel_vec` 将已在 FP32 累加的 `routed_sum` 先强转回 BF16 再乘 `kSGLangRoutedScale (2.5×)` 加 `shared_out`，在相消场景（如 `routed_f32=-1.00390625, shared=+2.5, R=2.5`）产生 100% 相对误差（输出 `0.0` vs 精确 `-0.009766`）。
  2. **`BUG-15b`（`sglang_quant=True` 硬裁顶削波）**：`tilelang_mega_moe_stage4.py` 在 `sglang_shared=True` 时关闭了 `+0x001FFFFF` UE8M0 向上进位并做 `±448.0` 硬截断，凡 1×32 块最大值落在 `[448·2^k, 512·2^k)` 区间均被平顶削波，最大误差达 `-12.49%`。
  3. **`BUG-15c`（`0xFFFF` 哨兵撞码 BF16 `-qNaN`）**：Combine 接收端原用 `0xFFFF`（`0xFFFFFFFFFFFFFFFF`）作为到达哨兵，但 `0xFFFF` 恰为 IEEE BF16 的 `-qNaN`；若任意专家输出 `-qNaN`，接收核会误判未到达并死等 60 秒直至 `__trap()` 超时。
- **修复措施**：
  1. 在 `vf_combine_reduce_sglang` 与 `combine_reduce_sentinel_vec` 两处移除中间 BF16 舍入，全程 FP32 完成 `* kSGLangRoutedScale + shared_out`，仅在最终输出写回时舍入一次；
  2. 在 `tilelang_mega_moe_stage4.py` 的 `sglang_shared` 分支关闭 `sglang_quant=True`，统一采用精确的 `+0x001FFFFF` UE8M0 向上进位量化（无硬裁顶）；
  3. 将 Combine Sentinel 切换为 BF16 `-sNaN`（`kCombineSentinelBF16 = 0xFF81u` / `kCombineSentinelU64 = 0xFF81FF81FF81FF81ull`，`init_workspace` 以 `int16(-127)` 初始化），与 Dispatch URMA 的 `0xFF`（`kDispatchSentinelU64`）哨兵解耦；全部 SIMD 哨兵检测改用 `asc_xor(v, 0xFF81) + asc_min + asc_reduce_min == 0` 精确匹配，彻底避免与任何 qNaN/有限值撞码。
- **验证结果**：
  - **EP8 专项 A/B 复现验证（BEFORE vs AFTER）**：
    - `15a` 相消反例（`NoSentinel` & `Sentinel`）：误差 `rel_l2` 从 `100.0%` 降至 **`0.0%`**（`act = -0.009766, cos = 1.000000`）；
    - `15b` 削波反例（`NoSentinel` & `Sentinel`）：误差 `rel_l2` 从 `12.50%`（`98.0` vs `112.0`）降至 **`0.0%`**（`112.0` vs `112.0`）；随机 SGLang Decode `rel_l2` 降低 **`10.3×`**（`6.72e-4 → 6.5e-5`）；
    - `15c` 撞码反例：向 Token 0 全部 7168 个 BF16 元素（含尾 8B）强制注入 `0xFFFF`（`-qNaN`），`RMSNorm Sentinel` 与 `SGLang Sentinel` 均在 `~0.5 ms` 内正常完成（**零卡死**），且同 batch 其余 token 精度不受影响（`nan=0, cos=0.999996 / 1.000000`）；8-Epoch 双 bank 交替复位全部通过。
  - **EP64 真机双模式复测（叠加 `BUG-01 + BUG-15` 最新主线，`T=96, B3=auto, warmups=3, tests=8`）**：

| Mode | Max (us) | Mean (us) | Min (us) | MAD% | MFU% | BWU% | Accuracy / Det |
| :--- |---:|---:|---:|---:|---:|---:|:---|
| `RMSNorm` (`has_rms_norm=True`) | **204.82** | 201.46 | 196.17 | 74.1% | 64.43% | 47.12% | `det=0 nan=0 cos=0.999996` |
| `SGLang_GLM` (`post_scale=2.5, soft_clamp=True`) | **205.84** | 201.83 | 196.43 | 74.2% | 64.11% | 46.89% | `det=0 nan=0 cos=1.000000` |

#### 修复三：整网精度与鲁棒性专项加固（`R-01 / R-02 / R-03 / R-04 / R-08`）
- **修复内容**：
  1. **`R-01`（Dispatch URMA 哨兵防撞码）**：将 `kDispatchSentinelU64` 由全 `0xFF`（`0xFFFFFFFFFFFFFFFF`）切换为交替 FP8 `+NaN/-NaN` 非对称魔数 `0xFF7FFF7FFF7FFF7F`（`init_workspace` 以 `int16(-129)` 初始化），消除上游全 `0xFF`（FP8 `-NaN` 或 UE8M0 NaN scale）触发的 60 秒卡死风险。
  2. **`R-02`（`topk_idx` 越界保护 + `T <= cap` 校验）**：`build_metadata_vf` 与 `aiv1_launch_dispatch_urma` 统一按完整 64-bit 读取 `topk_idx`，将任意 `< 0` 或 `>= E` 脏路由统一归一化为 `~0u`（杜绝 Combine 死等）；Host 侧入口增加 `0 <= num_tokens <= num_max_tokens_per_rank` 断言。
  3. **`R-03`（Hard-Clamp Gate 下界保护 + Soft-Clamp 参数校验）**：`soft_clamp=False` 分支为 gate 增加下界限幅 `-80.0`（杜绝 `g < -88.72` 导致 `exp(-g)=+Inf` 或 `-Inf/+Inf → NaN` 传染 1×32 MXFP8 块缩放）；`soft_clamp=True` 入口强制拦截 `+inf / NaN / <= 0` 非法 `activation_clamp`。
  4. **`R-04`（全路径 RMSNorm 消除多余中间 BF16 舍入）**：在 `combine_reduce_rms_sentinel_f32_vec`、`vf_finalize_shared_and_rms_norm_f32`、`vf_combine_reduce<true>` + `vf_rms_norm`（原地 FP32→BF16）与 `vf_combine_reduce_rms_sentinel` 全部 4 条 RMSNorm Combine 路径上移除多余的中间 `FP32→BF16→FP32` 舍入，全程 FP32 累加求 `square_sum` 并完成归一化后仅做最后一次 BF16 舍入。
  5. **`R-08`（Workspace 布局复用与 URMA 缓存生命周期防护）**：`Stage4WorkspaceLayout` 增加布局指纹注册表，防止不同 `cap/E/dispatch_urma/use_sentinel` 编译实例复用同一 `ws_u8` 而忘调 `init_workspace`；`UrmaChannelManager` 增加代数追踪，拦截已销毁句柄并在同地址重建时自动清零 `urma_jetty_cache`。
- **单机 EP8 真机回归结果（`195.121.26.10`，12 变体含 EP64 URMA+E2+B3 全部编译通过，`ALL_PASS=True`）**：
  - `R-01`：`dispatch_urma_recv` 100% 初始化为 `0xFF7FFF7FFF7FFF7F`（不含全 `0xFF`），设备端常量对齐；
  - `R-02`：注入 `-2 / E / E+100 / (1<<33) / -(1<<40)` 越界路由在 `Decode RMSNorm Sent` / `Decode SGLang Sent` / `Prefill RMSNorm` 下均与 `-1` 基准 **`neq=0, nan=0`**，无卡死；`T > cap` 与 `T < 0` 入口立即拦截；
  - `R-03`：强制构造 L1 Gate 通道 `-Inf`（同 32 通道块其余 31 通道正常），`nan=0, cos=1.000000, rel_l2=0.0`；`soft_clamp=True` 传 `inf / 0 / -7 / nan` 全部立即拦截；
  - `R-04`：全 3 条 RMSNorm 路径精度提升 **96×**（`Decode Sent` / `Decode MTE` / `Prefill` 均由 `cos=0.999996, rel_l2=2.8361e-3` 提升至 **`cos=1.000000, rel_l2=2.9539e-5, det=0, nan=0`**）；`SGLang` 保持 `cos=1.000000, det=0, nan=0`；跨轮异构 `T=0` 序列（`96 → 0/48 → 64`）保持 `cos=1.000000, rel_l2=2.9539e-5, nan=0`；
  - `R-08`：`cap=64` vs `cap=96` 复用 `ws_u8` 立即拦截、重调 `init_workspace` 恢复正常；URMA 销毁拦截与同地址重建自动清 `urma_jetty_cache` 均通过。

---

## 八、64 卡 EP64 实测性能结果

- **测试配置**：8 机 × 8 卡（EP64，`32 AIC / 64 AIV`），`E=576 (E_local=9), K=8, SH=1, H=7168, I=3072`，`has_rms_norm=True`，`routing=uniform`，`warmups=5, tests=16`。
- **Roofline 口径**（`tilelang-harness` `ascend950dt-32`）：`Peak_MXFP8 = 865 TFLOPS`，`HBM_BW = 4000 GB/s`，`Ridge = 216.25 FLOP/B`；`MFU%` 与 `BWU%` 均按 64 卡最慢卡（`Max us`）口径计算。
- **自适应最优配置说明**：下表按当前默认运行期自适应门控策略展示每个 Shape 的最优实测数据（`T ∈ [48, 64, 96]` 自动启用 `16:48` B3；`T ≤ 32` 与 `T = 128` 自动旁路 `16:48` 仅保留 `32:32` 路径）。全部 10 组 Shape 均验证 **`det=0, nan=0, neqB0=0, neqAC=0`**（100% 比特级一致）。

| T | (B, s) | Bound (AI) | 最优生效路径 | Max (us) | Mean (us) | Min (us) | R0 MAD% | MFU% | BWU% | vs E2_B0 | 同集群 AscendC (MTE*) |
|---:|:---|:---|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 | B1×S4 | mem (12) | `E2 (32:32)` | **146.33** | 143.07 | 138.29 | 42.2% | 3.76% | 65.62% | 0.00 us | 161.28 us |
| 8 | B1×S8 / B2×S4 | mem (25) | `E2 (32:32)` | **150.11** | 146.83 | 142.28 | 41.2% | 7.33% | 63.98% | 0.00 us | 165.08 us |
| 12 | B2×S6 | mem (37) | `E2 (32:32)` | **151.09** | 148.20 | 144.10 | 42.8% | 10.92% | 63.58% | 0.00 us | 166.68 us |
| 16 | B2×S8 / B4×S4 | mem (50) | `E2 (32:32)` | **152.56** | 148.81 | 144.21 | 41.8% | 14.42% | 62.98% | 0.00 us | 167.60 us |
| 24 | B4×S6 | mem (74) | `E2 (32:32)` | **154.89** | 151.60 | 147.42 | 49.8% | 21.30% | 62.06% | 0.00 us | 171.23 us |
| 32 | B4×S8 / B8×S4 | mem (99) | `E2 (32:32)` | **158.05** | 155.14 | 150.39 | 51.5% | 27.83% | 60.85% | 0.00 us | 175.91 us |
| 48 | B8×S6 | mem (148) | `E2 + B3 (16:48)` | **163.76** | 160.52 | 155.61 | 61.8% | 40.29% | 58.78% | **-1.15 us** | 197.63 us |
| 64 | B8×S8 / B16×S4 | mem (197) | `E2 + B3 (16:48)` | **173.69** | 170.36 | 165.92 | 68.4% | 50.65% | 55.47% | **-2.88 us** | 225.54 us |
| 96 | B16×S6 | com (296) | `E2 + B3 (16:48)` | **204.44** | 200.79 | 195.40 | 74.5% | 64.55% | 47.21% | **-5.02 us** | 291.94 us |
| 128 | B16×S8 | com (394) | `E2 (32:32)` | **255.91** | 252.70 | 248.06 | 73.5% | 68.76% | 37.78% | 0.00 us | 353.50 us |

> \* 注：
> 1. 上表最后一列同集群实测 `AscendC` 基线当前实际走的是 MTE Combine 路径（URMA 路径待后续环境配置就绪后补测）；作为参考，历史 B09 集群 `AscendC URMA` 在 `T=96` 实测为 `220.83 us max / 212.07 us mean`，当前 `E2 + B3`（`204.44 us max / 200.79 us mean`）领先约 **`16.4 us`（max）**。
> 2. 上表中 `T ≤ 32` 与 `T = 128` 展示的是已实测的 `E2_B0 (32:32)` 实测值；运行期自适应门控代码在 `T ≤ 36` 与 `T > 108` 下额外保留了 `Scalar kDispatched`（B1），预期与 `E2_B0` 持平或进一步小幅优于 `E2_B0`（如 `T=8` 实测 `B3` 已降至 `149.14 us`）。

---

## 十、EPLB 冗余专家（`E_local = 10 / 11`）与 36-AIC 算力卡支持

在同步上游 `45dd39b`（含 `BUG-01 NOTALLOC_KEEP`、`BUG-15` 与 `R-01~R-08`）基础上，本分支新增对 **每卡 1–2 个冗余专家（EP64 下 `E = 640 / 704`）** 与 **36-AIC 计算卡（`num_ai_cores = 36`，72 AIV，2×18 Locality Domains）** 的完整支持：

1. **修复 3 处非 2 次幂位遮罩缺陷**（`standalone_ops/mega_moe_stage4_comm.hpp`）：
   - `combine_reduce_sentinel_vec`（SGLang half-tail）、`combine_reduce_vec`（非 Sentinel half-tail）与 `reset_reduce` 中的 `aiv_idx & (kNumAIVs / 2u - 1u)` 在 `num_ai_cores = 20 / 24 / 28 / 36` 等非 2 次幂核数下会失效（如 36-AIC 时 `35 = 0b100011`），统一改为无除法精确分支 `(aiv_idx < kNumAICores) ? aiv_idx : (aiv_idx - kNumAICores)`。
2. **全链路参数化 `num_ai_cores`（要求 `num_ai_cores >= 4` 且为 4 的倍数）**：
   - `mega_moe_stage4_comm.hpp` 支持 `TL_S4_NUM_AI_CORES` 编译宏与 `static_assert(kNumAICores % 4u == 0u)`（保证 2 Locality Domains、4 Progress Shards、2-Lane URMA `1:3` 映射与 8-Shard Hybrid Reduce 全数整除），并新增 `E % R == 0`、`E <= 1024` 静态断言。
   - `Stage4WorkspaceLayout`、`build_mega_moe_stage4(..., num_ai_cores=36)`、`T.Kernel(num_ai_cores)`、`urma_rows((num_ai_cores,))`、`trace_bytes = aligned(num_ai_cores * 128, 512)`（36-AIC 为 `4608 B`）、`prof_num_blocks`、`layout_signature` 与 `_Stage4KernelWrapper._jetty_cache_end` 全链路同步参数化。
   - B3 协同 AIV0 默认值改为 `min(num_ai_cores // 2, max(0, num_ai_cores - E_local))`（32-AIC 维持 16，36-AIC 自动启用 18 核 = Domain 1 全域，且永不与 `core 0..E_local-1` 元数据核冲突）。
3. **验证与使用方式**（`test_eplb_and_36aic.py` & `test_mega_moe_stage4.py --num-ai-cores 36 --num-experts 640`）：
   - **离线 36-AIC EP64 编译验证**：8/8 生产配置（`E=576/640/704`、RMSNorm/SGLang、URMA+E2+B3、Trace/InstProf、Prefill `cap=2048`）全部通过 `Target("ascend")` 编译与静态断言。
   - **32-AIC 实卡非 2 次冪核数精度验证（`lab950-10` EP8）**：36/36 全数 PASS（`C ∈ {20, 24, 28, 32} × E_local ∈ {9, 10, 11}`，覆盖全部 SGLang half-tail、空冗余专家、越界路由、5-step 连续无重置及 AscendC 对标；全部 `det=0, nan=0, neq_vs_32=0, cos=1.000000`）。
   - **注意**：切勿在 32-AIC 硬件上直接 launch `num_ai_cores = 36` 的持久化 kernel（核间协作栅栏会死锁）；`num_ai_cores = 36` 实卡执行待 36-AIC 硬件就绪后运行 `test_mega_moe_stage4.py --num-ai-cores 36 --num-experts 640`（或 `704`）。
4. **MegaGate + Mega-MoE 单冗余专家动态连续调度闭环测试**（`test_eplb_chain.py` / `run_eplb_chain.sh`，内置 `megagate_unified/`）：
   - 串接 `bf16_mega_gate (ids_dtype="int64", routed_scaling_factor=2.5) → mega-moe (E_local=10, RMSNorm) → cum_stats 原子热点收集 → 贪心 EPLB 动态更新 to_physical_map / logical_count 与副本权重 → 无 Workspace 重置连续调度`，并在 `uniform` 与 `hotspot` 场景下分别输出 `MegaGate (decode + physical_map)`、**`Mega-MoE` 自身独立耗时与时间差（Δ vs E9 / Δ vs PreEPLB）**、`KernelSum` 与 `E2E Event` 耗时。
   - **单机 8 卡（EP8, 32-AIC）**：`bash run_eplb_chain.sh`
   - **8 机 64 卡（EP64, 32-AIC, URMA+E2+B3）**：
     ```bash
     # 可选：离线 CPU 预编译 Mega-MoE E=576 & E=640（不占卡）
     NNODES=8 bash run_eplb_chain.sh --precompile
     # 8 台节点同时执行（NODE_RANK=0..7）
     NNODES=8 NODE_RANK=$RUN_NODE_ID MASTER_ADDR=<NODE0_IP> bash run_eplb_chain.sh
     ```


