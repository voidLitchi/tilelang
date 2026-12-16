# TileLang Ascend Mega-MoE Stage 4 程式碼解讀與算子流程圖（Prefill & Decode）

> **對應原始碼**：
> - [tilelang_mega_moe_stage4.py](file:///D:/code/tilelang/tilelang-dev-worktree/mega-moe/examples/ascend/mega_moe/tilelang_mega_moe_stage4.py)
> - [mega_moe_stage4_comm.hpp](file:///D:/code/tilelang/tilelang-dev-worktree/mega-moe/examples/ascend/mega_moe/standalone_ops/mega_moe_stage4_comm.hpp)
> - [stage4_8card_smoke_and_bench.py](file:///D:/code/tilelang/tilelang-dev-worktree/mega-moe/examples/ascend/mega_moe/stage4_8card_smoke_and_bench.py)

---

## 一、架構總覽與 Prefill vs Decode 核心差異

Stage 4 將整個跨卡 MoE（`Dispatch + Shared FFN + Routed FFN + Combine + RMSNorm`）融合為**單一持久化 `T.Kernel(32)`（32 AIC + 64 AIV，`1 launch / rank`）**，關閉自動排程（`tl.enable_auto_schedule=False`），改由顯式硬體事件旗標（`MTE1_MTE2` / `MTE2_MTE1` / `M_MTE1` / 跨核 `PIPE_MTE1`/`PIPE_MTE3`/`PIPE_FIX`）與 2-Domain `take_linear_task` 無波次屏障調度器驅動。

由於 **Prefill（`low_latency=False`）**（計算密集、大 Batch）與 **Decode（`low_latency=True`）**（延遲/頻寬敏感、小 Batch `T ≤ 4096`）在元資料握手、Dispatch Pull 啟動時機、AIV0 UB 流水、SharedLinear2 排程順序及 Combine 完成廣播等 6 個關鍵環節差異顯著，故分別繪製兩幅完整計算單元級流程圖：

| 維度 | Prefill (`TL_S4_LOW_LATENCY == 0`) | Decode (`TL_S4_LOW_LATENCY == 1`, `T ≤ 4096`) |
| :--- | :--- | :--- |
| **Phase 0 元資料寫入順序** | 先寫遠端 `src_token_metadata` → `threadfence` → 再寫遠端 `expert_recv_count`（保證拉取時元資料已就緒） | **先發 `expert_recv_count`** → 再流式寫入帶 `bit31` (`kRecordArrivalBit`) 的固定步長 `fast_src_metadata` |
| **反向 `token_dst_metadata` 廣播** | 啟用（將每個 token 映射的 `pool_m_block_idx` 遠端寫回源卡，支援 16-block 流式 Combine Reduce） | **跳過**（源卡僅寫入哨兵 `dst_rank << 24 \| 0xffffff`，省去全量反向寫入延遲） |
| **AIV1 Dispatch Pull 策略** | 等 `metadata_ready == 2` 後每次拉 **2 行**（`NORMAL_LAST_VICTIM`），與計算交錯 | **搶跑 1st Wave**（僅需單專家 `metadata_ready >= 1`），每次 burst 拉 **8 行**並輪詢/清除 `bit31`（`NOTALLOC_KEEP`），同時暫緩 SharedL1 Epilogue 至首波拉完 |
| **2-Domain 任務排程順序** | `SharedL1` → `SharedL2` → 交錯 `Routed L1/L2`（L1 前瞻 `16` 任務） | `SharedL1` → 交錯 `Routed L1/L2`（L1 前瞻 `2 * N1_local`）→ **`SharedL2` 後置至全部 Routed 完成後**（與 Combine 通訊重疊） |
| **AIV0 UB 佈局與解量化** | `[0..128K)` 4-stage FP4 + `[128K..192K)` **1-stage NZ** + `[192K..256K)` 留給 **Early Combine Reduce**（每 K-block 穿插 1 步） | 滿血 256 KiB：`[0..128K)` **4-stage FP4** + `[128K..256K)` **2-stage NZ**，取消 K-loop 內 early reduce |
| **AIC Cube 主迴圈形狀** | 主走滿塊 `MAD_M=256, MAD_K=128`（2 K 子步）；尾塊 `valid_m ≤ 128` 自動走 `M128×K256` 快路徑 | 主走**無分支 `MAD_M=128, MAD_K=256`**（1 K 子步，基址算術偏移零分支） |
| **Phase 3 Combine 推送與完成同步** | 2 行/步、3-stage UB Push；每 **16 M-blocks** 發佈 `kCombineSent` 並單調更新 `combine_ready_prefix`；AIV0/AIV1 邊算邊做 Early Reduce | 1 行/步、**~7-stage 全空閒 UB Push**；所有 AIV1 推完經 `kCombinePushRetiredID` 一次性向全體 peer 廣播 **`~0ull` 哨兵**，集中執行 Final Reduce + 常駐權重 RMSNorm |

---

## 二、圖 1：Stage 4 Prefill（`low_latency=False`）算子流程圖

- **已渲染高解析度圖片**：[mega_moe_stage4_prefill.png](file:///D:/code/tilelang/docs/mega_moe/mega_moe_stage4_prefill.png)
- **Mermaid 原始碼檔**：[mega_moe_stage4_prefill.mmd](file:///D:/code/tilelang/docs/mega_moe/mega_moe_stage4_prefill.mmd)

```mermaid
%%{init: {
  'theme': 'base',
  'themeVariables': {
    'fontFamily': 'Arial, Helvetica, sans-serif',
    'fontSize': '13px',
    'lineColor': '#64748B'
  },
  'flowchart': {
    'curve': 'basis',
    'htmlLabels': false,
    'wrappingWidth': 420,
    'nodeSpacing': 28,
    'rankSpacing': 32,
    'padding': 16
  }
}}%%
flowchart TB
    classDef io fill:#FFFFFF,stroke:#64748B,color:#0F172A,stroke-width:1.4px
    classDef data fill:#FFFFFF,stroke:#94A3B8,color:#1E293B,stroke-width:1.2px
    classDef aic fill:#FEF3C7,stroke:#D97706,color:#78350F,stroke-width:1.6px
    classDef aiv fill:#DBEAFE,stroke:#2563EB,color:#1E3A8A,stroke-width:1.5px
    classDef comm fill:#FEE2E2,stroke:#DC2626,color:#7F1D1D,stroke-width:1.5px

    subgraph LEGEND["Legend · Stage 4 Prefill (low_latency=False, 32 AIC + 64 AIV, 1 Launch/Rank)"]
        direction LR
        L_AIC["AIC · Cube Compute Unit"]:::aic
        L_AIV["AIV · Vector / SIMT Compute"]:::aiv
        L_COMM["AIV COMM · UBMEM Remote R/W"]:::comm
        L_DATA["Buffer / Weight / Progress"]:::data
    end

    subgraph INPUT["INPUT · per source Rank"]
        direction LR
        IN_ROUTE["Router / TopK (outside Mega-MoE)<br/>topk_idx [T, K] INT64<br/>topk_weights [T, K] FP32"]:::io
        IN_ACT["Original Local Tokens · SymmBuffer<br/>in_x [T, H] FP8 E4M3FN<br/>in_x_sf [T, H/64] UINT16 (Row-Major)"]:::io
    end

    subgraph P0["0 · Dispatch & Metadata (Prefill) · AIV0 SIMT-512 + AIV1 Comm"]
        P0_CNT["AIV0 SIMT-512 · Route Count & Index Staging<br/>expert_token_topk_idx [E, slots] UINT32<br/>local ub_expert_send_count [E] UINT32"]:::aiv
        P0_META_STORE["AIV0 COMM · Peer Metadata Store (Meta → Fence → Count)<br/>remote src_token_metadata [E_local, W·slots] UINT64<br/>remote expert_recv_count [W, E_local] UINT32"]:::comm
        P0_PREFIX["AIV0 SIMT-512 · Expert Count Prefix Sum & Stride<br/>expert_src_m_end [E_local, W] UINT32 · stride [E_local] UINT32<br/>routed_m_block_count [1] UINT32 · cum_stats [E_local] INT32"]:::aiv
        P0_REV_META["AIV0 COMM · Reverse Dest Metadata Broadcast (Prefill)<br/>remote token_dst_metadata [T, K] UINT32<br/>packs (dst_rank, pool_m_block_idx) for streaming combine"]:::comm
        P0_PULL["AIV1 COMM · Dispatch Pull (2 rows/tick, 3-stage UB)<br/>Remote UBMEM load in_x + in_x_sf → local Ring<br/>routed.topk_weights [M_pool] FP32 · src_metadata [M_pool] UINT32"]:::comm
        P0_RING["Routed Linear1 Ring · GM (48 M-blocks)<br/>r_l1_x [R_rows, H] FP8 · r_l1_sf [R_rows, H/64] UINT16"]:::data
        P0_PROG["Publish kDispatched (4-shard MTE3 Atomic)<br/>progress.blocks [4, M_max_blk, 4] UINT32"]:::data

        P0_CNT --> P0_META_STORE --> P0_PREFIX --> P0_REV_META --> P0_PULL --> P0_RING --> P0_PROG
    end

    subgraph P12["1-2 · Persistent MixedKernel · SharedL1 → SharedL2 → Interleaved Routed L1/L2 (16-blk Lookahead)"]
        direction LR

        subgraph P2["2 · Routed Expert · Grouped M-Blocks + 48-Block Ring Reuse"]
            W_R1["Routed W1 + SF (Offline Interleaved NZ)<br/>w1_nz [E_local·I/128, 256, H/2] INT8 (Packed FP4)<br/>w1_sf [E_local·I/128, H/64, 256] UINT16 (+6 exp)"]:::data
            R_DQ1["AIV0 · FP4 Unpack → FP8 NZ (4-FP4 + 1-NZ UB)<br/>UB→L1B tiles [256, 256] FP8 (3-stage L1B)<br/>UB [192K..256K) reserved for early reduce"]:::aiv
            R_G1["AIC · Grouped GEMM1 (MXFP8, Dual-Shape M256/M128)<br/>FP8 × FP8 → L0C FP32 → FIX → AIV1 UB<br/>output [M_r, 2·I] BF16 (logical; ub_accum [2, 128, 256])"]:::aic
            R_CLAMP["AIV1 · Clamp (Gate & Up)<br/>output [M_r, 2·I] FP32 (in UB)"]:::aiv
            R_SWIGLU["AIV1 · SwiGLU Activation<br/>output [M_r, I] FP32 (in UB)"]:::aiv
            R_MUL["AIV1 · Route Weight Multiply<br/>weights [M_r] FP32 → output [M_r, I] FP32 (in UB)"]:::aiv
            R_QUANT["AIV1 · 1×32 MXFP8 Quant + UE8M0 SF<br/>Ring r_l2_x [R_rows, I] FP8 (logical [M_r, I])<br/>Ring r_l2_sf [R_blks, I/64, 256] UINT16"]:::aiv
            R_P1["Publish kLinear1Ready<br/>4-shard progress UINT32 / M-block"]:::data

            W_R2["Routed W2 + SF (Offline NZ)<br/>w2_nz [E_local·H/256, 256, I/2] INT8 (Packed FP4)<br/>w2_sf [E_local·H/256, I/64, 256] UINT16 (+6 exp)"]:::data
            R_DQ2["AIV0 · FP4 Unpack → FP8 NZ (W2)<br/>UB→L1B tiles [256, 256] FP8 (3-stage L1B)"]:::aiv
            R_G2["AIC · Grouped GEMM2 (MXFP8, Dual-Shape M256/M128)<br/>FP8 × FP8 → L0C FP32 → FIX → GM Ring<br/>output [M_r, H] BF16 (r_out [R_rows, H])"]:::aic
            R_P2["AIV1 · Linear2 Store Complete<br/>Publish kLinear2Ready · UINT32 / M-block"]:::data
            R_OUT_RING["Routed Output Ring · GM<br/>r_out [R_rows, H] BF16"]:::data

            W_R1 --> R_DQ1 --> R_G1 --> R_CLAMP --> R_SWIGLU --> R_MUL --> R_QUANT --> R_P1
            W_R2 --> R_DQ2 --> R_G2
            R_QUANT --> R_G2
            R_P1 -.-> R_G2
            R_G2 --> R_P2 --> R_OUT_RING
        end

        subgraph P1["1 · Shared Expert · Local Path (No Cross-Rank Dispatch)"]
            W_SH1["Shared W1 + SF (Interleaved NZ)<br/>sh_w1_nz [SI/128, 256, H] FP8<br/>sh_w1_sf [SI/128, H/64, 256] UINT16"]:::data
            SH_G1["AIC · Shared GEMM1 (FP8 × FP8 MX)<br/>L0C FP32 → FIX → AIV1 ub_accum<br/>output [T, 2·SI] BF16 (logical)"]:::aic
            SH_CLAMP["AIV1 · Clamp (Gate & Up)<br/>output [T, 2·SI] FP32 (in UB)"]:::aiv
            SH_SWIGLU["AIV1 · SwiGLU Activation<br/>output [T, SI] FP32 (in UB)"]:::aiv
            SH_QUANT["AIV1 · 1×32 MXFP8 Quant + UE8M0 SF<br/>sh_l2_x [T_pad, SI] FP8<br/>sh_l2_sf [M_sh_blk, SI/64, 256] UINT16"]:::aiv
            W_SH2["Shared W2 + SF (NZ)<br/>sh_w2_nz [H/256, 256, SI] FP8<br/>sh_w2_sf [H/256, SI/64, 256] UINT16"]:::data
            SH_G2["AIC · Shared GEMM2 (FP8 × FP8 MX)<br/>L0C FP32 → FIX → GM combine_input[K]<br/>output sh_out [T, H] BF16"]:::aic
            SH_SLOT["Local Shared Combine Slot + kLinear2Ready<br/>combine_input[K, 0:T, 0:H] BF16"]:::data

            W_SH1 --> SH_G1 --> SH_CLAMP --> SH_SWIGLU --> SH_QUANT --> SH_G2
            W_SH2 --> SH_G2 --> SH_SLOT
        end
    end

    subgraph P3["3 · Combine & Epilogue (Prefill) · Streaming 16-Block Prefix + Early/Final Reduce"]
        C_PUSH["AIV1 COMM · Combine Push (2 rows/tick, 3-stage UB)<br/>Read r_out [H] BF16 → UBMEM Remote Store<br/>per route [H] BF16 → dst_rank combine_input[k, tok]"]:::comm
        C_PREFIX["AIV1 COMM · Streaming Completion Prefix (every 16 M-blks)<br/>Publish kCombineSent → remote combine_ready_prefix [W] UINT64"]:::comm
        C_IN["Origin Rank · Combine Input GM (SymmBuffer)<br/>combine_input [K+1, T, H] BF16 (K routed + 1 shared)"]:::data
        C_RED["AIV0 + AIV1 · Early Streaming + Final Combine Reduce<br/>Interleaved in AIV0 K-loop & AIV1 tick + final pass<br/>FP32 sum of valid K+1 → [T, H] BF16 + sq_sum [64] FP32"]:::aiv
        W_RMS["RMSNorm Weight<br/>rms_weight [H] BF16"]:::data
        C_RMS["AIV0 + AIV1 · Optional RMSNorm + Cast + Store<br/>RMS over H (eps) × rms_weight → output [T, H] BF16"]:::aiv
        C_CLEAN["AIC · Cleanup & Epoch Retirement<br/>Zero progress/prefix/count · publish retired.epoch UINT64"]:::data

        C_PUSH --> C_PREFIX
        C_PUSH --> C_IN
        C_PREFIX -.-> C_RED
        C_IN --> C_RED
        C_RED --> C_RMS
        W_RMS --> C_RMS
        C_RMS -.-> C_CLEAN
    end

    OUT_FINAL["Mega-MoE Output (per Rank)<br/>output [T, H] BF16 · cum_stats [E_local] INT32"]:::io

    IN_ROUTE --> P0_CNT
    IN_ACT --> P0_PULL
    IN_ACT --> SH_G1
    P0_RING --> R_G1
    P0_PROG -.-> R_G1
    P0_PULL -.-> R_MUL
    P0_REV_META -.-> C_RED
    R_OUT_RING --> C_PUSH
    SH_SLOT --> C_IN
    C_RMS --> OUT_FINAL

    style LEGEND fill:#F8FAFC,stroke:#CBD5E1,color:#334155
    style INPUT fill:#F8FAFC,stroke:#94A3B8,color:#1E293B
    style P0 fill:#FFF5F5,stroke:#F87171,color:#991B1B
    style P12 fill:#F8FAFC,stroke:#94A3B8,color:#1E293B
    style P2 fill:#FFFBEB,stroke:#F59E0B,color:#92400E
    style P1 fill:#EFF6FF,stroke:#60A5FA,color:#1E40AF
    style P3 fill:#FFF5F5,stroke:#F87171,color:#991B1B
```

---

## 三、圖 2：Stage 4 Decode（`low_latency=True`）算子流程圖

- **已渲染高解析度圖片**：[mega_moe_stage4_decode.png](file:///D:/code/tilelang/docs/mega_moe/mega_moe_stage4_decode.png)
- **Mermaid 原始碼檔**：[mega_moe_stage4_decode.mmd](file:///D:/code/tilelang/docs/mega_moe/mega_moe_stage4_decode.mmd)

```mermaid
%%{init: {
  'theme': 'base',
  'themeVariables': {
    'fontFamily': 'Arial, Helvetica, sans-serif',
    'fontSize': '13px',
    'lineColor': '#64748B'
  },
  'flowchart': {
    'curve': 'basis',
    'htmlLabels': false,
    'wrappingWidth': 420,
    'nodeSpacing': 28,
    'rankSpacing': 32,
    'padding': 16
  }
}}%%
flowchart TB
    classDef io fill:#FFFFFF,stroke:#64748B,color:#0F172A,stroke-width:1.4px
    classDef data fill:#FFFFFF,stroke:#94A3B8,color:#1E293B,stroke-width:1.2px
    classDef aic fill:#FEF3C7,stroke:#D97706,color:#78350F,stroke-width:1.6px
    classDef aiv fill:#DBEAFE,stroke:#2563EB,color:#1E3A8A,stroke-width:1.5px
    classDef comm fill:#FEE2E2,stroke:#DC2626,color:#7F1D1D,stroke-width:1.5px

    subgraph LEGEND["Legend · Stage 4 Decode (low_latency=True, T ≤ 4096, 32 AIC + 64 AIV, 1 Launch/Rank)"]
        direction LR
        L_AIC["AIC · Cube Compute Unit"]:::aic
        L_AIV["AIV · Vector / SIMT Compute"]:::aiv
        L_COMM["AIV COMM · UBMEM Remote R/W"]:::comm
        L_DATA["Buffer / Weight / Progress"]:::data
    end

    subgraph INPUT["INPUT · per source Rank (Decode Small-Batch)"]
        direction LR
        IN_ROUTE["Router / TopK (outside Mega-MoE)<br/>topk_idx [T, K] INT64<br/>topk_weights [T, K] FP32"]:::io
        IN_ACT["Original Local Tokens · SymmBuffer<br/>in_x [T, H] FP8 E4M3FN<br/>in_x_sf [T, H/64] UINT16 (Row-Major)"]:::io
    end

    subgraph P0["0 · Fast Dispatch & Metadata (Decode) · Eager Count + Arrival-Bit Burst Pull"]
        P0_CNT["AIV0 SIMT-512 · Route Count & Index Staging<br/>expert_token_topk_idx [E, slots] UINT32<br/>token_dst_metadata [T, K] UINT32 = (dst_rank, 0xffffff)"]:::aiv
        P0_COUNT_FIRST["AIV0 COMM · Eager Recv-Count Push FIRST<br/>remote expert_recv_count [W, E_local] UINT32<br/>sent BEFORE token records to overlap pull startup"]:::comm
        P0_FAST_META["AIV0 COMM · Fast Metadata Store (Per-Record Arrival Bit)<br/>remote fast_src_metadata [E_local, W·4096] UINT64<br/>packs (weight_bits, bit31=arrived, token_topk_idx)"]:::comm
        P0_PREFIX["AIV0 SIMT-512 · Prefix Sum Only (No Reverse Broadcast)<br/>expert_src_m_end [E_local, W] UINT32 · stride [E_local] UINT32<br/>Early per-core metadata_ready = kMetadataPrefixesReady(1)"]:::aiv
        P0_PULL["AIV1 COMM · Early Burst Dispatch Pull (8 rows/tick, 3-stage UB)<br/>Starts 1st Wave early · polls bit31 & clears · NOTALLOC_KEEP<br/>routed.topk_weights [M_pool] FP32 · src_metadata [M_pool] UINT32"]:::comm
        P0_RING["Routed Linear1 Ring · GM (48 M-blocks)<br/>r_l1_x [R_rows, H] FP8 · r_l1_sf [R_rows, H/64] UINT16"]:::data
        P0_PROG["Publish kDispatched (4-shard MTE3 Atomic)<br/>progress.blocks [4, M_max_blk, 4] UINT32"]:::data

        P0_CNT --> P0_COUNT_FIRST --> P0_FAST_META
        P0_COUNT_FIRST --> P0_PREFIX --> P0_PULL --> P0_RING --> P0_PROG
        P0_FAST_META -.-> P0_PULL
    end

    subgraph P12["1-2 · Persistent MixedKernel (Decode) · SharedL1 → Routed L1/L2 (2·N1 Lookahead) → Deferred SharedL2"]
        direction LR

        subgraph P2["2 · Routed Expert · Full 256K AIV0 Pipe + Branchless AIC M128 Fast Path"]
            W_R1["Routed W1 + SF (Offline Interleaved NZ)<br/>w1_nz [E_local·I/128, 256, H/2] INT8 (Packed FP4)<br/>w1_sf [E_local·I/128, H/64, 256] UINT16 (+6 exp)"]:::data
            R_DQ1["AIV0 · Full 256K UB FP4→FP8 NZ (4-FP4 + 2-NZ)<br/>[0..128K) 4×32K FP4 + [128K..256K) 2×64K NZ<br/>UB→L1B tiles [256, 256] FP8 (No early reduce)"]:::aiv
            R_G1["AIC · Grouped GEMM1 (Branchless M128×K256 Fast Path)<br/>valid_m ≤ 128: 1 K-substep, 0-branch stage offset<br/>output [M_r, 2·I] BF16 → AIV1 ub_accum [1, 128, 256]"]:::aic
            R_CLAMP["AIV1 · Clamp (Gate & Up)<br/>output [M_r, 2·I] FP32 (in UB)"]:::aiv
            R_SWIGLU["AIV1 · SwiGLU Activation<br/>output [M_r, I] FP32 (in UB)"]:::aiv
            R_MUL["AIV1 · Route Weight Multiply<br/>weights [M_r] FP32 → output [M_r, I] FP32 (in UB)"]:::aiv
            R_QUANT["AIV1 · 1×32 MXFP8 Quant + UE8M0 SF<br/>Ring r_l2_x [R_rows, I] FP8 (logical [M_r, I])<br/>Ring r_l2_sf [R_blks, I/64, 256] UINT16"]:::aiv
            R_P1["Publish kLinear1Ready<br/>4-shard progress UINT32 / M-block"]:::data

            W_R2["Routed W2 + SF (Offline NZ)<br/>w2_nz [E_local·H/256, 256, I/2] INT8 (Packed FP4)<br/>w2_sf [E_local·H/256, I/64, 256] UINT16 (+6 exp)"]:::data
            R_DQ2["AIV0 · Full 256K UB FP4→FP8 NZ (W2)<br/>4-stage FP4 + 2-stage NZ → L1B [256, 256] FP8"]:::aiv
            R_G2["AIC · Grouped GEMM2 (Branchless M128×K256 Fast Path)<br/>FP8 × FP8 → L0C FP32 → FIX → GM Ring<br/>output [M_r, H] BF16 (r_out [R_rows, H])"]:::aic
            R_P2["AIV1 · Linear2 Store Complete<br/>Publish kLinear2Ready · UINT32 / M-block"]:::data
            R_OUT_RING["Routed Output Ring · GM<br/>r_out [R_rows, H] BF16"]:::data

            W_R1 --> R_DQ1 --> R_G1 --> R_CLAMP --> R_SWIGLU --> R_MUL --> R_QUANT --> R_P1
            W_R2 --> R_DQ2 --> R_G2
            R_QUANT --> R_G2
            R_P1 -.-> R_G2
            R_G2 --> R_P2 --> R_OUT_RING
        end

        subgraph P1["1 · Shared Expert · Local Path (SharedL2 Deferred After Routed)"]
            W_SH1["Shared W1 + SF (Interleaved NZ)<br/>sh_w1_nz [SI/128, 256, H] FP8<br/>sh_w1_sf [SI/128, H/64, 256] UINT16"]:::data
            SH_G1["AIC · Shared GEMM1 (FP8 × FP8 MX, M128 Fast Path)<br/>Runs immediately while AIV0 builds metadata<br/>output [T, 2·SI] BF16 → AIV1 ub_accum"]:::aic
            SH_CLAMP["AIV1 · Clamp (Gate & Up)<br/>Gated until 1st-wave Dispatch Pull completes<br/>output [T, 2·SI] FP32 (in UB)"]:::aiv
            SH_SWIGLU["AIV1 · SwiGLU Activation<br/>output [T, SI] FP32 (in UB)"]:::aiv
            SH_QUANT["AIV1 · 1×32 MXFP8 Quant + UE8M0 SF<br/>sh_l2_x [T_pad, SI] FP8<br/>sh_l2_sf [M_sh_blk, SI/64, 256] UINT16"]:::aiv
            W_SH2["Shared W2 + SF (NZ)<br/>sh_w2_nz [H/256, 256, SI] FP8<br/>sh_w2_sf [H/256, SI/64, 256] UINT16"]:::data
            SH_G2["AIC · Deferred Shared GEMM2 (FP8 × FP8 MX)<br/>Scheduled AFTER Routed L1/L2 (overlaps Combine!)<br/>output sh_out [T, H] BF16 → combine_input[K]"]:::aic
            SH_SLOT["Local Shared Combine Slot + kLinear2Ready<br/>(Polled inside aiv1_final_reduce)<br/>combine_input[K, 0:T, 0:H] BF16"]:::data

            W_SH1 --> SH_G1 --> SH_CLAMP --> SH_SWIGLU --> SH_QUANT --> SH_G2
            W_SH2 --> SH_G2 --> SH_SLOT
        end
    end

    subgraph P3["3 · Combine & Epilogue (Decode) · 7-Stage Push + Single ~0ull Broadcast"]
        C_PUSH["AIV1 COMM · Low-Latency Combine Push (1 row/tick, ~7-stage UB)<br/>Uses full spare UB (no early reduce) · NOTALLOC_DROP/CLEAN<br/>per route [H] BF16 → dst_rank combine_input[k, tok]"]:::comm
        C_BCAST["AIV1 COMM · Inter-Core Push Barrier + Single ~0ull Broadcast<br/>kCombinePushRetiredID → copy_ub_to_gm kUbReadySentinel (~0ull)<br/>to all peers' combine_ready_prefix [W] UINT64"]:::comm
        C_IN["Origin Rank · Combine Input GM (SymmBuffer)<br/>combine_input [K+1, T, H] BF16 (K routed + 1 shared)"]:::data
        W_RMS["Resident RMSNorm Weight in UB<br/>rms_weight [H] BF16 (loaded once)"]:::data
        C_RED["AIV0 + AIV1 · Final Combine Reduce (64 AIVs)<br/>Wait shared_output_ready & peer prefix == ~0ull<br/>FP32 sum of valid K+1 → [T, H] BF16 + sq_sum [64] FP32"]:::aiv
        C_RMS["AIV0 + AIV1 · Optional RMSNorm + Cast + Store<br/>RMS over H (eps) × resident rms_weight → output [T, H] BF16"]:::aiv
        C_CLEAN["AIC · Cleanup & Epoch Retirement<br/>Zero progress/prefix/count · publish retired.epoch UINT64"]:::data

        C_PUSH --> C_BCAST
        C_PUSH --> C_IN
        C_BCAST -.-> C_RED
        C_IN --> C_RED
        C_RED --> C_RMS
        W_RMS --> C_RMS
        C_RMS -.-> C_CLEAN
    end

    OUT_FINAL["Mega-MoE Output (per Rank)<br/>output [T, H] BF16 · cum_stats [E_local] INT32"]:::io

    IN_ROUTE --> P0_CNT
    IN_ACT --> P0_PULL
    IN_ACT --> SH_G1
    P0_RING --> R_G1
    P0_PROG -.-> R_G1
    P0_PULL -.-> R_MUL
    P0_PULL -.-> SH_CLAMP
    R_OUT_RING --> C_PUSH
    SH_SLOT --> C_IN
    C_RMS --> OUT_FINAL

    style LEGEND fill:#F8FAFC,stroke:#CBD5E1,color:#334155
    style INPUT fill:#F8FAFC,stroke:#94A3B8,color:#1E293B
    style P0 fill:#FFF5F5,stroke:#F87171,color:#991B1B
    style P12 fill:#F8FAFC,stroke:#94A3B8,color:#1E293B
    style P2 fill:#FFFBEB,stroke:#F59E0B,color:#92400E
    style P1 fill:#EFF6FF,stroke:#60A5FA,color:#1E40AF
    style P3 fill:#FFF5F5,stroke:#F87171,color:#991B1B
```
