# TileLang Stage 4 Mega-MoE（Ascend 950DT EP64 Decode）交接文檔

> **交接日期**：2026-12-17（**2026-12-19 補充更新**：後續已落地 **選擇性首波 Early Dispatch URMA `E2`**，64 卡實測推進至 `T=96` RMSNorm **`210.28 us` max / `205.98 us` mean**、`SGLang+GLM` **`208.47 us` max / `204.02 us` mean**、`T=96 skew` **`252.58 us`**、`T=192` **`376.12 us`**；並新增 v4 指令級流水採集系統與證偽 P0-1/P0-2 尾部微調〔見 `I6/2612191845`〕。最新測試、泛化驗證與流水採集用法請直接參閱 [`../TESTING_AND_PROFILING_GUIDE.md`](../TESTING_AND_PROFILING_GUIDE.md)。）  
> **程式碼倉庫與分支**：獨立 worktree `D:\code\tilelang\tilelang-dev-worktree\mega-moe`，分支 `feat/mega-moe`（遠端 `origin = https://github.com/voidLitchi/tilelang.git`；入網精簡版在分支 `feat/mega-moe-stage4-clean`）  
> **核心檔案**：
> - Python Kernel 與 JIT 建構：[`tilelang_mega_moe_stage4.py`](../tilelang_mega_moe_stage4.py)
> - 通信 / 排程 / Combine Reduce / URMA C++ Header：[`mega_moe_stage4_comm.hpp`](../standalone_ops/mega_moe_stage4_comm.hpp)
> - 2-lane HCOMM URMA 通道管理：[`tl_urma_channels.cpp`](../standalone_ops/tl_urma_channels.cpp)
> - 驗證、泛化測試與流水採集總指南：[`TESTING_AND_PROFILING_GUIDE.md`](../TESTING_AND_PROFILING_GUIDE.md)
> - 8 機 64 卡一鍵測試與自動報告：[`run_ep64_node.sh`](../run_ep64_node.sh)、[`bench_ep64_stage4.py`](../bench_ep64_stage4.py)、[`calibrate_proxy_from_ep64.py`](../calibrate_proxy_from_ep64.py)
> - v4 指令級流水採集與離線分析：[`run_inst_prof.sh`](../run_inst_prof.sh)、[`bench_ep64_inst_prof.py`](../bench_ep64_inst_prof.py)、[`analyze_mega_moe_inst_profile.py`](../analyze_mega_moe_inst_profile.py)
> - 單機 8 卡 EP64 代理建模腳本：[`stage4_ep64_proxy_bench.py`](../stage4_ep64_proxy_bench.py)

---

## 一、算子規格與功能現狀（Part 1 — Spec）

| 項目 | 生產目標規格（EP64 Decode） | 備註 |
| :--- | :--- | :--- |
| **硬體與規模** | 8 機 × 8 卡 = **64× Ascend 950DT**（每卡 32 AIC + 64 AIV） | 單卡峰值 FP8 `865 TFLOPS` @ `1.65 GHz`，實測持續 HBM `3,463 GB/s`（名義 `4,000 GB/s`） |
| **主驗收規格** | **`T = 96`（`B=16, s=6`）**、`E = 576`（`÷ EP64 = 9 / rank`）、`K = 8`、`SH = 1`、`H = 7168`、`I = 3072` | 泛化覆蓋 `T ∈ {4, 16, 24, 96 (uniform/skew), 192}`（單機最高測至 `T=768`） |
| **數值與權重契約** | 激活輸入 **MXFP8 E4M3**（1×32 UE8M0 SF）；路由權重 `W1/W2` **MXFP4 E2M1**；共享權重 `ShW1/ShW2` **MXFP8 E4M3**；輸出 **BF16** | 與 `DeepGEMM-Ascend`（AscendC）在預設 hard-clamp 模式達 **`BITEXACT neq = 0`** |
| **支援生產模式** | ① 預設 `RMSNorm=True, hard_clamp=7.0, URMA+Sentinel`；② **GLM-CSA** `soft_clamp=True`（`L·tanh(x/L)`）；③ **SGLang** `shared_routed_post_scale=2.5, RMSNorm=False`（含 masked `-1` 路由與 SGLang MXFP8 quant）；④ MTE Fallback（Sentinel / Non-Sentinel）；⑤ Prefill（`low_latency=False`, `T=8k..32k`） | 全部透過編譯期特化，關閉功能零開銷 |

---

## 二、相較上游 `Private-ascend` 所做的全部優化與改進

上游基準為 `dangyw18/Private-ascend`（包含 `main` 的 URMA + Dual-Bank Sentinel + `kInterleaveNZ` 及 `feat/glm-soft-clamp-post-scale` 分支）。本地分支在此基礎上完成了 **Prefill 簡化/優化**、**Decode 工程與演算法多輪優化**、**單機代理建模**與 **8 機自動化回歸腳本**。

### 2.1 已保留且經真實 64 卡 / 8 卡驗證的正向優化（Why / How / Effect）

| 編號 | 優化項目與程式碼位置 | Why（瓶頸根因） | How（實作方式） | Effect（實測收益與驗證範圍） |
| :---: | :--- | :--- | :--- | :--- |
| **O1** | **SwiGLU + MXFP8 Quant 2-row 4-way 向量化重構**<br>[`tilelang_mega_moe_stage4.py`](../tilelang_mega_moe_stage4.py#L465-L610) | 上游 `tl_s4_swiglu_quant_inplace_ub` 單行串行且未解耦 SFU 與乘法，AIV1 向量佔比偏高並在 16k+ Prefill 與 64 卡 Decode 產生 Epilogue 反壓。 | 2-row（4 向量）展開，使用 `vexpdif(0, g)`、4-way 解耦連續發射 `q0..q3 = vdiv(..., precision="ftz_true")` 再 `v0..v3 = vmul(q, u)`，搭配 `PK4_B32` 與 `ONEPT_B16` 直接寫出；同時刪除死碼與多餘分支。 | Prefill 16k/32k 反超 DeepInfer AscendC；Decode 主路徑保持 **`BITEXACT neq=0`** 且降低 AIV1 Epilogue 反壓。 |
| **O2** | **GLM-CSA `soft_clamp` 4-way 硬體 SFU 流水＋代數折疊**<br>[`tilelang_mega_moe_stage4.py`](../tilelang_mega_moe_stage4.py#L511-L567) | 上游移植版 `soft_clamp` 的 8 組 `vexp/vdiv` 未設 `precision="ftz_true"`（退化為軟體多週期實作），且未折疊 `L*(1 - 2/(e+1))`，在真實 64 卡把 `aiv_vec` 拉高至 `41.1%~42.1%`（`+3.4~5.6 us`）。 | 改寫為 `L + (-2L) / (exp(min(2x/L, 80)) + 1)`，8 組 `vexp/vdiv` 皆使用裸硬體 SFU `precision="ftz_true"`，並按 4-way 獨立向量交錯發射消除 RAW 停頓。 | 真實 64 卡：`aiv_vec` 降 **`-4.4%`**（`41.1% → 36.7%`），`GLM_soft_clamp` 減少 `-275k` AIV cycles；精度維持 `cos=0.999996`。 |
| **O3** | **修復 `kCombinePendingWindow` 1 KB UB 溢出，解鎖 `SGLang+GLM` URMA 雙緩衝**<br>[`mega_moe_stage4_comm.hpp`](../standalone_ops/mega_moe_stage4_comm.hpp#L126-L128) | `H=7168, K=8+1` 時原 `kCombinePendingWindow=16` 使 `combine_sentinel_base_addr()=5,120 B`，剩餘 `257,024 B` **僅差 1,024 B** 裝不下 2 階段完整行（`258,048 B`），導致 `kPreloadStages` 靜默退化為 `0`，`SGLang+GLM` 跌回無預載慢路徑。 | 1 行將 `kCombinePendingWindow` 由 `16 → 12`（仍可並發 768 tokens/rank，剩餘 `258,176 B >= 258,048 B`），直接解鎖 `kPreloadStages=2` 雙緩衝推測式 Sentinel Reduce。 | 與 O4 合計於真實 64 卡令 **`TL_URMA_SGLang_GLM` 大降 `-10.59 us`**（`227.70 → 217.11 us`，`spread 15.42 → 9.86 us`），首次大幅反超 B09 URMA AscendC。 |
| **O4** | **無 RMSNorm 路徑 64-AIV 零同步半行尾波均衡（`kCanHalfTailNoRMS` & `kCanHalfTailSentinelNoRMS`）**<br>[`mega_moe_stage4_comm.hpp`](../standalone_ops/mega_moe_stage4_comm.hpp#L2309-L2366) | `T=96` 派給 64 AIV 時，尾波 `tok 64..95` 僅跑在 AIV `0..31`，AIV `32..63` 閒置。 | 利用 `H/2 × 2B = 7168 B = 14 × 512 B` 嚴格對齊 URMA Sentinel 塊邊界的性質，尾波無核間同步拆給 AIV `0..31`（前半行）與 AIV `32..63`（後半行）並行歸約與檢查。 | `BITEXACT` 等價，顯著縮短 `T=96` 尾波延遲與 `SGLang+GLM` 跨卡 `spread`。 |
| **O5** | **`FastRMSNormSentinel` 啟用 512B/32B 16× 稀疏 Sentinel 重置 + `Shared L2` 期間預載（Dir 1A）**<br>[`mega_moe_stage4_comm.hpp`](../standalone_ops/mega_moe_stage4_comm.hpp#L3309-L3397) | 上游在 `kHasRMSNorm=True` 時把 URMA 稀疏重置鎖死為 `256B/256B`（多寫 16× 資料量），且所有 64 AIV 乾等 `shared_output_ready` 才開始搬運 8 條 routed 行。 | 對 `kCombineUrma=True` 放行 `512B/32B` 16× 稀疏重置（保留 MTE 為 `256B/256B` 避開 L2 32B RMW）；並在等待 `shared_output_ready` 時提前將就緒 token 的 8 條 routed 行 2D DMA 預載入 UB。 | `BITEXACT neq=0`；8 卡實測 `P1=190.24 vs AC 194.39 (0.9787×)`，並減少 64 卡 `T_final_reduce` 冷啟動等待。 |
| **O6** | **`FastRMSNormSentinel` 半行雙緩衝（`kCanFastRMSNormSentinelHalfDB`）**<br>[`mega_moe_stage4_comm.hpp`](../standalone_ops/mega_moe_stage4_comm.hpp#L2306-L2310) | `FastRMSNormSentinel` 原僅 1 階段 `129 KB` 輸入緩衝，每個 token 的 `PIPE_V` 必須乾等整行 `129 KB` `MTE2` 完成。 | 在完全相同 `215.8 KB` UB 內切為 `2 × 64.5 KB`（`[0..H/2)` 與 `[H/2..H)`，嚴格對齊 512B 邊界），以 `vf_combine_reduce_rms_sentinel_f32_half` 保持逐 lane 完全一致的 `square_sum` 順序，令 `Half 0` 計算與 `Half 1` `MTE2` 100% 重疊。 | 與 O7 合計於真實 64 卡將 **`T_final_reduce` 壓降 `-5.0 us max / -5.2 us mean`**（`49.9(35.4) → 44.9(30.2) us`，`min 16.0 → 8.8 us`），`TL_URMA_Sentinel` 降 **`-3.30 us`**（`221.49 → 218.19 us`），`GLM_soft_clamp` 降 **`-4.45 us`**（`224.25 → 219.80 us`），`T192` 降 **`-6.15 us`**（`395.97 → 389.82 us`），全數 **`BITEXACT neq=0`**。 |
| **O7** | **`FastRMSNormSentinel` 1-Shot 2D DMA 批次尾探針（Opt E）**<br>[`mega_moe_stage4_comm.hpp`](../standalone_ops/mega_moe_stage4_comm.hpp#L2989-L3045) | 原對每個 token 串行發射 8 次未快取 GM 純量 `asc_load_dev(tail_ptr)`。 | 利用 `ub_out_fast` 後方空閒 `256 B` UB，單次 `asc_copy_gm2ub_align` 批次拉回全部 8 路尾塊並與 `token_dst_metadata` 讀取重疊，再於 UB 本地 1 週期判讀。 | 1 卡額外再降 `-101k AIC / -60k AIV cycles`（`mad 79.8% → 80.6%`），與 O6 疊加於真實 64 卡全面突破 220 us。 |
| **O8** | **工程與觀測基礎設施 + Bug 修復** | ① 原 `aic_next_task` `kDone` 分支誤寫 `out_meta[15]`（越界 13 槽）；② 8 機缺乏穩態 5 階段打點與真實偏斜路由測試。 | 修復 `out_meta[12]`；加入零開銷（`if constexpr`）硬體 5 階段週期打點與慢網注入鉤子；修正 8 機 `skew` 為 DeepGEMM 蛇形打散 `(-log u)^0.80`；3 次背靠背穩態發射消除 Host barrier 偏斜。 | 8 機 `T_meta` 雜訊由 `60.0 → 35.5 us`、`T_total` 與 `msprof` 嚴格對齊，單機代理模型跨 6 組 shape 校準完畢。 |

### 2.2 已證偽並回退／關閉的負優化方向（請勿重複踩坑！）

| 證偽方向 | 實測證據與根因（為何失敗） | 處理狀態 |
| :--- | :--- | :---: |
| **1. `Route B`（`early_shared_l2=True`：將 `Shared Linear2` 前移至 `T_meta + T_first_wave_wait`）** | **真實 64 卡實測（`I6/2612170153`）全線負收益**：`T96_uniform` `218.19 → 222.17 (+3.98 us)`、`SGLang+GLM` `217.11 → 219.71 (+2.60 us)`、`T96_skew` `274.07 → 276.60 (+2.53 us)`。5 階段 trace 精準揭示根因：雖 `T_final_reduce` 降 `-2.3~3.0 us`，但把 `Shared L2` 移走後**失去對最後一塊遠端 URMA Combine Push 的掩蓋盾**（`T_tail_comm avg` 從 `0.4 → 5.1 us`），且延遲 `L1B` 移交給 `AIV0`（`T_aiv0_weights` 增 `+5.6~7.2 us`）。結論：**Decode 必須維持 `Shared L2` 置尾**。 | 保留開關（預設 `False`）僅供參考，不應開啟 |
| **2. 零 SFU Chebyshev 8 階多項式近似 `GLM soft_clamp`** | 全 65k BF16 精度過關（`cos=1.000000`），但實卡 `lab950-10` NPU 7 實測 **`aiv_vec` 反升 `35.6% → 39.0% (+3.4%)`、耗時反慢 `+2.07 us`**。證明 950DT 硬體 SFU `vexp/vdiv(ftz_true)` 吞吐已高於 7 次 FMA 多項式。 | 已完全回退 |
| **3. Decode `BLOCK_M=64` 小分塊** | 白盒核對：`asc_mmad_mx` 已按 **16 行分形粒度**（`ceil(m/16)*16`）發射，無 `M=128` 補零浪費；若改 `BLOCK_M=64`，每專家 `~85` tokens 會被拆成 2 塊迫使 `AIV0/AIC` 重讀 2 遍 44 MB FP4 權重，直接退化 `+100 us` 以上。 | 否定未實作 |
| **4. 貪心 `RL2` 尾波重排 / `kCanBalanceShL2` 核均衡** | 4 卡掩蓋了問題，8 卡獨佔實測證偽：`m=9` 時上游 `phase_offsets[3]` 本就保證每核 ≤1 個 `ShL2`；重排把 2 個 `ShL2` 串行堆疊到 `cores 8..11`，令 8 卡回退 `+3.0 ~ +7.1 us`。 | 已完全回退 |
| **5. `kCanFastRMSNormNoSentinel`（關閉非 Sentinel 半行雙緩衝）** | 停用了上游既有的 `kFinalRMSHalfPreload=2` 雙緩衝，使非 Sentinel RMSNorm 的 `MTE2` 與 `V` 串行化，8 卡回退 `+0.54 ~ +0.73 us`。 | 已完全回退 |
| **6. MTE 路徑啟用 `128B/32B` 稀疏 Sentinel 重置** | 在 `!kCombineUrma` 上將 256B 寫入拆成 32B 寫入觸發 128B L2 sector RMW，4 卡反慢 `+2.1 us`。 | 已回退（僅對 URMA 啟用 `512B/32B`） |

---

## 三、當前最新真實 8 機 64 卡性能現狀（`I6/2612170153`，commit `9c6692e8`）

> **證據邊界**：全部數據來自真實 8 機 64 卡實測（`E=576 -> E_local=9, H=7168, I=3072, K=8, SH=1`，`neq=0, det=0, nan=0`，`trace clock=1000.0 MHz`）。容器內預裝 `deep_gemm` 為 `MTE` 版（三輪穩定在 `292.58 → 292.40 → 291.50 us`）；URMA AscendC 基線（`220.83 max / 212.07 mean`）取自 B09 同規格實測參考。

### 3.1 主規格 `T=96`（Uniform）三輪演進與對標 URMA AscendC

| 64 卡 EP64 模式 | R1 (`2612162152`) | R2 (`2612162335`) | **R3 最新 (`2612170153`)** | **累計優化 (R1→R3)** | **對標 B09 URMA AscendC (`220.83 max / 212.07 mean`)** | PMU & 精度 |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`TL_URMA_SGLang_GLM`** | `227.70` (`mean 218.47`) | `219.28` (`mean 213.70`) | **`217.11`** (**`mean 212.68`**, `min 207.25`) | **`-10.59 us` max / `-5.79 us` mean** | **`0.9832×`（`-3.72 us` 反超！）** | `mad 71.1%`, `vec 38.4%`, `cos=1.0`, `masked(-1) cos=1.0` |
| **`TL_URMA_Sentinel`** | `222.15` (`mean 214.82`) | `221.49` (`mean 214.96`) | **`218.19`** (**`mean 214.01`**, `min 208.81`) | **`-3.96 us` max / `spread -3.74 us`** | **`0.9880×`（`-2.64 us` 反超！）** | `mad 70.6%`, `vec 35.2%`, `det4=0`, `neq=0`, `cos=0.999996` |
| **`TL_URMA_GLM_soft_clamp`** | `225.59` (`mean 219.31`) | `224.25` (`mean 218.36`) | **`219.80`** (**`mean 215.17`**, `min 210.06`) | **`-5.79 us` max / `-4.14 us` mean** | **`0.9953×`（`-1.03 us` 含 soft_clamp 仍反超！）** | `mad 70.2%`, `vec 37.1%`, `det=0`, `cos=0.999996` |
| `TL_URMA_Sentinel_RouteB`（對照證偽） | — | — | `222.17` (`mean 218.08`) | 較 Route A 慢 `+3.98 us` | `1.0061×`（證偽，不啟用） | `neq_vs_A=0` |
| `TL_MTE_NoSentinel` | `273.64` | `274.75` | **`273.38`** (`mean 270.30`) | 穩定 | 較容器 `AscendC MTE (291.50)` 快 `-18.12 us (0.9378×)` | `neq_vs_urma=0` |
| `AscendC_DeepGEMM (MTE)` | `292.58` | `292.40` | `291.50` (`mean 281.23`) | 環境對照穩定 | 容器 MTE-only（`TL_URMA/AC_MTE = 0.7485×`） | `neq_vs_tl=0` |

**里程碑**：所有三條生產 URMA 路徑（預設 `Sentinel`、`GLM soft_clamp`、`SGLang+GLM`）皆已於真實 64 卡**全面壓入 220 us 內並反超 B09 URMA AscendC（`220.83 us`）**，且全數 `neq=0 / det=0 / nan=0`。

### 3.2 泛化 Shape 與偏斜路由（全 `neq=0`）及單機 8 卡代理校準

| 測試規格 | 64 卡 TL URMA Max (us) | 64 卡 Mean (us) | 64 卡 AC (MTE) Max (us) | 單機 8 卡代理 TL (us) | 實測跨機增量 (us) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `T4_uniform` (`B4s1`) | **`144.55`** | `140.77` | `162.11` | `134.18` | `+10.37` |
| `T16_uniform` (`B16s1`) | **`151.82`** | `148.70` | `168.35` | `136.95` | `+14.87` |
| `T24_uniform` (`B4s6`) | **`154.62`** | `151.31` | `170.85` | `138.49` | `+16.13` |
| **`T96_uniform` (`B16s6`)** | **`218.19`** | **`214.01`** | `291.50` | `190.24` | **`+27.95`** |
| **`T96_skew_p1.1`** (`max_e=446, p95=222`) | **`274.07`** | **`265.05`** | `344.32` | `234.58` | **`+39.49`** |
| **`T192_uniform` (`B32s6`)** | **`389.82`** | **`384.18`** | `511.45` | `330.03` | **`+59.79`** |

### 3.3 真實 64 卡 5 階段硬體時間軸拆解（64-Rank Max / Mean，`1000.0 MHz`）

| Trace 情境 | `T_meta` | `T_first_wave_wait` | `T_compute_main` | `T_aiv0_weights` | `T_tail_comm` | `T_final_reduce` | `T_cleanup` | `T_total` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`T96_uniform_URMA` (Route A)** | `36.1 (23.7)` | `25.4 (15.3)` | `178.4 (162.0)` | `173.7 (152.8)` | `3.5 (0.4)` | **`44.9 (30.2, min 8.8)`** | `0.8 (0.5)` | **`221.5 (216.7)`** |
| `T96_uniform_URMA_RouteB` | `36.9 (24.1)` | `28.0 (13.9)` | `183.1 (160.6)` | `180.9 (158.4)` | **`7.0 (5.1)`** | `41.9 (27.9)` | `0.7 (0.5)` | `224.3 (218.2)` |
| **`T96_skew_URMA` (Route A)** | `30.3 (22.5)` | **`43.0 (28.8)`** | `236.9 (199.5)` | `227.8 (190.9)` | `0.0 (0.0)` | **`83.7 (45.5)`** | `0.8 (0.5)` | **`276.1 (268.0)`** |
| `T4_uniform_URMA` | `20.9 (16.2)` | `11.3 (6.9)` | `118.8 (112.2)` | `111.5 (105.2)` | `0.0 (0.0)` | `22.0 (9.6)` | `0.7 (0.5)` | `144.4 (138.5)` |

---

## 四、「160 us」目標第一性原理上限分析（為接手者明確邊界）

以 Ascend 950DT 實測硬體參數（`32 AIC @ 1.65 GHz`，FP8×FP8 峰值 **`865 TFLOPS`**，持續實測 HBM **`3,463 GB/s`**）針對 `T=96, E=576/EP64, K=8, SH=1, H=7168, I=3072` 推導硬體物理下界：

1. **Cube 計算物理下界（FP8×FP8）**：
   - 有用 FLOPs = `(768 + 96) × 3 × 2 × 7168 × 3072 = 114.151 GFLOPs` → 100% 理論峰值 = **`131.97 us`**。
   - 加硬體 **16 行分形對齊**（`9` 專家平均 `85.3 → ceil(m/16)*16 ≈ 92.8`, `+8.8%`）→ 平均卡純 `mmad` = **`143.6 us`**（實測 B09 AscendC R0 純 MAD = **`150.9 us`**、TL R0 = **`147.5 us`**）。
   - 加 **64 卡均勻路由二項分佈最慢卡偏斜**（`max_64(Binomial(6144, 1/64)) ≈ 832` vs 均值 `768`, `+8.3%`）→ **僅最慢卡純 Cube `mmad` 指令即達 `155.5 us`**！
2. **HBM 頻寬物理下界**：
   - 權重 `383.98 MB`（9× FP4 `315.85 MB` + 1× FP8 `68.12 MB`）+ 激活/環緩/Combine `~45 MB` = `429 MB ÷ 3,463 GB/s` = **`123.9 us`**（實測零算力 `T=4` 在 64 卡即需 `144.55 us`）。
3. **跨 8 機因果不可遮蓋首尾下界**：
   - 前端（`T_meta + Block 0 Dispatch Pull` 超出 `Shared Linear1` 之殘差 `≥ 8–12 us`）＋尾端（最慢卡最後一塊遠端 URMA RTT + `Combine Reduce + RMSNorm` `≥ 12–16 us`）= **`+20 ~ +28 us`**。
4. **綜合物理下界與推斷**：
   - **當前 W4A8 單算子（64 卡 max）**：**絕對物理極限 `175–184 us`，工程可達極限 `195–205 us`**；**160 us 在不改規格/精度下物理不可達**。
   - **「160 us」估算的三種可能前提**（若產品側堅持逼近 160 us，需確認是否放開以下任一邊界）：
     1. **粗粒度 Roofline**：`132 us (100% MFU) + 28 us (樂觀首尾) = 160 us`（忽略 16 行補零 `+12 us`、64 卡 max 方差 `+12 us`、小 `M` MFU 上限與跨機抖動）。
     2. **切換數值契約至 MXFP4×MXFP4（W4A4，`1,730 TFLOPS` 2× FP8 且 Dispatch 流量減半）**：Cube 下界折半至 `~78 us`，瓶頸轉為 HBM 權重（`~120 us`）+ 首尾（`~25–30 us`）= **`~150–160 us` 物理可達**；或縮小 `T`（如 `T=64`）/ 取消共享專家（`SH=0`）。
     3. **框架層 TBO（Two-Batch Overlap）**：在 SGLang 整網把兩組微批的 Attention/通信與 MoE 計算交錯重疊，攤薄首尾 `~40–50 us` 後等效增量可逼近 `~160–170 us`。

---

## 五、後續可能的優化方向（給接手同事的路線圖）

### 5.1 單算子 W4A8 內可繼續挖潛的方向（目標：`217–218 us → ~202–210 us`，共約 `8–15 us` 剩餘空間）

1. **P0 — `T_meta`（`23.7 avg / 36.1 max`）+ `T_first_wave_wait`（`15.3 avg / 25.4 max`，skew `28.8 / 43.0`）前端通信壓縮（預期 `5–10 us`）**：
   - **URMA 化 Dispatch Pull（遠端讀取升級）**：目前 **Combine Push** 已用 URMA（省了 ~55 us！），但 **Dispatch Pull**（`aiv1_advance_dispatch_pull`，讀 `in_x` 7 KB + `in_x_sf` 224 B）與 **Metadata 交換**（`build_metadata_vf`，SIMT `asc_stcg` 遠端寫）仍走 MTE/HCCS 跨機讀寫！實測顯示 `T_meta` 與 `T_first_wave_wait` 在 `T96_uniform` 合計佔去近 `40–60 us`（`skew` 高達 `73 us`）。若將 Dispatch Pull（或推模式 Dispatch Push）接入 URMA / 批次寫入，是突破 210 us 的最大單項槓桿。
   - **Expert 0 最小塊優先拉取（短塊先行）**：在 `T96_skew` 下 `T_first_wave_wait` 暴增至 `43.0 us`，因為 `Expert 0` 若恰好是熱專家（300–446 tokens），AIC 必須等整塊 256 tokens 拉完才能開工。若在 `build_metadata_vf` 根據各本地專家 token 數將**較輕或最快收齊的專家排作 `pool_block 0`**（動態調整專家索引表，不改動核心排程結構），可大幅縮短首波啟動空窗。
2. **P1 — 消除 `T_compute_main` 內剩餘 `~12–15 us` 計算空泡（`T_compute_main 162.0 avg / 178.4 max` vs 純 MAD `147.5 us`）**：
   - 檢視 `TL_URMA_Sentinel`（`r0_aic_mad = 70.6%`, `aiv_vec = 35.2%`）對比 B09 `AscendC URMA`（`r0_aic_mad = 73.9%`, `aiv_vec = 31.1%`）尚存 `~3.3%` 的 `aic_mad` 差與 `~4.1%` 的 `aiv_vec` 差：可從 `msprof op` 指令級剖面（`InstrTimeline` / `PipeTimeline`）核對 `tl_s4_swiglu_quant_inplace_ub` 與 AscendC `vf_swiglu_quant` 生成的彙編指令數與 `L1/L0` `wait_flag` 停頓分佈。
3. **P1 — `FastRMSNormSentinel` 尾波 `tok 64..95` 64-AIV 協作（預期 `1–2.5 us`）**：
   - `T96_uniform` 下 `T_final_reduce` 經 O6/O7 已壓至 `30.2 avg / 44.9 max`（`min 8.8 us`），較無 RMSNorm 的 `SGLang+GLM`（`217.11 us`）僅慢 `1.08 us`。若讓閒置的 AIV `32..63` 協助 AIV `0..31` 分擔 `tok 64..95` 的後半行 `[H/2..H)`，僅透過 L2 快取寫回 1 個 `float32`（`partial_sq_sum`）做配對交換，可再收回 `~1–2 us`（需注意浮點規約順序可能帶來 1 ULP 差異，建議驗證 `cos >= 0.999996`）。

### 5.2 超越單算子 W4A8 上限的大架構方向（逼近 `160–185 us` 必經之路）
1. **W4A4（MXFP4 激活 × MXFP4 權重）端到端融合**：硬體 Cube 算力翻倍、Dispatch 頻寬減半，同時免去 `AIV0` FP4→FP8 解包壓力（若使用原生 FP4 `mmad_mx`），可直接把物理下界拉進 `150–160 us` 區間。
2. **共享專家權重同步量化至 MXFP4**：`Shared Expert` 目前以 FP8 儲存（`68.1 MB`，佔總權重 `17.7%`），改為 MXFP4 可省下 `34 MB` HBM 流量（`~10 us`）並與路由專家共用水管。
3. **SGLang 框架層 TBO（雙微批重疊）**：將當前 `217 us` 的 Mega-MoE 與另一微批的 Attention/MLA 交錯排程，在不改單算子精度的前提下實現整網等效 `< 175 us`。

---

## 六、環境、倉庫與測試操作速查（接手即用）

### 6.1 重要紀律與環境邊界
- **禁止修改主倉 `D:\code\tilelang\tilelang-dev`**：所有開發與 git 操作僅在 worktree `D:\code\tilelang\tilelang-dev-worktree\mega-moe`（分支 `feat/mega-moe`）進行。
- **禁止存取 `Multi950-B02-*` / `Multi950-B09-*`**：該集群權限已回收。
- **禁止未經明確授權啟動 CANN Simulator**（`msprof op simulator` / `CAmodel` / `npusim`）。
- **禁止將 `tilelang` `pip install` 進共用環境**：一律以 `PYTHONPATH` 掛載開發目錄。

### 6.2 本地可隨時使用的 5 台 32-AIC 開發機（`lab950-6` ~ `lab950-10`）
- 全部 5 台均已佈署好獨立容器 **`z00957040-megamoe`** 與工作目錄 **`/home/z00957040/mega_moe_ws/{tilelang, DeepGEMM-Ascend, bench, tmp}`**（詳細指南見 [`container_migration_and_multinode_guide.md`](./container_migration_and_multinode_guide.md)）。
- 單卡快速開發驗證（`E=9, T=96`，精確還原 EP64 單卡算力/權重/Reduce 負載）：挑任一台有 1 張空閒 NPU 的機器設 `ASCEND_RT_VISIBLE_DEVICES=<id>` 即可跑；有 4/8 張空閒卡時可用 `stage4_ep64_proxy_bench.py` 跑多卡 P2P 代理回歸。

### 6.3 內網真實 8 機 64 卡一鍵測試指令（在 SGLang 多機容器內執行）
```bash
# 1. 拉取最新程式碼（commit 9c6692e8）
git pull origin feat/mega-moe

# 2. (可選) Node 0 執行 10 秒環境自檢（不佔卡）
bash examples/ascend/mega_moe/run_ep64_node.sh --check

# 3. 8 台節點同時啟動（僅 NODE_RANK=0..7 不同；可設 DEEP_GEMM_PATH=<urma版> 開啟 live URMA AscendC 同場對標）
NODE_RANK=0 MASTER_ADDR=<node0_ip> bash examples/ascend/mega_moe/run_ep64_node.sh
# 產出位於 examples/ascend/mega_moe/ep64_out/{ep64_summary.md, ep64_results.json, ep64_node0.log}
```

### 6.4 關鍵參考文檔索引
- 全歷史開發與調優日誌：[`decode_ep64_baseline.md`](./decode_ep64_baseline.md)
- 最新 64 卡校準簡表：[`ep64_real64_calibration_report.md`](./ep64_real64_calibration_report.md)
- 算子流程圖（Prefill / Decode）：[`mega_moe_stage4_flowchart.md`](./mega_moe_stage4_flowchart.md)
- 容器遷移與多機佈署指南：[`container_migration_and_multinode_guide.md`](./container_migration_and_multinode_guide.md)
