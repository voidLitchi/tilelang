# Mega-MoE Decode EP64 單機代理建模與 TileLang vs DeepGEMM-Ascend 基線報告

> **測試日期**：2026-12-15  
> **測試環境**：`lab950-8`（8× Ascend 950DT，驅動 `25.6.rc3.1`，全 8 卡空閒獨佔），獨立容器 `z00957040-megamoe`，工作目錄 `/home/z00957040/mega_moe_ws`  
> **程式碼基準**：Worktree `D:\code\tilelang\tilelang-dev-worktree\mega-moe`（branch `feat/mega-moe`）  
> **原始數據檔案**：[`decode_ep64_baseline.json`](./decode_ep64_baseline.json)

---

## 一、算子規格與測試目標

| 參數 | Decode 目標規格（EP64 生產場景） | 單機 8 卡代理映射（Layer 1） | 備註 |
| :--- | :--- | :--- | :--- |
| `H`（hidden） | `7168` | `7168` | FP8 E4M3 輸入 + UE8M0 SF |
| `I`（intermediate） | `3072` | `3072` | 路由權重 FP4，共享權重 FP8 |
| `E`（total experts） | `576`（`÷ EP64 = 9 / rank`） | **`72`（`÷ EP8 = 9 / rank`）**；另設 **`576`（`72 / rank`）** 單機滿載壓測點 | `E=72` 精確還原 EP64 單卡 9 專家權重足跡與 HBM 壓力 |
| `K`（top-k） | `8` | `8` | 每個 token 選 8 個不重複專家 |
| `num_shared_experts` | `1` | `1` | 本地 FP8 共享專家 |
| `B` / `seq_len` / `T` | `B ∈ {4,8,16,...,128}`，`s ∈ [1,6]` | 主規格 **`B=16, s=6 (T=96)`**；泛化 `T ∈ {4, 16, 24, 192, 384, 768}` | `T = B × seq_len`（每卡 token 數） |
| 融合後處理 | `RMSNorm = True`，`clamp = 7.0`，`rms_eps = 1e-6` | 完全一致 | BF16 輸出，與 DeepGEMM-Ascend 逐 bit 對齊 |
| `low_latency` | `True`（Decode 模式） | `True` | 含 `cap=1024, ll=True` 顯式對照組 |
| SGLang EP64 實機參考 | **`272.71 us`**（`B=16, s=6, E=576/EP64`） | 作為白盒 EP64 模型與偏斜代理的外部對照錨點 | 實測於 8 機 64 卡環境 |

---

## 二、單機 8 卡 EP64 代理建模落地架構

本套基線工具落地於 [`stage4_ep64_proxy_bench.py`](../stage4_ep64_proxy_bench.py)，並在 [`mega_moe_stage4_comm.hpp`](../standalone_ops/mega_moe_stage4_comm.hpp) 與 [`tilelang_mega_moe_stage4.py`](../tilelang_mega_moe_stage4.py) 中加入**預設全關（`if constexpr`，生產路徑零開銷）**的 opt-in 硬體打點與慢網注入鉤子：

1. **Layer 1：零改碼 8 卡精確算力/權重/流量代理矩陣（實卡量測）**
   - **`P1_ep64_uniform_r98`**（主規格均勻組）：`E=72 (E_local=9), T=96`，以 Gumbel-top-k 將本地專家選中機率壓低至 `1/64`，使遠端路由比例達 **`98.54%`**（精確對齊 EP64 的 `63/64 = 98.44%`，單卡遠端通信量 `16.27 MB`）。
   - **`P2_ep64_skew_worst8`**（主規格 EP64 最壞偏斜重放組）：先離線模擬完整 64-rank × 576-expert Zipf 偏斜，抽取最忙 4 卡 + 最閒 4 卡映射至物理 8 卡（同時保持 `98.31%` 遠端比例），在單機 8 卡上精確重現 EP64 最慢 rank 的 `recv=1020`（平均 `768` 的 `1.33×`）、`max_exp=352`、`exp>128=3`、`m_blks=10`。
   - **`P3_ep64_cap1024_ll1`**：模擬 SGLang 靜態大 `SymmBuffer` 容量（`cap=1024`）下顯式指定 `low_latency=True`，驗證緩衝區佈局開銷。
   - **`G1..G6` 泛化曲線**：覆蓋 `T=4 (B4s1)`、`16 (B16s1)`、`24 (B4s6)`、`192 (B32s6)`、`384 (B64s6)`、`768 (B128s6)`，貫穿極度 HBM-bound 到 Compute-bound 全區間。
   - **`S1_E576_local72_B16s6`**：單機全專家（`E_local=72`）AIV0 FP4 權重解包流水壓測點。
2. **Layer 2a：零侵擾 5 階段硬體週期拆分（實卡 `asc_get_system_cycle()` 量測）**
   - 透過 `trace_offset_bytes` 在 workspace 尾端記錄 32 個核組 × 16 個 `uint64` 硬體時鐘戳（實測校準為 **`~1000 ticks/us`**，與 `msprof` 總耗時對齊且 trace 開銷 `< 0.7 us`），無重疊加總拆分出：`T_meta`、`T_first_wave_wait`（含 `T_aic_wait_b0_stall` 與 `T_first_pull_from_meta`）、`T_compute_main`（含 `T_aiv0_weights_span`）、`T_tail_comm`、`T_final_reduce`、`T_cleanup`。
3. **Layer 2b：白盒 EP64 延遲預測器 + 動態慢網延遲注入壓測（參數化推演 + 實卡動態流水驗證）**
   - 針對 `Optimistic / Neutral / Pessimistic` 三組可替換的跨機通信參數檔（待取得 8 機環境時可直接換成實測值），同時計算白盒分段預測並透過 `sim_{meta,pull,push,tail}_delay_cycles` 在 8 卡實機上注入動態慢網壓力，觀察流水掩蓋破裂點與 `mad` 下降幅度。

> **額外程式碼修復**：本次加入打點時同步修復 [`mega_moe_stage4_comm.hpp`](../standalone_ops/mega_moe_stage4_comm.hpp) 中 `aic_next_task` 在 `BlockPhase::kDone` 分支誤寫 `out_meta[15]`（應為壓縮後 13 槽位的 `out_meta[12]`）的潛在越界問題。

---

## 三、TileLang Stage 4 vs DeepGEMM-Ascend 完整 8 卡基線結果

> **證據邊界**：本節所有 `TL / AC` 延遲、`neq`、PMU 佔比與 5 階段耗時均為 **`lab950-8` 實機 8 卡 `bench_msprof(backend='fast', barrier_comm_profiling=True)` 實測數據**；跨機 EP64 預測數值則標註為模型推估值。

### 3.1 核心與泛化規格 1:1 對標表（全 10 組均 `neq = 0` 逐 bit 零誤差）

| 規格代號 | `E (E_loc)` | `T (cap)` | 路由 | **TileLang `max` (us)** | **AscendC `max` (us)** | **TL / AC** | `neq` | TL `MFU` | TL `HBM` (GB/s) | TL `Comm` (GB/s) | 遠端% | `recv` 區間 / `maxE` / `mblk` |
| :--- | :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`P1_ep64_uniform_r98`** | `72 (9)` | **`96 (96)`** | `uniform_r98` | **`195.37`** | **`194.26`** | **`1.0057×`** | `0` | `67.6%` | `2089.0` | `83.3` | `98.5%` | `[714, 808]` / `108` / `[9, 9]` |
| **`P2_ep64_skew_worst8`** | `72 (9)` | **`96 (96)`** | `ep64_skew_worst8` | **`239.11`** | **`238.93`** | **`1.0008×`** | `0` | `55.2%` | `1706.9` | `67.9` | `98.3%` | `[527, 1020]` / `352` / `[9, 10]` |
| **`P3_ep64_cap1024_ll1`** | `72 (9)` | `96 (1024)` | `uniform_r98` | **`195.08`** | **`194.03`** | **`1.0054×`** | `0` | `67.7%` | `2092.2` | `83.4` | `98.5%` | `[714, 808]` / `108` / `[9, 9]` |
| `G1_ep64_B4_s1` | `72 (9)` | `4 (4)` | `uniform_r98` | `146.09` | `144.73` | `1.0094×` | `0` | `3.8%` | `2605.1` | `4.6` | `98.4%` | `[26, 38]` / `8` / `[8, 9]` |
| `G2_ep64_B16_s1` | `72 (9)` | `16 (16)` | `uniform_r98` | `147.98` | `146.78` | `1.0082×` | `0` | `14.9%` | `2622.0` | `18.3` | `98.3%` | `[114, 139]` / `22` / `[9, 9]` |
| `G3_ep64_B4_s6` | `72 (9)` | `24 (24)` | `uniform_r98` | `149.48` | `148.49` | `1.0067×` | `0` | `22.1%` | `2609.1` | `27.2` | `98.4%` | `[183, 211]` / `29` / `[9, 9]` |
| `G4_ep64_B32_s6` | `72 (9)` | `192 (192)` | `uniform_r98` | `335.03` | `335.06` | `0.9999×` | `0` | `78.8%` | `1290.4` | `97.0` | `98.4%` | `[1494, 1598]` / `199` / `[9, 9]` |
| `G5_ep64_B64_s6` | `72 (9)` | `384 (384)` | `uniform_r98` | `602.85` | `602.38` | `1.0008×` | `0` | `87.6%` | `797.3` | `107.8` | `98.4%` | `[3007, 3128]` / `390` / `[18, 18]` |
| `G6_ep64_B128_s6` | `72 (9)` | `768 (768)` | `uniform_r98` | `1165.44` | `1165.30` | `1.0001×` | `0` | `90.6%` | `495.3` | `111.6` | `98.4%` | `[6053, 6238]` / `736` / `[27, 27]` |
| `S1_E576_local72_B16s6` | `576 (72)` | `96 (96)` | `uniform` | `926.09` | `925.29` | `1.0009×` | `0` | `14.2%` | `2828.1` | `15.6` | `87.2%` | `[730, 833]` / `22` / `[72, 72]` |

**核心對標結論**：
1. **100% 精度對齊**：10 組規格全數達成 `neq = 0, nan_inf = 0`，證明 TileLang Stage 4 與最新 `DeepGEMM-Ascend`（`fd5d22d`）在 Decode 全區間完全逐 bit 一致。
2. **效能幾乎完全打平**：中大 batch（`T ≥ 192`）與 `P2_skew`、`S1_E576` 差距 `< 0.1%`（`0.9999× ~ 1.0009×`）；極小 batch（`T = 4..96`）TileLang 穩定多出 **`+1.0 ~ +1.36 us`**（`1.0054× ~ 1.0094×`），屬固定核啟動/純量開銷差異。
3. **兩段式 Roofline 特性**：
   - `T = 4 → 24`（`B4s1 ~ B4s6`）：耗時幾乎釘死在 **`146 ~ 149 us`**（`MFU 3.8% → 22.1%`，`HBM ~2610 GB/s`，處於 9 專家 FP4 權重搬運 + 首尾串行下限區）。
   - `T = 96`（主規格 `P1`）：正處 **Memory-to-Compute 拐點**（`MFU = 67.6%`，`mad = 73.3%`，`aic_mte2 = 72.7%`，`HBM = 2089 GB/s`）。
   - `T = 192 → 768`（`B32s6 ~ B128s6`）：進入 **Cube Compute-bound 區**（`MFU 78.8% → 90.6%`，`mad 83.5% → 94.4%`）。

---

### 3.2 Layer 2a：5 階段硬體週期精細拆分（實卡 `asc_get_system_cycle()`）

| 規格（最慢 Rank） | 總耗時 (us) | 校準時鐘 (`ticks/us`) | `T_meta` (us) | `T_first_wave_wait` (us) | ↳ `aic_wait_b0` / `first_pull` | `T_compute_main` (us) | ↳ `aiv0_weights_span` | `T_tail_comm` (us) | `T_final_reduce` (us) | `T_cleanup` (us) | **首尾非重疊佔比** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`P1_ep64_uniform_r98`** (`rank1`) | `195.24` | `1005.8` | **`9.20`** (`4.7%`) | **`15.26`** (`7.8%`) | `15.22` / `2.73` | **`152.19`** (`78.0%`) | `158.15` | `0.00` | **`18.60`** (`9.5%`) | `0.00` | **`43.06 us (22.1%)`** |
| **`P2_ep64_skew_worst8`** (`rank0`) | `239.84` | `994.6` | **`9.39`** (`3.9%`) | **`13.25`** (`5.5%`) | `13.22` / `5.71` | **`202.01`** (`84.2%`) | `207.35` | `0.00` | **`15.19`** (`6.3%`) | `0.00` | **`37.83 us (15.8%)`** |
| `S1_E576_local72_B16s6` (`rank4`) | `926.39` | `998.5` | `16.91` (`1.8%`) | `4.76` (`0.5%`) | `5.61` / `0.00` | `892.91` (`96.4%`) | `889.63` | `0.00` | `11.80` (`1.3%`) | `0.00` | `33.47 us (3.6%)` |

**5 階段拆解暴露的三大關鍵瓶頸**：
1. **`T_final_reduce = 18.60 us`（佔 `P1` 總耗時 `9.5%`）**：
   - 在全部 GEMM 與 sentinel 結束後完全串行執行 `combine_reduce + RMSNorm`。先前程式碼審計已確認：當 `kRMSNorm=True` 時 `kPreloadStages` 被硬編碼為 `0`，徹底關閉了低延遲增量預載（Route Arrival Preload），所有 64 個 AIV 必須乾等最後一個 sentinel 到齊後才啟動 96 token 的規約與歸一化。
2. **`T_first_wave_wait = 15.26 us`（佔 `P1` 總耗時 `7.8%`）**：
   - `T_first_pull_from_meta` 僅 `2.73 us`，但 AIC 在 `wait_progress(kDispatched)` 竟空等了 **`15.22 us`**！原因在於 `T=96` 的 Shared Expert 僅需約 `~9 us` 便與 `T_meta` 同時結束，隨後 32 個 AIC 集體停擺等待 routed block 0（約 85 個 token）整塊拉完才發射第一波 GEMM1。
3. **`T_compute_main = 152.19 us`（`P1`）/ `202.01 us`（`P2_skew`）且 `aiv0_weights_span > T_compute_main`**：
   - `P1` 上平均每專家僅 `~85` tokens（`low_latency=True` 仍按 `M=128` 補零 `1.5×`）；`P2_skew` 上最熱專家 `352` tokens 跨過 `128`/`256` 門檻被迫拆成 2 個大 M-block，直接令 `T_compute_main` 暴增 **`+49.82 us`**。
   - 同時 `AIV0` 的 FP4 權重解包總跨度達 `158.15 us`（`P1`）與 `207.35 us`（`P2`），在 `T=4..24` 時整體有效 HBM 僅 `~2610 GB/s`（對比硬體實測上限 `3463 GB/s` 仍有約 `25%` 頻寬未吃滿）。

---

### 3.3 Layer 2b：白盒 EP64 跨機預測 & 動態慢網壓測掃描（對照 SGLang `272.71 us`）

| 情境檔（可替換跨機參數） | 參數 (`Δmeta / Δrtt / BW_inter / Δbar`) | 白盒預測 `P1` (均勻) | **實卡慢網注入 `P1` (`sim_max` / `mad`)** | **白盒預測 `P2` (EP64 最壞偏斜)** | 與 SGLang EP64 實測 **`272.71 us`** 對照 |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **`Optimistic`** | `+10 us / +4 us / 140 GB/s / +6 us` | `215.2 us` | `195.88 us` (`mad=73.7%`) | `259.8 us` | 樂觀網況下限 |
| **`Neutral`（中性基準）** | `+18 us / +8 us / 100 GB/s / +12 us` | **`233.2 us`** | **`224.71 us`** (`mad=64.8%`) | **`277.8 us`** | **與實測 `272.71 us` 僅差 `+5.1 us` (`+1.9%`)！** |
| **`Pessimistic`** | `+30 us / +15 us / 70 GB/s / +22 us` | `284.4 us` | `293.56 us` (`mad=50.1%`) | `306.8 us` | 通信擊穿計算遮蓋牆（`mad` 掉至 `50.1%`） |

> **方法論校驗說明**：
> - `Neutral` 檔下，`P2_ep64_skew_worst8` 白盒預測為 **`277.8 us`**，與 SGLang 實機 EP64 測得的 **`272.71 us`** 高度吻合（誤差 `< 2%`），且動態慢網壓測在 `Neutral (224.71 vs 233.2 us)` 與 `Pessimistic (293.56 vs 284.4 us)` 兩點亦與白盒公式收斂在 `~3.5%` 以內。
> - `Optimistic` 動態壓測（`195.88 us`）貼近原始 `P1`（`195.37 us`），揭示了一個重要硬體特性：**只要有效跨機頻寬 `≥ 130–140 GB/s`，`T=96` 的遠端 Pull/Push（`16.27 MB`）仍幾乎可被 `152 us` 的計算流水線掩蓋**；一旦有效頻寬跌破 `~110 GB/s`（跨機擁塞或慢網），通信會立即擊穿遮蓋牆使 `mad` 從 `73.7%` 驟降至 `64.8% → 50.1%`。

---

## 四、後續 Decode 優化優先級排序（基於本基線）

| 優先級 | 優化方向 | 對應瓶頸（`P1` 實測 / `EP64` 推估） | 核心思路 | 預期收益空間 |
| :---: | :--- | :--- | :--- | :--- |
| **P0** | **重啟並重構 `kRMSNorm=True` 的增量 Combine Preload + 融合尾段** | `T_final_reduce = 18.6 us`（`9.5%`） | 解除 `kRMSNorm=True` 時 `kPreloadStages=0` 的硬編碼限制；在最後幾個 M-block 計算同時增量累積已抵達的遠端 Combine 結果，尾段僅剩最後 1 條路 + RMSNorm；同時檢視 `T=96` 下 64 AIV 負載粒度 | `~8 – 13 us`（單機與 EP64 雙重受益，EP64 偏斜下收益更大） |
| **P0** | **壓縮 Block-0 首波冷啟動等待（`T_first_wave_wait`）** | `T_first_wave_wait = 15.3 us`（`7.8%`；EP64 `21–30 us`） | 調查為何 `first_pull=2.73 us` 而 `wait_b0=15.22 us`：將所有 32 個 AIV1 優先集中拉取 Block 0（或支援更細粒度/小塊 `M` 首波觸發），避免 32 個 AIC 在 Shared Expert 結束後集體空轉 | `~8 – 12 us`（EP64 跨機高 RTT 下收益更顯著） |
| **P1** | **Decode 小 `M` 自適應分塊（`M=64` / 細粒度 tiling）與偏斜均衡** | `P1` 85→128 補零浪費；`P2_skew` 跨 128 門檻 `+49.8 us` | 在 `low_latency` Decode 模式引入更緊湊的 `M` 分塊（如 `M=64` 或雙粒度排程）以減少 `1.5×–2×` padding 浪費並緩解 `P2_skew` 跳階效應；改善 `m_blks=9` 跨 32 AIC 的波次切分 | `P1 ~10–15 us`；`P2_skew ~20–35 us` |
| **P1** | **AIV0 FP4 權重解包與 HBM 帶寬利用率提升** | `G1..G3` `HBM=2610 GB/s`（僅佔實測上限 `75%`），`aiv0_w=158 us > compute=152 us` | 縮短 AIV0 解包流水啟動與 L2/GM 往返開銷，提升 `T=4..96` 小 batch 權重讀取逼近 `3200+ GB/s` | `T=4..96` 約 `10 – 20 us` |
| **P2** | **消除小 shape TileLang 固定開銷（`+1.1 us`）與 `T_meta` 壓縮** | `TL/AC = 1.0057× ~ 1.0094×`；`T_meta = 9.2 us`（EP64 `27–39 us`） | 檢查 TileLang 與 AscendC 在 `T=4..96` 的 `+1.1 us` 固定純量/launch 差；優化小 `T` 元資料寫入與前綴和同步次數 | `~2 – 5 us`（EP64 元資料可省 `5–10 us`） |

---

## 五、`lab950-8` 獨立測試環境復現指令

```bash
# 容器與固定工作目錄（lab950-8）
# Container: z00957040-megamoe (獨立容器，容器內 /etc/hccl_rootinfo.json 已切換為 layer 0 Direct-Mesh)
# Workspace: /home/z00957040/mega_moe_ws/{tilelang, DeepGEMM-Ascend, bench}

ssh lab950-8 "docker exec z00957040-megamoe bash -lc '
  set -euo pipefail
  source /mnt/share/l30058153/cann/cann-9.3.0/set_env.sh
  export HCCL_NPU_SOCKET_PORT_RANGE=20000-20063
  export PYTHONPATH=/home/z00957040/mega_moe_ws/bench:/home/z00957040/mega_moe_ws/bench/standalone_ops:/home/z00957040/mega_moe_ws/DeepGEMM-Ascend:/home/z00957040/mega_moe_ws/tilelang:/home/z00957040/mega_moe_ws/tilelang/3rdparty/tvm/python
  cd /home/z00957040/mega_moe_ws/bench
  python3 stage4_ep64_proxy_bench.py --run-stress-sweep --output-json /home/z00957040/mega_moe_ws/bench/ep64_baseline.json --port 29736
'"
```

---

## 六、GLM-CSA `soft_clamp` 與 SGLang `shared_routed_post_scale` 移植驗收記錄（2026-12-15）

已將上游 `feat/glm-soft-clamp-post-scale`（`34ea6ac`）精準移植至本地簡化優化版 [`tilelang_mega_moe_stage4.py`](../tilelang_mega_moe_stage4.py)（保留 2-row 展開、`vexpdif`、`ftz_true`、`PK4_B32`、`ONEPT_B16` 與 opt-in 打點/慢網鉤子）與 [`mega_moe_stage4_comm.hpp`](../standalone_ops/mega_moe_stage4_comm.hpp)，並於 `lab950-8` 以 [`test_stage4_glm_sglang_parity.py`](../test_stage4_glm_sglang_parity.py) 完成全 4 組 8 卡實測（`E=72, T=96, uniform_r98, clamp=7.0`）：

| 測試項目 | 模式設定 | 8 卡 `max` 延遲 (us) | 精度 / 對拍驗證 | Rank-0 PMU 重點 |
| :--- | :--- | :---: | :--- | :--- |
| **TEST 1（預設回歸）** | `soft_clamp=False, post_scale=None, RMSNorm=True, ll=True` | **`195.19`**（AC `194.45`, **`1.0038×`**） | `neq = 0` vs AscendC，`det_neq = 0, nan = 0` | 零退化 |
| **TEST 2（GLM-CSA）** | `soft_clamp=True, post_scale=None, RMSNorm=True, ll=True` | **`195.57`**（僅 `+0.38 us`） | `cos = 0.999996, rel_l2 = 2.801e-3`，`det_neq = 0, nan = 0` | `mad=73.8%, aiv_vec=36.0%`（完全隱藏於 Cube 後） |
| **TEST 3（SGLang 全有效）** | `soft_clamp=True, post_scale=2.5, RMSNorm=False, ll=True/False` | **`ll1 = 188.57`** / `ll0 = 241.56` | **`ll_parity_neq = 0`**，`cos = 1.000000, rel_l2 = 8.622e-5` | `mad=75.1%, aic_mte2=74.6%, aiv_vec=36.5%` |
| **TEST 4（SGLang 含 `-1` 遮蔽路由）** | `soft_clamp=True, post_scale=2.5, RMSNorm=False`（含 0 有效路由與部分遮蔽） | — | **`ll_parity_neq = 0`**，`cos = 1.000000, rel_l2 = 7.426e-5` | 驗證 `with_sglang_route_weights<false>` 與預載路徑一致 |

---

## 七、Decode P0 優化迭代與 8 卡實測驗收記錄（2026-12-16）

> **證據邊界**：本節 Round 1 / 2A / 2C / 3A / 3B 數據皆為 **`lab950-8` 全 8 卡獨佔實測**；Round 4 因 `lab950-6..10` 全數被其他長時任務/CI 佔用，已主動回退未實測變更，確保本地工作樹維持在 **100% 8 卡驗證通過的 Round 3A** 狀態（全 5 組 Decode 核心/小 batch 規格 `neq = 0` 且全面反超 `DeepGEMM-Ascend`）。

### 7.1 32 核逐核硬體時間軸深度診斷（修正原始假設）

在動手實作 P0 之前，對 `P1_ep64_uniform_r98`（`RMSNorm=True` 與 `SGLang+GLM` 雙模式）導出了全部 32 個核組的 `asc_get_system_cycle()`（`~990 ticks/us`）逐核時間戳，推翻了原聚合統計的兩項直覺誤判：

1. **P0-B（`T_first_wave_wait = 15.26 us`）並非 32 核集體停擺**：
   - `24` 個 AIC（`0..11, 16..27`）在 `t = 2.5 → 23.5 us` 執行 `Shared Linear1`（`44 MB` FP8 權重，約 `21 us`），結束後立即零等待切入 Routed Block 0（`23.4 → 23.7 us`）。
   - 僅有跳過 `Shared Linear1` 的 `8` 個 AIC（`12..15, 28..31`）在 `t = 9.3 → 15.4 us` 實質空等 Block 0 `kDispatched`（真實空等僅 **`6.0 us`**；原 `15.26 us` 是跨核 `max(slot6) - min(slot5)` 把 Shared-L1 核與非 Shared-L1 核混算所致）。
   - 更關鍵的是，這 `8` 個核最終仍在 `t = 172.5 us` 完成全部 GEMM，比關鍵路徑核（`cores 0..3, 16..19`，執行 `1 ShL1 + 7 RL1 + 8 RL2 + 1 ShL2 = 17` 任務，結束於 **`178.5 us`**）**早了 `6.0 us`**！因此單純加速 Block 0 到達對 `P1` 端到端收益極小，必須與 P1 的 Shared/Routed 負載均衡聯合處理。
2. **P0-A（`T_final_reduce = 18.60 us`）才是真關鍵路徑瓶頸**：
   - `low_latency=True` 下 `Shared Linear2`（`28` N-blocks，`~9–11 us`）被延後至所有 Routed GEMM 之後、結束於 `174.7–178.5 us`（比 AIV1 Combine Push 完成晚約 `+3 us`）。
   - 原本 `kHasRMSNorm=True` 硬關了 `kPreloadStages=0` 且退化為 `6400 + 768` 兩塊切分，導致所有 32 個 AIV0 在 `163 → 178.5 us` 白白空轉 `15.5 us`，尾段串行耗時高達 `18.6 us`（`P2_skew` 為 `15.2 us`）。

### 7.2 保留優化項（Round 3A — 8 卡全過且反超 AscendC）

修改集中於 [`mega_moe_stage4_comm.hpp`](../standalone_ops/mega_moe_stage4_comm.hpp)：

1. **重啟 `kHasRMSNorm=True` 低延遲增量預載（Route Arrival Preload）+ 零切分單塊 UB 佈局**
   - 保留 UB 頂端 256B（`kFinalRMSNormEnd`）避開 `kUbReadySentinel`，於 `Shared Linear2` 期間背景非同步預載 `rms_weight`，並以 `PIPE_MTE3 → PIPE_MTE2` 事件（`kOutputRowEmpty`）消除同步停頓。
   - 取消 `6400 + 768` 兩段切分（`18` 次 DMA 降至 `9` 次），並採用**自適應半行 3-stage FIFO 預載（`kFinalRMSHalfPreload`）**：當 `num_max_tokens_per_rank > 64`（如 `T=96`）時啟用 3-stage 半行預載以覆蓋 2-token AIV 的第二個 token；當 `≤ 64`（如 `G1..G3`）保持 1-stage 全行預載避免單 token 翻倍 DMA。
2. **`vf_rms_norm` 寬度翻倍（64-ch → 128-ch）+ `vf_combine_reduce` 2× 通道展開**
   - `vf_rms_norm` 改用 `asc_loadalign + asc_intlv` 單拍處理 128 通道 BF16（減半迴圈開銷）；`vf_combine_reduce` 採用 2× 通道展開（256 ch/iter，嚴格保持由左至右 `square_sum` 累加順序，維持逐 bit 一致）。
3. **SGLang 路徑剔除無效 `topk_weights` 搬運**
   - `kSGLangSharedExpert=True` 下路由權重延至終端 Combine 套用，跳過 `build_metadata_vf` 讀取與 `aiv1_advance_dispatch_pull` 寫回 `routed.topk_weights`。

### 7.3 8 卡實測對標結果（Round 3A vs 基線 vs DeepGEMM-Ascend）

| 規格代號 | Baseline TL (us) | **Round 3A TL (us)** | 相比 Baseline | **同場 AscendC (us)** | **Round 3A / AC** | `neq` / 精度 | `T_final_reduce` 變化 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`P1_ep64_uniform_r98`** (`T=96`) | `195.37` | **`189.37`** | **`-6.00 us` (`-3.07%`)** | `194.39` | **`0.9742×`（反超 `-5.02 us`）** | `neq = 0` | `18.60 → 11.3 us` |
| **`P2_ep64_skew_worst8`** (`T=96`) | `239.11` | **`235.07`** | **`-4.04 us` (`-1.69%`)** | `239.73` | **`0.9806×`（反超 `-4.66 us`）** | `neq = 0` | `15.19 → 8.5 us` |
| `G1_ep64_B4_s1` (`T=4`) | `146.09` | **`144.40`** | **`-1.69 us` (`-1.16%`)** | `145.08` | **`0.9953×`（反超）** | `neq = 0` | — |
| `G2_ep64_B16_s1` (`T=16`) | `147.98` | **`146.04`** | **`-1.94 us` (`-1.31%`)** | `146.85` | **`0.9945×`（反超）** | `neq = 0` | — |
| `G3_ep64_B4_s6` (`T=24`) | `149.48` | **`147.05`** | **`-2.43 us` (`-1.63%`)** | `148.52` | **`0.9901×`（反超）** | `neq = 0` | — |
| `TEST 2` (`GLM soft_clamp, RMS=1`) | `195.57` | **`189.58`** | **`-5.99 us` (`-3.06%`)** | — | — | `cos=0.999996, det_neq=0` | — |
| `TEST 3/4` (`SGLang+GLM, RMS=0`) | `188.57` | **`189.36`** (`ll0=240.87`) | 持平（±0.8 us 波動） | — | — | `ll_parity_neq=0, cos=1.000000` | — |

> **尚未重測範圍（待 8 卡空閒後補齊）**：中大 batch（`G4..G6`, `S1`）全表回歸、Layer 2 慢網掃描更新，以及已暫時回退的 Round 4 實驗（32 核 `build_metadata_vf` + 尾段 Combine Push 突發排空）。

### 7.4 已嘗試但回退的實驗（負向證據存檔）

| 實驗代號 | 嘗試內容 | 實測結果 | 失敗根因與處置 |
| :--- | :--- | :--- | :--- |
| **Round 2A** | SGLang（`RMSNorm=False`）啟用 64-AIV 半行切分（`kFinalNoRMSChannelSplit=2`） | `TEST 3` 由 `188.57 → 190.77 us`（**退化 `+2.20 us`**，`aic_cycles` 上升 `+150k`） | 3-slot 預載在 `Shared Linear2` 期間過早觸發 24 次 MTE2 DMA，與 AIC 爭奪 L2 頻寬並增加 VF 發射次數；**已回退至 `1u`** |
| **Round 2C (無條件)** | 對所有 `RMSNorm=True` 規格無條件啟用 3-stage 半行預載 | `P1/P2` 再降 `0.4–1.0 us`，但 `G1..G3` 退化 `+0.7..+1.1 us` | `T ≤ 64` 每 AIV 僅 1 token，半行拆成 2× DMA 得不償失；**改為 `max_tokens > 64` 自適應開關後雙贏** |
| **Round 3A (SGLang 2× 展開)** | 在 `vf_combine_reduce_sglang` 加入 2× 通道展開 fold expression | 編譯 `sglang_ll0` 動態通道數時觸發 `bisheng` LLVM `InstructionCombiningPass` 崩潰 | 僅對 `vf_combine_reduce` 保留 2× 展開，`vf_combine_reduce_sglang` 維持 1× 迴圈 |
| **Round 3B** | 將 `Shared Linear2` 提前至 Routed 中段排程以消除尾端 `+3 us` | 精度破壞（`neq=3,931,197`）且耗時惡化至 `196.14 us`（**`+6.8 us`**） | `L1B` 權重緩衝區所有權僅在 `Shared L1 → Routed` 與 `Routed 全數結束 → Shared L2` 交接一次，中途插隊引發 `L1B` 競爭；**已回退** |
| **Round 4 (P0-B)** | 32 核 `build_metadata_vf` + 尾段 Combine Push 突發排空 | 因 5 台設備全數被佔用未及完成 8 卡實測（且靜態審查發現 32 核寫同一遠端 `expert_recv_count` L2 sector 可能有寫競爭風險） | **已主動回退至已驗證 Round 3A**，留待空閒機位以獨立 A/B 實驗檢驗 |

### 7.5 實測新發現的優化機會（供下階段與 P1 聯合規劃）

1. **跨階段核負載重排（解決 `178.5 us vs 167.2 us` 的 `11.3 us` AIC 核間極差）**：`Shared Linear1`（24 N-blocks，`~21 us`）固定只分給 `cores 0..11, 16..27`，導致 `cores 0..3, 16..19` 多扛 1 個任務（`17 vs 16`）成為關鍵路徑，而 `cores 4..5, 20..21` 早 `11.3 us` 完工。結合 P1 Decode 小 `M` / 細粒度 N 分塊可望重奪 **`~6–10 us`**。
2. **延遲觸發（L2 友善）的尾段 2-vs-1 Token 負載均衡**：Round 3A 之後 `P1` 最後 `14 us`（`175 → 189 us`）的最大剩餘浪費來自 `T=96` 分給 64 AIV 時的整數不均（32 個 AIV 算 2 token 耗 `14.2 us`，另 32 個算 1 token 耗 `6.6 us` 後乾等 **`7.6 us`**）。既然 Round 2A 證明「早發 3-slot 預載撞 L2」是主因，可改採**待 `Shared Linear2` 完成後（或僅對第 2 個 token）才啟用 64-AIV 半行協作**，在不傷 `aic_cycles` 的前提下吃掉這 `~4–6 us` 尾差（同時嘉惠 `RMSNorm=True` 與 `SGLang+GLM`）。
3. **小 shape 剩餘 `+1.0 us` TileLang 固定開銷審計**：檢視生成 `.asc` 的純量序言與核啟動參數傳遞，進一步拉大相對 AscendC 的領先幅度。

---

## 8. 上游 EP64 URMA + Sentinel 合併與回歸驗證（`63bd4bf` / `f2e177b` / `77f9aec`）

### 8.1 合併內容摘要（統一工作樹 `../tilelang-dev-worktree/mega-moe`）

將上游 `Private-ascend/main` 最新 3 筆提交（`63bd4bf`、`f2e177b`、`77f9aec`）完整合入本地 `feat/mega-moe` 分支，同時保留本地精簡 TileLang DSL 結構與所有既有特性：

1. **EP64 跨機 2-lane HCOMM URMA + 雙緩衝 `0xFF` Sentinel 協議**
   - 新增零 PyTorch 依賴 C++17 動態庫 `standalone_ops/tl_urma_channels.cpp` 及 Python 端 `ensure_urma_lib()`、`UrmaChannelManager`、雙緩衝 `Stage4WorkspaceLayout`（`ws_bytes = 339,738,624` 與上游逐 byte 一致）及 `init_workspace(..., use_sentinel=True)`。
   - 合入設備端 `namespace urma` POD ABI、2-lane URMA Combine Push + Drain、`kCanFastRMSNormSentinel`（512B URMA sentinel + 預解包 FP32 `rms_weight` + FP32 累加 + 雙緩衝輸出）及 2-stage `l1_ub_stage`（`aic_stage[5]` / `epi.l1_ub_stage`）。
2. **低延遲核內改進 + 精簡 DSL 結構保留**
   - 合入 `kInterleaveNZ`（256B 交錯 AIV0 `aiv0_process_task_ll`）、AIC `L0A/L1B` 重疊、2-row `dispatch_pair` 與 `shared_l1_needs_credit`。
   - 保留本地 TileLang DSL `run_aic_k_loop`（剔除上游死碼 `DynScheduleTable`、未用 `vf_swiglu_quant_fast` 與 30 參數 C++ `aic_run_gemm_m128_*`）、Prefill `vexpdif`/`ftz_true`/`PK4_B32`/`ONEPT_B16`、GLM `soft_clamp` + SGLang `shared_routed_post_scale`、Round 3A 非 Sentinel MTE `RMSNorm` 預載，以及零開銷 opt-in trace/慢網注入鉤子。
3. **回歸測試期間發現並修復的關鍵問題**
   - **修復上游 Decode `Routed → Shared Linear 2` 硬體 `L1B` 覆寫競爭（重要）**：`63bd4bf`/`77f9aec` 的 `L0A/L1B` 重疊在 Routed `is_m128_const` 任務中會於 `load_l0b` 讀取 `l1b` 之前提前釋放 `MTE1_MTE2(s_l1)` 供 `l1a` 重用；當 Decode 最後一個 Routed 任務立即切換至 `Shared Linear 2`（`is_shared=1`）時，`PIPE_MTE2` 搶先消費該提前旗標並以 Shared L2 權重覆寫 `l1b[0..2]`，引發全模式非確定性（單卡 4 輪 `d01 ~ 244k–526k`）。在 `aic_next_task` 增加 `first_handoff = 2`（由 Routed 切回 Shared L2 時一次性回收 `MTE1_MTE2(0..2)` 再重發）後，全模式 4 輪確定性降至 `det_neq = 0`（零常規迴圈開銷）。
   - **修復 Prefill `vf_combine_reduce<true>` 動態通道數觸發 `bisheng` LLVM `InstructionCombiningPass` 段錯誤**：2× 通道展開限定於 `if constexpr (kLowLatency)`。
   - **修正測試腳本雙緩衝對稱空間配置**：`test_stage4_glm_sglang_parity.py` 與 `stage4_ep64_proxy_bench.py` 改以 `max(ac_bytes, tl_layout_bytes)` 配置底層 `deep_gemm._C.SymmBuffer`，避免雙緩衝 workspace 超出預設 `SymmBuffer` 大小。

### 8.2 回歸驗證矩陣（含誠實證據範圍）

| 驗證項目 | 環境與規格 | 實測結果 | 狀態 |
| :--- | :--- | :--- | :---: |
| **`libtl_urma_channels.so` 建置** | `lab950-8` & `lab950-10` CANN 9.3.0-beta.1 | `47,920 B`，`ensure_urma_lib()` 載入成功 | **PASS** |
| **64 卡 EP64 URMA 編譯（RMSNorm=True / SGLang+soft_clamp）** | `num_ranks=64, E=576, T=96, H=7168, I=3072, combine_urma=True` | 雙變體編譯成功，`ws_bytes = 339,738,624`（與上游一致） | **PASS** |
| **4 卡多卡 P2P — TEST 1 (`default_ll1` vs AscendC)** | `lab950-10` NPU 2–5, `E=72 (E_loc=18), T=96, K=8, SH=1` | **`TL=265.88 us vs AC=281.65 us (0.9440×, -5.60%)`**, `neq=0`, `det_neq=0`, `nan=0` | **PASS** |
| **4 卡多卡 P2P — TEST 2 (`GLM soft_clamp`, RMS=True)** | 同上 | `266.65 us`, `det_neq=0`, `nan=0`, `cos=0.999996`, `rel_l2=2.829e-3` | **PASS** |
| **4 卡多卡 P2P — TEST 3 (`SGLang 2.5 + soft_clamp`, all-valid)** | 同上 | `ll1=263.33 us`, `ll0=422.29 us`, `ll_parity_neq=0`, `det_neq=0`, `cos=1.000000` | **PASS** |
| **4 卡多卡 P2P — TEST 4 (`SGLang 2.5 + soft_clamp`, masked `-1`)** | 同上（含 0 有效路由 token） | `ll_parity_neq=0`, `det_neq=0`, `nan=0`, `cos=1.000000` | **PASS** |
| **4 卡多卡 P2P — TEST 5 (`sentinel_ll1` 雙緩衝 4 輪 vs `default_ll1`)** | 同上（交替 bank 0 / bank 1） | `272.81 us`, **`neq_vs_default=0`**, **`det_neq_4runs=0`**, `nan=0` | **PASS** |
| **1 卡 Prefill (`ll=False`) vs AscendC + 4 模式確定性** | `lab950-8` 空閒 NPU 6, `E=9, T=96` | `prefill_ll0` vs AC `neq=0`; `def/sc × ll1/sent` 均 `d01=d12=d23=0` 且 MTE vs Sentinel `neq=0` | **PASS** |
| **8 卡全卡實測 & 8 機 64 卡 EP64 URMA 實測** | 5 台 8 卡機皆有他人在跑 / 8 機協調中 | **未執行（`not_run`）** — 已備妥單行指令待 8 卡或 8 機就緒後直接執行 | **PENDING** |

---

## 九、合併後 8 卡基線補測、方向 1 + 方向 2 優化與方向 3 評估（2026-12-16）

> **證據邊界**：
> - **9.1 合併後基線**為 `lab950-8` 全 8 卡空閒獨佔實測（[`ep64_post_merge_baseline.json`](./ep64_post_merge_baseline.json)）。
> - **9.2 方向 1 + 方向 2 優化驗證**因後續 `lab950-8` NPU 0 被他人單卡 CI 佔用（其餘 4 台 8 卡機亦佔用），改在 `lab950-8` 完整空閒的 **NPUs 4–7（4 卡多卡 P2P）** 以 `E=36 (E_local=9，精確還原 EP64 m=9 排程)` 與 `E=72 (E_local=18，同卡三輪 A/B)` 完成全數 10 組精度/性能回歸，並於 CPU 側通過 EP64 URMA+Sentinel（`RMSNorm=True` & `SGLang+GLM`）雙變體離線編譯；**8 卡全表最終複測標註為 `pending`（待 8 卡空閒後一鍵補齊）**。

### 9.1 上游合併後 `lab950-8` 8 卡基線（含 5 階段硬體時間軸）

| 規格 / 模式 | 合併前 R3A TL (us) | **合併後 TL `max` (us)** | 同場 AscendC `max` (us) | **TL / AC** | `neq` / 精度 | 關鍵指標 |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `P1_ep64_uniform_r98` (`T=96`) | `189.37` | **`191.49`** (`TEST 1: 190.10`) | `196.05` (`194.61`) | **`0.9767×`** | `neq=0` | `MFU=68.9%`, `HBM=2131 GB/s`；5 階段：`meta=9.6, fw=16.4, cmp=155.1(aiv0_w=160.0), red=10.9` |
| `P2_ep64_skew_worst8` (`T=96`) | `235.07` | **`237.18`** | `242.69` | **`0.9773×`** | `neq=0` | `mad=81.0%`；5 階段：`meta=11.0, fw=14.2, cmp=202.4(aiv0_w=206.6), red=9.6` |
| `G1_ep64_B4_s1` (`T=4`) | `144.40` | **`134.69`** | `146.00` | **`0.9226×` (`-11.31 us`)** | `neq=0` | `HBM=2825.7 GB/s`（`kInterleaveNZ` 吃掉 AIV0 瓶頸） |
| `G2_ep64_B16_s1` (`T=16`) | `146.04` | **`137.70`** | `147.57` | **`0.9331×` (`-9.87 us`)** | `neq=0` | `HBM=2817.8 GB/s` |
| `G3_ep64_B4_s6` (`T=24`) | `147.05` | **`138.93`** | `149.42` | **`0.9298×` (`-10.49 us`)** | `neq=0` | `HBM=2807.3 GB/s` |
| `G4_ep64_B32_s6` (`T=192`) | `335.03` | **`331.96`** | `336.39` | **`0.9868×` (`-4.43 us`)** | `neq=0` | `MFU=79.5%` |
| `TEST 2` (`GLM soft_clamp`, `RMS=1`) | `189.58` | **`190.33`** | — | — | `cos=0.999996, det=0` | `mad=74.5%` |
| `TEST 3/4` (`SGLang 2.5 + GLM`) | `189.36` | **`188.63`** (`ll0=240.44`) | — | — | `ll_parity=0, cos=1.000` | masked `-1` 全過 |
| `TEST 5` (`sentinel_ll1`) | — | **`197.81` (`r0=186.1`)** | `194.61` | `r0=0.956× / max=1.016×` | `neq_vs_def=0, det4=0` | 暴露 `FastRMSNormSentinel` `max` 與 `r0` 達 `+11.7 us` 尾差 |

### 9.2 方向 1 + 方向 2 優化實作（Why / How / Effect）

修改均集中於 [`mega_moe_stage4_comm.hpp`](../standalone_ops/mega_moe_stage4_comm.hpp)：

1. **方向 1A（`FastRMSNormSentinel` 稀疏重置與 `Shared Linear2` 期間預載）**：
   - **Why**：`kHasRMSNorm=True` 時 `kSentinelChunkBytes/WriteBytes` 被硬鎖為 `256B/256B`（URMA 無法享 `512B/32B` 16× 稀疏重置），且所有 64 AIV 乾等 `shared_output_ready` 才開始搬運 8 條 routed 行（`115 KB`）。
   - **How**：在 `kCombineUrma=True` 下解除 `!kHasRMSNorm` 限制啟用 `512B/32B` 16× 稀疏重置（MTE 則維持 `256B/256B` 避免 128B L2 sector 32B RMW 回退）；並在 `combine_reduce_final` 等待 `shared_output_ready` 期間，若首 token 的 8 條 routed 尾探針皆通過即先 2D strided DMA 預載至 `ub_reduce_inputs[0]`，待 `Shared L2` 就緒僅補讀 1 條 `shared_output`（`14 KB`）。
2. **方向 1B（將 `FastRMSNorm` 搬移至非 Sentinel 主路徑 `kCanFastRMSNormNoSentinel`）**：
   - **Why**：`TEST 5` Rank 0（`186.1 us`）證明預解包 FP32 `rms_weight` + FP32 累加 + 雙緩衝輸出 + 1-shot 2D DMA 顯著快於半行 BF16 路徑。
   - **How**：複用 `vf_combine_reduce_rms_sentinel_f32<..., kCheckSentinel=false>`（零 sentinel 開銷、逐 bit 一致）與 `vf_rms_norm_f32`，並保留增量 route-arrival 預載與全就緒 1-shot 2D DMA。
3. **方向 1C（SGLang `T=96` 零同步 64-AIV 半行尾波均衡 `kCanHalfTailNoRMS`）**：
   - **Why**：`T=96` 派給 64 AIV 時，尾波 32 token 由 AIV `0..31` 獨扛而 AIV `32..63` 閒置。
   - **How**：在 `!kHasRMSNorm && !kSentinel` 下，首波 `0..63` 維持整行零額外開銷；尾波 `64..95` 由 AIV `0..31` 處理 `[0..H/2)`、AIV `32..63` 處理 `[H/2..H)`，零核間同步且逐 bit 等價。
4. **方向 2（零波次破壞的純 `Shared Linear2` 跨階段核負載均衡 `kCanBalanceShL2`）**：
   - **Why**：`take_linear_task` 使 `cores 0..5` 同時承擔 `1 ShL1 + 7 RL1 + 8 RL2 + 1 ShL2`，較提早 `11 us` 完工的 `cores 8..11` 多出一個完整任務。
   - **How**：僅在進入 `BlockPhase::kSharedLinear2`（`num_shared_m_blocks == 1`）時以確定性權重（`16/22/11/19`）將 14 個 `ShL2` 任務轉移給最早結束 Routed GEMM 的核（`m=9` 時 `cores 0..5` 跳過 `ShL2`、`cores 8..11` 承接 2 個 `ShL2`），完全不觸動 `RL1`/`RL2`/`AIV0` 與波次完工順序。
5. **已嘗試並回退的負向實驗（誠實留存）**：
   - **`MTE+Sentinel` `128B/32B` 稀疏重置**：在 `!kCombineUrma` 上將 56 次連續 256B 寫入拆成 112 次 32B 寫入，引發 128B L2 sector RMW 與 `aic_cycles` 上升，使 `TEST 5` 反慢 `+2.1 us`；**已回退（僅對 `kCombineUrma=True` 啟用 `512B/32B`）**。
   - **貪心 `RL2` 尾波重排（`compute_tail_plan`）**：雖通過 `neq=0`，但拆散最後 2 個 M-block 的波次平行度（延後 `kLinear2Ready` 與 Combine Push）並增加輪詢純量開銷，令 `E=72` 回退 `+1.8 ~ +2.5 us`（`+102k..+158k aic_cycles`）；**已回退並改為上述純 `Shared Linear2` 平衡器**。

#### 同機同卡 4 卡多卡 P2P A/B 實測結果（`lab950-8` NPUs 4–7，全數 `neq=0, det=0, nan=0`）

| 規格與測試項 | Dir1 單獨 (`128B/32B` RMW) | Dir1 修正 + 貪心 RL2（回退） | **Dir1 修正 + 純 ShL2 平衡（保留）** | 同場 AscendC (us) | **TL / AC** | 關鍵變化 |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`E=36 (E_loc=9, m=9)` — TEST 1 (`default_ll1`)** | — | `228.73` | **`228.25`** | `233.99` | **`0.9755×` (`-5.74 us`)** | 較貪心 RL2 改善 `-0.48 us` |
| **`E=36 (E_loc=9, m=9)` — TEST 2 (`GLM soft_clamp`)** | — | `228.66` | **`227.92`** | — | — | `-0.74 us`，`cos=0.999996` |
| **`E=36 (E_loc=9, m=9)` — TEST 3 (`SGLang+GLM`)** | — | `226.23` | **`224.71`** | `233.99` | **`0.9603×` (`-9.28 us`)** | 較 `default_ll1` 再快 **`-3.54 us`**，`cos=1.000` |
| **`E=36 (E_loc=9, m=9)` — TEST 5 (`sentinel_ll1`)** | — | `236.75` (`r0=229.7`) | **`234.01` (`r0=229.7`)** | — | — | `-2.74 us`，`neq_vs_def=0, det4=0` |
| **`E=72 (E_loc=18)` — TEST 1 (`default_ll1`)** | `267.55` | `268.00` | **`266.68`** | `282.19` | **`0.9450×` (`-15.51 us`)** | 三輪最佳，零回退 |
| **`E=72 (E_loc=18)` — TEST 2 (`GLM soft_clamp`)** | `268.25` | `270.05` | **`268.26`** | — | — | 消除貪心 RL2 的 `+1.80 us` 退化 |
| **`E=72 (E_loc=18)` — TEST 3 (`SGLang+GLM`)** | `263.75` | `266.22` | **`263.57`** | `282.19` | **`0.9340×` (`-18.62 us`)** | 較 `default_ll1` 再快 **`-3.11 us`**，反超 AC `18.6 us` |
| **`E=72 (E_loc=18)` — TEST 5 (`sentinel_ll1`)** | `274.89` (`r0=270.8`) | `272.79` (`r0=271.8`) | **`272.32` (`r0=268.3`)** | — | — | **`max -2.57 us` / `r0 -2.5 us`**，`aiv_cycles -448k` |

### 9.3 方向 3（`M=64` 小分塊）白盒評估結論：**不建議實施**

對合併後程式碼與 8 卡 PMU 數據做白盒核對後，判定原定的方向 3（Decode `BLOCK_M=64` 切塊）**為負收益方向，不應執行**：
1. **硬體 Cube 本就無 `M=128` 補零浪費**：[`tilelang_mega_moe_stage4.py`](../tilelang_mega_moe_stage4.py#L1230-L1232) 已依 `aligned_m = ceil(valid_m / 16) * 16` 以 **16 行分形粒度**驅動 `asc_mmad_mx`（`P1` 平均 `85 → 96` 僅 `12.9%` 補零，並非 `1.5×`）。
2. **將 `BLOCK_M` 縮至 64 會翻倍 FP4 權重 HBM 流量**：`P1` 平均每專家 `85` tokens 若拆成 `64 + 21` 兩個 M-block，會迫使 `AIV0` 與 `AIC` 將每專家 `44 MB` 權重重讀兩遍（`9 → 18` M-blocks），在小/中 batch 權重搬運受限區直接造成 **`+100 us` 以上嚴重退化**。
3. **`P2_skew` 增時主因為 `+33%` token 偏斜（Cube 已 81% 飽和）**：`P2_skew` 的 `recv=1020` 較 `P1`（`768`）多出 `29.2%` FLOPs（`155.1 × 1.292 = 200.4 us ≈ 實測 202.4 us`），且 `mad` 已高達 **`81.0%`**，屬於演算法/路由負載不均本質下限，無法靠縮減 `BLOCK_M` 消除。

---

## 十、8 卡複測證偽回退、真實 8 機 64 卡實測校準與對標 URMA AscendC 新一輪優化（2026-12-16）

### 10.1 8 卡全量複測對 9.2 兩項子優化的證偽回退（`lab950-8` 全 8 卡空閒）

在 `lab950-8` 全 8 卡獨佔實測中（[`ep64_dir12_8card_results.json`](./ep64_dir12_8card_results.json) vs [`ep64_dir1ac_8card_results.json`](./ep64_dir1ac_8card_results.json)），驗證出 9.2 中兩項在 4 卡上未顯露的負優化並立即回退：
- **回退方向 2（`kCanBalanceShL2`）**：當 `m=9`（`ShL2=14` tasks / `16` cores）時，上游 `phase_offsets[3]` 本就確保每核 ≤1 個 `ShL2` 任務並跳過 `cores 4..5`；貪心重排反而把 2 個 `ShL2` 串行堆疊到 `cores 8..11`，造成 `P1` `T_compute_main` 回退 `+3.0 us`、`TEST 1/2/3` 回退 `+3.2 ~ +7.1 us`。
- **回退方向 1B（`kCanFastRMSNormNoSentinel`）**：停用了上游既有的 `kFinalRMSHalfPreload=2` 雙緩衝，使非 Sentinel RMSNorm 的 `MTE2` 與 `V` 串行化，造成 `P1/P2` `reduce_rms` 回退 `+0.54 ~ +0.73 us`。
- **僅保留方向 1A + 1C 後 8 卡全線恢復並優於基線**：`P1 = 190.24 vs AC 194.39 us (0.9787×)`、`P2_skew = 234.58 vs AC 238.96 us (0.9817×)`、`G1..G4 = 0.9270× ~ 0.9854×`，全數 `neq=0`。

### 10.2 真實 8 機 64 卡 EP64 首輪實測與 URMA AscendC 1:1 校準

內網 8 機 64 卡首輪實測（[`ep64_results.json`](file:///D:/code/transfer-pri/I6/2612162152/ep64_results.json)、[`ep64_real64_calibration_report.md`](./ep64_real64_calibration_report.md)）全數 `neq=0 / det4=0 / nan=0`：
- **主規格 `T=96`**：`TL_URMA_Sentinel = 222.15 us (mean 214.82, mad 70.6%)`，對標同場容器內 MTE 版 `AscendC_DeepGEMM`（`292.58 us`）快 `-70.43 us (0.7593×)`；對標 **B09 URMA 版 AscendC**（`220.83 us max / 212.07 us mean / mad 73.9% / aiv_vec 31.1%`）差 `+1.32 us max / +2.75 us mean`；但 **`GLM soft_clamp`（`225.59 us, aiv_vec 41.1%`）** 與 **`SGLang+GLM`（`227.70 us, aiv_vec 42.1%`）** 暴露出 `+3.4 ~ +5.6 us` 額外開銷。
- **單機代理建模校準**：實測跨 8 機增量為 `T=4: +10.71 us`、`T=16: +15.08 us`、`T=24: +16.04 us`、`T=96: +31.91 us`（對比建模 Neutral 預測 `228.8 us` 誤差僅 `2.9%`）、`T=192: +64.99 us`。
- **8 機腳本修正（已併入 [`bench_ep64_stage4.py`](../bench_ep64_stage4.py) / [`run_ep64_node.sh`](../run_ep64_node.sh)）**：自動偵測並啟用 `deep_gemm` URMA API（支援 `DEEP_GEMM_PATH` 指向新版 URMA `DeepGEMM-Ascend`，若容器為 MTE-only 則明確標註並同步對標 B09 URMA 基線 `220.83 us`）；修正 `skew` 路由為 DeepGEMM 蛇形打散 `(-log u)^0.80`（消除 `max_e=5165` 異常）；`PART 3` 改為同 stream 3 次背靠背穩態發射消除 Host barrier 啟動偏斜並以 `1000 MHz` 校準；預設 `TORCH_CPP_LOG_LEVEL=ERROR` 靜音無害的 `c10d` 反向 DNS 警告。

### 10.3 對標 URMA AscendC 新一輪優化（`Opt A2 + Opt B + Opt C1 + 4-way vdiv`）

> **證據邊界**：因 5 台 8 卡機持續被他人佔用，本輪優化於 `lab950-10` 單張空閒 **NPU 7** 以 **`world_size=1, E=9 (E_local=9), T=96`**（1:1 精確還原 EP64 單卡 AIC/AIV 算力、向量與 Combine Reduce 負載）完成同卡前後 A/B、多 shape（`T=4, 24, 64, 96, 100, 192` + 極值溢位保護）及 `BITEXACT neq=0 vs AscendC` 驗證，並於 CPU 側完成全部 9 個 64 卡 EP64 URMA 變體離線編譯；**真實 8 機 64 卡覆測標註為 `pending`（待下輪內網 8 機排隊執行驗收）**。

1. **Opt A2（`GLM soft_clamp` 4-way 流水化硬體 SFU + 代數折疊）**：
   - **Why**：真實 64 卡顯示 `soft_clamp=True` 使 `aiv_vec` 從 `34.6% → 41.1%`（`+3.4 ~ +4.5 us`）；根因為 `tl_s4_swiglu_quant_inplace_ub` 中 8 組 `vexp`/`vdiv` 未指定 `precision="ftz_true"`（退化為軟體多週期實作）且未折疊 `L * (1 - 2/(ez))`。
   - **How**：改寫為 `L + (-2L) / (exp(min(2x/L, 80)) + 1)`，8 組均改用硬體 SFU `precision="ftz_true"`，並保持 4-way 獨立向量交錯發射以隱藏 SFU 延遲（初版內聯 `vadds(vdiv(...))` 因 RAW 停頓反慢 `+5 us`，拆開 4-way 後立即轉正）。
2. **Opt B（`kCombinePendingWindow: 16 → 12` 修復 1 KB UB 溢出，解鎖 `SGLang+GLM` Sentinel/URMA 雙緩衝）**：
   - **Why**：`H=7168, K=8+1` 時 `kCombinePendingWindow=16` 使 `combine_sentinel_base_addr() = 5,120 B`，剩餘 `257,024 B` 僅差 **`1,024 B`** 放不下 2 階段完整行（`258,048 B`），導致 `kPreloadStages` 退化為 `0`，迫使生產 `SGLang+GLM` URMA 路徑跌回慢速分塊非預載迴圈。
   - **How**：將 `kCombinePendingWindow` 調整為 `12`（仍可並發 768 tokens/rank，剩餘 `258,176 B >= 258,048 B`），1 行改動直接解鎖 `kPreloadStages=2` 雙緩衝推測式 Sentinel Reduce。
3. **Opt C1（`SGLang+GLM` Sentinel/URMA 64-AIV 半行尾波拆分 `kCanHalfTailSentinelNoRMS`）**：
   - **Why**：解鎖 `kPreloadStages=2` 後，`T=96` 尾波 `tok 64..95` 仍只跑在 AIV `0..31`。
   - **How**：利用 `7168 / 2 × 2B = 7168 B = 14 × 512 B` 嚴格對齊 URMA 512B Sentinel 塊邊界的特性，將尾波無同步拆給 AIV `0..31`（`[0..H/2)`）與 AIV `32..63`（`[H/2..H)`）並行歸約與 Sentinel 檢查。
4. **Opt D（主 `SwiGLU` 迴圈 4-way `vdiv` / `vmul` 解耦）**：
   - **Why**：對比 `DeepGEMM-Ascend`（`aiv_vec 31.1%` vs TileLang `37.8%`），`tl_s4_swiglu_quant_inplace_ub` 的 `vmul(vdiv(g, e), u)` 將 4 組 `vdiv` 與 `vmul` 串行相連。
   - **How**：先連續發射 4 組 `q0..q3 = vdiv(g0..g3, e0..e3, precision="ftz_true")`，再連續執行 `v0..v3 = vmul(q0..q3, u0..u3)`，保持 `neq=0` 逐 bit 等價。

#### 1 卡 `E=9, T=96` 同卡前後 A/B 實測結果（`lab950-10` NPU 7）

| 測試模式 | 優化前 (`BASE`) | **優化後 (`FINAL_OPT`)** | 時延變化 | 硬體週期變化（無關頻率漂移） | 精度與回歸 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `1_hard_sent_rms`（預設 URMA/Sent） | `187.00 us` (`mad=79.8%`) | **`186.47 us`** (`mad=80.0%`) | **`-0.53 us`** | `-26k AIC / -54k AIV` | **`BITEXACT neq=0 vs AscendC`**, `det=0`, `cos=0.999996` |
| **`2_glm_sc_sent_rms`**（GLM `soft_clamp`） | `190.36 us` (`aiv_vec=41.0%`) | **`187.10 us`** (**`aiv_vec=35.7%`**) | **`-3.26 us`** | `-33k AIC / -57k AIV` (`aiv_vec -5.3%`) | `det=0, nan=0, cos=0.999996, rel=2.82e-03` |
| **`3_sglang_glm_sent`**（**SGLang+GLM** URMA/Sent） | `199.36 us` (`mad=74.8%, aiv_vec=39.2%`) | **`186.61 us`** (**`mad=80.0%, aiv_vec=35.3%`**) | **`-12.75 us` (`-6.4%`)** | **`-673k AIC / -907k AIV`** (`mad +5.2%`) | `det=0, cos=1.000000`, `masked(-1) cos=1.000000`, `T=4/24/64/96/100/192` 全過 |
| `4_hard_nosent_rms`（MTE Non-Sent） | `183.18 us` (`mad=82.8%`) | **`181.21 us`** (`mad=83.1%`) | **`-1.97 us`** | `-26k AIC / -55k AIV` | `det=0, nan=0, cos=0.999996` |

### 10.4 真實 8 機 64 卡 Round 2 驗收（`I6/2612162335`，commit `e0c170ba`）

內網 8 機 64 卡完成第二輪全量回歸（[`ep64_summary.md`](file:///D:/code/transfer-pri/I6/2612162335/ep64_summary.md)、[`ep64_results.json`](file:///D:/code/transfer-pri/I6/2612162335/ep64_results.json)），對照組 `AscendC_DeepGEMM (MTE)` 兩輪誤差僅 `-0.18 us`（`292.58 → 292.40 us`），測試環境高度穩定；全數 64 卡測試 **`neq=0 / det=0 / nan=0`**、`c10d` 警告已清零、5 階段 trace 穩態頻率鎖定 `1000.0 MHz`：

| `T=96` 64 卡 EP64 模式 | Round 1 (`2612162152`) | **Round 2 (`2612162335`)** | **真實 64 卡變化** | **對標 B09 URMA AscendC (`220.83 max / 212.07 mean`)** | PMU 與精度 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`TL_URMA_SGLang_GLM`** (`Opt A2+B+C1+D`) | `227.70` (`mean 218.47`, `spread 15.42`, `vec 42.1%`) | **`219.28`** (**`mean 213.70`**, `spread 10.28`, **`vec 38.0%`**) | **`-8.42 us` max / `-4.77 us` mean / `-469k` AIV cyc** | **`0.9930×` (`-1.55 us` 反超 B09 URMA AC max)** | `mad 70.6%`, `det=0`, `cos=1.0`, `masked(-1) cos=1.0` |
| **`TL_URMA_GLM_soft_clamp`** (`Opt A2+D`) | `225.59` (`mean 219.31`, `vec 41.1%`) | **`224.25`** (`mean 218.36`, **`vec 36.7%`**) | **`-1.34 us` max / `-0.95 us` mean / `-275k` AIV cyc** | `1.0155×` (`+3.42 us` max vs hard-clamp ref) | `mad 69.2%`, `det=0`, `cos=0.999996` |
| **`TL_URMA_Sentinel`** (`Opt D`) | `222.15` (`mean 214.82`, `spread 13.12`) | **`221.49`** (`mean 214.96`, `spread 11.64`) | `-0.66 us` max（`spread -1.48 us`） | **`1.0030×` (`+0.66 us` max / `+2.89 us` mean)** | `mad 70.3%`, `vec 34.9%`, `det4=0`, `neq=0` |
| `TL_MTE_NoSentinel` | `273.64` | `274.75` (`mean 271.82`) | 持平 | 較容器 `AscendC MTE (292.40)` 快 `-17.65 us (0.9396×)` | `det=0`, `neq_vs_urma=0` |
| `AscendC_DeepGEMM (MTE)` | `292.58` | `292.40` (`mean 282.07`) | `-0.18 us`（環境穩定基線） | 容器 MTE-only 對照（`TL_URMA/AC_MTE = 0.7575×`） | `neq_vs_tl_urma=0` |

- **修復後 `T96_skew` 與泛化校準全數落盤（全 `neq=0`）**：
  - `T96_skew_p1.1`（蛇形打散 `max_expert_tokens=446, p95=222`）：**`TL_URMA = 276.71 us (mean 266.35)` vs `AC (MTE) = 344.00 us (0.8044×)`**，實測跨機增量較單機 8 卡代理（`234.58 us`）為 **`+42.13 us`**。
  - 均勻全 shape 跨機增量：`T=4: +9.54 us`（`143.72`）、`T=16: +15.46 us`（`152.41`）、`T=24: +16.12 us`（`154.61`）、`T=96: +31.25 us`（`221.49`）、`T=192: +65.94 us`（`395.97`）。
- **乾淨 3 次穩態發射 5 階段硬體拆解（`1000.0 MHz`）揭示下輪關鍵瓶頸**：
  - `T96_uniform_URMA`：`T_meta = 35.5 (avg 23.0)`（已消除 Round 1 的 `60 us` Host barrier 偏斜）、`T_first_wave_wait = 25.1 (avg 15.9)`、`T_compute_main = 186.5 (avg 164.1)`、`T_aiv0_weights = 175.5 (avg 154.7)`、`T_tail_comm = 4.1 (avg 0.5)`、`T_final_reduce = 49.9 (avg 35.4, min 16.0)`、`T_total = 230.0 (avg 223.5)`。
  - `T96_skew_URMA`：`T_first_wave_wait` 升至 **`40.3 (avg 27.9)`**、`T_final_reduce` 達 **`79.9 (avg 46.4)`**（`T_total = 274.6`）。
  - 剩餘三處可挖潛空間：① `TL_URMA_Sentinel` 的 `FastRMSNormSentinel` `T_final_reduce`（`35.4 avg / 49.9 max`）落後已啟用 2-stage 預載 + 64-AIV 半行尾波的 `SGLang+GLM`（`219.28 us`）約 `2.21 us`；② `GLM soft_clamp` 較 `hard_clamp` 仍多 `+2.76 us`（`aiv_cycles +169k`, `aic_cycles +177k`）；③ `T_first_wave_wait`（uniform `15.9 avg / 25.1 max`、skew `27.9 avg / 40.3 max`）佔全核時延約 7–10%。

### 10.5 Round 3 優化（Route A 雙緩衝 + 批次尾探針）與並行架構路線（Route B：`early_shared_l2`）

> **證據邊界**：本輪於 `lab950-10` NPU 7（1 卡 `E=9, T=96`）及 `lab950-8` NPUs `0,1,2,4`（4 卡 P2P `E=36, E_local=9, T=96`）完成同卡前後 A/B 與精度/確定性驗收，並於 CPU/NPU 離線編譯通過全部 6 個 EP64 URMA（Route A + Route B）變體；**真實 8 機 64 卡驗收待下輪內網排隊執行（`bench_ep64_stage4.py` 已內建 Route A / Route B 同場對測）**。

1. **Route A — Dir 1（`kCanFastRMSNormSentinelHalfDB` 半行雙緩衝）**：
   - **Why**：`FastRMSNormSentinel` 原以單階段 `1 × 129 KB` 搬運 `9 × 7168 BF16`，每個 token 的 `V` 須乾等整行 `129 KB` `MTE2` 完成。
   - **How**：在完全相同 `215.8 KB` UB 預算下，將 `ub_reduce_inputs` 切為 `2 × 64.5 KB` 半行雙緩衝（`H/2 = 3584` 嚴格對齊 URMA 512B 邊界），以 `vf_combine_reduce_rms_sentinel_f32_half` 保持逐 lane 嚴格一致的 `square_sum` 累加順序，令 `Half 0` 歸約與 `Half 1` `MTE2` 100% 重疊（零跨 AIV 同步、`BITEXACT neq = 0`）。
   - **Effect**：1 卡 `189.52 → 186.99 us`（`-2.53 us`）；4 卡 P2P `231.95 → 230.92 us`（`-1.03 us` max / `-0.84 us` mean），`neq = 0, det = 0, nan = 0`。
2. **Route A — Opt E（1-Shot 2D DMA 批次尾探針）**：
   - **Why**：`FastRMSNormSentinel` 原對每 token 串行執行 8 次未快取 GM 純量 `asc_load_dev(tail_ptr)`。
   - **How**：利用 `ub_out_fast` 後方空閒 `256 B` UB（`215,808..216,064 B`），以單次 2D strided DMA（`asc_copy_gm2ub_align`）一次拉回全部 8 路尾塊並與 `token_dst_metadata` 讀取重疊，再於 UB 本地 1 週期判讀。
   - **Effect**：疊加 Dir 1 後，1 卡 `hard_sent_rms` 降至 **`186.54 us`**（總計 **`-2.98 us`, `mad 79.6% → 80.6%`, `-118k AIC / -81k AIV cycles`**），`glm_sent_rms` 降至 **`185.43 us`**（`-1.60 us`, `mad 80.6%`），全數 `BITEXACT neq = 0`。
3. **Dir 2 負向證偽回退（零 SFU Chebyshev 8 階 `soft_clamp` 近似）**：
   - **結果**：雖通過全 65k BF16 窮舉驗證（`max_rel = 2.05e-3`, `cos = 1.000000` vs `vexp`），但實卡 `lab950-10` NPU 7 實測 **`aiv_vec` 反升 `35.6% → 39.0%`（`+3.4%`），延遲反慢 `+2.07 us`（`187.03 → 189.10 us`）**。證明 Ascend 950DT 硬體 SFU `vexp/vdiv(ftz_true)` 吞吐已高於 7 次 FMA 多項式，Opt A2 乃精確且帕累托最優解；**已乾淨回退**。
4. **並行路線 Route B（`early_shared_l2=True`：將 `Shared Linear2` 前移至 `T_meta + T_first_wave_wait` 空窗）**：
   - **Why**：真實 64 卡 5 階段 trace 顯示 `T_first_wave_wait` 達 `15.9 avg / 25.1 max us`（`skew` 更達 `27.9 avg / 40.3 max us`），且 `T_final_reduce` 達 `35.4 avg / 49.9 max us`（`skew 79.9 max`），主因 `Shared L2`（`~9 us`）被延至所有 Routed GEMM 之後才執行。
   - **How**：在 `take_linear_task` 中令 `Shared L1 → Shared L2`（零 `metadata_ready` 依賴）先於 Routed L1/L2 執行，並移除 `Shared L1` epilogue 的 first-wave 阻塞，使 `shared_output_ready` 在 `t ≈ 26–28 us` 即就緒；同時 `AIV0` 於權重解包結束（早於 AIC ~10 us）即可啟動提前 Combine Reduce。
   - **實測邊界與權衡**：在短 `T_meta` 的單機 1 卡（`+3.58 us`）與 4 卡（`+18.0 us` local → 注入 `18 us` `sim_meta` 後收斂至 `+5.6 us`，同時 `red` 實降 `-2.6 ~ -6.6 us`）呈現預期劣化（因前移 `Shared L2` 會推遲 `first_handoff` 與遠端 `Combine Push` 發射時間）；但真實 8 機 64 卡擁有遠大於 4 卡的 `T_meta + T_first_wave_wait`（`39–61 us` uniform / `53–73 us` skew），因此保留為編譯期並行選項（`early_shared_l2=True`）並已接入 [`bench_ep64_stage4.py`](../bench_ep64_stage4.py)，供下輪 8 機同場對測驗證。

### 10.6 真實 8 機 64 卡 Round 3 + Route B 終版驗收（`I6/2612170153`，commit `9c6692e8`）

內網 8 機 64 卡完成第三輪全量回歸（[`ep64_summary.md`](./ep64_real64_calibration_report.md)、[`ep64_results.json`](./ep64_results_2612170153.json)），全數 `neq=0 / det=0 / nan=0`，容器對照組 `AscendC_DeepGEMM (MTE)` 穩定於 `291.50 us`：

| `T=96` 64 卡 EP64 模式 | R1 (`2612162152`) | R2 (`2612162335`) | **R3 (`2612170153`)** | **對標 B09 URMA AscendC (`220.83 max`)** | 關鍵變化 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`TL_URMA_SGLang_GLM`** | `227.70` | `219.28` | **`217.11`** (`mean 212.68`) | **`0.9832×`（`-3.72 us`）** | 累計 `-10.59 us`，`mad 71.1%`, `cos=1.0` |
| **`TL_URMA_Sentinel`** | `222.15` | `221.49` | **`218.19`** (`mean 214.01`) | **`0.9880×`（`-2.64 us`）** | R3 單輪 **`-3.30 us`**，`T_final_reduce 49.9(35.4) → 44.9(30.2) us`（`min 8.8 us`），`neq=0` |
| **`TL_URMA_GLM_soft_clamp`** | `225.59` | `224.25` | **`219.80`** (`mean 215.17`) | **`0.9953×`（`-1.03 us`）** | R3 單輪 **`-4.45 us`**，含 `soft_clamp` 亦壓入 220 us 並反超 |
| `TL_URMA_Sentinel_RouteB` | — | — | `222.17` (`mean 218.08`) | `1.0061×`（`+1.34 us`） | **64 卡證偽**：`T_tail_comm avg 0.4 → 5.1 us`、`T_aiv0_weights +5.6 us`，淨慢 `+3.98 us` |
| `TL_URMA_SGLang_GLM_RouteB` | — | — | `219.71` (`mean 216.00`) | `0.9949×` | 較 Route A 慢 `+2.60 us`（證偽） |
| `T96_skew_p1.1` (Route A / B) | — | `276.71` | **`274.07`** / `276.60` | — | R3 降 `-2.64 us`；Route B 慢 `+2.53 us`（證偽） |
| `T192_uniform` | `395.02` | `395.97` | **`389.82`** (`mean 384.18`) | — | R3 降 **`-6.15 us`**（3 tokens/AIV 放大 HalfDB+2D 探針收益） |

> 完整交接文件見 [`HANDOFF_MEGA_MOE_STAGE4.md`](./HANDOFF_MEGA_MOE_STAGE4.md)。

---

## 十一、「160 us」目標第一性原理硬體可行性審計（`T=96, E=576/EP64, K=8, SH=1, H=7168, I=3072`）

針對專家預估的 **160 us** 目標，以 Ascend 950DT 實測硬體參數（`32 AIC @ 1.65 GHz`，FP8×FP8 峰值 **`865 TFLOPS`**，實測 HBM 持續峰值 **`3,463 GB/s`**，名義 `4,000 GB/s`）做嚴格下界推導：

| 硬體物理下界維度 | 精確計算式 | 理論極限 (us) | 實測佐證 (`I6/2612162335` & B09) |
| :--- | :--- | :---: | :--- |
| **1. FP8×FP8 Cube 計算下界（零補零、均勻平均）** | `(768 + 96) × 3 × 2 × 7168 × 3072 = 114.151 GFLOPs ÷ 865 TFLOPS` | **`131.97 us`** | 100% MFU 無任何損耗純算力下限 |
| **2. + 硬體 16 行分形對齊（平均卡）** | `9` 專家平均 `85.3 → ceil(m/16)*16 ≈ 92.8`（`+8.8%`） | **`143.6 us`** | B09 AscendC URMA R0 純 MAD = **`150.9 us`** (`204.14 × 73.94%`)；TL R0 = **`147.5 us`** (`209.85 × 70.30%`) |
| **3. + 64 卡均勻路由二項分佈最慢卡偏斜** | `max_64(Binomial(6144, 1/64)) ≈ 832` vs 均值 `768`（`+8.3%`） | **`155.5 us`** | **僅最慢卡純 Cube `mmad` 指令執行時間即達 `155.5 us`**（`T_compute_main` 實測均值 `164.1` / 最大 `186.5 us`） |
| **4. HBM 頻寬下界（9 路由 FP4 + 1 共享 FP8）** | 權重 `383.98 MB` + 激活/環緩/Combine `~45 MB` = `429 MB ÷ 3463 GB/s` | **`123.9 us`** | 實測 `T=4`（幾近零算力）64 卡即需 **`143.72 us`**（單機 8 卡 `134.69 us`） |
| **5. 跨 8 機因果不可遮蓋首尾下界** | 前端 `T_meta + FirstPull` 超出 `ShL1` 殘差（`≥ 8–12 us`）+ 尾端最後一塊跨機 URMA RTT + `Reduce/RMSNorm`（`≥ 12–16 us`） | **`+20 ~ +28 us`** | 實測 64 卡 `T_meta=23.0(35.5)`, `fw=15.9(25.1)`, `red=35.4(49.9)` |
| **綜合物理下界（當前 W4A8 規格，64 卡 max）** | `155.5 us (純 MAD) + 20~28 us (因果首尾)` | **`175 ~ 184 us`（絕對物理極限）**<br>**`195 ~ 205 us`（工程可行下限）** | 現有最優：`219.28 us`（SGLang+GLM）/ `220.83 us`（B09 AC URMA） |

- **結論**：在**不改變算子數值/架構邊界**（維持 `T=96`、FP8×FP4 路由 + FP8 共享、單算子同步 64 卡 max、32 AIC @ 1.65 GHz）的前提下，**160 us 突破了物理計算與因果下界（不可達成）**；單算子 W4A8 工程極限約落在 **`195–205 us`**。
- **推斷專家「160 us」估算的三種可能來源**（以及若真要逼近 `160 us` 必須改變的前提）：
  1. **粗粒度 Roofline 估算**：`114.15 GFLOPs / 865 TFLOPS = 132 us` + 樂觀首尾通信 `~28 us` = `160 us`，忽略了 16 行分形補零（`+12 us`）、64 卡最慢卡二項統計偏斜（`+12 us`）、小 `M=85` 下 Cube/MTE1/AIV0 實際效率上限（`~82–85%` 而非 `100%`）與跨 8 機尾差。
  2. **不同精度/規格假設**：若改採 **MXFP4 × MXFP4（W4A4，`1,730 TFLOPS` 2× FP8 算力，且 Dispatch 減半）**，Cube 下界折半至 `~78 us`，瓶頸轉為 HBM 權重（`~120 us`）+ 首尾（`~25–30 us`）= **`~150–160 us` 物理可達**；或者規格為較小 `T`（如 `B=16, s=4 → T=64`：`88 us` 算力 + HBM `~124 us` → `~160 us`）、或 `SH=0`（省去 68 MB FP8 共享專家 `~15–20 us`）。
  3. **框架層雙微批重疊（TBO / Dual-Batch Ping-Pong）**：在 SGLang 整網將兩組微批的 Attention/通信與 MoE 計算交錯隱藏，攤薄首尾 `~40–50 us` 後，單步等效 MoE 增量可接近 `~160–170 us`。





