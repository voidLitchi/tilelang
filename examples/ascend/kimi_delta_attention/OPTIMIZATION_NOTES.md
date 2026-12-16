# KimiDeltaAttention (Ascend TileLang) 設計與後續優化備忘

本文檔記錄 `examples/ascend/kimi_delta_attention`（基於 V26 動態形狀架構 + `kda_gate` / `beta_is_logit` 融合）的規格、演算法至昇騰 NPU 映射，以及已盤點的後續性能優化與推理框架對接方向。

---

## 1. 算子規格（Operator Specification）

- **輸入**：
  - `q, k`: `[B, T, H, Dk]`（`BF16` / `FP16`，`packed` 兜底亦支援 `FP32`；`B, T, H` 為動態維度，`1 <= Dk <= 128`，主優化 `64 / 128`）
  - `v`: `[B, T, H, Dv]`（與 `q` 同 dtype）
  - `g`: `[B, T, H, Dk]`（`FP32`）
  - `beta`: `[B, T, H]`（`FP32`）
  - `initial_state`: `[B, H, Dk, Dv]`（`FP32`）
  - `A_log`: `[H]`（可選，`FP32`，`use_gate_in_kernel=True` 時生效）
  - `dt_bias`: `[H, Dk]` 或 `[H * Dk]`（可選，`FP32`，`use_gate_in_kernel=True` 時生效）
- **控制參數**：
  - `use_qk_l2norm: bool = True`（分母 `sqrt(sum(x^2) + 1e-6)`）
  - `scaleValue: float = -1.0`（`<= 0` 時取 `1 / sqrt(Dk)`）
  - `use_gate_in_kernel: bool = False`, `lower_bound: float = -5.0`（要求 `< 0`）
  - `beta_is_logit: bool = False`
- **輸出**：
  - `y`: `[B, T, H, Dv]`（與 `q` 同 dtype）
  - `final_state`: `[B, H, Dk, Dv]`（`FP32`）

---

## 2. 實作設計（Functionality -> Algorithm -> Ascend Architecture Mapping）

### 2.1 數學功能

對每個 `(b, h)` 與時間步 $t \in [0, T)$：
1. 若 `use_gate_in_kernel=True`，先在 FP32 計算有界對數衰減門控：
   $$g_{\log} = \text{lower\_bound} \cdot \sigma\!\left(\exp(A_{\log}[h]) \cdot (g + \text{dt\_bias}[h, :]\right))$$
   （`A_log=None` 視作 $\exp(0)=1$，`dt_bias=None` 視作 $+0$）；否則直接使用輸入 $g$。
2. 若 `beta_is_logit=True`，$\beta_{\text{eff}} = \sigma(\beta)$；否則直接使用 $\beta$。
3. 可選對 $q, k$ 做 L2 歸一化並對 $q$ 乘上縮放係數 `scale`。
4. 執行 FP32 狀態遞推：
   $$S_t = S_{t-1} \odot \exp(g_{\log, t}), \quad \Delta_t = \beta_{\text{eff}, t}(v_t - k_t^\top S_t), \quad S_t \leftarrow S_t + k_t \Delta_t^\top, \quad y_t = q_t^\top S_t$$

### 2.2 邏輯階段與三條動態路徑

1. **`decode`（`T = 1`, `Dk, Dv ∈ {64, 128}`, `BF16/FP16`）**：純 AIV 向量路徑。逐頭先於 UB 中完成 Q/K 歸一化、融合 `kda_gate` 與 `exp(g_log)`，再以兩階段向量點積/外積更新 FP32 狀態並輸出 `y`。
2. **`chunked`（`T >= 32`, `B * H <= 32`, `Dk, Dv ∈ {64, 128}`, `norm=True`, `lower_bound >= -5`）**：AIC + AIV 混合分塊路徑（chunk 大小 `C = 32`）。
   - `D = 128` 走 `kda_ring`（手工同步），`D = 64` 走 `kda_chunk`（`T.MixedKernel`）。
   - 每塊以 chunk 中點做對數前綴平移（midpoint centering）確保正負指數因子在 `G ∈ [-5, 0]` 內不溢位；由 Cube 計算塊內 Gram 矩陣、狀態投影（`K/Q @ S`）與狀態增量（`R^T @ delta`），由 Vector 完成門控激活、因果三角遞推求解 `delta`、輸出聚合與狀態推進。
3. **`packed`（其餘全部情況：`1 < T < 32`、`B * H > 32` prefill、非 64/128 維度、`FP32`、`norm=False`、`lower_bound < -5`）**：通用純 AIV 向量路徑，按 `V` 維切條並逐 token 遞推。

### 2.3 昇騰 NPU 核間職責映射

- **AIC（Cube）職責**（僅 `chunked` 路徑）：負責 chunk 內 `Gram`（`[2C, D] x [C, D]^T`）、`K/Q` 對狀態面板的投影（`[C, D] x [D, panel]`）以及狀態更新（`[D, C] x [C, panel]`），經 L1 / L0A / L0B / L0C 計算後由 Fixpipe 寫入 AIV UB。
- **AIV（Vector）職責**：全路徑均在 `T.SimdVF()` 中以 2048-bit SIMD 指令完成 FP32 歸一化、無溢位分段 `sigmoid`（`kda_gate` 與 `beta_is_logit`）、指數衰減、因果三角求解及狀態縮放/累加；在 `chunked` 中兩個 AIV 沿 key 維拆分狀態、沿 value 維拆分輸出並透過 `T.dual_copy` 與 AIC 交換資料。
- **跨單元資料流**：GM ↔ UB（`Q, K, V, G, Beta, A_log, dt_bias, State, Y`）；在 `chunked` 中透過 UB（NZ 緊湊格式）→ L1 → L0 → L0C → UB 形成 AIC/AIV 閉環。

---

## 3. 優化記錄與後續性能優化方向（Roadmap）

### 3.1 本次完成項（初版正確性優先）

- **Why**：擴展 KDA 算子原生融合 `kda_gate`（含 `A_log`、`dt_bias`、`lower_bound * sigmoid`）與 `beta_is_logit`（`sigmoid(beta)`），同時引入 V26 的 `(B, T, H)` 動態形狀零重編能力。
- **How**：在全部 3 條動態路徑（4 個 `@T.prim_func`：`kda_packed`、`kda_decode`、`kda_ring`、`kda_chunk`）的 AIV `SimdVF` 中嵌入無溢位 FP32 `sigmoid` 與門控縮放，保持首塊 `pad > 0` 與非 64 對齊尾端 lane 的單位轉移語意；同步擴展 `precompile()` 介面支援融合開關。
- **Effect**：`verified`（Ascend 950DT 實卡 NPU 4 驗證全數通過：`smoke.py` D64/D128 各 11 組動態形狀 0 重編通過；`test_kda_fused_gate.py` 涵蓋 D64/D128 各 12 組全融合動態形狀 0 重編 + 20 組開關/dtype/非對齊/極值/回退兩段式對照 + 7 組異常校驗全數通過，FP32 `final_state` 較 CPU FP64 最大絕對誤差 $\le 6.30 \times 10^{-8}$）。尚未對新增門控指令與排程做微調。

### 3.2 已完成優化（Round 1：解除 `B*H <= 32` 限制 + 啟用動態 `full_head` `P=1`）

- **Why**：
  1. 原 V26 因 `beta` UB 固定為 `(C, 32)` 而將 `chunked` 限制在 `B * H <= 32`，導致 `B5_T8192` 在 `H >= 8` 時全部掉回純 Vector `kda_packed`（5×–8× 性能斷崖）。
  2. 原 V26 動態模式關閉了 `full_head`（`P=1`），使 `B * H > 16` 強行跑 `P=2` 導致 Gram 重算兩遍（有效 FP32 Cube MFU 上限被壓至 87.5%），且單塊 Cube 較短無法掩蓋融合 `activate_g` 的 Vector 開銷。
- **How**：
  - 將 `kda_ring` 與 `kda_chunk` 的 `beta` UB 改為單頭 `(C, 8)`（按 `Beta[b, off:off+C, h:h+1]` 搬運，`solve` 讀 `beta[row, 0]`），移除 `_kernel` 中 `b * h <= 32` 的限制。
  - 在 `chunked` 新增 `full_head_mode` 參數，當 `D == V == 128` 且 `B * H > 16` 時自動選用動態 `full_head=True`（`panel=128, P=1`）；`precompile` 為 D128 預編譯 4 核（D64 維持 3 核），零執行期重編。
- **Effect**：`improved`（Ascend 950DT_9582 NPU 4 純硬體 `torch_npu.profiler` 實測 + `smoke.py` / `test_kda_fused_gate.py` 全量精度與 0 重編回歸通過，全 FP32 Cube 口徑 `7 B H T D V / 27.0336 TFLOPS`）：
  - `B5_T8192_H32_D128`：`49.16 ms → 6.11 ms`（**8.05× 加速**），Fused MFU 達 **91.04%**（Unfused **97.40%**），Fused 較兩段式淨加速 **1.21×**。
  - `B5_T8192_H16_D128`：`24.55 ms → 3.66 ms`（**6.71× 加速**），Fused MFU **76.03%**（3 waves 核占比上限 83.3%），較兩段式 **1.16×**。
  - `B5_T8192_H8_D128`：`12.32 ms → 2.43 ms`（**5.06× 加速**），Fused MFU **57.09%**（2 waves 核占比上限 62.5%），較兩段式 **1.11×**。
  - `B5_T8192_H4/H6_D128`：`2.04 ms → 1.22 ms`（**1.67× 加速**，2 waves → 1 wave），`H6` Fused MFU 達 **85.26%**（較兩段式 **1.19×**）。
  - `B5_T153600_H4/H8/H16_D128`：`22.83 / 45.48 / 68.31 ms`（與 `T=8192` 嚴格呈 `18.75×` 線性擴展，無衰減），Fused MFU **57.09% / 57.32% / 76.31%**（均達對應 wave 核占比天花板的 **91%+**），較兩段式 **1.10×–1.16×**。
  - **新發現邊界（大張量索引溢位）**：當 `B * T * H * D > 2^31 - 1`（例如 `B5_T153600_H32_D128` = `3.15B` 元素）時，預設 `int32` 動態索引會溢位；後續支援該級別單次呼叫須將動態軸與索引切為 `int64`（或於框架側按 `T` 切塊低於 `2^31` 元素）。

### 3.3 已完成優化（Round 2：低精度混合 WY Prefill `kda_wy_ring`，對齊 `sgl-kernel-npu` 精度契約）

#### 新增實作設計（Part 2 增量：`wy_ring` / `kda_wy_ring`，僅針對 `D=V=128, BF16, T>=32`）

- **演算法分塊（`C = 64` 單核片上零 Workspace WY 表示）**：
  1. **Prepare（每 64-token chunk 由 AIV0/AIV1 各負責前後 32 行）**：以 FP32 完成可選 `kda_gate` / `beta_is_logit` 激活、塊內前綴和 `gk` 與 Q/K L2 歸一化；針對 `gk` 使用塊中點錨定分塊（`[0:32]×[0:32]`、`[32:64]×[32:64]`、`[32:64]×[0:32]`）避免 `exp(gk_i - gk_j)` 溢位，由 Cube 以 BF16×BF16→FP32 計算三個 `64×32` Score 塊（同時得出 `A_qk` 與 `A_kk`）。
  2. **Triangular Solve（IEEE FP32 精確求逆）**：兩個 AIV 並行反解各自的兩個 `16×16` 對角塊並合併為 `32×32`（`Ai_00`, `Ai_11`），再交由 Cube IEEE FP32 執行兩次 `32×32` 矩陣乘完成下左塊 `Ai_10 = -Ai_11 @ A_10 @ Ai_00`，拼裝出 `64×64` `Akk_inv`（轉 BF16 進 L1）。
  3. **WY 與狀態遞推（BF16 Cube + FP32 State）**：Cube 計算 `-W = Akk_inv @ (-W_seed)`、融合 `V_new = U + (-W) @ H`、融合 `O = QG @ H + A_qk @ V_new`（完整 chunk 直接由 L0C FP32 量化 BF16 寫出 GM `Y`；非 64 對齊尾塊經 UB 裁切寫出），以及狀態增量 `Upd = KG^T @ V_new`；AIV 在 UB 中以 FP32 執行 `H ← H * exp(gk_last) + Upd` 並打包下一塊 BF16 `H` 至 L1。
  4. **核心劃分與對稱性**：`B * H > 16` 採 `panels=1`（`V=128`），`B * H <= 16` 採 `panels=2`（`V=64`）；兩種模式在 K 維與 chunk 內歸約順序完全一致，確保跨 TP 邊界逐位一致；動態軸 `(B, T, H)` 全程採用 `int64` 索引，支援 `> 2^31` 元素輸入且零 GM Workspace。

#### 優化迭代歷程（Why / How / Effect）

1. **v1 → v2（代數複用 `exp` + 32×32 求逆卸載 Cube + 誤引入 `ai_reg[16]` 區域陣列）**
   - **Why**：v1 `B5_T8192_H12_fused` 為 `~3.4 ms`，`msprof op` 顯示 Vector（`968 us`）與串列等待是主要瓶頸，包含每塊 256 次重複 `vexp` 與 AIV 串列 `32×32` 合併。
   - **How**：在 `direct_ub` 快取 `ep/en` 消除 256 次 `vexp`；將 `32×32` `Ai_10` 合併卸載至 Cube IEEE FP32；嘗試在 `16×16` 求逆中以 `S.alloc_local((16,), "float32")` 保留 16 行暫存器消除 `mem_bar`。
   - **Effect**：`regressed`（`B5_T8192_H12` `3.44 ms`、`aiv_vec_time` 反升至 `1185 us`）。透過 `InstrTimeline` + `llvm-objdump` 定位：`ai_reg[16]` 搭配迴圈下標被 bisheng 溢出至 4352 B UB 堆疊並在內層迴圈插入 120 次 `SMEM_BAR.VST_VLD`，且使 `vf_8` 失去 `.vector.thread` 資格，單一 `vf_8` 飆升至 `4.58 us/chunk`。後續已回退 `ai_reg[16]`。

2. **v3（4 行暫存器前遞 `16×16` 求逆 + 4 行展開 `16→32` 合併 + 雙槽跨塊 Lookahead Ring）**
   - **Why**：消除 `vf_8` 的堆疊溢出與 `SMEM_BAR` 停頓（`4.58 us/chunk`），並消除單塊串列執行下 AIV 等待 Cube 的 5 段氣泡（`~3.4 us/chunk`）。
   - **How**：改以 4 行一組的暫存器前遞完成 `16×16` 求逆（僅 4 次 `mem_bar`、0 堆疊）與 4 行展開 `16→32` 合併；在 L1 建立 2-slot 環形緩衝（總 L1 308/512 KiB），使 `step` 的 `Prepare(nxt)` 與 `FwdH+Output(cur)` 完全重疊；融合 `state_update + pack_state_to_l1` 並特化滿塊無分支快速路徑；將互斥的 `nz_state` 與 `nz_64x128` 複用使 `P=1` UB 降至 237.4 KiB。
   - **Effect**：`improved`（Ascend 950DT 實卡驗證：`vf_8` 由 `4.58 us` 降至 `0.99 us`，全 20 個 VF 均編譯為 `.vector.thread`；`aiv_vec_time` 由 `1185 us` 降至 `684.6 us`；`B5_T8192_H12_fused` 由 `3.44 ms` 驟降至 **`1.83 ms`**，首度超越全 FP32 基線 `2.44 ms` 達 **1.33×**）。

3. **v4（4 合 1 批次 `vsqrt+vdiv` + 4 向量批次 `beta` sigmoid + 嘗試直接 `L0C→L1`）**
   - **Why**：進一步壓縮 L2Norm（每塊 64 次 `vsqrt+vdiv`）與 `beta_is_logit`（每塊 32 次標量 sigmoid），並探索硬件 `L0C→L1` 直寫。
   - **How**：將每 pair 4 組範數打包進單向量前 4 lane 執行單次 `vsqrt+vdiv`；`beta_ub` 改以 4 條連續 64-lane 向量完成 sigmoid；實測確認 TileLang Ascend codegen 尚不支援 `L0C→L1` 與 `L0C(FP32)→UB(BF16)` dual_copy，但支援滿 64 行 `L0C(FP32)→GM(BF16)` 硬件直寫。
   - **Effect**：`neutral`（`B5_T8192_H12_fused = 1.84 ms`），反證此時瓶頸已轉移至 `aic_fixpipe_time = 567.6 us`（每塊 256 KiB Fixpipe→UB 與 Vector 爭搶 UB 頻寬）與 Phase 1 同步 `MTE2` 搬運。

4. **v5（L0C 原地融合 `V_new = U + (-W)@H` 與 `O = QG@H + A_qk@V_new` + 滿塊 `L0C→GM` 直寫 + 雙緩衝 `G/Beta` 全預取）**
   - **Why**：削減 256 KiB/chunk 的 Fixpipe→UB 流量與 UB 頻寬爭用，並消除 Phase 1 同步 `G_own`/`Beta` 的 `MTE2` 停頓。
   - **How**：在 Pass 3a 輸出 `-W_seed` 使 Cube 在同一 `l0c_64p_a` 原地累加 `U + (-W)@H = V_new`（省去 `U` 的 Fixpipe→UB 與 `wh_ub`）；在同一 `l0c_64p_b` 原地累加 `QG@H + A_qk@V_new = O` 並於滿 64 行時以 `asc_copy_l0c2gm` 直接 BF16 寫回 GM `Y`（省去 `O_inter`/`O_intra` Fixpipe→UB、`o_inter_ub`、`O_out` VF 與 `Y` MTE3）；利用釋放出的 32 KiB UB 雙緩衝 `g_ub`/`beta_ub`，全輸入於 Phase 2 非同步預取。
   - **Effect**：`improved`（Ascend 950DT 實卡 `torch_npu.profiler` + `msprof op` 實測，全部 4 套精度測試 100% PASS，含 CP 64 對齊與跨 `P1/P2` TP `0.00e+00` 逐位一致）：
     - Fixpipe→UB 流量減少 38%（`256 → 160 KiB/chunk`），`aic_fixpipe_time` 由 `567.6 us` 降至 `474.8 us`，`aiv_vec_ratio` 達 **78.6%**（Cube 計算僅 `124.1 us`，較 FP32 基線 `1112 us` 縮減 **9.0×**）。
     - `B5_T8192_H12`：**`1.732 ms`**（Fused）/ **`1.664 ms`**（Unfused），較全 FP32 `2.44 ms` 加速 **1.41× / 1.47×**。
     - `B5_T8192_H32`：**`4.193 ms`**（Fused）/ **`4.009 ms`**（Unfused），較全 FP32 `6.11 ms` 加速 **1.46× / 1.52×**（BF16 有效算力 `53.8 / 56.2 TFLOPS`）。
     - `B5_T153600_H12`：**`31.76 ms`**（Fused）/ **`30.78 ms`**（Unfused），較全 FP32 `45.63 ms` 加速 **1.44× / 1.48×**。
     - `B5_T153600_H32`：**`78.22 ms`**（3.15B 元素 `int64` 無溢位、0 GB Workspace，較全 FP32 `~115 ms` 加速 **1.47×**）。
     - **單核 WY v5 階段性瓶頸**：已達未啟用 `L0C→L1` 時的 AIV Vector 上限（`aiv_vec_ratio = 78.6%`），且當 `B*H < 32`（如 `B=1, H=12` 僅佔 12/32 AIC）時存在空核。

5. **v6（路線 1 單核 `kda_wy_single.py` · 導入硬體 `FIX_L0C_TO_L1`）**
   - **Why**：單核 WY 內 `-W`（`64×128`）、L0C 原地融合的 `V_new = U + (-W)@H`（`64×128`）與 IEEE FP32 `Solve1`（`32×32`）均被迫經 `L0C → UB → AIV 轉型打包 → L1`，浪費 `68 KiB/chunk` Fixpipe→UB、兩組完整 `64×128` AIV VF 與 3 次跨核同步。
   - **How**：將單核 WY 獨立拆分至 [kda_wy_single.py](file:///D:/code/tilelang/tilelang-dev-worktree/kda-lowprec/examples/ascend/kimi_delta_attention/kda_wy_single.py)（`KDA_WY_MODE=single`），免改編譯器透過 `T.call_extern("void", "asc_copy_l0c2l1", ...)` 直接發射硬體 `FIX_L0C_TO_L1`：`-W` 與滿塊 `V_new` 經 `quant_pre=16 (F322BF16)` 直寫 `L1_w / L1_vnew`（BF16 NZ），`Solve1` 經 `quant_pre=0, channel_split=True` 直寫 `L1_solve_a`（FP32 NZ），搭配 `unit_flag=3` 與 `FIX_MTE1` 同步。
   - **Effect**：`improved`（5 套精度 100% PASS，含 CP/TP `0.00e+00`）：`B5_T8192_H12` Fused 由 `1732 → 1529.5 us`（**-202.5 us / 1.13×**）、Unfused 由 `1664 → 1389.2 us`（**-274.8 us / 1.20×**，首度反超兩段式 v5 Unfused `1490.3 us`）。

6. **v7 / v7b（單核最終版 · 單趟 1-Row `DINTLV_B32 + S.vexpdif` + 融合門控 + `vmula`）**
   - **Why**：v6 的 `build_score_and_seeds` 仍執行 4 趟 UB 重讀並將 `ep/en` 寫入 `direct_ub`，且 `_sigmoid_f32_fast` 與 `update_and_pack_state` 仍有冗餘指令。
   - **How**：移植 1 行 `(even, odd)` `NORM_B16 + S.vld2("DINTLV_B32") + S.vexpdif` 單趟融合 `build_score_and_seeds`（零 `vdintlv`、零 `direct_ub` 寫入並移除 `flag 7`）；尾塊專用 `u_ub/y_ub` 複用已死亡的 `g_ub[0]/q_ub` 釋放 24 KiB UB；簡化 `_sigmoid_f32_fast`、合併 `activate_other_and_own` 為單 VF、`update_and_pack_state` 改用 `S.vmula`。
   - **Effect**：`improved`（5 套精度 100% PASS + `smoke.py` 24/24 0-recompile + `msprof op` 實證 `L0C_to_L1_datas = 4608.0 KB`，`aic_fixpipe_time` 由 `474.8 → 346.4 us` 降 **27%**，`aiv_vec_time` 由 `684.6 → 529.7~556.2 us` 降 **20%**）：
     - `B5_T8192_H12`：**`1396.8 us`**（`msprof 1393.2 us`，Fused）/ **`1288.4 us`**（Unfused），較 FP32 基線加速 **1.75× / 1.89×**、較單核 v5 加速 **1.24× / 1.29×**、反超兩段式 v5 **1.08× / 1.16×**；
     - `B5_T8192_H32`：**`3464.4 / 3197.8 us`**（**70.5 TFLOPS BF16**，快於兩段式 v5 **1.13× / 1.22×**）；
     - `B5_T153600_H12`：**`25.90 / 23.70 ms`**（較 FP32 **1.76× / 1.93×**，快於兩段式 v5 **1.08× / 1.17×**）；
     - `B5_T153600_H32`：**`64.53 ms`**（**0 GB Workspace**，快於兩段式 v5 `73.69 ms` 達 **1.14×**）。

7. **v8（嘗試以 `Final` 512 B L2 交換消除 `activate_and_sum_other`）— 已回退（reverted）**
   - **Why**：嘗試以 AIV0↔AIV1 透過已分配 `Final` 輸出張量做 2-slot 512 B `UB→GM + asc_sync_subblock + GM→UB` 交換，省去 50% `G` HBM 讀取與重複門控計算。
   - **How**：移除 `G_other` 載入與 `activate_and_sum_other`，於 `activate_cumsum_own` 尾端透過 `Final` 與 `mode=1` subblock 屏障交換 `g_own_sum`。
   - **Effect**：`regressed`（精度全數 PASS，但效能顯著倒退：`B5_T8192_H12_unfused` 由 `1292.9 → 1544.7 us`、`B1_T8192_H12_fused` 由 `732.2 → 820.7 us`）。實測證明同步 `MTE3→L2→subblock→MTE2` 往返延遲（`~1.1 us/chunk`）高於本地重算（`~0.15–0.4 us/chunk`），立即回退至 v7b。

8. **v9（單核最終版 · 四步零精度損失流水重排）**
   - **Why**：實卡 `trace.json` 剖析顯示 v7b 每 `5.328 us` 循環存在 `0.984 us`（`veccore1`）/ `1.194 us`（`veccore0`）的 Vector 空閒，主因是 Score/Solve 兩次串行往返、`Cube Phase 3b (Upd+O)` 晚排導致 `0.98 us` Cube 死等與 GM 帶寬爭搶，以及 3 處冗餘 `sync("MTE3_V")`。
   - **How**：(1) Cube 滿塊將 `Phase 3b (Upd + O→GM)` 前移至 `Phase 3a (Score)` 之前；(2) AIV1 拆分 `wait_flag(8)` 與 `wait_flag(9)` 先跑 `Solve 16×16/32×32` 並將 `pack_aqk` 後置至 `set_flag(2)` 之後；(3) 將 `build_u_seed`（`nz_u`）抽離至 `Score` MTE3 後，搭配提早就緒的 `update_and_pack_state(cur)` 填滿 Window A；(4) 在 Window B 內以 `pack_aqk + activate_other(step+1)`（Unfused 下為全 `activate_other_and_own(step+1)`）填滿 `Solve1+2` 等待，並將全部 `MTE3_V` 推遲至下一次覆寫對應 UB 前才等（末尾統一 drain 事件 `0, 1, 3, 4`）。
   - **Effect**：`improved`（5 套精度 100% PASS 且與 v7b 逐位一致；24-case `smoke.py` 0 重編 PASS；`msprof op` `profiles/B5_T8192_H12_single_v9_reorder` 實證穩態週期由 `5.328 → 4.761 us`，`veccore1` 穩態 Vector 佔比達 **`94.5%`**、全核均值 **`93.0%`**、空閒減 **73.5%**）：
     - `B1_T8192_H12`：**`619.6 / 580.1 us`**（**-13.6% / -11.7%**）；`B2_T8192_H12`：**`617.4 us`**（反超兩段式 v5 `653.3 us`）；
     - `B5_T8192_H12`：**`1232.5 / 1157.3 us`**（`msprof 1241.4 us`，較 FP32 **1.98× / 2.11×**、較兩段式 v5 **1.22× / 1.29×**）；
     - `B5_T8192_H32`：**`3076.9 / 2888.3 us`**（**73.3 / 78.1 TFLOPS**，快於兩段式 v5 **1.28× / 1.35×**）；
     - `B5_T153600_H12 / H32`：**`22.87 / 21.46 ms`** 與 **`57.20 ms`**（**73.9 TFLOPS**，0 GB Workspace，快於兩段式 v5 **1.23×–1.29×**）。

### 3.4 方向 A：Mega-Segmented 兩段式跨 Chunk 並行 WY（`kda_wy_twostage.py`，v1 → v5）

為徹底解除單核 WY 的 **小 `B*H` 滿核空轉** 與 **AIV0/AIV1 重複計算門控** 兩大結構瓶頸，新增 [kda_wy_twostage.py](file:///D:/code/tilelang/tilelang-dev-worktree/kda-lowprec/examples/ascend/kimi_delta_attention/kda_wy_twostage.py) 並設為 `D=V=128, BF16, T>=32` 預設路徑（`KDA_WY_MODE=single` 保留單核 `kda_wy_ring`）。

1. **v1（Stage 1 全片 64-AIV 1-chunk/AIV + Stage 2 極簡 FwdH + `<= 1.6 GiB` Mega-Segment 驅動）**
   - **Why**：
     - 單核 WY 在 `B=1, H=12` 下僅用到 12/32 AIC（37.5% 算力）；此外 2-AIV 協作每個 chunk 需重複做一次 `G_other` 門控激活。
     - 將 WY 拆分為 **Stage 1（跨 `(B, H, NC)` 展開至全片 32 AIC / 64 AIV，每個 AIV 獨佔 1 個完整 chunk、0 重複門控）** 與 **Stage 2（跨 `(B, H)` 的極簡 FwdH + Output）**，並於驅動層按可重用有界 Workspace（預設 `<= 1.6 GiB`，`72.5 KiB/chunk`）執行 64-token 對齊 Mega-Segment 切段以支援 `T=150k/1M+`。
   - **How**：Stage 1 輸出 6 份精簡中間張量（`QG, KG, W_seed, U_seed, A_qk, g_last`）至單一 flat `uint8` workspace；Stage 2 採 3-slot Cube MTE2 `ND2NZ` 預取環 + 滿塊 `L0C(FP32)→GM(BF16)` 直寫 `Y`；驗證 5 套精度測試（含新增 `3 MB` 強制多段 Mega-Segment `0.00e+00` 逐位一致）與 24-case 0 重編譯。
   - **Effect**：`improved`（Ascend 950DT 實卡驗證：`B1_T8192_H12_fused` 由單核 v5 `822 us` 驟降至 `470 us`（**1.75×**）；但 `B5_T8192_H12_fused` 為 `1975 us`（`S1=1518 us, S2=454 us`），高於單核 v5 的 `1732 us`——`msprof` 顯示 Stage 1 `aiv_vec_time = 1138 us` 與 `aiv_mte2/mte3` 串行等待）。

2. **v2（嘗試 2-row 融合 Half 0/1 + 4-row 前遞 4-way 求逆）— 已回退（reverted）**
   - **Why**：嘗試降低 Stage 1 的 Vector 循環開銷。
   - **How**：每個迴圈同時處理 2 行 Half 0/1，並以 4 行前遞改寫 4-way SIMD 求逆。
   - **Effect**：`regressed`（`S1` 由 `1518 us` 退化至 `~1600 us`）。經 `bisheng --save-temps` + `llvm-objdump` 反組譯確診：高暫存器壓力觸發 **`33 / 39 / 28` 次 `[S95]` 標量地址暫存器溢出（register spill）**，且 `S.vld` 逐行載入與 4 路 `vdintlv` 開銷未縮減。立即回退並轉向 v3。

3. **v3（1-Row `(even, odd)` `NORM_B16` + `S.vld2("DINTLV_B32")` + 原生 `S.vexpdif` + 2-row 4-way 求逆 + 嘗試 Stage 2 AIV-MTE3 寫出 `Y`）**
   - **Why**：借鑒 `sgl-kernel-npu` Arch35 模式根除 Half 0/1 的 `vdintlv` 與暫存器溢出；並檢驗 Stage 2 將 `Y` 改由 `L0C→UB→AIV MTE3` 寫出能否紓解 `PIPE_FIX`。
   - **How**：
     - 針對 `D=128`（1 行 BF16 剛好 256 B = 1 條向量暫存器）：Q/K/V 改用 `S.vld(..., "NORM_B16")` + `vcvt(part=0/1)`、G 改用 `S.vld2("DINTLV_B32")` 同時得到 `(even, odd)` 兩條 FP32 向量，`vsstb` / `vsts("NORM_B16")` 直接寫出 NZ/ND 零 `vdintlv`；
     - `use_gate` 且 `-5.0 <= lower_bound <= 0.0` 時啟用單條硬體指令 `S.vexpdif`（`VEXPDIF.f32`）；
     - 4-way SIMD `16×16` 求逆改為 2-row 前遞（64/64 lane 滿載、全 VF **0 register spill**）；
     - 同時對比 Stage 2 `L0C→GM` 直寫 vs `L0C→UB + AIV MTE3` 寫出 `Y`。
   - **Effect**：`mixed`（Stage 1 `improved` / Stage 2 AIV-MTE3 `reverted`）：
     - Stage 1 大幅提速 27%（`B5_T8192_H12`：`1518 → 1106 us`，全部 VF 0 spill）；
     - Stage 2 改用 AIV MTE3 寫出 `Y` 反而慢 `11 us`（`438 → 449 us`，因新增 FP32→BF16 轉換與 `L0C→UB` 佔用同樣的 `PIPE_FIX`），立即回退至 `L0C→GM` 直寫並移除臨時參數。

4. **v4 / v5（Stage 1 零 UB 成本 MTE2 預取 + 雙緩衝 `L1_w_seed/u_seed/akk_inv` + 延後 HBM Workspace 寫回解除 `PIPE_MTE3` FIFO 擁塞）**
   - **Why**：v3 `msprof` 顯示 `PIPE_MTE3` 為嚴格有序 FIFO——在 Half 1 剛結束就發射 32 KiB `QG_ws/KG_ws` HBM 寫回，一方面與下輪 `it+1` 82 KiB MTE2 預取同時搶佔 HBM 使 MTE2 頻寬驟降至 `33 GB/s`，另一方面堵塞 `PIPE_MTE3` 導致 Cube `Merge1/2` 所需的 `UB→L1` 搬運被拖慢。
   - **How**：
     - 兩槽雙緩衝 `L1_w_seed/u_seed/akk_inv` 與雙 `l0c_solve0/1`，並把 `it+1` 的 `Q/K/V/G/Beta` MTE2 預取藏進 `it` 的 Solve 階段（利用 0 額外 UB 成本）；
     - 將全部 GM workspace 寫回（`QG_ws, KG_ws, Aqk_ws`）延後至迭代尾段，與下輪 `it+1` 的 `vf_0`（純 Vector 門控/L2Norm）重疊，徹底錯開 `PIPE_MTE2` 與 `UB→L1` 關鍵路徑。
   - **Effect**：`improved`（Ascend 950DT 實卡 `torch_npu.profiler` + `msprof op` 最終實測，5 套精度測試與 `smoke.py` 24/24 0-recompile 全部 PASS）：
     - MTE2 頻寬自 `33 GB/s` 恢復至 **`69.4 GB/s`**，`Stage 1` 降至 `1068 us`（`aiv_vec_ratio = 75.3%`），`Stage 2` 達 `438.3 us`（`aic_fixpipe_ratio = 98.9%`、`63.5 GB/s` 硬體飽和）；
     - **`B1_T8192_H12`**：**`369.1 us`**（Fused）/ **`366.3 us`**（Unfused），較單核 v5（`822 us`）加速 **2.23×**，與參考 CCE 表格（`367.1 us`）打平／略勝；
     - **`B1_T16384..153600_H12`（Fused）**：`726.5 us` / `1432.8 us` / `2840.2 us` / **`6681.6 us`**，全線領先參考 CCE 表格（`730.5 / 1449.7 / 2893.3 / 6772.1 us`）；
     - **`B5_T8192_H12`**：**`1506.6 us`**（Fused）/ **`1490.3 us`**（Unfused），較全 FP32 基線（`2.44 ms`）加速 **1.62× / 1.64×**，較單核 v5（`1.732 ms`）再提速 **1.15×**；
     - **`B5_T8192_H32`**：**`3927.8 us`**（Fused）/ **`3887.3 us`**（Unfused），較全 FP32（`6.11 ms`）加速 **1.56× / 1.57×**；
     - **`B5_T153600_H12`**：**`28.06 ms`**（Fused，7 段 Mega-Segment）/ **`27.77 ms`**（Unfused），較全 FP32（`45.63 ms`）加速 **1.63× / 1.64×**；
     - **`B5_T153600_H32`**：**`73.69 ms`**（18 段 Mega-Segment，`<= 1.6 GiB` Workspace，較單核 v5 `78.22 ms` 加速 **1.06×**）。
     - **當前瓶頸與對標 CCE 分析**：`Stage 2` 已 98.9% 打滿 `PIPE_FIX` 物理極限；`Stage 1` 佔 `B5_T8192_H12` 總耗時 71%（`1068 us`，其中純 Vector 佔 `799.7 us` = 75.3%，每 AIV 處理 120 chunks、平均 `6.66 us/chunk` 用於融合門控+L2Norm+11 路 NZ 打包+FP32 求逆）。參考 CCE 表格在 `B5_T8192_H12` 為 `785.6 us`（且 `B=1→B=2` 幾乎不增耗時、`B=5` 恰好 `2×` 於 `B=2`，推測其為 1-head/core 單核調度且口徑/是否融合門控與 L2Norm/單塊 Score/核數未確認）。註：硬體不支援 `UB→L1` 隨路 ND2NZ（僅 `GM→L1` 支援）；若在 TileLang 補齊 `FIX_L0C_TO_L1`（`L0C→L1`）可消除 `Merge1/Solve1`（兩段式）及 `W/V_new`（單核 WY）的 `L0C→UB→L1` 往返，而在 Stage 1 向量瓶頸側則需透過演算法面（例如在溫和 `lower_bound` 區間提供單次 `64×64` Score + `exp2` 快速路徑，或剝離融合門控/L2Norm）才可能大幅逼近 CCE 數值。

### 3.5 路線 3：實驗單核 `C = 32` 雙獨立 Chunk + 3-Stage Ring WY（`kda_wy_c32.py`，v1 → v5）

為突破路線 1（`C=64` v9）已達 `94.5%` 佔用率的單核 Vector 計算量牆，獨立新增 [kda_wy_c32.py](file:///D:/code/tilelang/tilelang-dev-worktree/kda-lowprec/examples/ascend/kimi_delta_attention/kda_wy_c32.py)（`KDA_WY_MODE=c32`），保留 `kda_wy_single.py` 與 `kda_wy_twostage.py` 不變：

- **演算法與硬體映射（Part 2 增量）**：
  - 將 WY 塊長由 `C=64` 降至 `C=32`，每 64-token 步長由 AIV0 獨立準備 `c0 = [0:32]`、AIV1 獨立準備 `c1 = [32:64]`，徹底消除重複 `G_other` 計算與讀取、消除跨界 `Score10` 與 `64×64` `Solve1/2`，並將 7 路打包壓縮為中點錨定 3 路（`Q_pos, K_pos, K_neg`）。
  - 100% 將 `V` 轉移至 `AIC MTE2` 硬體 `GM→L1 ND2NZ` 2-slot 雙緩衝預取（AIV 全程零 `V` 讀寫與 `U_seed` 計算）。
  - 以 **片上 Cube Crossbar（`L1_e_ex @ I_16` IEEE FP32 直通、`l0b_e` 迴圈前預載一次）** 在 `~0.08 us` 內完成 AIV0↔AIV1 512 B 衰減向量 `[e_mid, e_end]` 交換（0 GM/L2 流量），並建構 **3-Stage 全解耦 L1 環（`279/512 KiB`）** 同步推進 `Rec(step-2)`、`Merge(step-1)`、`Score+Xbar(step)`。
- **優化歷程（Why / How / Effect）**：
  1. **v1（`T.alloc_ss` 初版）**：驗證 `C=32` 精度（5 套全 PASS）與純 Vector 計算量直降 `-35%`，但 `T.alloc_ss` volatile 標量迴圈（64 讀+64 寫）耗時 `2.84 us`、乒乓等 `2.15 us`，實測 `1752.3 us`（另確認 `Final` GM 緩衝因 `UB→GM` 預設 `NOTALLOC_CI` 缺乏跨 AIV L2 一致性已捨棄）。
  2. **v2（片上 Cube Crossbar + `c1` 拆兩段穿插）**：移除 `T.alloc_ss` 改以 `E_xbar` 交換並拆分 `c1` 填滿 Score 縫隙 → **`1168.2 us`**（**-584 us**，首次反超單核 v9 `1232.5 us`）。
  3. **v3（`V` 1 步雙緩衝預取 + `State(c0)/Merge` 重疊）**：解除 `AIC MTE2` 載入 `V` 的 `1.20 us` 停頓 → **`1097.7 us`**。
  4. **v4（3-Stage 全解耦環形流水）**：切為 3-slot L1 環並重排 Cube 為 `Rec c0 → Merge → Rec c1 → Score+Xbar` → **`999.5 us`**（首度跌破 `1 ms`）。
  5. **v5（`Prep_Part1` 嵌入 `flag 12` 等候空窗）**：拆出門控+`cumsum`+`e_ex` 填補 `0.46 us` 空窗 → **`938.4 us`**（`msprof 937.88 us`，穩態週期 `3.575 us / 64 tok`，`FIXP 83.6%` / `Vector 80.4% (375.4 us, -31.5%)` / `GM→L1 2048 KB` / `L0C→L1 4608 KB`）。
- **實卡驗收（Ascend 950DT NPU 1）**：5 套精度 PASS（含 `160=64+96` 32 對齊 CP `0.00e+00` 與 TP `0.00e+00`）+ 19 組極端門控／邊界長度（含全域 `g=-5.0`、`g=0`、`T=1..193`）PASS + `smoke.py` 24/24 0 重編 PASS；冷 HBM 效能：`B1_T8192_H12 = 414.3 us`（較 v9 **-33.1%**）、`B2_T8192_H12 = 471.0 us`（**-23.7%**）、`B5_T8192_H12 = 938.4 / 935.0 us`（Fused/Unfused 僅差 `3.4 us`，較 v9 **-23.9%**、較 FP32 **2.61×**）、`B5_T8192_H32 = 2334.9 us`（**96.6 TFLOPS**）、`B5_T153600_H12 / H32 = 17.31 / 43.41 ms`（**97.4 TFLOPS**，0 GB Workspace）。

### 3.6 路線 4：跨 AIC L2 環形共享 Prep 負載均衡 `C = 32` WY（`kda_wy_c32_lb.py`，v1 → v4）

針對推理框架重點部署形態 **`B <= 5` × `H ∈ {12, 24, 48, 96}`**（特別是 TP8 標準 `H = 12` 導致 `B*H = 12, 24, 36, 48, 60` 的 32-AIC 波次量化浪費），在完整保留 0-Workspace `kda_wy_c32.py`（v5）不變的前提下，新增獨立實驗路線 [kda_wy_c32_lb.py](file:///D:/code/tilelang/tilelang-dev-worktree/kda-lowprec/examples/ascend/kimi_delta_attention/kda_wy_c32_lb.py)（`KDA_WY_MODE=c32_lb`）：

- **演算法與硬體映射（Part 2 增量）**：
  - **跨 AIC 對稱共享 Prep + 切 `V` 遞推**：當剩餘尾波頭數 `rem = (B*H) % 32` 落於 `1..8`（`P=4`, `panel=32`）或 `9..16`（`P=2`, `panel=64`）時，將同一 head 分配給 `P` 個 AIC 協同計算；每個 AIC 僅負責其 `1/P` 時間塊的 Prep（門控、歸一化、Score、16×16/32×32 求逆，並在 Producer Cube 預先算好 `-W = M_neg @ K_pos` 寫出 BF16），將精簡後的 `(Q_pos, K_neg, -W, M_pos, A_qk, e_mid/e_end)` 寫入固定 **`5.44–10.88 MiB`** 的 **3-slot L2 常駐環形緩衝（`l2_cache_ctrl="NORMAL_FV"`，與序列長度 `T` 無關）**；經單次全核 `asc_sync_inter(PIPE_FIX)` 屏障後，全部 `P` 個 AIC 從 L2 共享讀取所有 Chunk 並各自獨立推進 `V/P` 狀態與輸出。
  - **零回歸波次調度**：滿 32 頭整波直接走零 Workspace `P=1`（完全對齊 `c32 v5` 4-phase 排程），尾波 `rem <= 8 → P=4`、`9..16 → P=2`、`rem >= 17 → P=1`（0-WS），確保全形狀 `>= 1.00×` 且不引入 `B2_H12 / B5_H12` 回歸；因 `C=32` 歸約順序與 Fixpipe 量化完全一致，`P=1/2/4` 與 `c32 v5` **逐位一致（`0.000e+00`）**。
- **優化歷程（Why / How / Effect）**：
  1. **v1（2-slot L2 環 `3.625 MiB` + 雙屏障初版）**：驗證跨 AIC 共享 Prep 與 `0.000e+00` 逐位一致，`msprof` 證實 AIV `aiv_vec_time` 如期減半（`375 → 196.8 us`），但受 `1.91 us` 屏障後 MTE2 排隊、`1.03 us` `Prep_Part2` 阻塞與 `0.98 us` 雙屏障拖累，`B1_T8192_H12 = 542.4 us`（`msprof 522.9 us`）。
  2. **v2（3-slot L2 環 + 雙緩衝 `Q/K/G/Beta` UB + 屏障前 `V(k=0)` 預取 + 拆分 `Prep_Part2` + 單 `PIPE_FIX` 屏障）**：`B1_T4096_H12` 由 `266.6 → 219.1 us`、`B1_T8192_H12` 由 `542.4 → 443.1 us`（`msprof 441.65 us`，`L2Cache.csv` 實證 `aic_read_hit_rate = 87.5%`、`aiv_write_hit_rate = 99.1%` 確認 100% 命中 L2）；`trace.json` 暴露出三大殘餘瓶頸：(a) `P=1` 滿波核排程與 `c32 v5` 差異造成 `+182 us` 退化；(b) `Rec(k)` 末尾同步 `sync("FIX_M", 0)` 在每個 Chunk 阻塞 `0.215 us`；(c) 屏障後 `1.51 us` BIU 撞車。
  3. **v3 / v3b（對齊 `c32 v5` 4-phase 滿波 + 合併 `L1_rec_qkw/ma` 兩路突發 L2 DMA + 全 `unit_flag_ctrl=3` 非阻塞 `FIX_M(1..6)` + `V_MTE2 / MTE1_MTE2` 門控根除 BIU 撞車 + `rem >= 17 → P=1`）**：
     - `v3` 先將全部 `FIX_M` 阻塞歸零（4 Chunk 有效計算縮至 `4.20 us`）、消除所有形狀回歸（`B3_T8192_H12 = 757.0 us / 1.23×`、`B1_T8192_H48 = 836.4 us / 1.12×`），但 `v3` `msprof`（`405.61 us`，已歸檔至 `profiles/B1_T8192_H12_c32_lb_v3`）進一步捕獲到 AIV/AIC 標量超前排程使屏障後 MTE2 突發仍高達 `2.03 us`；
     - `v3b` 僅以 4 行 `sync("V_MTE2", 0)` / `sync("MTE1_MTE2", 7)` 錯開屏障出口流量，`B1_T4096_H12` 驟降至 **`186.2 us`**（`1.14×`，首度反超 CCE `186.6 us`）、`B1_T8192_H12 = 376.5 us`（`1.10×`）、`B1_T153600_H12 = 6.615 ms`（`1.14×`，反超 CCE `6.772 ms`）、`B3_T153600_H12 = 13.56 ms`（`1.27×`）、`B1_T8192_H48 = 791.8 us`（`1.18×`）。
  4. **v4（`P=2` 雙倍 `2×` Super-Macro-Step，`macro_pairs=2` 統一 8 chunks / 256 tokens 每屏障，`10.88 MiB` 固定 L2 環）**：將 `P=2` 全核屏障與冷啟動次數砍半（`64 → 32 @ T=8K`、`1200 → 600 @ T=150K`），0 額外 UB / L1 壓力 → 空卡 `msprof`（`profiles/B1_T8192_H12_c32_lb_v4`）達 **`335.79 us`**（256-tok 穩態 `9.98 us`，Cube `59.5%` / Vector `61.7%` 1:1 平衡，屏障後 `k=0` L2 載入壓至 `0.362 us`，`L2Cache` 命中率 `87.50% / 97.66%`）；全序列實測 **`B1_T4096..153600_H12`**（`170.8 / 338.9 / 661.5 / 1314.5 / 2615.4 / 5220.8 / 6116.6 us`）全線領先 CCE **7.7%–9.7%**（`1.23–1.25×` vs `c32 v5`），**`B3_T8192_H12 = 738.1 us`**（`1.26×`）、**`B4_T8192_H12 = 825.6 us`**（`1.13×`）、**`B2_T8192_H24 = 791.6 us`**（`1.18×`）、**`B1_T8192_H48 = 773.6 us`**（`1.21×`）、**`B3/B4_T153600_H12 = 13.565 / 15.076 ms`**（`1.27× / 1.15×`）。
- **實卡驗收（Ascend 950DT NPU 1）**：`test_kda_lowprec.py` 5 套精度全 PASS（含 CP 32/64 對齊、TP 跨 `P1↔P2`、`MegaSeg` 全 `0.00e+00`）+ `smoke.py` 24/24 PASS（D128 5 預編譯核、0 額外重編）+ 20 組極端邊界／門控壓測與 `c32 v5` 全部 `0.000e+00` 逐位一致。

### 3.7 後續待辦性能優化方向（Roadmap）

1. **【中優先】為全 FP32 回退路徑（`chunked` / `packed`）補齊 `int64` 索引支援**
   - **Why**：`kda_wy_twostage` 與 `kda_wy_ring` 已完整支援 `int64` 與 `B5_T153600_H32`（`3.15 × 10^9` 元素），但 FP32 回退路徑在 `> 2^31` 元素時仍預設 `int32`。
   - **How**：將 `chunked` / `packed` 的動態軸與地址偏移驗證切為 `int64`（或由入口自動按 chunk 切分 `T` 串聯 `state`）。

2. **【高優先】對接推理框架的 `state_indices` 原地狀態池與 `cu_seqlens` 變長混批**
   - **Why**：
     - Decode：主流推理框架（vLLM / vLLM-Ascend / SGLang）以 `state_pool[max_slots, H, D, V]` + `state_indices[B]` 管理多請求狀態。若算子只接收連續 `initial_state[B, H, D, V]`，外層需額外 `index_select` + `index_copy_`，會將每步 HBM 狀態流量放大為 3 倍（D128×128 FP32 單頭即 64 KiB）。
     - Prefill：Continuous Batching 會將多條不同長度請求 pack 為 `[1, total_tokens, H, D]` + `cu_seqlens`，缺乏原生 varlen 支援時只能逐條拆開呼叫。
   - **How**：
     - Decode 新增可選 `state_indices: [B]`（`int32`），在 kernel 內直接對 `state_pool[state_indices[b], h, :, :]` 原地讀寫；同時約定 `state_indices[b] < 0` 代表 ACLGraph/Bucket 的 padding slot，直接跳過該槽的 state DMA 與計算，消除 padding 帶寬浪費。
     - Prefill 在手工同步的 `kda_ring` 上擴展 `cu_seqlens`（按 `(seq_idx, h, panel)` 讀取 `bos/eos` 與動態 `seq_len`）及 `state_indices`。

3. **【中優先】Decode 動態核在小 Batch 下的核利用率回補與參數搬運優化**
   - **Why**：
     - V26 動態 `decode` 收斂成單一 `compact + credit_ring` 核，放棄了 V25 在極小 batch（如 `B=1, H=16, D=128`）下的 `panels=2`（單頭拆 2 個 AIV）與 `prepare_pair` / `queue_states` / `prime_ring` 調度，小 batch 延遲較 V25 靜態版略有回退。
     - 融合 `dt_bias` / `A_log` 後，目前在 `compact` 模式下以 `for idx in T.serial(size)` 逐 head 發行小 DMA 拷貝 `DTBias[hd, :]` 與 `ALog[hd:hd+1]`；當多請求共享同一組 `H` 個 head 且 `size >= H` 時存在重複搬運。
   - **How**：
     - 針對 `B * H <= aivs // 2` 的小 batch D128 情境，可額外預編譯 1 個 `panels=2` 動態 decode 核（總預編譯核數僅從 3 變 4），快速回補小 batch 延遲。
     - 當 `H <= 64` 時，可將 `ALog[:H]` 合併為單次連續 DMA；`DTBias` 在不跨 batch 邊界時亦可合併為單次連續區間 DMA。
     - 針對固定 ACLGraph 階梯桶部署場景，評估「階梯桶靜態特化 + `state_indices`」vs「純動態 `decode`」的實卡延遲對比。

4. **【中優先】`kda_chunk`（D=64）AutoSchedule Z3 排程優化或遷移至手工 `kda_ring`**
   - **Why**：在 V25 驗證中已觀察到 `kda_chunk` 開啟 `A_log` + `dt_bias` 融合時，TileLang AutoSchedule 的 Z3 排程器可能出現 `solver returned unsat` 並退回拓撲排序，影響流水重疊效率；動態 `blocks` 下亦應持續關注其排程品質。
   - **How**：檢查 `dt_b` / `a_log_ub` 的版本與 `Stage` 約束（或將 `activate_g` 與 `center` 合併進同一個 `SimdVF` 降低任務圖複雜度），或直接將全手工同步的 `kda_ring` 泛化至 `D = 64` 以獲得可預期的雙緩衝流水重疊。

5. **【中低優先】`kda_gate` / `sigmoid` SIMD 微架構優化**
   - **Why**：初版為求無條件高精度與數值穩定，在 `sigmoid` 中使用分段 `vabs + vneg + vexp + vcmps + vsel + vdiv(..., precision="exact")`（且 `kda_ring` 在 `activate_g` 後額外加了獨立 `SimdVF` 與 `PIPE_V` barrier）。
   - **How**：
     - 實卡 profile（`msprof op`）確認 `activate_g` 與 `beta` sigmoid 在各路徑的實際占比後：
       - 在 `kda_ring` / `kda_chunk` 中將 `activate_g`、`pad` 歸零與 `center` 合併至同一 `T.SimdVF()` 並做向量暫存器複用，減少一次對 UB `g` 的寫回與重讀；
       - 在滿足精度閾值（如 `rtol` 要求）前提下，評估 `vdiv(..., precision="ftz_true")` 或 `vrec` 近似方案的吞吐與誤差權衡；
       - 在 `decode` `prepare` 與 `kda_ring` `activate_g` 中，將多個 token/head 的 `exp(A_log[h])` 預計算或跨 token 複用，減少重複 `vexp` 呼叫。

6. **【低優先】將 `scale` 與 `lower_bound` 轉為執行期標量參數**
   - **Why**：目前 `scale` 與 `lower_bound` 仍是 `@lru_cache` 編譯常數；雖然單一模型通常固定，但若同進程混載多模型或動態調整 `lower_bound` / `scaleValue` 仍會觸發重編。
   - **How**：在 `@T.prim_func` 簽名中改以 `T.float32` 標量傳入 `scale` 與 `lower_bound`，並在 `T.SimdVF()` 內以 `S.vdup` / `S.vmuls` 使用即可徹底去耦。
