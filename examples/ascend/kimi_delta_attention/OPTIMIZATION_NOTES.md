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

### 3.2 待辦性能優化方向（供後續迭代）

以下為已識別的高價值優化項，按預估收益與推理框架落地優先順序排列：

1. **【高優先】解除 `chunked` Prefill 的 `B * H <= 32` 限制（讓大頭數 / 多 batch Prefill 也能上 Cube）**
   - **Why**：目前 `chunked` 將 `beta` UB 固定開為 `(32, 32)` 並按 `Beta[b, off:off+C, :]` 整行搬運，導致準入條件被迫限制在 `B * H <= 32`。當模型單卡頭數 `H = 32` 且 `B > 1`（或 `H > 32`）時，Prefill 會整體退回不含 Cube 的純 Vector `kda_packed`，長序列吞吐大幅下降。
   - **How**：比照 V26 在 `kda_packed` 中的做法，將 `chunked` 的 `beta` UB 改為固定 `(C, 8)`（32 B 對齊），每個 block 只拷貝自身負責的 `Beta[b, off:off+C, h:h+1]` 到 `beta[:, :1]`，並同步解除 `B * H <= 32` 門檻（可依總 head 數合理分波執行）。
   - **預期收益**：多 batch 或 `H > 32` 的長序列 Prefill 從純 Vector 切回 Cube+Vector 混合核，獲得顯著加速。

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
