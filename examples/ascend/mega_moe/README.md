# TileLang Stage 4 Mega-MoE (Ascend 950) — 交付與框架接入指南

本分支（`feat/mega-moe-eplb-36aic-clean`）為單獨交付 **Mega-MoE** 算子的精簡潔淨版本，基於上游 `45dd39b`（含 `BUG-01 NOTALLOC_KEEP`、`BUG-15` 與 `R-01~R-08` 整網精度/魯棒性加固，以及 E2 + B3 執行期自適應協同派發），新增對 **EPLB 冗餘專家（每卡 1–2 個，`E_local = 10 / 11`）** 與 **36-AIC 計算卡（`num_ai_cores = 36`）** 的完整支援。

| 檔案 | 說明 |
| :--- | :--- |
| `tilelang_mega_moe_stage4.py` | 公開 API（`build_mega_moe_stage4`、`Stage4WorkspaceLayout`、`UrmaChannelManager`、`ensure_urma_lib`、`transform_weights_stage4`） |
| `standalone_ops/mega_moe_stage4_comm.hpp` | Device 端 AIC/AIV 通算融合、URMA/Sentinel、B3 協同與熱點統計原語（由 `build_mega_moe_stage4` 自動引入） |
| `standalone_ops/mega_moe_stage4_prof.hpp` | 可選 Device 端指令級時間線採集頭檔（`enable_inst_prof=False` 時零開銷） |
| `standalone_ops/tl_urma_channels.cpp` | Host 端 HCOMM UBC_CTP (URMA) 通道封裝（`ensure_urma_lib()` 自動編譯至節點本地快取） |
| `demo_stage4.py` | 最小端到端示範（支援 EP1、EP8/EP64、EPLB 冗餘專家、32/36-AIC 離線預編譯） |

---

## 1. 本版關鍵更新摘要

1. **整網精度與魯棒性修復（同步上游 `45dd39b`）**：
   - `BUG-01`：Combine Push MTE2 讀取全面改為 `NOTALLOC_KEEP`（全檔案零 `NOTALLOC_DROP`），徹底修復奇數 512B 髒 L2 行丟失導致的陳舊資料讀取。
   - `BUG-15`：移除 SGLang 乘 `2.5×` 前多餘 BF16 舍入與 `±448` 硬截斷；Combine Sentinel 切換為 `0xFF81`（BF16 `-sNaN`），不與 `-qNaN` 撞碼。
   - `R-01 ~ R-08`：Dispatch URMA 哨兵防撞碼（`0xFF7F`）、64-bit `topk_idx` 越界歸一化與 `0 <= T <= cap` 校驗、Hard-Clamp `-80.0` 下界保護、RMSNorm 全 FP32 累加、Workspace 佈局指紋與 URMA 代數生命週期防護。
   - `E2 + B3`：預設開啟 `opt_b3_head_coop=True`（Scalar `kDispatched` 發布 + 執行期視窗自適應 AIV0 協同首波 Dispatch）。
2. **EPLB 冗餘專家支援（`E_local = 10 / 11`，EP64 下 `E = 640 / 704`）**：
   - 支援任意滿足 `E % num_ranks == 0` 且 `E <= 1024` 的物理專家總數；空置冗餘槽位由 `get_routed_m_blocks(0) == 0` 零開銷跳過。
   - B3 預設協同 AIV0 核數自動取 `min(num_ai_cores // 2, max(0, num_ai_cores - E_local))`，永不與 `core 0..E_local-1` 元數據建構核衝突。
3. **36-AIC 算力卡支援（`num_ai_cores` 全鏈路參數化）**：
   - 修復 `combine_reduce_sentinel_vec`、`combine_reduce_vec` 與 `reset_reduce` 中 3 處非 2 次冪位遮罩缺陷（`aiv_idx & (kNumAIVs / 2u - 1u)` 改為無除法精確分支），支援任意 4 的倍數核數（`20 / 24 / 28 / 32 / 36`）。
   - `Stage4WorkspaceLayout`、`build_mega_moe_stage4(..., num_ai_cores=...)`、`T.Kernel(num_ai_cores)`、`urma_rows((num_ai_cores,))`、`trace_bytes`、`prof_num_blocks` 與 `UrmaChannelManager(num_jetties=num_ai_cores)` 全鏈路對齊。

---

## 2. 快速運行與離線編譯檢查

```bash
# 1) 單卡 EP1 快速冒煙（無需 HCCL / deep_gemm）
python3 demo_stage4.py --mask-ratio 0.25

# 2) 離線編譯檢查 EP64 +1 冗餘專家（32-AIC 或 36-AIC，無需 NPU）
python3 demo_stage4.py --precompile-only --world-size 64 --num-experts 640 \
    --num-ai-cores 32 --cap 96 --combine-urma --dispatch-urma --dispatch-urma-experts 2

python3 demo_stage4.py --precompile-only --world-size 64 --num-experts 640 \
    --num-ai-cores 36 --cap 96 --combine-urma --dispatch-urma --dispatch-urma-experts 2

# 3) 8 機 EP64 Decode 運行（以 E=640 單冗餘專家為例）
torchrun --nnodes=8 --nproc_per_node=8 --node_rank=$NODE_RANK \
    --master_addr=$MASTER_ADDR --master_port=29861 \
    demo_stage4.py --num-experts 640 --num-ai-cores 32 --cap 96 --num-tokens 96 \
    --combine-urma --dispatch-urma --dispatch-urma-experts 2
```

> **硬體安全提示**：切勿在 32-AIC 實體卡上直接 launch `num_ai_cores=36` 的持久化 kernel（核間協作柵欄 `wait_for_block(..., 36)` 會因同時僅 32 block 可調度而死鎖）；`num_ai_cores=36` 僅於離線編譯或 36-AIC 真機上執行。

---

## 3. 推薦編譯配置（EP64 Decode）

以 GLM-5 EP64 單冗餘專家（`E_phys = 640, E_local = 10, H = 7168, I = 3072, K = 8, SH = 1, cap = 96`）為例：

```python
kernel, layout = build_mega_moe_stage4(
    num_ranks=64,
    num_experts=640,               # 無冗餘 576；每卡 +1 冗餘 640；每卡 +2 冗餘 704（上限 1024）
    num_shared_experts=1,
    num_max_tokens_per_rank=96,
    num_topk=8,
    hidden=7168,
    intermediate_hidden=3072,
    has_rms_norm=True,             # 融合 RMSNorm 模式；SGLang 外置殘差/RMSNorm 改為 False
    low_latency=True,              # Decode=True, Prefill=False
    soft_clamp=False,              # RMSNorm 模式通常 False；GLM soft-clamp 改為 True
    shared_routed_post_scale=None, # RMSNorm 模式為 None；SGLang 語義改為 2.5（見第 5 節防雙重縮放！）
    combine_urma=True,             # 2-lane URMA Combine（需多機 EP8/16/32/64）
    dispatch_urma=True,            # 首波選擇性 Early Dispatch URMA
    dispatch_urma_experts=2,       # 僅提前推 local_expert_idx < 2，避免隊頭阻塞
    use_sentinel_combine=True,     # combine_urma=True 時必須為 True
    opt_b3_head_coop=True,         # 預設 True（執行期依 T 自動門控，無需重編譯）
    num_ai_cores=32,               # 32-AIC 卡填 32；36-AIC 卡填 36（須為 4 的倍數）
)
```

---

## 4. 框架接入流程（對照 `demo_stage4.py`）

1. **HCCL 預熱**：初始化 HCCL `ProcessGroup` 後先執行一次 `dist.all_reduce`，再建立對稱記憶體與 URMA 通道。
2. **節點內編譯序列化**：每節點由 `local_rank == 0` 先呼叫 `ensure_urma_lib()` 與 `build_mega_moe_stage4(...)`，`dist.barrier()` 後再由其餘 rank 載入快取。
3. **SymmBuffer 與 Workspace（僅啟動時初始化一次）**：
   - 依 `layout.num_aligned_bytes` 分配對稱記憶體（如 `deep_gemm._C.SymmBuffer`），取得 `buf_u8`（`uint8` 視圖）與 `peer_offsets`（`int64[num_ranks]`，`peer_ptr - local_ptr`）。
   - 若啟用 `combine_urma=True`，以同一塊 `buf_u8`、對應 `rank_hosts` 與 **`num_jetties=num_ai_cores`** 建立 `UrmaChannelManager`：
     ```python
     urma_mgr = UrmaChannelManager(
         hccl_group_name=comm_name,
         buf_u8=buf_u8,
         rank_idx=rank,
         num_ranks=num_ranks,
         rank_hosts=rank_hosts,
         buffer_name="tl_mega_moe_urma_0",
         num_jetties=layout.num_ai_cores,  # 必須與 build_mega_moe_stage4 的 num_ai_cores 一致
     )
     ```
   - **僅在啟動時（或切換 `cap / E / dispatch_urma / num_ai_cores / use_sentinel` 佈局時）呼叫一次** `layout.init_workspace(buf_u8, use_sentinel=...)`，再取得零拷貝視圖 `views = layout.slice_views(buf_u8)`。**切勿每步清空 workspace**，否則會破壞雙 bank sentinel epoch 輪轉。
4. **權重格式與離線轉換**：
   - 呼叫 `transform_weights_stage4(w1_raw, w2_raw)`（與 `deep_gemm.transform_weights_for_mega_moe` 1:1 等價）。
   - **Routed 權重與 scale 必須壓平為 3D**：`t.reshape(-1, t.shape[-2], t.shape[-1]).contiguous()`；Shared 權重維持原輸出形狀。
5. **每步呼叫與輸出**：
   - 輸入寫入 `views["in_x"][:T]`（`float8_e4m3fn`）、`views["in_x_sf"][:T]`（`uint16`）、`views["topk_idx"][:T]`（`int64`）、`views["topk_weights"][:T]`（`float32`）。
   - 必填參數 `cum_stats`（連續 NPU `int32[E_local]`，即使不啟用 EPLB 也需傳入合法張量，不可傳 `None`）。
   - `combine_urma=True` 時於末尾附加傳入 `urma_mgr.device_channels_addr, urma_mgr.urma_rows`。
   - 有效輸出位於 `output[:T]`（`bfloat16[T, H]`）。
6. **銷毀順序**：先 `urma_mgr.destroy()`（銷毀後的句柄會被 R-08 代數追蹤攔截，不可重用），再銷毀對稱記憶體與 `dist.destroy_process_group()`。

---

## 5. 與上游 `mega-gate` 串接與 EPLB 動態冗餘專家對接事項

與同事交付的 `bf16_mega_gate`（含 `to_physical_map / logical_count` 物理副本映射）在框架內串聯時，請務必逐項核對以下 5 點契約：

### 5.1 權重縮放係數（嚴防 6.25× 雙重放大）

`bf16_mega_gate` 預設會將輸出權重乘以 `routed_scaling_factor = 2.5`，必須與 `mega-moe` 模式嚴格互斥對齊：

| `mega-moe` 運行模式 | `mega-moe` 編譯參數 | `bf16_mega_gate` 呼叫參數 | 說明 |
| :--- | :--- | :--- | :--- |
| **RMSNorm 模式** | `has_rms_norm=True, shared_routed_post_scale=None` | **`routed_scaling_factor=2.5`** | `mega-moe` 直接於 Linear1 SwiGLU 乘入 `topk_weights`，不額外縮放 |
| **SGLang+GLM 模式** | `has_rms_norm=False, shared_routed_post_scale=2.5` | **`routed_scaling_factor=1.0`** | `mega-moe` 於 Combine 階段額外乘 `2.5`；若 `mega-gate` 仍傳 `2.5` 會造成 `6.25×` 雙重放大！（或反過來將 `mega-moe` 設 `shared_routed_post_scale=1.0`） |

### 5.2 `topk_idx` 型別與越界/Mask 語義

- `bf16_mega_gate` 預設 `ids_dtype="int32"`，而 `mega-moe` 嚴格要求 **`int64`**。呼叫 `bf16_mega_gate` 時**必須顯式傳 `ids_dtype="int64"`**（`mega-gate` 主核與 `physical_map` 核均原生支援 `int64`，無需額外 cast）。
- `mega-gate` 對 `mask=False` 的 token 輸出 `ids = -1, weights = 0.0`；`mega-moe`（R-02）對任意 `< 0` 或 `>= E_phys` 的 64-bit 路由值皆安全視為無效路由（跳過 dispatch 與 combine 等待），不會卡死。
- `to_physical_map` 每列前 `logical_count[e]` 個活躍物理 ID 須位於 `[0, E_phys - 1]` 且互異，以確保單個 token 的 Top-8 物理目標無重複。

### 5.3 零拷貝落地與激活量化橋接

- **零拷貝寫入路由**：可直接將 `mega-moe` SymmBuffer 的切片傳給 `bf16_mega_gate` 的 `out` 參數（`[T, 8]` 在記憶體中連續，免去額外 D2D 拷貝）：
  ```python
  bf16_mega_gate(
      x_bf16, gate_weight,
      bias=gate_bias,
      ids_dtype="int64",
      routed_scaling_factor=gate_scale,  # RMSNorm=2.5, SGLang(post_scale=2.5)=1.0
      to_physical_map=to_physical_map,   # int32 [576, D]
      logical_count=logical_count,       # int32 [576]
      ep_rank=rank,
      out=(views["topk_idx"][:T], views["topk_weights"][:T]),
  )
  ```
- **激活量化**：`bf16_mega_gate` 吃 `BF16 [T, 7168]`，而 `mega-moe` 吃 `MXFP8 (in_x: fp8_e4m3fn [T, 7168], in_x_sf: uint16 [T, 112])`（每 32 通道一組 UE8M0 scale，兩組打包成 1 個 `uint16`，採用 `+0x001FFFFF` 向上進位量化）。框架需由前序算子或並行量化核將 `x_bf16` 量化至 `views["in_x"][:T]` 與 `views["in_x_sf"][:T]`。
- **Host 派發空隙提示**：在 `TASK_QUEUE_ENABLE=0` 同步派發下，`bf16_mega_gate` 每次申請 `scratch` 與連續派發多核會引入額外 host 間隙；在 SGLang 開啟異步任務隊列或 ACL Graph 捕獲後可消除此額外開銷。

### 5.4 熱點統計（`cum_stats`）與 EPLB 無重置動態閉環

- **原子累加語義**：`mega-moe` 每次執行會在 `build_metadata_vf` 內對 `cum_stats[0 .. E_local - 1]` 執行 `asc_atomic_add`，跨 step 累計本 rank 每個**物理專家槽位**收到的總 token 數（**不自動清零**）。
- **物理 → 邏輯聚合**：EPLB 監控視窗結束時，框架跨 EP `all_gather(cum_stats)` 取得全長 `E_phys` 的物理熱度向量，透過當前 `phy2log` 映射表把多副本物理槽位計數加回 576 個邏輯專家（或者直接使用 `bf16_mega_gate` 的可選輸出 `unmapped_topk_idx` 在本地統計邏輯熱度）。
- **熱更新無需重編譯、無需重置 Workspace**：
  1. EPLB 決策完成後，框架**原地更新**設備端 `to_physical_map`、`logical_count` 及各卡冗餘槽位對應的本地權重切片 `w1_nz / w1_sf / w2_nz / w2_sf`；
  2. 呼叫 `cum_stats.zero_()` 開啟下一統計視窗；
  3. 直接進入下一 step 繼續呼叫 `bf16_mega_gate → mega-moe`，**無需重新編譯 kernel，也切勿重新呼叫 `init_workspace`**（雙 bank sentinel 會自動無縫輪轉）。

---

## 6. 常見運維注意事項

- **Import 順序**：`import tilelang` 必須在 `from tvm.target import Target` 之前。
- **共享 NFS 防 `SIGBUS` 與 `/tmp` 爆滿**：多機容器共享掛載目錄時，務必將 `TILELANG_CACHE_DIR` 與 `TMPDIR` 指向各節點本地空間充足的磁碟（`ensure_urma_lib()` 預設以內容雜湊 + `flock` 編譯至 `${TILELANG_CACHE_DIR:-/tmp}/tl_urma_cache`）。
- **GCC 13 `stl_pair.h` 相容**：若環境預設 GCC 13 導致 `bisheng -std=c++20` 編譯失敗，將 `CPLUS_INCLUDE_PATH` 指向 GCC 11/12 C++ headers（如 `/usr/include/c++/11:/usr/include/aarch64-linux-gnu/c++/11`）。
- **異質 DP `T` 與 `soft_clamp` 邊界**：執行期各 rank 可傳入不同 `0 <= T <= cap`（R-02 會立即攔截 `T > cap`）；`soft_clamp=True` 時 `activation_clamp` 必須為有限正數（如 `7.0`，傳入 `+inf` 或 `<= 0` 會被 R-03 攔截）。
- **Workspace 佈局切換防護（R-08）**：若同一 `ws_u8` 緩衝區在不同 `cap / E / dispatch_urma / num_ai_cores / use_sentinel` 實例間複用，切換前必須重新呼叫目標 `layout.init_workspace(ws_u8, use_sentinel=...)`，否則 host wrapper 會主動報錯攔截。
