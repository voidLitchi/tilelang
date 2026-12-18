# TileLang Stage 4 Mega-MoE (Ascend 950) — 快速上手與框架接入指南

本目錄為 `feat/mega-moe-stage4-clean` 精簡版本，僅包含執行期必需檔、最小示範腳本與本說明：

| 檔案 | 說明 |
| :--- | :--- |
| `tilelang_mega_moe_stage4.py` | 公開 API（`build_mega_moe_stage4`、`Stage4WorkspaceLayout`、`UrmaChannelManager`、`ensure_urma_lib`、`transform_weights_stage4`） |
| `standalone_ops/mega_moe_stage4_comm.hpp` | Device 端 AIC/AIV 通算融合與同步原語（由 `build_mega_moe_stage4` 自動引入） |
| `standalone_ops/tl_urma_channels.cpp` | Host 端 HCOMM UBC_CTP (URMA) 通道封裝（`ensure_urma_lib()` 自動編譯至節點本地快取） |
| `demo_stage4.py` | 最小端到端示範（支援單卡 EP1、多卡 `torchrun` EP8/EP64、離線 `--precompile-only`） |

---

## 1. 快速運行 Demo

確保環境已載入 CANN、`torch` / `torch_npu` 與 `tilelang`（多卡模式另需 `deep_gemm._C.SymmBuffer` 或等價對稱記憶體）：

```bash
# 1) 單卡 EP1 快速冒煙（無需 HCCL / deep_gemm，預設 E=9, cap=96, T=16）
python3 demo_stage4.py --sglang --mask-ratio 0.25

# 2) 離線編譯檢查 EP64 目標配置（無需 NPU）
python3 demo_stage4.py --precompile-only --world-size 64 --num-experts 576 \
    --cap 96 --combine-urma --dispatch-urma --dispatch-urma-experts 2 --sglang

# 3) 單機 EP8（URMA Combine + MTE Dispatch）
torchrun --nproc_per_node=8 demo_stage4.py --combine-urma

# 4) 8 機 EP64 推薦 Decode 配置（URMA Combine + 選擇性首波 Early Dispatch URMA E2）
torchrun --nnodes=8 --nproc_per_node=8 --node_rank=$NODE_RANK \
    --master_addr=$MASTER_ADDR --master_port=29861 \
    demo_stage4.py --num-experts 576 --cap 96 --num-tokens 96 \
    --combine-urma --dispatch-urma --dispatch-urma-experts 2 --sglang
```

`demo_stage4.py` 會連續執行兩次前向並自動校驗：無 `NaN/Inf`、兩次輸出逐位元一致（`det_neq=0`）、以及 `cum_stats` 總接收路由數與有效 `topk_idx` 一致。

---

## 2. 推薦配置（EP64 Decode）

以 `E=576, H=7168, I=3072, K=8, SH=1, cap=96` 為例：

```python
kernel, layout = build_mega_moe_stage4(
    num_ranks=64,
    num_experts=576,
    num_shared_experts=1,
    num_max_tokens_per_rank=96,
    num_topk=8,
    hidden=7168,
    intermediate_hidden=3072,
    has_rms_norm=False,            # SGLang 語義；若需內建 RMSNorm 改為 True
    low_latency=True,              # Decode=True, Prefill=False
    soft_clamp=True,               # 平滑 L * tanh(x / L)
    shared_routed_post_scale=2.5,  # SGLang 語義；原生 DeepGEMM 語義改為 None
    combine_urma=True,             # 2-lane URMA Combine（需 EP8/16/32/64）
    dispatch_urma=True,            # 啟用 Early Dispatch URMA（可選，預設 False）
    dispatch_urma_experts=2,       # 僅提前推 local_expert_idx < 2，避免 T_meta 隊頭阻塞
    use_sentinel_combine=True,     # combine_urma=True 時必須為 True
)
```

> 參考實測（8×8 慢網段集群 `141.61.141.14`，`T=96` 均勻路由，`det=0, neq=0`）：
> - `dispatch_urma=False`：`216.5 us` max（`212.2 us` mean），`ws96 = 339.7 MB`
> - `dispatch_urma=True, dispatch_urma_experts=2`：**`208.7 us` max（`205.2 us` mean）**（`-7.8 us`），`ws96 = 482.3 MB`
> - `T=96` 傾斜路由（Zipf `p=1.1`）：`272.5 → 254.0 us`（`-18.5 us`）；`T=192`：`390.7 → 378.2 us`（`-12.6 us`）

---

## 3. 框架接入流程（對照 `demo_stage4.py`）

1. **啟動與 HCCL 預熱**：初始化 HCCL `ProcessGroup` 後，先做一次 `dist.all_reduce` 預熱再建立 `SymmBuffer` 與 `UrmaChannelManager`。
2. **編譯序列化**：每節點由 `local_rank == 0` 先呼叫 `ensure_urma_lib()` 與 `build_mega_moe_stage4(...)`，再 `dist.barrier()` 後讓其餘 rank 載入快取。
3. **對稱記憶體與 Workspace（僅初始化一次）**：
   - 依 `layout.num_aligned_bytes` 分配一塊對稱記憶體（如 `deep_gemm._C.SymmBuffer`），取出 `buf_u8` 與 `peer_offsets`（`int64[num_ranks]`，`peer_ptr - local_ptr`）。
   - 若啟用 `combine_urma=True`，以同一塊 `buf_u8` 與 `rank_hosts`（每個 rank 所屬節點編號）建立 `UrmaChannelManager`。
   - **僅在啟動時呼叫一次** `layout.init_workspace(buf_u8, use_sentinel=...)` 並取得 `views = layout.slice_views(buf_u8)`。**切勿每步清空 workspace**，否則會破壞 sentinel epoch 輪轉。
4. **權重離線轉換**：呼叫 `transform_weights_stage4(w1_raw, w2_raw)`（與 `deep_gemm.transform_weights_for_mega_moe` 1:1 等價）；**routed 權重（含 scale）需壓平為 3D**：`t.reshape(-1, t.shape[-2], t.shape[-1]).contiguous()`，shared 權重維持原輸出形狀。
5. **每步執行**：
   - 將本 rank 輸入寫入 `views["in_x"][:T]`（`float8_e4m3fn`）、`views["in_x_sf"][:T]`（`uint16`，打包兩組 UE8M0）、`views["topk_idx"][:T]`（`int64`，`-1` 表示 masked）、`views["topk_weights"][:T]`（`float32`）。
   - 呼叫 `kernel(...)`（`combine_urma=True` 時末尾多傳 `urma_mgr.device_channels_addr, urma_mgr.urma_rows`）。
   - 有效輸出位於 `out[:T]`（`bfloat16[T, H]`）。
6. **銷毀順序**：先 `urma_mgr.destroy()` 與 `raw_sb.destroy()`，再 `dist.destroy_process_group()`。

---

## 4. 常見注意事項

- **Import 順序**：`import tilelang` 必須在 `from tvm.target import Target` 之前。
- **共享 NFS 避免 `SIGBUS`**：`TILELANG_CACHE_DIR` 與 `TMPDIR` 建議指向**節點本地磁碟**（`ensure_urma_lib()` 預設寫入 `${TILELANG_CACHE_DIR:-/tmp}/tl_urma_cache` 並加 `flock`）。若 `/tmp` 空間不足，請將兩者一併改指本地空間充足目錄。
- **Workspace 大小一致性**：若自行實例化 `Stage4WorkspaceLayout`，`dispatch_urma` 必須與 `build_mega_moe_stage4` 一致（否則 C++ 編譯期 `static_assert` 或越界校驗會失敗）。
- **異質 DP `T`**：執行期各 rank 可傳入不同的 `T <= cap`；若想在極小 batch（如 `T=4`）關閉 `dispatch_urma`，請在**編譯期**依 `cap >= 32` 切換，不可依執行期 `T` 動態切換（收發端無法得知彼此 `T`）。
- **`soft_clamp=True` 約束**：執行期 `activation_clamp` 必須為有限正數（例如 `7.0`），傳入 `+inf` 或 `<= 0` 會產生 `NaN`。
