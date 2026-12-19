# 8 機 64 卡（EP64）Mega-MoE 實測極簡指南

本指南用於在**已能拉起多機 SGLang 整網的昇騰 950 Docker 容器**內，用最少步驟完成 TileLang Stage 4 Mega-MoE 的 **8 機 64 卡精度、性能對比（vs DeepGEMM-Ascend）及 5 階段硬體 cycle 拆解**。

> 完整的單機泛化驗證、64 卡消融與 **v4 指令級流水採集（`run_inst_prof.sh` / `analyze_mega_moe_inst_profile.py`）**說明，請參見 [`TESTING_AND_PROFILING_GUIDE.md`](./TESTING_AND_PROFILING_GUIDE.md)。

---

## 第 1 步：拉取最新代碼

在 8 台機器的共享目錄（或各自容器內）切換到 `feat/mega-moe` 分支並拉取最新代碼：

```bash
git fetch origin
git checkout feat/mega-moe
git pull origin feat/mega-moe
```

> 若容器內尚未安裝/編譯過帶 `ND2NZ FP8` patch 的 `tilelang`，可先執行第 2 步的 `--check` 自動檢測；若提示缺少 `tilelang`，在 repo 根目錄編譯一次即可（詳見下方「常見問題」）。

---

## 第 2 步：單機 10 秒環境自檢（不佔 NPU）

在 **Node 0 的 SGLang 容器內** 執行：

```bash
bash examples/ascend/mega_moe/run_ep64_node.sh --check
```

看到 `=== PREFLIGHT PASSED: Ready for 8-node EP64 benchmark! ===` 即可進入第 3 步。
（腳本會自動檢測 CANN 路徑、`bisheng`、GCC 11/13 頭文件相容性、`torch_npu`、`deep_gemm`、`tilelang` 並自動編譯 `tl_urma_channels.so`。）

---

## 第 3 步：啟動 8 機 64 卡測試（任選其一，全程約 4~5 分鐘）

### 方式 A（推薦：節點間有免密 SSH，Node 0 一條指令拉起全部 8 台）

在 Node 0 宿主機執行（替換 8 台 IP、容器名、容器內倉庫路徑）：

```bash
bash examples/ascend/mega_moe/launch_ep64_cluster.sh \
  --hosts "ip0,ip1,ip2,ip3,ip4,ip5,ip6,ip7" \
  --container <你的sglang容器名> \
  --repo <容器內tilelang倉庫路徑>
```

> 可先加 `--check-only` 一次驗證全部 8 台容器都就緒。

### 方式 B（無免密 SSH：在 8 台容器內各執行 1 行）

在 8 台 SGLang 容器中，進入 `tilelang` 倉庫根目錄，分別執行（**只需把 `NODE_RANK` 改成 `0` ~ `7`**，`MASTER_ADDR` 均填 Node 0 的通信 IP）：

```bash
# Node 0:
NODE_RANK=0 MASTER_ADDR=<Node0_IP> bash examples/ascend/mega_moe/run_ep64_node.sh

# Node 1..7:
NODE_RANK=1 MASTER_ADDR=<Node0_IP> bash examples/ascend/mega_moe/run_ep64_node.sh
# ...
NODE_RANK=7 MASTER_ADDR=<Node0_IP> bash examples/ascend/mega_moe/run_ep64_node.sh
```

---

## 第 4 步：回收結果文件

測試結束後，**只需將 Node 0 容器內產出的以下 2 個文件帶回即可**（預設位於 `examples/ascend/mega_moe/ep64_out/`）：

1. **`ep64_results.json`**：完整 64 卡 JSON 數據（共 21 組變體），包含：
   - **主規格 `T=96 (B=16, s=6), E=576 (E_local=9)`**：`TL E0 (URMA+Sent)` / **`TL E2 (URMA+Sent + 選擇性首波 Dispatch URMA，推薦)`** / 實驗性尾部消融 `E2+P0-1/P0-2` / `TL MTE+Sent` / `TL MTE NoSent` vs `AscendC DeepGEMM`（bit-exact `neq`、多次確定性、FP32 參考精度、64 卡 max/mean/min 時延與 `aic_mad`）
   - **GLM / SGLang 模式**：`GLM soft_clamp=True`、`SGLang post_scale=2.5 + soft_clamp`（含 `E0` / `E2` 與 `-1` masked 路由）
   - **負載不均與泛化規格**：`T=96 skew (Zipf p=1.1)` 及 `T=4, 16, 24, 192`
   - **單機代理建模校準數據**：真實 64 卡 5 階段硬體 cycle 拆解（`T_meta` / `T_first_wave_wait` / `T_compute_main` / `T_aiv0_weights` / `T_tail_comm` / `T_final_reduce` / `T_cleanup`）
2. **`ep64_summary.md`**：自動生成的 Markdown 總結表（可順帶附上 `ep64_node0.log`）。

---

## 常見問題（SGLang 跨機容器適配）

1. **容器內還沒有編譯 `tilelang`（`--check` 提示 `import tilelang` 失敗）**：
   - 若能復用別處已編譯好的 `tilelang/build`（同架構 arm64 + Python 版本），直接把 `build/` 目錄拷到本倉庫根目錄即可；
   - 或在容器內倉庫根目錄編譯一次：
     ```bash
     mkdir -p build && cd build && cmake .. -DUSE_ASCEND=ON && make -j$(nproc)
     ```
2. **多網卡環境 HCCL 建鏈卡住或超時**：
   - 直接沿用你拉起多機 SGLang 時的網卡環境變數（例如 `HCCL_SOCKET_IFNAME`、`GLOO_SOCKET_IFNAME`、`HCCL_IF_IP`），本腳本不會覆蓋任何已設定的 HCCL 變數。
3. **與 URMA 版 AscendC (`deep_gemm`) 做 1:1 公平對比**：
   - 腳本啟動時會自動偵測容器內 `deep_gemm` 是否支援 URMA Combine（`--check` 亦會印出 `AscendC_URMA=True/False`）。
   - 若環境另有新版 URMA `DeepGEMM-Ascend`，只要在啟動命令前加上 `DEEP_GEMM_PATH=/path/to/DeepGEMM-Ascend-urma`，腳本就會自動載入並以 **URMA-vs-URMA** 同場對標。
   - 若容器內僅有 MTE 版 `deep_gemm`，腳本與 `ep64_summary.md` 會明確標註 `AscendC_DeepGEMM (MTE)`，並同時輸出 **同路徑 MTE-vs-MTE** 與 **URMA-vs-URMA（對標 B09 URMA AscendC 基線 `220.83 us max / 212.07 us mean`）** 兩組對照，避免跨通信模式誤判。
4. **只想跑快一點（跳過 `T=192` 或跳過 AscendC 對比）**：
   - 傳入 `EXTRA_ARGS="--no-t192"`（或 `--skip-ascendc`）即可。
5. **若希望先離線編譯好全部 EP64 kernel 再佔卡跑（減少 8 機同步等待）**：
   - 在各節點先執行 `bash examples/ascend/mega_moe/run_ep64_node.sh --precompile`，再執行第 3 步。
6. **避免共享 NFS `SIGBUS` 或 `/tmp` 空間耗盡導致 `msprof` 報 `No unique kernel matching 'kernel'`**：
   - 在啟動前將 `TILELANG_CACHE_DIR` 與 `TMPDIR` 同時設為節點本地剩餘空間充足的目錄（例如 `export TILELANG_CACHE_DIR=/home/$USER/tl_local_cache TMPDIR=/home/$USER/tl_local_tmp`）。
7. **異常退出後完整清理殘留進程**：
   - 8 機分別執行 `pkill -9 -f "bench_ep64_stage4\.py|bench_ep64_inst_prof\.py|run_ep64_node\.sh|run_inst_prof\.sh|msprof" || true`，再以 `npu-smi info` 確認無殘留 NPU 進程。
8. **指令級流水採集（Perfetto / CSV）**：
   - 使用 `NODE_RANK=0 MASTER_ADDR=<Node0_IP> bash examples/ascend/mega_moe/run_inst_prof.sh --sync-mode 0 --tokens 96 --mode uniform --dispatch-urma --dispatch-urma-experts 2 --compare-unprof`，詳見 [`TESTING_AND_PROFILING_GUIDE.md`](./TESTING_AND_PROFILING_GUIDE.md)。
