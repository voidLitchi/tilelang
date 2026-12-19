# TileLang Stage 4 Mega-MoE — 驗證、泛化測試與指令級流水採集指南

> 適用分支：`feat/mega-moe`（開發、驗證與分析分支）。  
> 框架入網最小精簡版請見分支 `feat/mega-moe-stage4-clean`（含 `demo_stage4.py` 與接入 README）。

本指南整理本目錄下所有**精度校驗、泛化 Shape 測試、單機 EP64 代理回歸、8 機 64 卡基準測試與指令級流水採集**腳本的使用方式與實戰注意事項，方便同事直接複現並開展泛化驗證或後續調優。

---

## 一、腳本總覽

| 腳本 | 用途 | 設備需求 | 關鍵產物 / 指標 |
| :--- | :--- | :---: | :--- |
| [`test_stage4_glm_sglang_parity.py`](./test_stage4_glm_sglang_parity.py) | GLM `soft_clamp`、SGLang `shared_routed_post_scale`、masked `-1`、異質 DP 專項精度/確定性回歸 | 單機 8 卡（或指定 `--world-size`） | FP32 參考 `cos / rel_l2`、`det=0`、masked 路由逐位元校驗 |
| [`stage4_8card_smoke_and_bench.py`](./stage4_8card_smoke_and_bench.py) | 通用 **Shape / 規格泛化**冒煙與基準（自訂 `H/I/E/K/SH/T`、Prefill & Decode、與 AscendC 對拍） | 單機 8 卡 | `neq` vs AscendC、FP32 精度、`msprof` 時延、MFU/BWU |
| [`stage4_ep64_proxy_bench.py`](./stage4_ep64_proxy_bench.py) | 單機 8 卡模擬 EP64 負載代理基準（`E=72 -> E_local=9`，支援 stress sweep） | 單機 8 卡 | 代理時延 JSON、5 階段硬體 cycle 拆解 |
| [`run_ep64_node.sh`](./run_ep64_node.sh) + [`bench_ep64_stage4.py`](./bench_ep64_stage4.py) | **真實 8 機 64 卡 EP64** 全套精度、消融與性能基準（21 組變體 + 5 階段 trace） | 8 機 × 8 卡（SGLang 容器） | `ep64_out/ep64_results.json`、`ep64_summary.md`、`ep64_node*.log` |
| [`launch_ep64_cluster.sh`](./launch_ep64_cluster.sh) | 免密 SSH 環境下於 Node 0 一鍵拉起 8 機 `run_ep64_node.sh` | 8 機宿主機 | 同上 |
| [`calibrate_proxy_from_ep64.py`](./calibrate_proxy_from_ep64.py) | 離線從 `ep64_results.json` 生成 `ep64_summary.md` 並與單機代理對標 | 僅需 CPU | `ep64_summary.md` |
| [`run_inst_prof.sh`](./run_inst_prof.sh) + [`bench_ep64_inst_prof.py`](./bench_ep64_inst_prof.py) | **v4 指令單元級流水採集**（`get_sys_cnt` 低開銷硬體打點，支援單機 8 卡與 8 機 64 卡） | 單機 8 卡 / 8 機 64 卡 | `prof_dumps/rank_*_prof.bin`、`analysis/{summary.txt, *.csv, chrome_trace_r0_slowest.json}` |
| [`analyze_mega_moe_inst_profile.py`](./analyze_mega_moe_inst_profile.py) | 對已採集的 `prof_dumps/` **離線重分析**與重新生成 Perfetto JSON / CSV | 僅需 CPU（零 NPU） | `summary.txt`、4 份 CSV、Perfetto JSON |

---

## 二、單機 8 卡驗證與泛化測試（開發機 / 單節點）

以下腳本在單機 8 張 32-AIC Ascend 950DT 上即可執行（無需多機集群；**注意：單機 8 卡不支援 URMA，一律走 MTE/Sentinel 路徑**）。

### 2.1 GLM / SGLang 語義與邊界條件專項回歸

校驗 `soft_clamp`（`L * tanh(x / L)`）、`shared_routed_post_scale`、全/部分 masked `-1` 路由與多步確定性：

```bash
python3 examples/ascend/mega_moe/test_stage4_glm_sglang_parity.py \
  --world-size 8 --num-experts 72 --port 29741
```

### 2.2 泛化 Shape / 規格冒煙與 AscendC 對拍

`stage4_8card_smoke_and_bench.py` 支援自由指定 `--hidden`、`--intermediate`、`--experts`、`--topk`、`--shared`、`--shapes`、`--routing`，適合入網前泛化矩陣驗證：

```bash
# 1) Decode 泛化（low_latency=True，與 AscendC 逐 bit 對拍 + FP32 參考校驗）
python3 examples/ascend/mega_moe/stage4_8card_smoke_and_bench.py \
  --world-size 8 --experts 72 --topk 8 --shared 1 \
  --hidden 7168 --intermediate 3072 \
  --shapes 4 16 24 96 192 --routing uniform \
  --low-latency --check-ll-parity --verify-fp32 --compare-ascendc \
  --warmups 3 --iters 10

# 2) Prefill 泛化（low_latency=False，大 T 吞吐與精度回歸）
python3 examples/ascend/mega_moe/stage4_8card_smoke_and_bench.py \
  --world-size 8 --experts 384 --topk 6 --shared 1 \
  --hidden 7168 --intermediate 3072 \
  --shapes 2048 4096 8192 --routing uniform \
  --verify-fp32 --compare-ascendc --warmups 3 --iters 10

# 3) 只做精度冒煙不跑 bench（加速泛化矩陣遍歷，例如測試不同 H/I/K/SH）
python3 examples/ascend/mega_moe/stage4_8card_smoke_and_bench.py \
  --world-size 8 --experts 64 --topk 8 --shared 0 \
  --hidden 5120 --intermediate 2048 \
  --shapes 16 96 --low-latency --verify-fp32 --compare-ascendc --skip-bench
```

### 2.3 單機 8 卡 EP64 代理建模回歸

以 `E=72`（`E_local=9`，精確還原 EP64 每卡權重與計算負載）對比 TileLang vs AscendC 並輸出代理 JSON：

```bash
python3 examples/ascend/mega_moe/stage4_ep64_proxy_bench.py \
  --world-size 8 --topk 8 --shared 1 \
  --hidden 7168 --intermediate 3072 \
  --output-json /tmp/ep64_proxy_out.json
# 可選：--only-tags <tag1> <tag2> 只跑指定子項；--run-stress-sweep 執行跨機延遲注入掃描
```

---

## 三、真實 8 機 64 卡 EP64 全套基準測試

詳細步驟亦可參見 [`EP64_RUN_GUIDE.md`](./EP64_RUN_GUIDE.md)。

### 3.1 環境自檢與離線預編譯（不佔 NPU）

```bash
# Node 0 上 10 秒環境自檢（自動檢測 CANN、bisheng、GCC 11/13、torch_npu、deep_gemm、tilelang 並編譯 URMA helper）
bash examples/ascend/mega_moe/run_ep64_node.sh --check

# （可選）先在各節點離線預編譯全部 EP64 kernel，減少 8 機同步佔卡等待時間
bash examples/ascend/mega_moe/run_ep64_node.sh --precompile
```

### 3.2 8 機啟動指令

在 8 台多機 SGLang 容器中同時執行（僅 `NODE_RANK=0..7` 不同，`MASTER_ADDR` 均填 Node 0 通信 IP）：

```bash
# 建議設定節點本地大空間暫存目錄，避免共享 NFS 觸發 SIGBUS 或 /tmp 空間耗盡
export TILELANG_CACHE_DIR=/home/$USER/tl_local_cache
export TMPDIR=/home/$USER/tl_local_tmp
mkdir -p "$TILELANG_CACHE_DIR" "$TMPDIR"

# 各節點執行（NODE_RANK=0..7）：
NODE_RANK=0 MASTER_ADDR=<Node0_IP> bash examples/ascend/mega_moe/run_ep64_node.sh
```

常用選配環境變數：
- `EXTRA_ARGS="--no-t192"`：跳過 `T=192` 加速運行；`EXTRA_ARGS="--skip-ascendc"`：跳過容器內 AscendC 對照。
- `DEEP_GEMM_PATH=/path/to/DeepGEMM-Ascend-urma`：指定 URMA 版 `DeepGEMM-Ascend` 進行同場 1:1 URMA-vs-URMA 對標（未設且容器僅有 MTE 版時，會自動與凍結 B09 URMA AscendC 基線 `220.83 us max / 212.07 us mean` 對照）。
- `OUT_DIR=<dir>`：自訂輸出目錄（預設 `examples/ascend/mega_moe/ep64_out`）。
- 節點間有免密 SSH 時，可在 Node 0 宿主機直接執行 `launch_ep64_cluster.sh --hosts "ip0,...,ip7" --container <name> --repo <path>`。

### 3.3 測試覆蓋內容與最新 64 卡參考基線（`I6/2612191845`）

`bench_ep64_stage4.py` 單次共覆蓋 **21 組變體**（全數校驗 `det=0, nan=0, neq=0`）：
- **Part 1 主規格 `T=96 uniform`**（`E=576, K=8, SH=1, H=7168, I=3072`）：`E0`（`URMA+Sent`）、`E2`（推薦配置，`dispatch_urma_experts=2`）、實驗性消融 `E2+P0-1/P0-2`、`TL MTE+Sent / NoSent`、`AscendC`、`GLM soft_clamp`、`SGLang+GLM`（含 masked `-1`）。
- **Part 2 Skew 與泛化 Shape**：`T=96 skew (Zipf p=1.1, max_e=446)`、`T=4 / 16 / 24 / 192 uniform`。
- **Part 3 真實 64 卡 5 階段硬體週期拆解**：`T_meta`、`T_first_wave_wait`、`T_compute_main`、`T_aiv0_weights`、`T_tail_comm`、`T_final_reduce`、`T_cleanup`。

> **最新 8×8 慢網段集群實測參考（`141.61.141.14`，全部 `det=0, neq=0`）**：
> - **`E2`（推薦入網配置，`clean` 分支）**：`T=96` RMSNorm **`210.28 us` max / `205.98 us` mean**；`SGLang+GLM` **`208.47 us` max / `204.02 us` mean**；`T=96 skew` **`252.58 us`**；`T=192` **`376.12 us`**。
> - 對比凍結 B09 AscendC URMA（`220.83 max / 212.07 mean`）領先 **`-10.55 ~ -12.36 us`**。
> - 實驗性尾部開關 `opt_tail_comb`（P0-1）與 `opt_reduce_steal`（P0-2）在 64 卡收益處於 `±1 us` 抖動區間且泛化微幅回退（`+0.5 ~ +2.3 us`），**預設保持關閉（`False`）且未合入 `clean` 分支**。

### 3.4 離線重跑報告匯總

```bash
python3 examples/ascend/mega_moe/calibrate_proxy_from_ep64.py \
  --ep64-json examples/ascend/mega_moe/ep64_out/ep64_results.json \
  --proxy-json examples/ascend/mega_moe/ep64_proxy_baseline_8card.json \
  --out-md examples/ascend/mega_moe/ep64_out/ep64_summary.md
```

---

## 四、指令單元級流水採集與離線分析（v4 Profiler）

當需要定位單卡或 64 卡的核內瓶頸、空泡成因、跨卡通信 RTT 與 AIV1 空白段等待對象時，使用 `run_inst_prof.sh`（底層呼叫 `bench_ep64_inst_prof.py` + `standalone_ops/mega_moe_stage4_prof.hpp` + `analyze_mega_moe_inst_profile.py`）。

### 4.1 兩種採集模式（`--sync-mode`）

| 模式 | 旗標 | 特點與建議用途 |
| :--- | :---: | :--- |
| **OVERLAP（預設，推薦）** | `--sync-mode 0` | 零額外 pipe 同步，純 `get_sys_cnt` 輕量打點，真實還原通算重疊態。64 卡實測開銷僅 **`+4.6%`**（`+9.8 us`）、`det=0, neq_vs_unprof=0`。**定位真實瓶頸與跨卡 RTT 首選。** |
| **PIPESYNC** | `--sync-mode 1` | 在每個單元前後插入硬體 pipe sync，用於測量各指令單元的絕對耗時上限（會打斷重疊，僅作局部算子耗時校對）。 |

### 4.2 採集指令

```bash
# 1) 8 機 64 卡採集推薦 E2 配置（同時對比無插樁基線以確認開銷未失真）
#    8 台容器同時執行，僅 NODE_RANK=0..7 不同：
export TILELANG_CACHE_DIR=/home/$USER/tl_local_cache
export TMPDIR=/home/$USER/tl_local_tmp
mkdir -p "$TILELANG_CACHE_DIR" "$TMPDIR"

NODE_RANK=0 MASTER_ADDR=<Node0_IP> bash examples/ascend/mega_moe/run_inst_prof.sh \
  --sync-mode 0 --tokens 96 --mode uniform \
  --dispatch-urma --dispatch-urma-experts 2 --compare-unprof

# 2) 採集 SGLang+GLM 或 Skew 負載的 64 卡流水
NODE_RANK=0 MASTER_ADDR=<Node0_IP> bash examples/ascend/mega_moe/run_inst_prof.sh \
  --sync-mode 0 --tokens 96 --mode skew \
  --dispatch-urma --dispatch-urma-experts 2 --sglang --compare-unprof

# 3) 單機 8 卡快速驗證採集流程（單機無 URMA，須加 --no-combine-urma）
NNODES=1 NODE_RANK=0 MASTER_ADDR=127.0.0.1 bash examples/ascend/mega_moe/run_inst_prof.sh \
  --sync-mode 0 --tokens 96 --mode uniform --no-combine-urma --compare-unprof

# 4) 僅離線預編譯插樁 kernel（不佔 NPU）
bash examples/ascend/mega_moe/run_inst_prof.sh --precompile \
  --sync-mode 0 --tokens 96 --dispatch-urma --dispatch-urma-experts 2
```

### 4.3 產物結構與解讀方式

採集完成後，Node 0 會自動匯聚全部 64 卡 dump 並執行分析，預設產出於 `examples/ascend/mega_moe/inst_prof_v4_overlap/`：

| 產物路徑 | 體積 | 說明 |
| :--- | :---: | :--- |
| `prof_dumps/rank_00_prof.bin` ~ `rank_63_prof.bin` | 每卡 ~6 MB | 原始硬體時間戳二進制記錄，**建議保留供後續零 NPU 離線深挖** |
| `analysis/summary.txt` | ~10 KB | 完整文字摘要（64 卡 makespan、AIC/AIV0/AIV1 時間切分、指令單元 Top-N、跨卡 RTT、殘餘空泡 Top-N） |
| `analysis/unit_breakdown.csv` | ~5 KB | 各角色各指令單元耗時明細（含 **AIV1 細粒度等待標籤**：`aiv1_idle[meta+disp]`、`aiv1_idle[epi_l1+comb_l2]`、`aiv1_idle[epi_l2+comb_l2]` 等，精準填補舊版 AIV1 空白段） |
| `analysis/comm_latency.csv` | ~1 KB | 跨卡通信延遲統計（Dispatch metadata 觀測、UBMEM 拉取、Combine ALL / CRITICAL last-sender RTT） |
| `analysis/bubbles_by_role.csv` | ~5 KB | 各角色相鄰事件間殘餘空泡轉移對排序 |
| `analysis/rank_makespan.csv` | ~3 KB | 64 張卡逐卡 `AIC / AIV0 / AIV1` 耗時與卡內核間極差（方便找出最慢卡與墊底角色） |
| `analysis/chrome_trace_r0_slowest.json` | 數十 MB | Perfetto（https://ui.perfetto.dev ）或 `chrome://tracing` 視覺化流水圖（預設收錄 `rank 0` + 最快/中位/最慢共 4 張卡） |

> **內網導出提示**：若 `chrome_trace_r0_slowest.json` 體積過大無法導出，僅導出 `analysis/summary.txt` 與 4 份 `analysis/*.csv`（合計 < 30 KB）即可完成絕大多數瓶頸定位。

### 4.4 零 NPU 離線重分析

已有 `prof_dumps/` 後，可在任意有 Python 的機器上隨時離線重跑分析、更換要畫入 Perfetto JSON 的 rank 清單或匯出完整原始事件表：

```bash
python3 examples/ascend/mega_moe/analyze_mega_moe_inst_profile.py \
  --in-dir examples/ascend/mega_moe/inst_prof_v4_overlap/prof_dumps \
  --out-dir examples/ascend/mega_moe/inst_prof_v4_overlap/analysis_custom \
  --trace-ranks 0,21 \
  --events-csv
```

---

## 五、多機測試實戰排錯（常見坑點）

1. **共享 NFS 觸發 `SIGBUS`（`process X terminated with signal SIGBUS`）**：
   - 原因：多個容器節點共享同一掛載目錄時，若 `TILELANG_CACHE_DIR` 或編譯暫存檔落在 NFS，並發寫入 `.so` 會引發 `SIGBUS`。
   - 解決：確保 `TILELANG_CACHE_DIR` 與 `TMPDIR` 均指向**節點本地磁碟**（`ensure_urma_lib()` 已加上內容雜湊 + `flock` + `hostname.pid` 保護，但仍需避免指向共享 NFS）。
2. **`/tmp` 空間不足導致 `msprof` 報 `RuntimeError: No unique kernel matching 'kernel': (none)`**：
   - 原因：`msprof` 預設在 `/tmp` 產生暫存目錄，節點 `/tmp` 滿時採集失敗為空。
   - 解決：在全部 8 個節點同時設定 `export TMPDIR=/home/$USER/tl_local_tmp`（指向剩餘空間充足的本地目錄）與 `export TILELANG_CACHE_DIR=/home/$USER/tl_local_cache`。
3. **單機 8 卡開啟 `--combine-urma` 報 `Expected >= 2 HCCL rank graph layers` 或 `must span at least 2 hosts`**：
   - 原因：HCOMM UBC_CTP (URMA) 僅用於跨機鏈路（`num_layers >= 2`）。單機 8 卡測試請改走 MTE/Sentinel（`--no-combine-urma`）。
4. **任務異常退出後 8 機殘留進程完整清理**：
   - 僅用 `pkill -9 -f bench_ep64_stage4.py` 往往殺不乾淨 `torch.multiprocessing.spawn` 派生子進程與 `msprof` 進程，導致下次啟動 HCCL 埠口佔用或 NPU 記憶體洩漏。請在 8 台容器內執行：
   ```bash
   pkill -9 -f "bench_ep64_stage4\.py|bench_ep64_inst_prof\.py|run_ep64_node\.sh|run_inst_prof\.sh|msprof" || true
   # 確認所有佔用 NPU 的 python 進程已清零：
   npu-smi info
   # 若仍有頑固子進程殘留，可依 npu-smi 顯示的 PID 逐一 kill -9 <pid>
   ```
