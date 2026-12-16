# Mega-MoE 容器遷移指南與雙機多節點探索報告（`lab950-7` / `lab950-10`）

> **驗證日期**：2026-12-10  
> **驗證節點**：`lab950-10`（`195.161.17.33` / `172.27.5.133`，`sp_0_srv_32`）與 `lab950-7`（`195.121.21.5` / `172.27.5.105`，`sp_0_srv_4`）

---

## 一、容器鏡像遷移與新機拉起指南（已於 `lab950-7` 實測通過）

### 1.1 鏡像結構與是否需要本地備份
對 `lab950-10` 上原有 `dyw_megamoe` 容器進行 `docker inspect` 與 `docker diff` 審計，結論如下：
- **基礎鏡像**：`swr.cn-southwest-2.myhuaweicloud.com/base_image/dockerhub/lmsysorg/sglang:cann9.3.0-950-test-arm64`（Image ID `91d41c70caf9`，約 `21.6 GB`），集群內 `lab950-10` 與 `lab950-7` **已預裝完全一致的同 ID 鏡像**。
- **容器可寫層審計**：`dyw_megamoe` 可寫層僅 `115 MB`，全部為運行時日誌（`/root/ascend/log`、`/root/ascend/atrace`）、JIT 緩存（`~/.tilelang/cache`、`~/.dj/cache`）及 `/etc/hccl_rootinfo.json`；**未在容器內修改任何 Python `site-packages` 依賴**。
- **真正需要遷移的運行時資產**：
  1. 共享 NFS 上的 CANN 9.3.0：`/mnt/share/l30058153/cann/cann-9.3.0`（集群節點已共同掛載 `172.27.1.6:/Share`，無需重複拷貝）。
  2. 編譯好的 `tilelang`（含 8-bit ND2NZ 補丁）+ `DeepGEMM-Ascend`：剔除 `tilelang/build/CMakeFiles` 與 `tilelang/build/tvm` 內的中間 `.o` 後，打包僅 **`77 MB`**！
- **本地備份建議**：**無需將 21.6 GB 的 Docker 基礎鏡像下載至本地 Windows 磁碟**（基礎鏡像可透過 SWR 倉庫拉取，且節點間可透過 `/mnt/share` 共享）；若未來需離線/氣隙環境遷移，僅需在宿主机執行 `docker save 91d41c70caf9 | gzip > sglang_cann9.3.0_950_arm64.tar.gz` 存於共享 NFS `/mnt/share/` 並配合下述 `77 MB` 運行時包即可秒級復原。

---

### 1.2 在新 Ascend 950DT 節點拉起容器的標準步驟（以 `lab950-7` `mega_moe_dev` 為例）

#### Step 1：確認基礎鏡像與建立工作目錄
```bash
# 確認同 ID 基礎鏡像存在（若無則 docker pull 或 docker load）
docker images | grep cann9.3.0-950-test-arm64
mkdir -p /home/mega_moe
```

#### Step 2：遷移 `tilelang` 運行時與 `DeepGEMM-Ascend`（僅 77 MB）
```bash
# 在來源機（lab950-10）打包（剔除大體積中間編譯產物）
tar -C /home/dyw \
  --exclude='tilelang/build/CMakeFiles' \
  --exclude='tilelang/build/tvm' \
  --exclude='**/__pycache__' \
  -czf /mnt/share/.tmp_mega_moe_migrate.tar.gz tilelang DeepGEMM-Ascend

# 在目標機（lab950-7）解壓並清理共享臨時包
tar -xzf /mnt/share/.tmp_mega_moe_migrate.tar.gz -C /home/mega_moe
rm -f /mnt/share/.tmp_mega_moe_migrate.tar.gz

# 【關鍵防踩坑】補建空目錄 build/tvm！
# tilelang/env.py:96 強制檢查 build/lib 與 build/tvm 兩個目錄皆存在（即使 .so 全在 build/lib）
mkdir -p /home/mega_moe/tilelang/build/tvm
```
並將本地 worktree 的 `examples/ascend/mega_moe/` 同步至 `/home/mega_moe/mega_moe/`。

#### Step 3：拉起容器（嚴格對齊 `--network=host --ipc=host --privileged` 與昇騰掛載）
```bash
docker run -d --name mega_moe_dev \
  --network=host --ipc=host --privileged --shm-size=64g \
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver \
  -v /usr/local/Ascend/firmware:/usr/local/Ascend/firmware \
  -v /usr/local/sbin:/usr/local/sbin \
  -v /etc/ascend_install.info:/etc/ascend_install.info \
  -v /etc/hccn.conf:/etc/hccn.conf \
  -v /var/queue_schedule:/var/queue_schedule \
  -v /var/queue_scheduler:/var/queue_scheduler \
  -v /mnt/share:/mnt/share \
  -v /home/mega_moe:/home/mega_moe \
  swr.cn-southwest-2.myhuaweicloud.com/base_image/dockerhub/lmsysorg/sglang:cann9.3.0-950-test-arm64 \
  sleep infinity
```

#### Step 4：配置容器內 `/etc/hccl_rootinfo.json`（**切勿改動宿主机原檔**）
> **必看防踩坑**：若該節點 SuperPod `layer 1`（`plane_0`）鏈路為 `DOWN`，直接使用宿主机 3 層 `hccl_rootinfo.json` 或不拷貝該檔案會導致 `DeepGEMM-Ascend` `HCCLSymmetricBuffer` 選中 `layer 1` 並觸發 `HcclChannelAcquire timeout (9)`（120 秒逾時）。因此單機 8 卡測試須在**容器內**保留僅含 `layer 0`（Direct-Mesh）的複本：

```bash
docker cp /etc/hccl_rootinfo.json mega_moe_dev:/etc/hccl_rootinfo.full.json
docker exec mega_moe_dev bash -lc '
python3 -c "
import json
d = json.load(open(\"/etc/hccl_rootinfo.full.json\"))
for r in d[\"rank_list\"]:
    r[\"level_list\"] = [lv for lv in r[\"level_list\"] if lv.get(\"net_layer\") == 0]
json.dump(d, open(\"/etc/hccl_rootinfo.direct_mesh.json\", \"w\"), indent=1)
"
cp /etc/hccl_rootinfo.direct_mesh.json /etc/hccl_rootinfo.json
'
```

#### Step 5：8 卡端到端簡短驗證（`lab950-7` 實測通過）
```bash
# 先確認 8 卡空閒
npu-smi info

docker exec mega_moe_dev bash -lc '
set -euo pipefail
source /mnt/share/l30058153/cann/cann-9.3.0/set_env.sh
export HCCL_NPU_SOCKET_PORT_RANGE=20000-20063
export PYTHONPATH=/home/mega_moe/DeepGEMM-Ascend:/home/mega_moe/tilelang:/home/mega_moe/mega_moe:/home/mega_moe/mega_moe/standalone_ops:${PYTHONPATH:-}
python3 /home/mega_moe/mega_moe/stage4_8card_smoke_and_bench.py \
  --world-size 8 --experts 576 --topk 8 --shapes 24 --routing uniform \
  --low-latency --check-ll-parity --verify-fp32 --compare-ascendc \
  --warmups 2 --iters 5
'
```

**`lab950-7` `mega_moe_dev` 實測結果（2026-12-10）**：
- `T=24, E=576, K=8, low_latency=True, routing=uniform`：
  - **延遲**：`max = 897.43 us`（`mean = 894.58 us, min = 893.63 us`），AscendC `895.43 us`（**`TL/AC = 1.0022×`**，與 `lab950-10` `896.72 us` 完全一致）
  - **確定性與雙路徑對拍**：`det_neq = 0`, `nan = 0`, `inf = 0`, `stats_ok = True`, `ll_parity_neq = 0`
  - **精度與 AscendC 對拍**：FP32 參考 `cos = 0.999995, rel_l2 = 3.124e-03`；與 AscendC 逐 bit 零誤差（`neq = 0, cos = 1.000000, rel_l2 = 0.000e+00`）
  - **Rank-0 PMU**：`mad=44.0%, aic_mte2=46.3%, aic_mte1=66.8%, aic_fix=19.1%, aiv_vec=33.3%, aiv_mte2=48.2%, aiv_mte3=49.2%`

---

## 二、雙機多節點探索結果（`lab950-7` + `lab950-10`）與根因分類

### 2.1 實驗與探測證據彙總
我們在兩機容器內臨時啟用完整 3 層 `/etc/hccl_rootinfo.json`（`lab950-7`: `sp_0_srv_4`，`lab950-10`: `sp_0_srv_32`，`npu-smi info -t spod-info` 確認兩機同屬 `Super Pod ID = 0, Super Pod Size = 768`），嘗試拉起 2-node 2-rank 探測進程（`MASTER_ADDR=172.27.5.105:29810`, `HCCL_SOCKET_IFNAME=data0.172`），並逐層檢查控制面與物理 NPU 鏈路，得到以下確鑿證據：

1. **控制面 TCP 探測結果**：
   - `lab950-10` Rank 1 連線 `172.27.5.105:29810` 時在 PyTorch `c10d::TCPStore` 立即失敗：`errno: 113 - No route to host`（兩機間 `ping` 通 `0.462 ms`，為防火牆主動 ICMP 拒絕）。
   - `firewall-cmd --list-all` 核查：兩機均運行 `firewalld`，`data0.172` 與 `enp161s0f0` 均位於 `public` zone，僅放行 `ssh / mdns / dhcpv6-client`；`lab950-10` 僅存在一條歷史 rich rule（僅放行 `172.27.5.106/32 → 172.27.5.133/32` TCP），未放行 `lab950-7`（`172.27.5.105`）。
2. **NPU 物理 UB / UBoE 網口狀態（`hccn_tool -g -link` 實測）**：

| 網口（`hccn_tool`） | 對應拓撲層（`hccl_rootinfo.json`） | `lab950-7` (`sp_0_srv_4`) | `lab950-10` (`sp_0_srv_32`) | 影響 |
| :--- | :--- | :---: | :---: | :--- |
| **`u=0, p=1..8` (`plane_0`)** | **Layer 1 `superpod_0` CLOS（跨機 UB / UBMEM）** | **`DOWN`** | **`DOWN`** | **致命**：跨機 UBMEM/URMA 物理不可達；亦是單機未剔除 `layer 1` 時 `HcclChannelAcquire timeout` 的根本原因 |
| **`u=1, p=1..7` (`plane_1`)** | **Layer 0 `sp_0_srv_*` Direct-Mesh（單機 8 卡）** | **`UP`** | **`UP`** | 僅支撐單機內 8 卡互連 |
| **`u=1, p=8` (`plane_uboe`)** | **Layer 2 `cluster` CLOS（跨機 UBoE IPv4）** | **`UP`** | **`DOWN`** | `lab950-10` 端 UBoE 物理未連通，跨機集合通信亦無鏈路 |

3. **單機 `layer 1` 實測佐證**：在 `lab950-7` 上開啟 `layer 1` 時，HCCL 日誌 `plog-723` 明確顯示所有 `COMM_PROTOCOL_UB_MEM` (`Proto=6`) 通道均嘗試連線 `layer 1` EID（`00000000003f0300:00100000df04*b04`, `TlsStatus=ENABLE`），持續 `CONNECTING` 120,000 ms 後超時。

---

### 2.2 問題歸因與修改責任矩陣（環境 vs Runtime vs 算子）

| 層級 | 是否阻塞雙機/多機？ | 問題來源與詳細現狀 | 需要修改的項目 |
| :--- | :---: | :--- | :--- |
| **1. 宿主机硬體與網絡環境** | **是（主阻塞）** | ① 兩機 SuperPod `plane_0`（`u=0, p=1..8`）物理為 `DOWN`，且 `lab950-10` `plane_uboe`（`u=1, p=8`）亦為 `DOWN`；<br/>② 兩機 `firewalld` 阻斷 `data0.172` 節點間任意 TCP 埠；<br/>③ 驅動小版本存在輕微差異（`lab950-7`: `25.6.rc3.1` vs `lab950-10`: `25.6.rc3`）。 | **需維運/環境側配合**：<br/>① 選用同一 SuperPod 內 `plane_0 (u=0, p=1..8)` 全部為 `UP` 的雙機/多機（或修復 `lab950-7`/`lab950-10` UB 交換網口）；<br/>② 在測試機組間放行 `data0.172` TCP 互訪（控制面 `MASTER_PORT` 與 `HCCL_NPU_SOCKET_PORT_RANGE`）；<br/>③ 對齊驅動版本，多機時容器內使用完整 3 層 `/etc/hccl_rootinfo.full.json`。 |
| **2. 容器環境** | **否** | `--network=host --ipc=host --privileged` 與驅動/HCCN/隊列掛載已完全滿足多機需求。 | 無結構缺陷；僅需按單機（`direct_mesh.json`）或多機（`full.json`）切換容器內 `/etc/hccl_rootinfo.json`。 |
| **3. Runtime（`DeepGEMM-Ascend` `HCCLSymmetricBuffer`）** | **否（跨機原生支援）；<br/>有體驗缺口** | `csrc/backends/hccl.hpp` 已原生支援跨機 `COMM_PROTOCOL_UB_MEM`（上限 `kNumMaxRanks=256`），但行 133 硬編碼 `layers[num_layers > 1 ? 1 : 0]`，且不支持跨越 Layer 2 UBoE/RoCE。 | **多機在 SuperPod 內不需改動即可運作**；建議後續在 `hccl.hpp` 增加可選層覆寫環境變數（如 `DG_HCCL_LAYER=0/1`）以避免單機/多機反覆替換 `hccl_rootinfo.json`。 |
| **4. 算子 Kernel 本體（`tilelang_mega_moe_stage4.py` + `mega_moe_stage4_comm.hpp`）** | **否（已原生支援 EP≤256）** | 全部遠端存取走統一 `sym_map(..., ub_offsets)`，`kNumMaxRanks = 256`、`kNumMaxExperts = 1024`，SIMT 元資料前綴和與 `combine_ready_prefix` 廣播均支援 `num_ranks > 32`（EP16/EP64 無硬編碼 8 卡假設）。 | **Kernel 無需修改**；執行時保持 `num_experts % world_size == 0`（如 EP16 配 `E=384/576`，EP64 配 `E=384/512`）並留意大 EP Prefill 的 `SymmBuffer` 顯存占用。 |
| **5. 測試腳本（`stage4_8card_smoke_and_bench.py`）** | **是（需輕量改造）** | 目前硬編碼單機 `MASTER_ADDR="127.0.0.1"`、`torch.npu.set_device(rank)` 與單機 `mp.spawn(..., nprocs=args.world_size)`；且僅 `rank == 0` 預編譯磁碟緩存。 | **需改造啟動入口**（約 20 行）：改為支援 `torchrun` 或對齊 `DeepGEMM-Ascend/deep_gemm/testing/envs.py`（讀取 `MASTER_ADDR` / `MASTER_PORT` / `RANK` / `WORLD_SIZE` 與 `local_rank`，每節點 `local_rank == 0` 各預編譯一次本地緩存）。 |

---

## 3. 16 機 EP64 集群（`Multi950-B02-[1-8]` & `Multi950-B09-[1-8]`）容器部署記錄

### 3.1 `sglang:glm-1213` 鏡像直接複用結論

所有 16 台節點本地均已緩存同一鏡像 `sglang:glm-1213`（Image ID `7d912a321394`，30.8 GB，Ubuntu 22.04.5 `aarch64`），**確認可直接複用、零聯網與零 `pip install`**：

- **完整預裝依賴**：CANN `9.3.0-beta.1`（含 `bisheng 15.0.5`、`msprof`、`libhcomm.so` 與 `adv_api/hcomm/hcomm_host.h`、`hcomm_aiv_urma.h`）、`Python 3.12.16`、`torch 2.13.0+cpu`、`torch_npu 2.13.0`、`torch_c_dlpack_ext 0.1.5`、`apache-tvm-ffi 0.1.12`、`z3-solver 4.15.4.0`、`Cython 3.3.1`、`ninja 1.13.2` 及含 URMA 支援（`deep_gemm::urma`）的 `deep_gemm 0.1.6`。
- **唯一差異與隔離方案**：鏡像 `site-packages` 內的 `tilelang 0.1.16` 為上游 CUDA 版（不含 `tilelang.ascend` / `T.simd`）。遵循零污染原則，不更動 `site-packages`，改將已針對同 ABI（Ubuntu 22.04 `aarch64` + Py3.12.16 + `torch 2.13.0` + CANN `9.3.0-beta.1`）預編譯的 Ascend TileLang 開發樹部署於 16 機共享 NFS `/mnt/share/z00957040/mega_moe_ws/tilelang`，透過 `PYTHONPATH` 前置覆蓋。

### 3.2 16 機統一部署架構

- **容器名稱**：全部 16 台統一建立隔離容器 `z00957040-megamoe`（參數：`--privileged --security-opt label=disable --net=host --ipc=host --shm-size=16g`，掛載 `/usr/local/Ascend/driver`、`firmware:ro`、`/etc/ascend_install.info:ro`、`/usr/local/sbin:ro`、`/home`、`/data`、`/mnt`）。
- **工作目錄與磁碟保護**：考量部分節點根分割區空間吃緊（如 `B02-8` 餘 27G、`B09-1` 餘 32G），共享程式碼與建置產物置於 16 機共享 NFS `/mnt/share/z00957040/mega_moe_ws`（餘 14 TB），各節點建立符號連結 `/home/z00957040/mega_moe_ws -> /mnt/share/z00957040/mega_moe_ws`（零本地根磁碟佔用）；每節點 JIT 與運行日誌緩存（`TILELANG_CACHE_DIR=/tmp/z00957040_tl_cache`、`ASCEND_PROCESS_LOG_PATH=/tmp/z00957040_ascend_log`）獨立置於各節點 1.2 TB 本地 RAM `tmpfs`（`/tmp`），避免 64 rank NFS 鎖競爭。
- **節點專屬 HCCL 拓撲**：已從各節點既有 `sglang_glm` 容器唯讀複製對應的 `/etc/hccl_rootinfo.json` 至 `z00957040-megamoe:/etc/hccl_rootinfo.json`（不修改來源容器或宿主機 `/etc`）。
- **網路介面摘要**：
  - **B02 集群**（`Multi950-B02-1..8`）：`data0.172` = `172.27.2.101..108`，`enp39s0f0` = `197.13.29.1..36.1`
  - **B09 集群**（`Multi950-B09-1..8`）：`data0.172` = `172.27.9.101..108`，`enp39s0f0` = `197.53.21.1..28.1`
- **工具鏈注意事項**：鏡像內 `/usr/bin/g++` 為 GCC 13.4，編譯 `libtl_urma_channels.so`（已完成並置於共享目錄）不可設定全域 `CPLUS_INCLUDE_PATH=/usr/include/c++/11:...`；若後續呼叫 `deep_gemm` JIT 時遇 `bisheng` + GCC 13 `stl_pair.h` 報錯，再僅針對該次 `deep_gemm` 命令單獨加前綴 `CPLUS_INCLUDE_PATH=/usr/include/c++/11:/usr/include/aarch64-linux-gnu/c++/11`。

### 3.3 16 機全量離線驗收結果（未觸碰任何在用 NPU）

- **16/16 並行檢查全過**（`Multi950-B02-1..8` & `Multi950-B09-1..8`）：容器狀態 `running`、`tilelang` 由 dev root 載入（`te=14`、`T.ascend_cross_core_set_flag`、`T.simd.vexpdif` 均可用）、`deep_gemm 0.1.6`（URMA）可用、`libtl_urma_channels.so` 載入正常、`ws64=339,738,624 B`、`/etc/hccl_rootinfo.json`（`20952B` / `20960B`）、`/dev/davinci0..7`（`8/8`）與 `/dev/uburma`（`10` 設備）全數就緒。
- **Tier 1 編譯器單測 + 離線 64 卡 EP64 URMA 編譯（`Multi950-B02-1`）**：`testing/ascend/analysis/test_ascend_vf_checker.py` **22 passed in 1.79s**；`Target("ascend")` 下離線編譯 64 卡 `EP64 URMA`（`E=576, T=96, combine_urma=True`）通過（`8s`，`ws_bytes = 339,738,624`）。
- **待辦**：目前 16 台節點 NPU 皆在跑其他任務（`free_npus=0/8`），待任一 8 機集群空閒後即可透過 `/home/z00957040/mega_moe_ws/tl-exec.sh` 直接啟動 64 卡實測。

