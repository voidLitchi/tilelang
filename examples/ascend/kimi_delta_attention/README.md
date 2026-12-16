# KimiDeltaAttention Low-Precision WY Prefill & Fused Gate · TileLang Ascend

本目录包含 Ascend 950DT 上的 KimiDeltaAttention (KDA) 混合精度前向实现，面向真实推理框架（对齐 `sgl-kernel-npu` 精度契约），并在同一分支内清晰拆分并同时保留**四条低精度 WY 路线**（可通过环境变量 `KDA_WY_MODE` 切换）：

- **路线 1：单核 `C=64` 零 Workspace WY（[kda_wy_single.py](kda_wy_single.py)，`KDA_WY_MODE=single`）**
  - 单一融合内核（`kda_wy_ring`，v9），**0 GB Workspace**，原生 `int64` 索引支持 `T=150k/1M+`；
  - 结合 **`FIX_L0C_TO_L1`**（通过 `T.call_extern("void", "asc_copy_l0c2l1", ...)` 免改编译器直接发射硬件指令将 `-W`、`V_new` 与 `Solve1` 直传 L1）、单趟 1-row `NORM_B16 + DINTLV_B32 + S.vexpdif`、融合 `L0C→GM` 直写输出与四步流水重排（稳态 Vector 占用 94.5%）。
- **路线 2：Mega-Segmented 两段式跨 Chunk 并行 WY（[kda_wy_twostage.py](kda_wy_twostage.py)，`KDA_WY_MODE=twostage`，当前默认）**
  - 由 `kda_wy_stage1`（全片 32 AIC / 64 AIV 跨 `(B, H, chunk)` 并行 Prepare）+ `kda_wy_stage2`（极简 `FwdH + Output` 递推）+ 有界 `<= 1.6 GiB` 可复用 Mega-Segment 驱动组成；
  - 在小 `B*H` 场景（如 `B=1, H=12, T=4k..150k`）可打满全片 64 AIV，延迟领先单核路线。
- **路线 3：单核 `C=32` 双独立 Chunk + 3-Stage Ring WY（[kda_wy_c32.py](kda_wy_c32.py)，`KDA_WY_MODE=c32`，0 Workspace 基准）**
  - 单一融合内核（`kda_wy_c32_kernel`，v5），**0 GB Workspace**，原生 `int64` 索引；
  - 采用 `C=32` 中点锚定（3 路打包、0 重复 `G_other`）、**Cube `AIC MTE2` 硬件 `GM→L1 ND2NZ` 双缓冲直读 `V`**、**片上 Cube Crossbar** 跨 AIV 交换衰减向量（0 GM/L2 流量）及 **3-Stage 全解耦 L1 环 + `Prep_Part1` 隐藏门控**；在 `B*H >= 24` 全线最快且零 Workspace（`B5_T8192_H12 = 938 us`，`B5_T153600_H32 = 97.4 TFLOPS`）。
- **路线 4：跨 AIC L2 环形共享 Prep 负载均衡 `C=32` WY（[kda_wy_c32_lb.py](kda_wy_c32_lb.py)，`KDA_WY_MODE=c32_lb`）**
  - 保留路线 3 零 Workspace `P=1` 满波内核不变，针对 `B*H % 32 ∈ [1..16]` 欠载场景（如框架重点 `B <= 5 × H ∈ {12, 24, 48}`）以固定 **`5.44–10.88 MiB` L2 常驻 3-slot 环形缓冲**（与序列长度 `T` 无关）将单头按 `V` 维切分至 `P=2/4` 个 AIC 协同分摊 Prep，并用单次 `asc_sync_inter` 屏障 + `2×` Super-Macro-Step（8 chunks/屏障）消除跨波尾浪；
  - 与 `c32 v5` 全场景 `0.000e+00` 逐位一致，`B1_T4096_H12 = 171.5 us`（`1.24×`）、`B1_T8192_H12 = 338.8 us`（`1.22×`）、`B1_T153600_H12 = 6.169 ms`（均反超参考 CCE）、`B3_T8192_H12 = 738.5 us`（`1.26×`）、`B4_T8192_H12 = 827.0 us`（`1.13×`），且 `rem >= 17` 自动直走 `0-WS P=1` 零回归。
- **Decode / 短序列 / D64 / FP16（[kimi_delta_attention.py](kimi_delta_attention.py)）**：沿用原有 `decode`、`chunked`、`packed` 全 FP32 动态内核，保持完整接口兼容与零重编特性。

四条路线均保证全主 GEMM 走 BF16 Cube（432 TFLOPS），门控/cumsum/下三角求逆 `(I+A_kk)^{-1}`/递推状态 `H`/L0C 累加保持 IEEE FP32，且全部满足 `0.00e+00` 对齐 CP / 跨 `P1↔P2` TP / Mega-Segment 切分逐位一致。

## 环境与验证

在配置好 CANN 的 Ascend 950DT 环境中使用相互匹配的 PyTorch、torch_npu 和支持 Ascend 的 TileLang（需提供 `tilelang.ascend.language.simd` 和 `make_ascend_compact_nz_layout`）。

```bash
# 1. 低精度 WY 5 套精度验收（可设 KDA_WY_MODE=single、twostage、c32 或 c32_lb）
KDA_WY_MODE=single   KDA_DEVICE=npu:0 python examples/ascend/kimi_delta_attention/test_kda_lowprec.py
KDA_WY_MODE=twostage KDA_DEVICE=npu:0 python examples/ascend/kimi_delta_attention/test_kda_lowprec.py
KDA_WY_MODE=c32      KDA_DEVICE=npu:0 python examples/ascend/kimi_delta_attention/test_kda_lowprec.py
KDA_WY_MODE=c32_lb   KDA_DEVICE=npu:0 python examples/ascend/kimi_delta_attention/test_kda_lowprec.py

# 2. 动态 shape 零重编全路径回归（D64 3 核 / D128: single/c32 4 核, twostage/c32_lb 5 核）
KDA_WY_MODE=single   python examples/ascend/kimi_delta_attention/smoke.py --device 0
KDA_WY_MODE=twostage python examples/ascend/kimi_delta_attention/smoke.py --device 0
KDA_WY_MODE=c32      python examples/ascend/kimi_delta_attention/smoke.py --device 0
KDA_WY_MODE=c32_lb   python examples/ascend/kimi_delta_attention/smoke.py --device 0

# 3. 纯硬件冷 HBM 性能压测
KDA_WY_MODE=single   KDA_DEVICE=npu:0 python examples/ascend/kimi_delta_attention/bench_kda_lowprec.py
KDA_WY_MODE=twostage KDA_DEVICE=npu:0 python examples/ascend/kimi_delta_attention/bench_kda_lowprec.py
KDA_WY_MODE=c32      KDA_DEVICE=npu:0 python examples/ascend/kimi_delta_attention/bench_kda_lowprec.py
KDA_WY_MODE=c32_lb   KDA_DEVICE=npu:0 python examples/ascend/kimi_delta_attention/bench_kda_lowprec.py
```

## 动态 shape 和预编译

同一进程内，`B`、`T` 和 `H` 在运行时传入。固定 `Dk`、`Dv`、`dtype`、归一化开关、有效缩放值、融合开关及设备资源配额时，按需编译至多三种内核（`decode`、`chunked`、`packed`）。服务启动前可调用 `precompile(...)` 预热，无需样例张量：

```python
import torch
import torch_npu
from examples.ascend.kimi_delta_attention import precompile

torch.npu.set_device(0)
precompile(
    128, 128, torch.bfloat16,
    device="npu:0",
    use_gate_in_kernel=True,
    lower_bound=-5.0,
    has_a_log=True,
    has_dt_bias=True,
    beta_is_logit=True,
)
```

## 调用

两个公开入口 `kimi_delta_attention` 和 `kimi_delta_attention_bench` 为同一函数：

```python
from examples.ascend.kimi_delta_attention import kimi_delta_attention

y, final_state = kimi_delta_attention(
    q, k, v, g, beta, initial_state,
    use_qk_l2norm=True,
    scaleValue=-1.0,
    A_log=A_log,              # 可选 [H] FP32
    dt_bias=dt_bias,          # 可选 [H, Dk] 或 [H * Dk] FP32
    use_gate_in_kernel=True,  # 开启 kda_gate 融合
    lower_bound=-5.0,         # 负下界（chunked 路径安全范围 [-5, 0)）
    beta_is_logit=True,       # 开启 beta = sigmoid(beta) 融合
)
```

| 张量 / 参数 | 形状 | 数据类型和语义 |
|---|---|---|
| `q, k` | `[B, T, H, Dk]` | `FP16` / `BF16`（通用路径也支持 `FP32`） |
| `v` | `[B, T, H, Dv]` | 与 `q` 同类型 |
| `g` | `[B, T, H, Dk]` | `FP32`；`use_gate_in_kernel=False` 时为自然对数衰减量，`True` 时为未激活门控输入 |
| `beta` | `[B, T, H]` | `FP32`；`beta_is_logit=False` 时为已激活更新系数，`True` 时核内先执行 `sigmoid(beta)` |
| `initial_state` | `[B, H, Dk, Dv]` | `FP32`，首次使用可置零 |
| `A_log` | `[H]`（可为 `None`） | `FP32`，`use_gate_in_kernel=True` 时的逐头对数缩放参数 |
| `dt_bias` | `[H, Dk]` 或 `[H*Dk]`（可为 `None`） | `FP32`，`use_gate_in_kernel=True` 时的偏置项 |
| `y` | `[B, T, H, Dv]` | 与 `q` 同类型 |
| `final_state` | `[B, H, Dk, Dv]` | `FP32`，可传入下一次调用 |

开启 `use_gate_in_kernel=True` 时，核内按 FP32 计算：

$$t = g + \text{dt\_bias}[h, k], \quad s = \exp(A_{\log}[h]) \cdot t, \quad g_{\log} = \text{lower\_bound} \cdot \sigma(s)$$

`A_log=None` 时等效 $\exp(0)=1$，`dt_bias=None` 时等效 $+0$。当 `lower_bound < -5.0` 时自动绕过 `chunked`（改走 `packed`）以保证数值稳定。

关于算法架构映射与后续性能优化方向，请参见 [OPTIMIZATION_NOTES.md](OPTIMIZATION_NOTES.md)。
