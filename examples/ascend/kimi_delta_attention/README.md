# KimiDeltaAttention V26 (Fused Gate & Beta) · TileLang Ascend

本目录包含 Ascend 950DT 上的 KimiDeltaAttention (KDA) 前向实现，支持 `B`、`T`、`H` 动态 shape 零重编（基于 V26 动态架构），并融合了 `kda_gate`（`A_log` + `dt_bias` + `lower_bound * sigmoid`）与 `beta` sigmoid 激活（`beta_is_logit`）。训练反向不在本包范围内。

## 环境与验证

在配置好 CANN 的 Ascend 950DT 环境中使用相互匹配的 PyTorch、torch_npu 和支持 Ascend 的 TileLang（需提供 `tilelang.ascend.language.simd` 和 `make_ascend_compact_nz_layout`）。

```bash
# 1. 原版动态 shape 零重编回归（D64/D128 各 3 个预编译内核，切换 B/T/H 不触发重编）
python examples/ascend/kimi_delta_attention/smoke.py --device 0

# 2. 融合 kda_gate + beta_is_logit 全量验证（含动态零重编、CPU FP64 标杆、NPU 两段式对照与极值压测）
python examples/ascend/kimi_delta_attention/test_kda_fused_gate.py --device 0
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
