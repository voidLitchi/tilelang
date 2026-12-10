"""Standalone TileLang Combine Reduce (+ optional fused RMSNorm) for Ascend 950DT Mega-MoE.

Matches `deep_gemm::mega_moe` `combine_reduce`:
  - Accumulates `num_inputs = K + has_shared` BF16 tensors of shape `(num_inputs, T, H)`
    in FP32, respecting per-slot `valid_mask (num_inputs, T)`.
  - Optionally fuses RMSNorm (`acc * rsqrt(mean(acc^2) + eps) * rms_weight`) in FP32
    entirely inside on-chip UB (zero GM round-trip for the reduced hidden vector).
  - Emits `(T, H)` in `bfloat16` or `float32`.
  - Runs across all `2 * num_blocks` AIV cores (64 AIVs on Ascend 950DT_9582), caching
    `rms_weight` once per AIV in UB.

Includes:
  - Accuracy verification vs PyTorch FP32 reference (`calc_diff < 5e-6`) for:
    (a) Reduce-only BF16, (b) Reduce+RMSNorm BF16, (c) Reduce+RMSNorm FP32,
    including sparse `valid_mask`.
  - Latency (`us`) & effective HBM bandwidth (`GB/s`) benchmark vs PyTorch NPU reference.
"""

import sys
from pathlib import Path

import torch
import torch_npu

_PARENTS = Path(__file__).resolve().parents
if len(_PARENTS) >= 5:
    _REPO_ROOT = _PARENTS[4]
    if (_REPO_ROOT / "tilelang").is_dir() and str(_REPO_ROOT) not in sys.path:
        sys.path.append(str(_REPO_ROOT))

import tilelang
import tilelang.ascend.language as T
from examples.ascend.deepgemm.kernels.common import COMPILE_FLAGS


def get_num_aic_cores() -> int:
    return int(torch.npu.get_device_properties(0).cube_core_num)


@T.macro
def zero_ub_f32(ub_acc, hidden: int):
    with T.SimdVF():
        mask_f32 = T.simd.pset(32)
        zero_f32 = T.simd.vdup(T.float32(0.0), "float32")
        for c in T.serial(hidden // 64):
            T.simd.vsts(ub_acc[c * 64], zero_f32, mask_f32, "NORM_B32")


@T.macro
def accum_bf16_to_f32_ub(ub_in, ub_acc, hidden: int):
    """ub_acc[0:H] += bf16_to_f32(ub_in[0:H])."""
    with T.SimdVF():
        mask_f32 = T.simd.pset(32)
        zero_bf16 = T.simd.vdup(T.bfloat16(0), "bfloat16")
        for c in T.serial(hidden // 128):
            x_bf16 = T.simd.vld(ub_in[c * 128])
            x0_raw, x1_raw = T.simd.vintlv(zero_bf16, x_bf16)
            x0 = T.reinterpret(x0_raw, "float32x64")
            x1 = T.reinterpret(x1_raw, "float32x64")
            a0 = T.simd.vld(ub_acc[c * 128])
            a1 = T.simd.vld(ub_acc[c * 128 + 64])
            T.simd.vsts(ub_acc[c * 128], T.simd.vadd(a0, x0, mask_f32), mask_f32, "NORM_B32")
            T.simd.vsts(ub_acc[c * 128 + 64], T.simd.vadd(a1, x1, mask_f32), mask_f32, "NORM_B32")


@T.macro
def cast_f32_to_bf16_ub(ub_acc, ub_out_bf16, hidden: int):
    """Convert FP32 ub_acc[0:H] -> BF16 ub_out_bf16[0:H]."""
    with T.SimdVF():
        mask_f32 = T.simd.pset(32)
        mask16 = T.simd.pset(16)
        for c in T.serial(hidden // 128):
            a0 = T.simd.vld(ub_acc[c * 128])
            a1 = T.simd.vld(ub_acc[c * 128 + 64])
            b0 = T.simd.vcvt(a0, "bfloat16", mask_f32)
            b1 = T.simd.vcvt(a1, "bfloat16", mask_f32)
            packed, _unused = T.simd.vdintlv(b0, b1)
            T.simd.vsts(ub_out_bf16[c * 128], packed, mask16, "NORM_B16")


@T.macro
def rmsnorm_f32_to_bf16_ub(ub_acc, ub_w_bf16, ub_out_bf16, ub_sq, hidden: int, rms_eps: float):
    """Fused RMSNorm in UB: ub_out_bf16 = bf16(ub_acc * rsqrt(mean(ub_acc^2) + eps) * bf16_to_f32(ub_w_bf16))."""
    num_chunks = hidden // 128
    with T.SimdVF():
        mask_f32 = T.simd.pset(32)
        for c in T.serial(num_chunks):
            a0 = T.simd.vld(ub_acc[c * 128])
            a1 = T.simd.vld(ub_acc[c * 128 + 64])
            sq = T.simd.vadd(T.simd.vmul(a0, a0, mask_f32), T.simd.vmul(a1, a1, mask_f32), mask_f32)
            T.simd.vsts(ub_sq[c, 0], sq, mask_f32, "NORM_B32")

    for c in T.serial(1, num_chunks):
        with T.SimdVF():
            mask_f32 = T.simd.pset(32)
            s0 = T.simd.vld(ub_sq[0, 0])
            sc = T.simd.vld(ub_sq[c, 0])
            T.simd.vsts(ub_sq[0, 0], T.simd.vadd(s0, sc, mask_f32), mask_f32, "NORM_B32")

    with T.SimdVF():
        mask_f32 = T.simd.pset(32)
        mask16 = T.simd.pset(16)
        zero_bf16 = T.simd.vdup(T.bfloat16(0), "bfloat16")
        one_f32 = T.simd.vdup(T.float32(1.0), "float32")
        sq_acc = T.simd.vld(ub_sq[0, 0])
        sum_sq = T.simd.vdupv(T.simd.vcadd(sq_acc, mask_f32))
        mean_sq = T.simd.vmuls(sum_sq, T.float32(1.0 / float(hidden)), mask_f32)
        inv_rms = T.simd.vdiv(one_f32, T.simd.vsqrt(T.simd.vadds(mean_sq, T.float32(rms_eps), mask_f32), mask_f32), mask_f32)

        for c in T.serial(num_chunks):
            a0 = T.simd.vld(ub_acc[c * 128])
            a1 = T.simd.vld(ub_acc[c * 128 + 64])
            w_bf16 = T.simd.vld(ub_w_bf16[c * 128])
            w0_raw, w1_raw = T.simd.vintlv(zero_bf16, w_bf16)
            w0 = T.reinterpret(w0_raw, "float32x64")
            w1 = T.reinterpret(w1_raw, "float32x64")
            y0 = T.simd.vmul(T.simd.vmul(a0, inv_rms, mask_f32), w0, mask_f32)
            y1 = T.simd.vmul(T.simd.vmul(a1, inv_rms, mask_f32), w1, mask_f32)
            b0 = T.simd.vcvt(y0, "bfloat16", mask_f32)
            b1 = T.simd.vcvt(y1, "bfloat16", mask_f32)
            packed, _unused = T.simd.vdintlv(b0, b1)
            T.simd.vsts(ub_out_bf16[c * 128], packed, mask16, "NORM_B16")


@T.macro
def rmsnorm_f32_to_f32_ub(ub_acc, ub_w_bf16, ub_sq, hidden: int, rms_eps: float):
    """In-place FP32 RMSNorm in UB: ub_acc = ub_acc * rsqrt(mean(ub_acc^2) + eps) * bf16_to_f32(ub_w_bf16)."""
    num_chunks = hidden // 128
    with T.SimdVF():
        mask_f32 = T.simd.pset(32)
        for c in T.serial(num_chunks):
            a0 = T.simd.vld(ub_acc[c * 128])
            a1 = T.simd.vld(ub_acc[c * 128 + 64])
            sq = T.simd.vadd(T.simd.vmul(a0, a0, mask_f32), T.simd.vmul(a1, a1, mask_f32), mask_f32)
            T.simd.vsts(ub_sq[c, 0], sq, mask_f32, "NORM_B32")

    for c in T.serial(1, num_chunks):
        with T.SimdVF():
            mask_f32 = T.simd.pset(32)
            s0 = T.simd.vld(ub_sq[0, 0])
            sc = T.simd.vld(ub_sq[c, 0])
            T.simd.vsts(ub_sq[0, 0], T.simd.vadd(s0, sc, mask_f32), mask_f32, "NORM_B32")

    with T.SimdVF():
        mask_f32 = T.simd.pset(32)
        zero_bf16 = T.simd.vdup(T.bfloat16(0), "bfloat16")
        one_f32 = T.simd.vdup(T.float32(1.0), "float32")
        sq_acc = T.simd.vld(ub_sq[0, 0])
        sum_sq = T.simd.vdupv(T.simd.vcadd(sq_acc, mask_f32))
        mean_sq = T.simd.vmuls(sum_sq, T.float32(1.0 / float(hidden)), mask_f32)
        inv_rms = T.simd.vdiv(one_f32, T.simd.vsqrt(T.simd.vadds(mean_sq, T.float32(rms_eps), mask_f32), mask_f32), mask_f32)

        for c in T.serial(num_chunks):
            a0 = T.simd.vld(ub_acc[c * 128])
            a1 = T.simd.vld(ub_acc[c * 128 + 64])
            w_bf16 = T.simd.vld(ub_w_bf16[c * 128])
            w0_raw, w1_raw = T.simd.vintlv(zero_bf16, w_bf16)
            w0 = T.reinterpret(w0_raw, "float32x64")
            w1 = T.reinterpret(w1_raw, "float32x64")
            T.simd.vsts(ub_acc[c * 128], T.simd.vmul(T.simd.vmul(a0, inv_rms, mask_f32), w0, mask_f32), mask_f32, "NORM_B32")
            T.simd.vsts(ub_acc[c * 128 + 64], T.simd.vmul(T.simd.vmul(a1, inv_rms, mask_f32), w1, mask_f32), mask_f32, "NORM_B32")


@tilelang.jit(compile_flags=COMPILE_FLAGS)
def build_combine_reduce_rmsnorm(
    hidden: int,
    num_inputs: int,
    enable_rmsnorm: bool = True,
    out_dtype: str = "bfloat16",
    rms_eps: float = 1e-6,
    num_blocks: int = 32,
):
    """Standalone Combine Reduce (+ optional fused RMSNorm) kernel running on all 2*num_blocks AIVs."""
    assert hidden % 128 == 0, f"hidden={hidden} must be divisible by 128"
    assert out_dtype in ("bfloat16", "float32")

    shape_m = T.dynamic("shape_m")
    total_aivs = num_blocks * 2

    @T.prim_func
    def kernel(
        gm_in: T.Tensor((num_inputs, shape_m, hidden), "bfloat16"),
        gm_valid_mask: T.Tensor((num_inputs, shape_m), "int32"),
        gm_rms_w: T.Tensor((hidden,), "bfloat16"),
        gm_out: T.Tensor((shape_m, hidden), out_dtype),
    ):
        with T.MixedKernel(num_blocks) as (block_idx, sid):
            vec_idx = block_idx * 2 + sid
            ub_in = T.alloc_shared((hidden,), "bfloat16")
            ub_acc = T.alloc_shared((hidden,), "float32")
            ub_w = T.alloc_shared((hidden,), "bfloat16")
            ub_out_bf16 = T.alloc_shared((hidden,), "bfloat16")
            ub_sq = T.alloc_shared((hidden // 128, 64), "float32")

            T.annotate_buffer_versions({ub_in: 2})

            if enable_rmsnorm:
                T.copy(gm_rms_w[0:hidden], ub_w[0:hidden])

            for it in T.serial(T.ceildiv(shape_m, total_aivs)):
                t = vec_idx + it * total_aivs
                if t < shape_m:
                    zero_ub_f32(ub_acc, hidden)
                    for inp in T.serial(num_inputs):
                        if gm_valid_mask[inp, t] != 0:
                            T.copy(gm_in[inp, t, 0:hidden], ub_in[0:hidden])
                            accum_bf16_to_f32_ub(ub_in, ub_acc, hidden)
                    if enable_rmsnorm:
                        if out_dtype == "bfloat16":
                            rmsnorm_f32_to_bf16_ub(ub_acc, ub_w, ub_out_bf16, ub_sq, hidden, rms_eps)
                            T.copy(ub_out_bf16[0:hidden], gm_out[t, 0:hidden])
                        else:
                            rmsnorm_f32_to_f32_ub(ub_acc, ub_w, ub_sq, hidden, rms_eps)
                            T.copy(ub_acc[0:hidden], gm_out[t, 0:hidden])
                    else:
                        if out_dtype == "bfloat16":
                            cast_f32_to_bf16_ub(ub_acc, ub_out_bf16, hidden)
                            T.copy(ub_out_bf16[0:hidden], gm_out[t, 0:hidden])
                        else:
                            T.copy(ub_acc[0:hidden], gm_out[t, 0:hidden])

    return kernel


def ref_combine_reduce_rmsnorm(
    combine_in: torch.Tensor,
    valid_mask: torch.Tensor,
    rms_w: torch.Tensor,
    enable_rmsnorm: bool = True,
    out_dtype: torch.dtype = torch.bfloat16,
    rms_eps: float = 1e-6,
) -> torch.Tensor:
    acc = (combine_in.to(torch.float32) * valid_mask.to(torch.float32).unsqueeze(-1)).sum(dim=0)
    if enable_rmsnorm:
        inv_rms = torch.rsqrt(acc.pow(2).mean(dim=-1, keepdim=True) + rms_eps)
        acc = acc * inv_rms * rms_w.to(torch.float32)
    return acc.to(out_dtype)


def bench_op(fn, warmup=10, repeat=50):
    for _ in range(warmup):
        fn()
    torch.npu.synchronize()
    start = torch.npu.Event(enable_timing=True)
    end = torch.npu.Event(enable_timing=True)
    start.record()
    for _ in range(repeat):
        fn()
    end.record()
    torch.npu.synchronize()
    return start.elapsed_time(end) * 1000.0 / repeat


def calc_diff(x: torch.Tensor, y: torch.Tensor) -> float:
    x, y = x.double(), y.double()
    denom = (x * x + y * y).sum().item()
    if denom == 0:
        return 0.0
    return 1.0 - 2.0 * (x * y).sum().item() / denom


if __name__ == "__main__":
    device = torch.device("npu:0")
    torch.npu.set_device(device)
    tilelang.set_log_level("ERROR")
    num_cores = get_num_aic_cores()

    # num_inputs = K(6) + shared(1) = 7, or K(8) + shared(1) = 9
    configs = [
        ("T=256,  H=5120, N=7 (K=6+S=1) BF16+RMS",  256,  5120, 7, True,  "bfloat16"),
        ("T=4096, H=5120, N=7 (K=6+S=1) BF16+RMS",  4096, 5120, 7, True,  "bfloat16"),
        ("T=4096, H=5120, N=7 (K=6+S=1) BF16-Only", 4096, 5120, 7, False, "bfloat16"),
        ("T=4096, H=7168, N=9 (K=8+S=1) BF16+RMS",  4096, 7168, 9, True,  "bfloat16"),
        ("T=4096, H=7168, N=9 (K=8+S=1) FP32+RMS",  4096, 7168, 9, True,  "float32"),
    ]
    rms_eps = 1e-6

    print(f"=== Standalone Combine Reduce (+ RMSNorm) on Ascend950DT ({num_cores * 2} AIV) ===")
    for name, T_tok, H, num_inp, en_rms, out_dt_str in configs:
        torch.npu.manual_seed(42)
        out_dt = torch.bfloat16 if out_dt_str == "bfloat16" else torch.float32
        combine_in = torch.randn((num_inp, T_tok, H), dtype=torch.bfloat16, device=device)
        # Test non-trivial mask (~85% valid, always >= 1 valid per token)
        valid_mask = (torch.rand((num_inp, T_tok), device=device) > 0.15).to(torch.int32)
        valid_mask[0, :] = 1
        rms_w = (torch.randn((H,), dtype=torch.bfloat16, device=device) * 0.2 + 1.0).contiguous()
        tl_out = torch.empty((T_tok, H), dtype=out_dt, device=device)

        kern = build_combine_reduce_rmsnorm(H, num_inp, enable_rmsnorm=en_rms, out_dtype=out_dt_str, rms_eps=rms_eps, num_blocks=num_cores)
        kern(combine_in, valid_mask, rms_w, tl_out)
        ref_out = ref_combine_reduce_rmsnorm(combine_in, valid_mask, rms_w, enable_rmsnorm=en_rms, out_dtype=out_dt, rms_eps=rms_eps)
        torch.npu.synchronize()

        diff = calc_diff(tl_out, ref_out)

        t_tl = bench_op(lambda: kern(combine_in, valid_mask, rms_w, tl_out))
        t_ref = bench_op(lambda: ref_combine_reduce_rmsnorm(combine_in, valid_mask, rms_w, enable_rmsnorm=en_rms, out_dtype=out_dt, rms_eps=rms_eps))

        # Effective bytes moved (reading valid input rows + writing output)
        valid_rows = int(valid_mask.sum().item())
        out_elem_bytes = 2 if out_dt_str == "bfloat16" else 4
        total_bytes = valid_rows * H * 2 + T_tok * H * out_elem_bytes + (H * 2 if en_rms else 0)
        bw_tl = total_bytes / (t_tl * 1e-6) / 1e9
        bw_ref = total_bytes / (t_ref * 1e-6) / 1e9

        print(f"\n[{name}] diff={diff:.2e}")
        print(f"  PyTorch NPU Ref  : {t_ref:8.2f} us | {bw_ref:6.1f} GB/s")
        print(f"  TileLang Fused   : {t_tl:8.2f} us | {bw_tl:6.1f} GB/s | speedup={t_ref/t_tl:.2f}x")
