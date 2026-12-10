import os
import sys
import importlib.util
from pathlib import Path
import torch
import torch_npu

_PARENTS = Path(__file__).resolve().parents
if len(_PARENTS) >= 5:
    _REPO_ROOT = _PARENTS[4]
    if (_REPO_ROOT / "tilelang").is_dir() and str(_REPO_ROOT) not in sys.path:
        sys.path.append(str(_REPO_ROOT))
if Path("/home/dyw/DeepGEMM-Ascend").is_dir() and "/home/dyw/DeepGEMM-Ascend" not in sys.path:
    sys.path.append("/home/dyw/DeepGEMM-Ascend")

import deep_gemm
import tilelang
import tilelang.ascend.language as T
from tilelang.layout import make_ascend_compact_nz_layout
from examples.ascend.deepgemm.config import GemmConfig, Major
from examples.ascend.deepgemm.kernels.common import COMPILE_FLAGS, MK_ALIGNMENT, MX_SF_DIVISOR
from examples.ascend.deepgemm.kernels.compute import make_compute
from examples.ascend.deepgemm.kernels.copy import make_gm_to_l1_copy, make_scale_copy

device = torch.device("npu:0")
torch.npu.set_device(device)


def scale_fp4_weight_sf(sf: torch.Tensor) -> torch.Tensor:
    """Add +6 to each UE8M0 byte in int16 packed SF to compensate 1/64 FP4->FP8 cast."""
    u8 = sf.view(torch.uint8)
    u8_scaled = torch.clamp(u8.to(torch.int16) + 6, max=254).to(torch.uint8)
    return u8_scaled.view(torch.int16)


def interleave_w1_gate_up(w1: torch.Tensor, w1_sf: torch.Tensor, block_n: int = 256):
    """Interleave W1 [E, 2*I, K//2] and W1_sf [E, K//64, 2*I] so each block_n=256 tile
    has 128 Gate columns followed by 128 Up columns (matching fp8_fp4_mega_moe).
    """
    E, two_I, half_K = w1.shape
    I = two_I // 2
    half_bn = block_n // 2
    assert I % half_bn == 0
    num_n_blocks = I // half_bn

    # w1: [E, 2, num_n_blocks, half_bn, half_K] -> [E, num_n_blocks, 2, half_bn, half_K] -> [E, 2*I, half_K]
    w1_int = w1.view(E, 2, num_n_blocks, half_bn, half_K).permute(0, 2, 1, 3, 4).contiguous().view(E, two_I, half_K)

    # w1_sf: [E, sf_k, 2, num_n_blocks, half_bn] -> [E, sf_k, num_n_blocks, 2, half_bn] -> [E, sf_k, 2*I]
    sf_k = w1_sf.shape[1]
    w1_sf_int = w1_sf.view(E, sf_k, 2, num_n_blocks, half_bn).permute(0, 1, 3, 2, 4).contiguous().view(E, sf_k, two_I)
    return w1_int, w1_sf_int


def transform_fp4_weight_nz(w: torch.Tensor, block_n: int = 256, block_k: int = 256) -> torch.Tensor:
    """Transform packed FP4 weight [E, N, K//2] (int8) into per-(block_n, block_k) NZ tiles."""
    E, N, half_K = w.shape
    K = half_K * 2
    assert N % block_n == 0 and K % block_k == 0
    w_view = w.view(E, N // block_n, block_n, K // block_k, block_k // 32, 16)
    w_nz = w_view.permute(0, 1, 3, 4, 2, 5).contiguous()
    return w_nz.view(E, N // block_n, K // block_k, block_n * (block_k // 2))


@T.macro
def dequant_fp4_to_fp8_ub(ub_fp4, ub_fp8, num_bytes: int):
    """Expand packed FP4 (int8) in ub_fp4 to 1/64-scaled FP8 (float8_e4m3fn) in ub_fp8, preserving NZ order."""
    with T.SimdVF():
        mask_b8 = T.simd.pset(8)
        shift_left = T.reinterpret(T.simd.vdup(T.uint16(4), "uint16"), "int8x256")
        shift_right = T.simd.vdup(T.int8(2), "int8")
        fp8_mask = T.simd.vdup(T.int8(-100), "int8")  # 0x9c

        src_flat = T.view(ub_fp4, (num_bytes,), dtype="int8")
        dst_flat = T.view(ub_fp8, (num_bytes * 2,), dtype="int8")

        for i in T.serial(num_bytes // 256):
            raw = T.simd.vld(src_flat[i * 256])
            lo_dup, hi_dup = T.simd.vintlv(raw, raw)

            lo_v = T.simd.vshl(lo_dup, shift_left, mask_b8)
            lo_v = T.simd.vshr(lo_v, shift_right, mask_b8)
            lo_v = T.simd.vand(lo_v, fp8_mask, mask_b8)
            T.simd.vsts(dst_flat[i * 512], lo_v, mask_b8, dist="NORM_B8")

            hi_v = T.simd.vshl(hi_dup, shift_left, mask_b8)
            hi_v = T.simd.vshr(hi_v, shift_right, mask_b8)
            hi_v = T.simd.vand(hi_v, fp8_mask, mask_b8)
            T.simd.vsts(dst_flat[i * 512 + 256], hi_v, mask_b8, dist="NORM_B8")


@T.macro
def swiglu_weight_quant_ub(ub_gate, ub_up, ub_w, ub_out_fp8, ub_out_sf, valid_m, clamp_val: float):
    """Fused Linear1 Epilogue in AIV1 UB:
    ub_gate: (MAD_M, 128) bfloat16
    ub_up:   (MAD_M, 128) bfloat16
    ub_w:    (MAD_M,) float32 (route topk weights)
    ub_out_fp8: (MAD_M, 128) float8_e4m3fn
    ub_out_sf:  (2, MAD_M) int16 (col-major packed UE8M0: 2 pairs of 64 cols x MAD_M rows)
    """
    with T.SimdVF():
        output_bytes = T.view(ub_out_fp8, ub_out_fp8.shape, dtype="uint8")
        mask_f32 = T.simd.pset(32)
        mask32_f32 = T.simd.pset(32, "PAT_VL32")
        mask_hi32_f32 = T.simd.pnot(mask32_f32, mask_f32)
        mask16 = T.simd.pset(16)
        mask_fp8 = T.simd.pset(8, "PAT_VL128")

        zero_bf16 = T.simd.vdup(T.bfloat16(0), "bfloat16")
        zero_f32 = T.simd.vdup(T.float32(0.0), "float32")
        exp_mask = T.simd.vdup(T.uint32(0x7F800000), "uint32")
        sub8_exp = T.simd.vdup(T.uint32(0x04000000), "uint32")
        inv_bias = T.simd.vdup(T.uint32(0x7F000000), "uint32")
        indices = T.reinterpret(T.simd.vci(0, "int16"), "uint16x128")

        for m_base in T.serial(T.ceildiv(valid_m, 128)):
            for row in T.serial(T.min(valid_m - m_base * 128, 128)):
                r = m_base * 128 + row
                row_mask = T.simd.vcmps(indices, T.uint16(row), mask16, op="eq")

                # Exact BF16 -> FP32 widen via zero interleave (matching mega_moe)
                g_bf16 = T.simd.vld(ub_gate[r, 0])
                u_bf16 = T.simd.vld(ub_up[r, 0])
                g0_raw, g1_raw = T.simd.vintlv(zero_bf16, g_bf16)
                u0_raw, u1_raw = T.simd.vintlv(zero_bf16, u_bf16)
                g0 = T.reinterpret(g0_raw, "float32x64")
                g1 = T.reinterpret(g1_raw, "float32x64")
                u0 = T.reinterpret(u0_raw, "float32x64")
                u1 = T.reinterpret(u1_raw, "float32x64")

                w_vec = T.simd.vld(ub_w[r], "BRC_B32")

                # Clamp gate above, up on both sides
                g0 = T.simd.vmins(g0, T.float32(clamp_val), mask_f32)
                g1 = T.simd.vmins(g1, T.float32(clamp_val), mask_f32)
                u0 = T.simd.vmaxs(T.simd.vmins(u0, T.float32(clamp_val), mask_f32), T.float32(-clamp_val), mask_f32)
                u1 = T.simd.vmaxs(T.simd.vmins(u1, T.float32(clamp_val), mask_f32), T.float32(-clamp_val), mask_f32)

                # SwiGLU * route_weight: gate / (1 + exp(-gate)) * up * w
                e0 = T.simd.vadds(T.simd.vexp(T.simd.vsub(zero_f32, g0, mask_f32), mask_f32), T.float32(1.0), mask_f32)
                e1 = T.simd.vadds(T.simd.vexp(T.simd.vsub(zero_f32, g1, mask_f32), mask_f32), T.float32(1.0), mask_f32)
                v0 = T.simd.vmul(T.simd.vmul(T.simd.vdiv(g0, e0, mask_f32), u0, mask_f32), w_vec, mask_f32)
                v1 = T.simd.vmul(T.simd.vmul(T.simd.vdiv(g1, e1, mask_f32), u1, mask_f32), w_vec, mask_f32)

                # Pair 0 (cols 0..63): per-32 amax -> UE8M0 scale -> FP8
                abs0 = T.reinterpret(T.simd.vabs(v0, mask_f32), "uint32x64")
                lo0 = T.simd.vdupv(T.simd.vcmax(abs0, mask32_f32))
                hi0 = T.simd.vdupv(T.simd.vcmax(abs0, mask_hi32_f32))
                # Compute exponent for lo0 and hi0 separately (and combined for scaling)
                lo0_e = T.simd.vmins(T.simd.vsub(T.simd.vand(T.simd.vadds(T.simd.vmaxs(lo0, T.uint32(0x38D1B717), mask_f32), T.uint32(0x001FFFFF), mask_f32), exp_mask, mask_f32), sub8_exp, mask_f32), T.uint32(0x7F000000), mask_f32)
                hi0_e = T.simd.vmins(T.simd.vsub(T.simd.vand(T.simd.vadds(T.simd.vmaxs(hi0, T.uint32(0x38D1B717), mask_f32), T.uint32(0x001FFFFF), mask_f32), exp_mask, mask_f32), sub8_exp, mask_f32), T.uint32(0x7F000000), mask_f32)
                exp0_bits = T.simd.vsel(lo0_e, hi0_e, mask32_f32)
                inv0 = T.reinterpret(T.simd.vsub(inv_bias, exp0_bits, mask_f32), "float32x64")
                fp8_0 = T.simd.vcvt(T.simd.vmul(v0, inv0, mask_f32), "float8_e4m3fn", mask_f32)
                sf0_u32 = T.simd.vor(T.simd.vshrs(lo0_e, 23, mask_f32), T.simd.vshls(T.simd.vshrs(hi0_e, 23, mask_f32), 8, mask_f32), mask_f32)
                sf0_dup = T.simd.vor(sf0_u32, T.simd.vshls(sf0_u32, 16, mask_f32), mask_f32)
                T.simd.vsts(ub_out_sf[0, m_base * 128], T.reinterpret(sf0_dup, "int16x128"), row_mask, "NORM_B16")

                # Pair 1 (cols 64..127)
                abs1 = T.reinterpret(T.simd.vabs(v1, mask_f32), "uint32x64")
                lo1 = T.simd.vdupv(T.simd.vcmax(abs1, mask32_f32))
                hi1 = T.simd.vdupv(T.simd.vcmax(abs1, mask_hi32_f32))
                lo1_e = T.simd.vmins(T.simd.vsub(T.simd.vand(T.simd.vadds(T.simd.vmaxs(lo1, T.uint32(0x38D1B717), mask_f32), T.uint32(0x001FFFFF), mask_f32), exp_mask, mask_f32), sub8_exp, mask_f32), T.uint32(0x7F000000), mask_f32)
                hi1_e = T.simd.vmins(T.simd.vsub(T.simd.vand(T.simd.vadds(T.simd.vmaxs(hi1, T.uint32(0x38D1B717), mask_f32), T.uint32(0x001FFFFF), mask_f32), exp_mask, mask_f32), sub8_exp, mask_f32), T.uint32(0x7F000000), mask_f32)
                exp1_bits = T.simd.vsel(lo1_e, hi1_e, mask32_f32)
                inv1 = T.reinterpret(T.simd.vsub(inv_bias, exp1_bits, mask_f32), "float32x64")
                fp8_1 = T.simd.vcvt(T.simd.vmul(v1, inv1, mask_f32), "float8_e4m3fn", mask_f32)
                sf1_u32 = T.simd.vor(T.simd.vshrs(lo1_e, 23, mask_f32), T.simd.vshls(T.simd.vshrs(hi1_e, 23, mask_f32), 8, mask_f32), mask_f32)
                sf1_dup = T.simd.vor(sf1_u32, T.simd.vshls(sf1_u32, 16, mask_f32), mask_f32)
                T.simd.vsts(ub_out_sf[1, m_base * 128], T.reinterpret(sf1_dup, "int16x128"), row_mask, "NORM_B16")

                # Pack 128 FP8 values and store once
                compact, unused = T.simd.vdintlv(T.reinterpret(fp8_0, "uint16x128"), T.reinterpret(fp8_1, "uint16x128"))
                T.simd.vsts(output_bytes[r, 0], T.simd.vpack(compact), mask_fp8, "NORM_B8")


@tilelang.jit(compile_flags=COMPILE_FLAGS)
def build_fp8_fp4_grouped_gemm1_swiglu_quant(
    intermediate_hidden: int,
    hidden: int,
    block_m: int,
    mad_m: int,
    mad_k: int,
    clamp_val: float = 7.0,
    num_blocks: int = 28,
):
    """Fused Kernel 1: FP8 x FP4 GroupedGEMM1 (Gate+Up) + Clamp + SwiGLU + TopK Weight + FP8 Quant.
    AIV0: Packed FP4 NZ -> FP8 NZ -> L1B
    AIC:  MX FP8xFP8 MAD -> L0C -> AIV1 UB (Gate + Up BF16, zero GM intermediate!)
    AIV1: SwiGLU * topk_weight -> FP8 + col-major UE8M0 SF -> GM (ready for GEMM2!)
    """
    block_n = 256  # 128 Gate + 128 Up
    block_k = 256
    mad_n = 128    # tile 0 = Gate (128), tile 1 = Up (128)
    n = 2 * intermediate_hidden
    k = hidden

    shape_m = T.dynamic("shape_m")
    num_groups = T.dynamic("num_groups")
    shape_sf_k = k // MX_SF_DIVISOR
    shape_sf_out = intermediate_hidden // MX_SF_DIVISOR
    sf_k_blocks = min(4, k // block_k)
    sf_pairs_per_chunk = sf_k_blocks * (block_k // MX_SF_DIVISOR)
    num_n_blocks = n // block_n
    num_k_blocks = k // block_k
    fp4_tile_bytes = block_n * (block_k // 2)

    config = GemmConfig(
        block_m=block_m,
        block_n=block_n,
        block_k=block_k,
        mad_m=mad_m,
        mad_n=mad_n,
        mad_k=mad_k,
        num_l1_stages=3,
        num_l0_stages=2,
        num_epilogue_stages=2,
        num_l1_sf_stages=4,
        sf_k_blocks=sf_k_blocks,
        l2_ctrl_a=0,
        l2_ctrl_b=0,
        l2_ctrl_store_cd=0,
        num_blocks=num_blocks,
        direct_store=False,
    )

    num_mad_m_tiles = block_m // mad_m
    num_mad_n_tiles = block_n // mad_n  # 2
    copy_a = make_gm_to_l1_copy(Major.K, 0)
    copy_sfa = make_scale_copy(0)
    copy_sfb = make_scale_copy(0)
    compute_k_block = make_compute(config, Major.K, Major.K, blockscaled=True, operand_bits=8)

    @T.prim_func
    def kernel(
        gm_a: T.Tensor((shape_m, k), "float8_e4m3fn"),
        gm_b_nz: T.Tensor((num_groups, num_n_blocks, num_k_blocks, fp4_tile_bytes), "int8"),
        gm_sfa: T.Tensor((shape_sf_k, shape_m), "int16"),
        gm_sfb: T.Tensor((num_groups, shape_sf_k, n), "int16"),
        gm_topk_w: T.Tensor((shape_m,), "float32"),
        gm_out_fp8: T.Tensor((shape_m, intermediate_hidden), "float8_e4m3fn"),
        gm_out_sf: T.Tensor((shape_sf_out, shape_m), "int16"),
        grouped_layout: T.Tensor((num_groups,), "int32"),
    ):
        with T.MixedKernel(num_blocks) as (block_idx, sid):
            scheduler = T.AscendMGroupedTileScheduler(
                block_m=block_m,
                block_n=block_n,
                num_cores=num_blocks,
                shape_m=shape_m,
                shape_n=n,
                num_groups=num_groups,
                alignment=MK_ALIGNMENT,
                grouped_layout=grouped_layout,
            )
            l1a = T.alloc_l1((block_m, block_k), "float8_e4m3fn")
            l1b = T.alloc_l1((block_n, block_k), "float8_e4m3fn")
            l1_sfa = T.alloc_l1((block_m, sf_pairs_per_chunk), "int16")
            l1_sfb = T.alloc_l1((block_n, sf_pairs_per_chunk), "int16")
            l0a = T.alloc_l0a((mad_m, mad_k), "float8_e4m3fn")
            l0b = T.alloc_l0b((mad_n, mad_k), "float8_e4m3fn")
            l0_sfa = T.alloc_l0a_sf(l0a, sf_dtype="int16")
            l0_sfb = T.alloc_l0b_sf(l0b, sf_dtype="int16")
            l0c = T.alloc_l0c((num_mad_m_tiles, num_mad_n_tiles, mad_m, mad_n), "float32")

            # AIV0 UB: FP4 -> FP8 NZ
            ub_fp4 = T.alloc_shared((fp4_tile_bytes,), "int8")
            ub_fp8 = T.alloc_shared((block_n, block_k), "float8_e4m3fn")
            T.annotate_layout({ub_fp8: make_ascend_compact_nz_layout(ub_fp8)})

            # AIV1 UB: Gate & Up BF16 from L0C, topk weight, FP8 output & SF
            ub_gate = T.alloc_shared((mad_m, 128), "bfloat16")
            ub_up = T.alloc_shared((mad_m, 128), "bfloat16")
            ub_w = T.alloc_shared((mad_m,), "float32")
            ub_out_fp8 = T.alloc_shared((mad_m, 128), "float8_e4m3fn")
            ub_out_sf = T.alloc_shared((2, mad_m), "int16")

            T.annotate_buffer_versions(
                {
                    l1a: 3,
                    l1b: 3,
                    l1_sfa: (4, "write_counter"),
                    l1_sfb: (4, "write_counter"),
                    l0a: 2,
                    l0b: 2,
                    ub_fp4: 2,
                    ub_fp8: 2,
                    ub_gate: (2, "auto"),
                    ub_up: (2, "auto"),
                    ub_w: (2, "auto"),
                    ub_out_fp8: (2, "auto"),
                    ub_out_sf: (2, "auto"),
                }
            )

            T.set_mmad_direction("n")
            scheduler.init(block_idx)
            while scheduler.valid():
                group_idx = scheduler.group()
                m_idx, n_idx, actual_m, actual_n = scheduler.tile()
                n_block_idx = n_idx // block_n
                for k_block_idx in range(num_k_blocks):
                    k_within_chunk = k_block_idx % sf_k_blocks
                    k_idx = k_block_idx * block_k
                    actual_k = block_k
                    if sid == 0:
                        T.copy(gm_b_nz[group_idx, n_block_idx, k_block_idx, 0:fp4_tile_bytes], ub_fp4[0:fp4_tile_bytes])
                        dequant_fp4_to_fp8_ub(ub_fp4, ub_fp8, fp4_tile_bytes)
                        T.copy(ub_fp8[0:block_n, 0:block_k], l1b[0:block_n, 0:block_k])
                    with T.Task():
                        copy_a(gm_a, l1a, m_idx, k_idx, actual_m, actual_k, 0)
                    if k_within_chunk == 0:
                        sf_pair_idx = k_idx // MX_SF_DIVISOR
                        chunk_sf_pairs = T.min(k - k_idx, sf_k_blocks * block_k) // MX_SF_DIVISOR
                        with T.Task():
                            copy_sfa(gm_sfa, l1_sfa, m_idx, sf_pair_idx, actual_m, chunk_sf_pairs, 0)
                            copy_sfb(gm_sfb, l1_sfb, n_idx, sf_pair_idx, actual_n, chunk_sf_pairs, group_idx)
                    compute_k_block(
                        l1a,
                        l1b,
                        l0a,
                        l0b,
                        l0c,
                        k_block_idx,
                        num_k_blocks,
                        actual_m,
                        actual_n,
                        actual_k,
                        l1_sfa=l1_sfa,
                        l1_sfb=l1_sfb,
                        l0_sfa=l0_sfa,
                        l0_sfb=l0_sfb,
                        k_within_chunk=k_within_chunk,
                    )
                with T.Stage(0):
                    for m_mad_tile_idx in T.Unroll(num_mad_m_tiles, explicit=True):
                        m_mad_idx = m_mad_tile_idx * mad_m
                        if m_mad_idx < actual_m:
                            eff_mad_m = T.min(actual_m - m_mad_idx, mad_m)
                            if sid == 1:
                                for _ in T.serial(1):
                                    T.assume_no_conflict(gm_out_fp8)
                                    T.assume_no_conflict(gm_out_sf)
                                    T.copy(l0c[m_mad_tile_idx, 0, 0:eff_mad_m, 0:128], ub_gate[0:eff_mad_m, 0:128], unit_flag_ctrl=3)
                                    T.copy(l0c[m_mad_tile_idx, 1, 0:eff_mad_m, 0:128], ub_up[0:eff_mad_m, 0:128], unit_flag_ctrl=3)
                                    T.copy(gm_topk_w[m_idx + m_mad_idx : m_idx + m_mad_idx + eff_mad_m], ub_w[0:eff_mad_m])
                                    swiglu_weight_quant_ub(ub_gate, ub_up, ub_w, ub_out_fp8, ub_out_sf, eff_mad_m, clamp_val)
                                    T.copy(
                                        ub_out_fp8[0:eff_mad_m, 0:128],
                                        gm_out_fp8[m_idx + m_mad_idx : m_idx + m_mad_idx + eff_mad_m, n_block_idx * 128 : n_block_idx * 128 + 128],
                                    )
                                    T.copy(
                                        ub_out_sf[0:2, 0:eff_mad_m],
                                        gm_out_sf[n_block_idx * 2 : n_block_idx * 2 + 2, m_idx + m_mad_idx : m_idx + m_mad_idx + eff_mad_m],
                                    )
                scheduler.next_block()

    return kernel


@tilelang.jit(compile_flags=COMPILE_FLAGS)
def build_fp8_fp4_grouped_gemm2(
    hidden: int,
    intermediate_hidden: int,
    block_m: int,
    mad_m: int,
    mad_k: int,
    num_blocks: int = 28,
):
    """Kernel 2: FP8 x FP4 GroupedGEMM2 (Down Projection) -> BF16 direct L0C->GM."""
    block_n = 256
    block_k = 256
    mad_n = 128
    n = hidden
    k = intermediate_hidden

    shape_m = T.dynamic("shape_m")
    num_groups = T.dynamic("num_groups")
    shape_sf_k = k // MX_SF_DIVISOR
    sf_k_blocks = min(4, k // block_k)
    sf_pairs_per_chunk = sf_k_blocks * (block_k // MX_SF_DIVISOR)
    num_n_blocks = n // block_n
    num_k_blocks = k // block_k
    fp4_tile_bytes = block_n * (block_k // 2)

    config = GemmConfig(
        block_m=block_m,
        block_n=block_n,
        block_k=block_k,
        mad_m=mad_m,
        mad_n=mad_n,
        mad_k=mad_k,
        num_l1_stages=3,
        num_l0_stages=2,
        num_epilogue_stages=2,
        num_l1_sf_stages=4,
        sf_k_blocks=sf_k_blocks,
        l2_ctrl_a=0,
        l2_ctrl_b=0,
        l2_ctrl_store_cd=0,
        num_blocks=num_blocks,
        direct_store=True,
    )

    num_mad_m_tiles = block_m // mad_m
    num_mad_n_tiles = block_n // mad_n
    copy_a = make_gm_to_l1_copy(Major.K, 0)
    copy_sfa = make_scale_copy(0)
    copy_sfb = make_scale_copy(0)
    compute_k_block = make_compute(config, Major.K, Major.K, blockscaled=True, operand_bits=8)

    @T.prim_func
    def kernel(
        gm_a: T.Tensor((shape_m, k), "float8_e4m3fn"),
        gm_b_nz: T.Tensor((num_groups, num_n_blocks, num_k_blocks, fp4_tile_bytes), "int8"),
        gm_sfa: T.Tensor((shape_sf_k, shape_m), "int16"),
        gm_sfb: T.Tensor((num_groups, shape_sf_k, n), "int16"),
        gm_d: T.Tensor((shape_m, n), "bfloat16"),
        grouped_layout: T.Tensor((num_groups,), "int32"),
    ):
        with T.MixedKernel(num_blocks) as (block_idx, sid):
            scheduler = T.AscendMGroupedTileScheduler(
                block_m=block_m,
                block_n=block_n,
                num_cores=num_blocks,
                shape_m=shape_m,
                shape_n=n,
                num_groups=num_groups,
                alignment=MK_ALIGNMENT,
                grouped_layout=grouped_layout,
            )
            l1a = T.alloc_l1((block_m, block_k), "float8_e4m3fn")
            l1b = T.alloc_l1((block_n, block_k), "float8_e4m3fn")
            l1_sfa = T.alloc_l1((block_m, sf_pairs_per_chunk), "int16")
            l1_sfb = T.alloc_l1((block_n, sf_pairs_per_chunk), "int16")
            l0a = T.alloc_l0a((mad_m, mad_k), "float8_e4m3fn")
            l0b = T.alloc_l0b((mad_n, mad_k), "float8_e4m3fn")
            l0_sfa = T.alloc_l0a_sf(l0a, sf_dtype="int16")
            l0_sfb = T.alloc_l0b_sf(l0b, sf_dtype="int16")
            l0c = T.alloc_l0c((num_mad_m_tiles, num_mad_n_tiles, mad_m, mad_n), "float32")

            ub_fp4 = T.alloc_shared((fp4_tile_bytes,), "int8")
            ub_fp8 = T.alloc_shared((block_n, block_k), "float8_e4m3fn")
            T.annotate_layout({ub_fp8: make_ascend_compact_nz_layout(ub_fp8)})

            T.annotate_buffer_versions(
                {
                    l1a: 3,
                    l1b: 3,
                    l1_sfa: (4, "write_counter"),
                    l1_sfb: (4, "write_counter"),
                    l0a: 2,
                    l0b: 2,
                    ub_fp4: 2,
                    ub_fp8: 2,
                }
            )

            T.set_mmad_direction("n")
            scheduler.init(block_idx)
            while scheduler.valid():
                group_idx = scheduler.group()
                m_idx, n_idx, actual_m, actual_n = scheduler.tile()
                n_block_idx = n_idx // block_n
                for k_block_idx in range(num_k_blocks):
                    k_within_chunk = k_block_idx % sf_k_blocks
                    k_idx = k_block_idx * block_k
                    actual_k = block_k
                    if sid == 0:
                        T.copy(gm_b_nz[group_idx, n_block_idx, k_block_idx, 0:fp4_tile_bytes], ub_fp4[0:fp4_tile_bytes])
                        dequant_fp4_to_fp8_ub(ub_fp4, ub_fp8, fp4_tile_bytes)
                        T.copy(ub_fp8[0:block_n, 0:block_k], l1b[0:block_n, 0:block_k])
                    with T.Task():
                        copy_a(gm_a, l1a, m_idx, k_idx, actual_m, actual_k, 0)
                    if k_within_chunk == 0:
                        sf_pair_idx = k_idx // MX_SF_DIVISOR
                        chunk_sf_pairs = T.min(k - k_idx, sf_k_blocks * block_k) // MX_SF_DIVISOR
                        with T.Task():
                            copy_sfa(gm_sfa, l1_sfa, m_idx, sf_pair_idx, actual_m, chunk_sf_pairs, 0)
                            copy_sfb(gm_sfb, l1_sfb, n_idx, sf_pair_idx, actual_n, chunk_sf_pairs, group_idx)
                    compute_k_block(
                        l1a,
                        l1b,
                        l0a,
                        l0b,
                        l0c,
                        k_block_idx,
                        num_k_blocks,
                        actual_m,
                        actual_n,
                        actual_k,
                        l1_sfa=l1_sfa,
                        l1_sfb=l1_sfb,
                        l0_sfa=l0_sfa,
                        l0_sfb=l0_sfb,
                        k_within_chunk=k_within_chunk,
                    )
                with T.Stage(0):
                    for m_mad_tile_idx in T.Unroll(num_mad_m_tiles, explicit=True):
                        m_mad_idx = m_mad_tile_idx * mad_m
                        if m_mad_idx < actual_m:
                            eff_mad_m = T.min(actual_m - m_mad_idx, mad_m)
                            for n_mad_tile_idx in T.Unroll(num_mad_n_tiles, explicit=True):
                                n_mad_idx = n_mad_tile_idx * mad_n
                                if n_mad_idx < actual_n:
                                    eff_mad_n = T.min(actual_n - n_mad_idx, mad_n)
                                    T.copy(
                                        l0c[m_mad_tile_idx, n_mad_tile_idx, 0:eff_mad_m, 0:eff_mad_n],
                                        gm_d[m_idx + m_mad_idx : m_idx + m_mad_idx + eff_mad_m, n_idx + n_mad_idx : n_idx + n_mad_idx + eff_mad_n],
                                        unit_flag_ctrl=3,
                                    )
                scheduler.next_block()

    return kernel


def bench_op(fn, warmup=10, repeat=30):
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


def load_ref_swiglu():
    ops_dir = Path("/home/dyw/DeepGEMM-Ascend/third-party/tilelang_ops")
    spec = importlib.util.spec_from_file_location(
        "tilelang_ops", ops_dir / "swiglu_apply_weight_to_fp8.py", submodule_search_locations=[str(ops_dir)]
    )
    mod = importlib.util.module_from_spec(spec)
    sys.modules["tilelang_ops"] = mod
    spec.loader.exec_module(mod)
    return mod.swiglu_apply_weight_to_fp8


if __name__ == "__main__":
    tilelang.set_log_level("ERROR")
    ref_swiglu = load_ref_swiglu()

    # Shapes matching test_mega_moe.py: H=5120, I=2304, E_local=48 (384/8 ranks), topk=6
    # Test both T=256 (m/exp=32) and T=4096 (m/exp=512), plus H=7168, I=3072
    configs = [
        ("H=5120,I=2304,E=48,m/exp=32  (T=256)",  48,  32, 5120, 2304, 128, 128, 256),
        ("H=5120,I=2304,E=48,m/exp=512 (T=4096)", 48, 512, 5120, 2304, 256, 128, 256),
        ("H=7168,I=3072,E=48,m/exp=32  (T=256)",  48,  32, 7168, 3072, 128, 128, 256),
        ("H=7168,I=3072,E=48,m/exp=512 (T=4096)", 48, 512, 7168, 3072, 256, 128, 256),
    ]
    clamp_val = 7.0

    print("=== Step 4 & 5: Dispatch-to-Combine TileLang Fused MoE FFN vs DeepGEMM-Ascend Unfused ===")
    for name, E, m_g, H, I, bm, mm, mk in configs:
        align = 256
        padded = ((m_g + align - 1) // align) * align
        total_m = E * padded
        layout = torch.tensor([g * padded + m_g for g in range(E)], dtype=torch.int32, device=device)

        torch.npu.manual_seed(42)
        x = (torch.randn((total_m, H), dtype=torch.bfloat16, device=device) * 4).to(torch.float8_e4m3fn)
        x_sf_col = torch.randint(123, 131, (H // 32, total_m), dtype=torch.uint8, device=device)
        # Pack two adjacent K32 scales into int16 [H//64, total_m]
        x_sf_col = (x_sf_col[0::2].to(torch.int16) | (x_sf_col[1::2].to(torch.int16) << 8)).contiguous()
        topk_w = torch.rand((total_m,), dtype=torch.float32, device=device) * 0.5 + 0.1

        w1 = torch.randint(-128, 128, (E, 2 * I, H // 2), dtype=torch.int8, device=device)
        w1_sf_u8 = torch.randint(123, 129, (E, H // 32, 2 * I), dtype=torch.uint8, device=device)
        w1_sf_col = (w1_sf_u8[:, 0::2, :].to(torch.int16) | (w1_sf_u8[:, 1::2, :].to(torch.int16) << 8)).contiguous()

        w2 = torch.randint(-128, 128, (E, H, I // 2), dtype=torch.int8, device=device)
        w2_sf_u8 = torch.randint(123, 129, (E, I // 32, H), dtype=torch.uint8, device=device)
        w2_sf_col = (w2_sf_u8[:, 0::2, :].to(torch.int16) | (w2_sf_u8[:, 1::2, :].to(torch.int16) << 8)).contiguous()

        # Prepare offline weights for our TileLang Fused kernel
        w1_int, w1_sf_int = interleave_w1_gate_up(w1, w1_sf_col, block_n=256)
        w1_nz = transform_fp4_weight_nz(w1_int, block_n=256, block_k=256)
        w1_sf_scaled = scale_fp4_weight_sf(w1_sf_int)

        w2_nz = transform_fp4_weight_nz(w2, block_n=256, block_k=256)
        w2_sf_scaled = scale_fp4_weight_sf(w2_sf_col)

        # Allocate buffers
        ref_l1_y = torch.empty((total_m, 2 * I), dtype=torch.bfloat16, device=device)
        ref_l2_y = torch.empty((total_m, H), dtype=torch.bfloat16, device=device)

        tl_l2_x = torch.empty((total_m, I), dtype=torch.float8_e4m3fn, device=device)
        tl_l2_sf = torch.empty((I // 64, total_m), dtype=torch.int16, device=device)
        tl_l2_y = torch.empty((total_m, H), dtype=torch.bfloat16, device=device)

        # Build TileLang kernels (use mm=256, mk=128 for K2 when bm=256 to match optimal L0C throughput)
        k1 = build_fp8_fp4_grouped_gemm1_swiglu_quant(I, H, bm, mm, mk, clamp_val=clamp_val, num_blocks=28)
        k2_mm, k2_mk = (256, 128) if bm == 256 else (mm, mk)
        k2 = build_fp8_fp4_grouped_gemm2(H, I, bm, k2_mm, k2_mk, num_blocks=28)

        def run_ref():
            deep_gemm.m_grouped_fp8_fp4_gemm_nt_contiguous(
                (x, x_sf_col.T), (w1, w1_sf_col.transpose(1, 2)), ref_l1_y, layout, recipe=(1, 1, 32), use_psum_layout=True
            )
            l2_x_pair = ref_swiglu(ref_l1_y, psum_num_tokens_per_expert=layout, topk_weights=topk_w, expert_alignment=align, clamp_value=clamp_val)
            deep_gemm.m_grouped_fp8_fp4_gemm_nt_contiguous(
                l2_x_pair, (w2, w2_sf_col.transpose(1, 2)), ref_l2_y, layout, recipe=(1, 1, 32), use_psum_layout=True
            )

        def run_tl():
            k1(x, w1_nz, x_sf_col, w1_sf_scaled, topk_w, tl_l2_x, tl_l2_sf, layout)
            k2(tl_l2_x, w2_nz, tl_l2_sf, w2_sf_scaled, tl_l2_y, layout)

        # Correctness check
        run_ref()
        run_tl()
        torch.npu.synchronize()

        valid_ref = torch.cat([ref_l2_y[g * padded : g * padded + m_g] for g in range(E)], dim=0)
        valid_tl = torch.cat([tl_l2_y[g * padded : g * padded + m_g] for g in range(E)], dim=0)
        diff = calc_diff(valid_tl, valid_ref)

        # Timing breakdown
        t_ref_g1 = bench_op(lambda: deep_gemm.m_grouped_fp8_fp4_gemm_nt_contiguous(
            (x, x_sf_col.T), (w1, w1_sf_col.transpose(1, 2)), ref_l1_y, layout, recipe=(1, 1, 32), use_psum_layout=True))
        t_ref_sw = bench_op(lambda: ref_swiglu(
            ref_l1_y, psum_num_tokens_per_expert=layout, topk_weights=topk_w, expert_alignment=align, clamp_value=clamp_val))
        l2_x_ref = ref_swiglu(ref_l1_y, psum_num_tokens_per_expert=layout, topk_weights=topk_w, expert_alignment=align, clamp_value=clamp_val)
        t_ref_g2 = bench_op(lambda: deep_gemm.m_grouped_fp8_fp4_gemm_nt_contiguous(
            l2_x_ref, (w2, w2_sf_col.transpose(1, 2)), ref_l2_y, layout, recipe=(1, 1, 32), use_psum_layout=True))
        t_ref_total = bench_op(run_ref)

        t_tl_k1 = bench_op(lambda: k1(x, w1_nz, x_sf_col, w1_sf_scaled, topk_w, tl_l2_x, tl_l2_sf, layout))
        t_tl_k2 = bench_op(lambda: k2(tl_l2_x, w2_nz, tl_l2_sf, w2_sf_scaled, tl_l2_y, layout))
        t_tl_total = bench_op(run_tl)

        flops = 6.0 * H * I * (E * m_g)
        print(f"\n[{name}] diff={diff:.2e}")
        print(f"  DeepGEMM Unfused (G1 + SwiGLU + G2) : {t_ref_total:8.2f} us (G1={t_ref_g1:.1f}, SwiGLU={t_ref_sw:.1f}, G2={t_ref_g2:.1f}) | {flops/t_ref_total/1e6:5.1f} TFLOPS")
        print(f"  TileLang Fused   (G1+SwiGLU + G2)   : {t_tl_total:8.2f} us (K1={t_tl_k1:.1f}, K2={t_tl_k2:.1f}) | {flops/t_tl_total/1e6:5.1f} TFLOPS | speedup={t_ref_total/t_tl_total:.3f}x")
