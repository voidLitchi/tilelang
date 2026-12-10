"""Standalone TileLang Shared Expert FFN (FP8 x FP8) for Ascend 950DT Mega-MoE.

Implements the Shared Expert branch matching `deep_gemm::mega_moe`:
  1. Fused `Shared GEMM1 (FP8 x FP8 Gate+Up) + Clamp + SwiGLU (no route weight) + 1x32 MXFP8 Quant`
     - AIC: Dense MX FP8 x FP8 MAD (L1A/L1B -> L0A/L0B -> L0C), zero AIV0 dequant overhead.
     - AIV1: L0C -> UB (128 Gate + 128 Up BF16) -> FP32 Clamp/SwiGLU -> per-32 UE8M0 MXFP8 Quant -> GM.
  2. `Shared GEMM2 (FP8 x FP8 Down Projection -> BF16)`
     - AIC: Pure Cube MX FP8 x FP8 MAD with direct L0C -> GM BF16 store.

Includes:
  - Exact PyTorch mathematical reference for 1x32 UE8M0 MXFP8 GEMM + SwiGLU + Quant (`calc_diff < 5e-6`).
  - Performance benchmark vs Unfused baseline (TileLang DeepGEMM FP8 GEMM1 + standalone SwiGLU Quant + GEMM2).
"""

import importlib.util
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
from examples.ascend.deepgemm.config import GemmConfig, Major
from examples.ascend.deepgemm.kernels.common import COMPILE_FLAGS, MX_SF_DIVISOR
from examples.ascend.deepgemm.kernels.compute import make_compute
from examples.ascend.deepgemm.kernels.copy import make_gm_to_l1_copy, make_scale_copy


def get_num_aic_cores() -> int:
    return int(torch.npu.get_device_properties(0).cube_core_num)


def interleave_shared_w1_gate_up(w1: torch.Tensor, w1_sf: torch.Tensor, block_n: int = 256):
    """Interleave dense Shared W1 [2*SI, H] (FP8) and W1_sf [H//64, 2*SI] (int16)
    so each block_n=256 tile has 128 Gate columns followed by 128 Up columns.
    """
    two_si, h = w1.shape
    si = two_si // 2
    half_bn = block_n // 2
    assert si % half_bn == 0, f"shared_intermediate_hidden={si} must be divisible by {half_bn}"
    num_n_blocks = si // half_bn

    w1_int = w1.view(2, num_n_blocks, half_bn, h).permute(1, 0, 2, 3).contiguous().view(two_si, h)
    sf_k = w1_sf.shape[0]
    w1_sf_int = w1_sf.view(sf_k, 2, num_n_blocks, half_bn).permute(0, 2, 1, 3).contiguous().view(sf_k, two_si)
    return w1_int, w1_sf_int


@T.macro
def swiglu_quant_shared_ub(ub_gate, ub_up, ub_out_fp8, ub_out_sf, valid_m, clamp_val: float):
    """Fused Shared Linear1 Epilogue in AIV1 UB (no route weight multiplication):
    ub_gate:    (MAD_M, 128) bfloat16
    ub_up:      (MAD_M, 128) bfloat16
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

                g_bf16 = T.simd.vld(ub_gate[r, 0])
                u_bf16 = T.simd.vld(ub_up[r, 0])
                g0_raw, g1_raw = T.simd.vintlv(zero_bf16, g_bf16)
                u0_raw, u1_raw = T.simd.vintlv(zero_bf16, u_bf16)
                g0 = T.reinterpret(g0_raw, "float32x64")
                g1 = T.reinterpret(g1_raw, "float32x64")
                u0 = T.reinterpret(u0_raw, "float32x64")
                u1 = T.reinterpret(u1_raw, "float32x64")

                # Clamp gate above, up on both sides
                g0 = T.simd.vmins(g0, T.float32(clamp_val), mask_f32)
                g1 = T.simd.vmins(g1, T.float32(clamp_val), mask_f32)
                u0 = T.simd.vmaxs(T.simd.vmins(u0, T.float32(clamp_val), mask_f32), T.float32(-clamp_val), mask_f32)
                u1 = T.simd.vmaxs(T.simd.vmins(u1, T.float32(clamp_val), mask_f32), T.float32(-clamp_val), mask_f32)

                # SwiGLU (no route weight): gate / (1 + exp(-gate)) * up
                e0 = T.simd.vadds(T.simd.vexp(T.simd.vsub(zero_f32, g0, mask_f32), mask_f32), T.float32(1.0), mask_f32)
                e1 = T.simd.vadds(T.simd.vexp(T.simd.vsub(zero_f32, g1, mask_f32), mask_f32), T.float32(1.0), mask_f32)
                v0 = T.simd.vmul(T.simd.vdiv(g0, e0, mask_f32), u0, mask_f32)
                v1 = T.simd.vmul(T.simd.vdiv(g1, e1, mask_f32), u1, mask_f32)

                # Pair 0 (cols 0..63)
                abs0 = T.reinterpret(T.simd.vabs(v0, mask_f32), "uint32x64")
                lo0 = T.simd.vdupv(T.simd.vcmax(abs0, mask32_f32))
                hi0 = T.simd.vdupv(T.simd.vcmax(abs0, mask_hi32_f32))
                lo0_e = T.simd.vmins(
                    T.simd.vsub(
                        T.simd.vand(T.simd.vadds(T.simd.vmaxs(lo0, T.uint32(0x38D1B717), mask_f32), T.uint32(0x001FFFFF), mask_f32), exp_mask, mask_f32),
                        sub8_exp,
                        mask_f32,
                    ),
                    T.uint32(0x7F000000),
                    mask_f32,
                )
                hi0_e = T.simd.vmins(
                    T.simd.vsub(
                        T.simd.vand(T.simd.vadds(T.simd.vmaxs(hi0, T.uint32(0x38D1B717), mask_f32), T.uint32(0x001FFFFF), mask_f32), exp_mask, mask_f32),
                        sub8_exp,
                        mask_f32,
                    ),
                    T.uint32(0x7F000000),
                    mask_f32,
                )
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
                lo1_e = T.simd.vmins(
                    T.simd.vsub(
                        T.simd.vand(T.simd.vadds(T.simd.vmaxs(lo1, T.uint32(0x38D1B717), mask_f32), T.uint32(0x001FFFFF), mask_f32), exp_mask, mask_f32),
                        sub8_exp,
                        mask_f32,
                    ),
                    T.uint32(0x7F000000),
                    mask_f32,
                )
                hi1_e = T.simd.vmins(
                    T.simd.vsub(
                        T.simd.vand(T.simd.vadds(T.simd.vmaxs(hi1, T.uint32(0x38D1B717), mask_f32), T.uint32(0x001FFFFF), mask_f32), exp_mask, mask_f32),
                        sub8_exp,
                        mask_f32,
                    ),
                    T.uint32(0x7F000000),
                    mask_f32,
                )
                exp1_bits = T.simd.vsel(lo1_e, hi1_e, mask32_f32)
                inv1 = T.reinterpret(T.simd.vsub(inv_bias, exp1_bits, mask_f32), "float32x64")
                fp8_1 = T.simd.vcvt(T.simd.vmul(v1, inv1, mask_f32), "float8_e4m3fn", mask_f32)
                sf1_u32 = T.simd.vor(T.simd.vshrs(lo1_e, 23, mask_f32), T.simd.vshls(T.simd.vshrs(hi1_e, 23, mask_f32), 8, mask_f32), mask_f32)
                sf1_dup = T.simd.vor(sf1_u32, T.simd.vshls(sf1_u32, 16, mask_f32), mask_f32)
                T.simd.vsts(ub_out_sf[1, m_base * 128], T.reinterpret(sf1_dup, "int16x128"), row_mask, "NORM_B16")

                # Pack 128 FP8 values and store once
                compact, _unused = T.simd.vdintlv(T.reinterpret(fp8_0, "uint16x128"), T.reinterpret(fp8_1, "uint16x128"))
                T.simd.vsts(output_bytes[r, 0], T.simd.vpack(compact), mask_fp8, "NORM_B8")


@tilelang.jit(compile_flags=COMPILE_FLAGS)
def build_shared_gemm1_swiglu_quant(
    shared_intermediate: int,
    hidden: int,
    block_m: int = 256,
    mad_m: int = 128,
    mad_k: int = 256,
    clamp_val: float = 7.0,
    num_blocks: int = 32,
):
    """Fused Shared Linear1: FP8 x FP8 GEMM1 (Gate+Up) + Clamp + SwiGLU + 1x32 MXFP8 Quant."""
    block_n = 256  # 128 Gate + 128 Up
    block_k = 256
    mad_n = 128
    n = 2 * shared_intermediate
    k = hidden

    shape_m = T.dynamic("shape_m")
    shape_sf_k = k // MX_SF_DIVISOR
    shape_sf_out = shared_intermediate // MX_SF_DIVISOR
    sf_k_blocks = min(4, k // block_k)
    sf_pairs_per_chunk = sf_k_blocks * (block_k // MX_SF_DIVISOR)
    num_k_blocks = k // block_k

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
    copy_b = make_gm_to_l1_copy(Major.K, 0)
    copy_sfa = make_scale_copy(0)
    copy_sfb = make_scale_copy(0)
    compute_k_block = make_compute(config, Major.K, Major.K, blockscaled=True, operand_bits=8)

    @T.prim_func
    def kernel(
        gm_a: T.Tensor((shape_m, k), "float8_e4m3fn"),
        gm_b: T.Tensor((n, k), "float8_e4m3fn"),
        gm_sfa: T.Tensor((shape_sf_k, shape_m), "int16"),
        gm_sfb: T.Tensor((shape_sf_k, n), "int16"),
        gm_out_fp8: T.Tensor((shape_m, shared_intermediate), "float8_e4m3fn"),
        gm_out_sf: T.Tensor((shape_sf_out, shape_m), "int16"),
    ):
        with T.MixedKernel(num_blocks) as (block_idx, sid):
            scheduler = T.AscendTileScheduler(
                block_m=block_m,
                block_n=block_n,
                num_cores=num_blocks,
                shape_m=shape_m,
                shape_n=n,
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

            ub_gate = T.alloc_shared((mad_m, 128), "bfloat16")
            ub_up = T.alloc_shared((mad_m, 128), "bfloat16")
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
                    ub_gate: (2, "auto"),
                    ub_up: (2, "auto"),
                    ub_out_fp8: (2, "auto"),
                    ub_out_sf: (2, "auto"),
                }
            )

            T.set_mmad_direction("n")
            scheduler.init(block_idx)
            while scheduler.valid():
                m_idx, n_idx, actual_m, actual_n = scheduler.tile()
                n_block_idx = n_idx // block_n
                for k_block_idx in range(num_k_blocks):
                    k_within_chunk = k_block_idx % sf_k_blocks
                    k_idx = k_block_idx * block_k
                    actual_k = block_k
                    with T.Task():
                        copy_a(gm_a, l1a, m_idx, k_idx, actual_m, actual_k, 0)
                        copy_b(gm_b, l1b, n_idx, k_idx, actual_n, actual_k, 0)
                    if k_within_chunk == 0:
                        sf_pair_idx = k_idx // MX_SF_DIVISOR
                        chunk_sf_pairs = T.min(k - k_idx, sf_k_blocks * block_k) // MX_SF_DIVISOR
                        with T.Task():
                            copy_sfa(gm_sfa, l1_sfa, m_idx, sf_pair_idx, actual_m, chunk_sf_pairs, 0)
                            copy_sfb(gm_sfb, l1_sfb, n_idx, sf_pair_idx, actual_n, chunk_sf_pairs, 0)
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
                                    swiglu_quant_shared_ub(ub_gate, ub_up, ub_out_fp8, ub_out_sf, eff_mad_m, clamp_val)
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
def build_shared_gemm2(
    hidden: int,
    shared_intermediate: int,
    block_m: int = 256,
    mad_m: int = 256,
    mad_k: int = 128,
    num_blocks: int = 32,
):
    """Shared Linear2: Pure Cube FP8 x FP8 Down Projection -> BF16 (direct L0C->GM store)."""
    block_n = 256
    block_k = 256
    mad_n = 128
    n = hidden
    k = shared_intermediate

    shape_m = T.dynamic("shape_m")
    shape_sf_k = k // MX_SF_DIVISOR
    sf_k_blocks = min(4, k // block_k)
    sf_pairs_per_chunk = sf_k_blocks * (block_k // MX_SF_DIVISOR)
    num_k_blocks = k // block_k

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
    copy_b = make_gm_to_l1_copy(Major.K, 0)
    copy_sfa = make_scale_copy(0)
    copy_sfb = make_scale_copy(0)
    compute_k_block = make_compute(config, Major.K, Major.K, blockscaled=True, operand_bits=8)

    @T.prim_func
    def kernel(
        gm_a: T.Tensor((shape_m, k), "float8_e4m3fn"),
        gm_b: T.Tensor((n, k), "float8_e4m3fn"),
        gm_sfa: T.Tensor((shape_sf_k, shape_m), "int16"),
        gm_sfb: T.Tensor((shape_sf_k, n), "int16"),
        gm_d: T.Tensor((shape_m, n), "bfloat16"),
    ):
        with T.MixedKernel(num_blocks) as (block_idx, sid):
            scheduler = T.AscendTileScheduler(
                block_m=block_m,
                block_n=block_n,
                num_cores=num_blocks,
                shape_m=shape_m,
                shape_n=n,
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

            T.annotate_buffer_versions(
                {
                    l1a: 3,
                    l1b: 3,
                    l1_sfa: (4, "write_counter"),
                    l1_sfb: (4, "write_counter"),
                    l0a: 2,
                    l0b: 2,
                }
            )

            T.set_mmad_direction("n")
            scheduler.init(block_idx)
            while scheduler.valid():
                m_idx, n_idx, actual_m, actual_n = scheduler.tile()
                for k_block_idx in range(num_k_blocks):
                    k_within_chunk = k_block_idx % sf_k_blocks
                    k_idx = k_block_idx * block_k
                    actual_k = block_k
                    with T.Task():
                        copy_a(gm_a, l1a, m_idx, k_idx, actual_m, actual_k, 0)
                        copy_b(gm_b, l1b, n_idx, k_idx, actual_n, actual_k, 0)
                    if k_within_chunk == 0:
                        sf_pair_idx = k_idx // MX_SF_DIVISOR
                        chunk_sf_pairs = T.min(k - k_idx, sf_k_blocks * block_k) // MX_SF_DIVISOR
                        with T.Task():
                            copy_sfa(gm_sfa, l1_sfa, m_idx, sf_pair_idx, actual_m, chunk_sf_pairs, 0)
                            copy_sfb(gm_sfb, l1_sfb, n_idx, sf_pair_idx, actual_n, chunk_sf_pairs, 0)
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


def unpack_col_sf_to_f32(sf_col: torch.Tensor) -> torch.Tensor:
    """Unpack col-major packed int16 UE8M0 SF [K//64, M] -> [M, K//32] float32 power-of-2 scales."""
    sf_u8 = sf_col.contiguous().view(torch.uint8)  # [K//64, M*2] -> reshape
    sf_k_half, m = sf_col.shape
    lo = (sf_col & 0xFF).to(torch.int32)
    hi = ((sf_col >> 8) & 0xFF).to(torch.int32)
    exp = torch.stack([lo, hi], dim=1).reshape(sf_k_half * 2, m).T.contiguous()  # [M, K//32]
    bits = (exp << 23).to(torch.int32)
    return bits.view(torch.float32)


def ref_mxfp8_matmul(a_fp8: torch.Tensor, a_sf_col: torch.Tensor, b_fp8: torch.Tensor, b_sf_col: torch.Tensor) -> torch.Tensor:
    """Exact PyTorch FP32 reference for 1x32 MXFP8 matmul: (M, K) @ (N, K).T -> (M, N) bfloat16."""
    m, k = a_fp8.shape
    n = b_fp8.shape[0]
    a_scale = unpack_col_sf_to_f32(a_sf_col).unsqueeze(-1)  # [M, K//32, 1]
    b_scale = unpack_col_sf_to_f32(b_sf_col).unsqueeze(-1)  # [N, K//32, 1]
    a_f32 = (a_fp8.to(torch.float32).view(m, k // 32, 32) * a_scale).view(m, k)
    b_f32 = (b_fp8.to(torch.float32).view(n, k // 32, 32) * b_scale).view(n, k)
    return (a_f32 @ b_f32.T).to(torch.bfloat16)


def ref_shared_swiglu_quant_torch(l1_y_bf16: torch.Tensor, clamp_val: float = 7.0):
    """Exact PyTorch reference for Shared Clamp + SwiGLU (no route weight) + 1x32 MXFP8 quant."""
    t, two_si = l1_y_bf16.shape
    si = two_si // 2
    gate = l1_y_bf16[:, :si].to(torch.float32).clamp(max=clamp_val)
    up = l1_y_bf16[:, si:].to(torch.float32).clamp(min=-clamp_val, max=clamp_val)
    act = (gate / (1.0 + torch.exp(-gate))) * up  # [T, SI]

    # 1x32 UE8M0 quantization matching hardware bit logic
    act_blk = act.view(t, si // 32, 32)
    amax = act_blk.abs().amax(dim=-1)  # [T, SI//32]
    amax_u32 = amax.clamp(min=1e-4).view(torch.int32)
    exp_bits = (((amax_u32 + 0x001FFFFF) & 0x7F800000) - 0x04000000).clamp(max=0x7F000000)
    inv_scale = (0x7F000000 - exp_bits).to(torch.int32).view(torch.float32)
    q_fp8 = (act_blk * inv_scale.unsqueeze(-1)).to(torch.float8_e4m3fn).view(t, si)

    sf_u8 = (exp_bits >> 23).to(torch.uint8).T.contiguous()  # [SI//32, T]
    sf_col = (sf_u8[0::2].to(torch.int16) | (sf_u8[1::2].to(torch.int16) << 8)).contiguous()
    return q_fp8, sf_col


def load_ref_swiglu():
    ops_dir = Path("/home/dyw/DeepGEMM-Ascend/third-party/tilelang_ops")
    spec = importlib.util.spec_from_file_location(
        "tilelang_ops", ops_dir / "swiglu_apply_weight_to_fp8.py", submodule_search_locations=[str(ops_dir)]
    )
    mod = importlib.util.module_from_spec(spec)
    sys.modules["tilelang_ops"] = mod
    spec.loader.exec_module(mod)
    return mod.swiglu_apply_weight_to_fp8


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


if __name__ == "__main__":
    device = torch.device("npu:0")
    torch.npu.set_device(device)
    tilelang.set_log_level("ERROR")
    num_cores = get_num_aic_cores()
    ref_swiglu_kernel = load_ref_swiglu()

    configs = [
        ("T=256,  H=5120, SI=2304", 256,  5120, 2304, 128, 128, 256),
        ("T=4096, H=5120, SI=2304", 4096, 5120, 2304, 256, 128, 256),
        ("T=256,  H=7168, SI=3072", 256,  7168, 3072, 128, 128, 256),
        ("T=4096, H=7168, SI=3072", 4096, 7168, 3072, 256, 128, 256),
    ]
    clamp_val = 7.0

    print(f"=== Standalone Shared Expert FFN (FP8 x FP8) on Ascend950DT ({num_cores} AIC) ===")
    for name, T_tok, H, SI, bm, mm, mk in configs:
        torch.npu.manual_seed(42)
        x = (torch.randn((T_tok, H), dtype=torch.bfloat16, device=device) * 2).to(torch.float8_e4m3fn)
        x_sf_u8 = torch.randint(123, 130, (H // 32, T_tok), dtype=torch.uint8, device=device)
        x_sf_col = (x_sf_u8[0::2].to(torch.int16) | (x_sf_u8[1::2].to(torch.int16) << 8)).contiguous()

        w1 = (torch.randn((2 * SI, H), dtype=torch.bfloat16, device=device) * 2).to(torch.float8_e4m3fn)
        w1_sf_u8 = torch.randint(123, 129, (H // 32, 2 * SI), dtype=torch.uint8, device=device)
        w1_sf_col = (w1_sf_u8[0::2].to(torch.int16) | (w1_sf_u8[1::2].to(torch.int16) << 8)).contiguous()
        w1_int, w1_sf_int = interleave_shared_w1_gate_up(w1, w1_sf_col, block_n=256)

        w2 = (torch.randn((H, SI), dtype=torch.bfloat16, device=device) * 2).to(torch.float8_e4m3fn)
        w2_sf_u8 = torch.randint(123, 129, (SI // 32, H), dtype=torch.uint8, device=device)
        w2_sf_col = (w2_sf_u8[0::2].to(torch.int16) | (w2_sf_u8[1::2].to(torch.int16) << 8)).contiguous()

        # Fused TileLang Shared FFN (K1: GEMM1+SwiGLU+Quant, K2: GEMM2)
        k1_fused = build_shared_gemm1_swiglu_quant(SI, H, bm, mm, mk, clamp_val=clamp_val, num_blocks=num_cores)
        k2_mm, k2_mk = (256, 128) if bm == 256 else (mm, mk)
        k2_fused = build_shared_gemm2(H, SI, bm, k2_mm, k2_mk, num_blocks=num_cores)

        tl_mid_x = torch.empty((T_tok, SI), dtype=torch.float8_e4m3fn, device=device)
        tl_mid_sf = torch.empty((SI // 64, T_tok), dtype=torch.int16, device=device)
        tl_out = torch.empty((T_tok, H), dtype=torch.bfloat16, device=device)

        # Unfused Baseline (Pure Cube Dense FP8 GEMM1 + standalone SwiGLU + GEMM2)
        unfused_g1 = build_shared_gemm2(2 * SI, H, bm, k2_mm, k2_mk, num_blocks=num_cores)
        unfused_l1_y = torch.empty((T_tok, 2 * SI), dtype=torch.bfloat16, device=device)
        unfused_out = torch.empty((T_tok, H), dtype=torch.bfloat16, device=device)
        ones_w = torch.ones((T_tok,), dtype=torch.float32, device=device)

        def run_fused():
            k1_fused(x, w1_int, x_sf_col, w1_sf_int, tl_mid_x, tl_mid_sf)
            k2_fused(tl_mid_x, w2, tl_mid_sf, w2_sf_col, tl_out)

        def run_unfused():
            unfused_g1(x, w1, x_sf_col, w1_sf_col, unfused_l1_y)
            mid_x, mid_sf_t = ref_swiglu_kernel(unfused_l1_y, topk_weights=ones_w, clamp_value=clamp_val)
            k2_fused(mid_x, w2, mid_sf_t.T.contiguous(), w2_sf_col, unfused_out)

        # Accuracy verification vs PyTorch mathematical reference & vs Unfused NPU baseline
        run_fused()
        run_unfused()
        torch.npu.synchronize()

        ref_l1 = ref_mxfp8_matmul(x, x_sf_col, w1, w1_sf_col)
        ref_mid_x, ref_mid_sf = ref_shared_swiglu_quant_torch(ref_l1, clamp_val=clamp_val)
        ref_out = ref_mxfp8_matmul(ref_mid_x, ref_mid_sf, w2, w2_sf_col)

        diff_vs_torch = calc_diff(tl_out, ref_out)
        diff_vs_unfused = calc_diff(tl_out, unfused_out)

        t_k1 = bench_op(lambda: k1_fused(x, w1_int, x_sf_col, w1_sf_int, tl_mid_x, tl_mid_sf))
        t_k2 = bench_op(lambda: k2_fused(tl_mid_x, w2, tl_mid_sf, w2_sf_col, tl_out))
        t_fused = bench_op(run_fused)

        t_u_g1 = bench_op(lambda: unfused_g1(x, w1, x_sf_col, w1_sf_col, unfused_l1_y))
        t_u_sw = bench_op(lambda: ref_swiglu_kernel(unfused_l1_y, topk_weights=ones_w, clamp_value=clamp_val))
        t_unfused = bench_op(run_unfused)

        flops = 6.0 * T_tok * H * SI
        print(f"\n[{name}] diff_vs_torch={diff_vs_torch:.2e} | diff_vs_unfused={diff_vs_unfused:.2e}")
        print(f"  Unfused (G1 + SwiGLU + G2) : {t_unfused:8.2f} us (G1={t_u_g1:.1f}, SwiGLU={t_u_sw:.1f}, G2={t_k2:.1f}) | {flops/t_unfused/1e6:5.1f} TFLOPS")
        print(f"  Fused   (K1[G1+Sw] + K2)   : {t_fused:8.2f} us (K1={t_k1:.1f}, K2={t_k2:.1f}) | {flops/t_fused/1e6:5.1f} TFLOPS | speedup={t_unfused/t_fused:.3f}x")
