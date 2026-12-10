import os
import sys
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


def transform_fp4_weight_nz(w: torch.Tensor, block_n: int = 256, block_k: int = 256) -> torch.Tensor:
    """Transform packed FP4 weight [E, N, K//2] (int8) into per-(block_n, block_k) NZ tiles:
    [E, N//block_n, K//block_k, block_n * block_k // 2] where each tile is [block_k//32, block_n, 16] bytes.
    """
    E, N, half_K = w.shape
    K = half_K * 2
    assert N % block_n == 0 and K % block_k == 0
    # [E, N//block_n, block_n, K//block_k, block_k//32, 16]
    w_view = w.view(E, N // block_n, block_n, K // block_k, block_k // 32, 16)
    # -> [E, N//block_n, K//block_k, block_k//32, block_n, 16]
    w_nz = w_view.permute(0, 1, 3, 4, 2, 5).contiguous()
    return w_nz.view(E, N // block_n, K // block_k, block_n * (block_k // 2))


@T.macro
def dequant_fp4_to_fp8_ub(ub_fp4, ub_fp8, num_bytes: int):
    """Expand packed FP4 (int8) in ub_fp4 to 1/64-scaled FP8 (float8_e4m3fn) in ub_fp8, preserving NZ order."""
    with T.SimdVF():
        mask_b8 = T.simd.pset(8)
        shift_left = T.reinterpret(T.simd.vdup(T.uint16(4), "uint16"), "int8x256")
        shift_right = T.simd.vdup(T.int8(2), "int8")
        fp8_mask = T.simd.vdup(T.int8(-100), "int8")  # 0x9c as signed int8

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


@tilelang.jit(compile_flags=COMPILE_FLAGS)
def build_fp8_fp4_m_grouped_gemm(n: int, k: int, block_m: int, block_n: int, block_k: int, mad_m: int, mad_n: int, mad_k: int, num_blocks: int = 28):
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

            # AIV0 UB buffers for FP4 NZ -> FP8 NZ weight dequantization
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
                    # AIV0 dequants packed FP4 NZ -> FP8 NZ and pushes directly to AIC L1B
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


if __name__ == "__main__":
    cases = [
        ("GEMM1 T=256  (H=5120,2I=4608)", 48, 32, 4608, 5120, 128, 256, 256, 128, 128, 256),
        ("GEMM2 T=256  (H=5120, I=2304)", 48, 32, 5120, 2304, 128, 256, 256, 128, 128, 256),
        ("GEMM1 T=4096 (H=5120,2I=4608)", 48, 512, 4608, 5120, 256, 256, 256, 256, 128, 128),
        ("GEMM2 T=4096 (H=5120, I=2304)", 48, 512, 5120, 2304, 256, 256, 256, 256, 128, 128),
    ]
    for name, E, m_g, N, K, bm, bn, bk, mm, mn, mk in cases:
        align = 256
        padded = ((m_g + align - 1) // align) * align
        total_m = E * padded
        layout = torch.tensor([g * padded + m_g for g in range(E)], dtype=torch.int32, device=device)

        a = (torch.randn((total_m, K), dtype=torch.bfloat16, device=device) * 4).to(torch.float8_e4m3fn)
        sfa_col = torch.full((K // 64, total_m), 0x7F7F, dtype=torch.int16, device=device)
        b = torch.randint(-128, 128, (E, N, K // 2), dtype=torch.int8, device=device)
        b_nz = transform_fp4_weight_nz(b, block_n=bn, block_k=bk)
        sfb_col = torch.full((E, K // 64, N), 0x7F7F, dtype=torch.int16, device=device)
        sfb_col_scaled = scale_fp4_weight_sf(sfb_col)

        d_dg = torch.empty((total_m, N), dtype=torch.bfloat16, device=device)
        d_tl = torch.empty((total_m, N), dtype=torch.bfloat16, device=device)

        # Reference: DeepGEMM-Ascend FP8xFP4
        t_dg = bench_op(lambda: deep_gemm.m_grouped_fp8_fp4_gemm_nt_contiguous(
            (a, sfa_col.T), (b, sfb_col.transpose(1, 2)), d_dg, layout, recipe=(1, 1, 32), use_psum_layout=True))

        # Our TileLang FP8xFP4 GroupedGEMM (with offline NZ + bit-shift dequant)
        tl_kernel = build_fp8_fp4_m_grouped_gemm(N, K, bm, bn, bk, mm, mn, mk, num_blocks=28)
        t_tl = bench_op(lambda: tl_kernel(a, b_nz, sfa_col, sfb_col_scaled, d_tl, layout))

        # Verify numerical accuracy on valid rows of first 4 groups
        max_diff = 0.0
        rel_err = 0.0
        for g in range(min(E, 4)):
            r0, r1 = g * padded, g * padded + m_g
            diff = (d_dg[r0:r1].float() - d_tl[r0:r1].float()).abs().max().item()
            denom = d_dg[r0:r1].float().abs().max().item() + 1e-6
            max_diff = max(max_diff, diff)
            rel_err = max(rel_err, diff / denom)

        flops = 2.0 * E * m_g * N * K
        print(f"\n[{name}]")
        print(f"  DeepGEMM-Ascend FP8xFP4 : {t_dg:8.2f} us | {flops/t_dg/1e6:6.1f} TFLOPS")
        print(f"  TileLang Opt    FP8xFP4 : {t_tl:8.2f} us | {flops/t_tl/1e6:6.1f} TFLOPS | ratio(TL/DG)={t_tl/t_dg:.3f}x | max_diff={max_diff:.4f} (rel={rel_err:.2e})")
