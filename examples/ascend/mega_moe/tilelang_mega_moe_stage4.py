"""Stage 4 Single Persistent Manual-Schedule TileLang Mega-MoE (`1:1` AscendC Parity).

Replaces Z3 auto-schedule with explicit manual-schedule TileLang (`tl.enable_auto_schedule=False`)
combining:
  - 100% TileLang manual-schedule `T.Cube()` persistent AIC pipeline:
      * Full 512 KiB L1 (`3x64K l1a`, `3x64K l1b` shared between Shared/Routed, `4x16K l1_sfa`, `4x16K l1_sfb`)
      * Zero wave barriers (interleaved `take_linear_task` with 1-wave Linear1 lookahead across 2 locality domains)
      * Weight & SF prefetch BEFORE `wait_for_block(kDispatched / kLinear1Ready)`
      * Native Row-Major (`Major::K`) SF DMA (`dn2nz`, ZERO SF transpose!) for Linear1
      * Native `T.gemm_blockscaled` (`MAD_M=256, MAD_K=128, MAD_N=128`) with hardware `unit_flag_ctrl`
      * Direct `L0C -> AIV1 UB` (`sub_blockid=1`) for Linear1 and `L0C -> GM` (`NORMAL_FV`) for Linear2
      * Unified 48-block ring buffer (`routed.l1_acts`, `routed.l2_acts`, `routed.output`)
  - 100% TileLang `T.SimdVF` AIV0 FP4->FP8 NZ weight dequantization + 512-thread SIMT metadata builder +
    early streaming Combine Reduce + RMSNorm interleaved after every K-block.
  - 100% TileLang `T.SimdVF` AIV1 in-place SwiGLU + topk_w + 1x32 MXFP8 Quant (`kWriteThroughShare` mode 12) +
    non-blocking unified event loop (Dispatch Pull, Combine Push, 4-shard hardware MTE3 atomic progress,
    16-block streaming `combine_ready_prefix`, early + final streaming Combine Reduce + RMSNorm).
"""

from dataclasses import dataclass
from pathlib import Path
import sys
import torch
import torch_npu

_THIS_DIR = Path(__file__).resolve().parent
if len(_THIS_DIR.parents) >= 3:
    _REPO_ROOT = _THIS_DIR.parents[2]
    if (_REPO_ROOT / "tilelang").is_dir() and str(_REPO_ROOT) not in sys.path:
        sys.path.append(str(_REPO_ROOT))
if str(_THIS_DIR / "standalone_ops") not in sys.path:
    sys.path.insert(0, str(_THIS_DIR / "standalone_ops"))

import tilelang
import tilelang.ascend.language as T
from examples.ascend.deepgemm.kernels.common import COMPILE_FLAGS

STAGE4_COMM_PATH = Path(__file__).resolve().parent / "standalone_ops" / "mega_moe_stage4_comm.hpp"
STAGE4_COMM_SRC = STAGE4_COMM_PATH.read_text(encoding="utf-8")

BLOCK_M = 256
BLOCK_N = 256
BLOCK_K = 256
STORE_BLOCK_M = 128
MX_SF_DIVISOR = 64
K_NUM_COMPLETION_M_BLOCKS = 16
K_NUM_PROGRESS_SHARDS = 4
K_NUM_MAX_RANKS = 256
K_NUM_MAX_EXPERTS = 1024
K_L2_SECTOR_BYTES = 128
K_BUF_ALIGN_BYTES = 512
K_NUM_AI_CORES = 32
K_NUM_FAST_SRC_SLOTS = K_NUM_COMPLETION_M_BLOCKS * BLOCK_M


def _cdiv(a: int, b: int) -> int:
    return (a + b - 1) // b


def _aligned(a: int, b: int) -> int:
    return ((a + b - 1) // b) * b


@dataclass
class Stage4WorkspaceLayout:
    """Exact Python mirror of `tl_mega_s4::Workspace` byte offsets."""

    num_ranks: int
    num_experts: int
    num_shared_experts: int
    num_max_tokens_per_rank: int
    num_topk: int
    hidden: int
    intermediate_hidden: int

    def __post_init__(self):
        self.shared_intermediate_hidden = self.num_shared_experts * self.intermediate_hidden
        self.num_input_sf_pairs = self.hidden // MX_SF_DIVISOR
        self.num_src_slots_per_expert = _aligned(self.num_max_tokens_per_rank * self.num_topk, K_L2_SECTOR_BYTES // 8)
        self.num_src_indices = self.num_experts * self.num_src_slots_per_expert
        self.num_padded_shared_rows = _aligned(self.num_max_tokens_per_rank, BLOCK_M)
        self.num_max_shared_m_blocks = _cdiv(self.num_max_tokens_per_rank, BLOCK_M) if self.num_shared_experts > 0 else 0

        normal_blocks = _cdiv(self.num_ranks * self.num_max_tokens_per_rank * self.num_topk, BLOCK_M)
        ll_tokens = min(self.num_max_tokens_per_rank, K_NUM_FAST_SRC_SLOTS)
        ll_blocks = _cdiv(self.num_ranks * ll_tokens * self.num_topk, BLOCK_M // 2)
        self.num_max_m_blocks = max(normal_blocks, ll_blocks) + self.num_experts // self.num_ranks
        self.num_full_pool_rows = self.num_max_m_blocks * BLOCK_M

        num_compute_blocks = (
            1
            + _cdiv(K_NUM_AI_CORES, self.hidden // BLOCK_N)
            + _cdiv(3 * K_NUM_AI_CORES, self.intermediate_hidden // (BLOCK_N // 2))
        )
        ring_blks = _aligned(num_compute_blocks + 2 * K_NUM_COMPLETION_M_BLOCKS, K_NUM_COMPLETION_M_BLOCKS)
        self.num_ring_blocks = min(self.num_max_m_blocks, ring_blks)
        self.num_ring_rows = self.num_ring_blocks * BLOCK_M
        self.num_max_progress_blocks = self.num_max_shared_m_blocks + self.num_max_m_blocks

        self.src_m_end_ub_stride = _aligned(self.num_ranks, 32 // 4)
        self.src_m_end_gm_stride = _aligned(self.src_m_end_ub_stride, K_L2_SECTOR_BYTES // 4)

        off = 0

        def alloc(num_elems: int, stride_bytes: int, align_bytes: int | None = None) -> int:
            nonlocal off
            al = stride_bytes if align_bytes is None else align_bytes
            start = _aligned(off, al)
            off = start + num_elems * stride_bytes
            return start

        self.off_dispatch_epoch = alloc(1, K_L2_SECTOR_BYTES)
        self.off_retired = alloc(1, K_L2_SECTOR_BYTES)
        self.off_combine_ready_prefix = alloc(K_NUM_MAX_RANKS, K_L2_SECTOR_BYTES)
        self.off_expert_recv_count = alloc(K_NUM_MAX_EXPERTS, 4)
        self.off_expert_recv_stats = alloc(K_NUM_MAX_EXPERTS, 4)
        self.off_fast_src_metadata = alloc(K_NUM_MAX_EXPERTS * K_NUM_FAST_SRC_SLOTS, 8, K_BUF_ALIGN_BYTES)
        self.off_routed_m_block_count = alloc(1, 4, K_L2_SECTOR_BYTES)

        self.off_progress_blocks = alloc(4 * self.num_max_progress_blocks * K_NUM_PROGRESS_SHARDS, K_L2_SECTOR_BYTES)
        self.off_progress_num_issued = alloc(K_NUM_AI_CORES, K_L2_SECTOR_BYTES)
        self.off_progress_metadata_ready = alloc(K_NUM_AI_CORES, K_L2_SECTOR_BYTES)

        self.off_expert_src_m_end = alloc((self.num_experts // self.num_ranks) * self.src_m_end_gm_stride, 4, K_BUF_ALIGN_BYTES)
        self.off_expert_src_m_stride = alloc(self.num_experts // self.num_ranks, 4, K_L2_SECTOR_BYTES)
        self.off_src_token_metadata = alloc(self.num_src_indices, 8, K_BUF_ALIGN_BYTES)
        self.off_expert_token_topk_idx = alloc(self.num_src_indices, 4, K_BUF_ALIGN_BYTES)

        # input
        self.off_input_x = alloc(self.num_max_tokens_per_rank * self.hidden, 1, K_BUF_ALIGN_BYTES)
        self.off_input_x_sf = alloc(self.num_max_tokens_per_rank * _cdiv(self.hidden, MX_SF_DIVISOR), 2, K_BUF_ALIGN_BYTES)
        self.off_input_topk_idx = alloc(self.num_max_tokens_per_rank * self.num_topk, 8, K_BUF_ALIGN_BYTES)
        self.off_input_topk_w = alloc(self.num_max_tokens_per_rank * self.num_topk, 4, K_BUF_ALIGN_BYTES)

        # routed
        self.off_routed_l1_x = alloc(self.num_ring_rows * self.hidden, 1, K_BUF_ALIGN_BYTES)
        self.off_routed_l1_sf = alloc(self.num_ring_rows * _cdiv(self.hidden, MX_SF_DIVISOR), 2, K_BUF_ALIGN_BYTES)
        self.off_routed_topk_w = alloc(self.num_full_pool_rows, 4, K_BUF_ALIGN_BYTES)
        self.off_routed_src_meta = alloc(self.num_full_pool_rows, 4, K_BUF_ALIGN_BYTES)
        self.off_routed_l2_x = alloc(self.num_ring_rows * self.intermediate_hidden, 1, K_BUF_ALIGN_BYTES)
        self.off_routed_l2_sf = alloc(self.num_ring_rows * _cdiv(self.intermediate_hidden, MX_SF_DIVISOR), 2, K_BUF_ALIGN_BYTES)
        self.off_routed_out = alloc(self.num_ring_rows * self.hidden, 2, K_BUF_ALIGN_BYTES)

        # combine_input: (K + has_shared, max_T, H) BF16
        self.num_combine_slots = self.num_topk + (1 if self.num_shared_experts > 0 else 0)
        self.off_combine_input = alloc(self.num_combine_slots * self.num_max_tokens_per_rank * self.hidden, 2, K_BUF_ALIGN_BYTES)

        # shared_l2_acts
        sh_rows = self.num_padded_shared_rows if self.num_shared_experts > 0 else 0
        self.off_shared_l2_x = alloc(sh_rows * self.shared_intermediate_hidden, 1, K_BUF_ALIGN_BYTES)
        self.off_shared_l2_sf = alloc(sh_rows * _cdiv(self.shared_intermediate_hidden, MX_SF_DIVISOR), 2, K_BUF_ALIGN_BYTES)

        self.off_token_dst_meta = alloc(self.num_max_tokens_per_rank * self.num_topk, 4, K_BUF_ALIGN_BYTES)
        self.num_aligned_bytes = _aligned(off, 2 * 1024 * 1024)

    def slice_views(self, buf_u8: torch.Tensor) -> dict[str, torch.Tensor]:
        """Return zero-copy PyTorch views into the single symmetric workspace buffer."""
        assert buf_u8.dtype == torch.uint8 and buf_u8.numel() >= self.num_aligned_bytes

        def view(offset: int, shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
            elem_bytes = torch.empty((), dtype=dtype).element_size()
            nbytes = elem_bytes
            for d in shape:
                nbytes *= d
            return buf_u8[offset : offset + nbytes].view(dtype).view(*shape)

        sf_h = self.hidden // MX_SF_DIVISOR
        sf_i = self.intermediate_hidden // MX_SF_DIVISOR
        sf_si = self.shared_intermediate_hidden // MX_SF_DIVISOR if self.num_shared_experts > 0 else 1
        comb_in = view(self.off_combine_input, (self.num_combine_slots, self.num_max_tokens_per_rank, self.hidden), torch.bfloat16)
        sh_out = comb_in[self.num_topk] if self.num_shared_experts > 0 else comb_in[0]
        return {
            "buf_u8": buf_u8,
            "in_x": view(self.off_input_x, (self.num_max_tokens_per_rank, self.hidden), torch.float8_e4m3fn),
            "in_x_sf": view(self.off_input_x_sf, (self.num_max_tokens_per_rank, sf_h), torch.uint16),
            "topk_idx": view(self.off_input_topk_idx, (self.num_max_tokens_per_rank, self.num_topk), torch.int64),
            "topk_weights": view(self.off_input_topk_w, (self.num_max_tokens_per_rank, self.num_topk), torch.float32),
            "r_l1_x": view(self.off_routed_l1_x, (self.num_ring_rows, self.hidden), torch.float8_e4m3fn),
            "r_l1_sf": view(self.off_routed_l1_sf, (self.num_ring_rows, sf_h), torch.uint16),
            "r_l2_x": view(self.off_routed_l2_x, (self.num_ring_rows, self.intermediate_hidden), torch.float8_e4m3fn),
            "r_l2_sf": view(self.off_routed_l2_sf, (self.num_ring_blocks, sf_i, BLOCK_M), torch.uint16),
            "r_out": view(self.off_routed_out, (self.num_ring_rows, self.hidden), torch.bfloat16),
            "sh_l2_x": view(
                self.off_shared_l2_x,
                (max(self.num_padded_shared_rows, BLOCK_M), max(self.shared_intermediate_hidden, 128)),
                torch.float8_e4m3fn,
            )
            if self.num_shared_experts > 0
            else view(self.off_routed_l2_x, (BLOCK_M, self.intermediate_hidden), torch.float8_e4m3fn),
            "sh_l2_sf": view(
                self.off_shared_l2_sf,
                (max(self.num_max_shared_m_blocks, 1), sf_si, BLOCK_M),
                torch.uint16,
            )
            if self.num_shared_experts > 0
            else view(self.off_routed_l2_sf, (1, sf_i, BLOCK_M), torch.uint16),
            "comb_in": comb_in,
            "sh_out": sh_out,
            "expert_recv_stats": view(
                self.off_expert_recv_stats, (self.num_ranks, self.num_experts // self.num_ranks), torch.int32
            ),
        }


def _interleave_w(t: torch.Tensor) -> torch.Tensor:
    dtype = t.dtype
    if dtype == torch.float8_e4m3fn:
        t = t.view(torch.uint8)
    *batch, n, k = t.shape
    half = n // 2
    gran = BLOCK_N // 2
    num_n_blocks = half // gran
    gate = t[..., :half, :].reshape(*batch, num_n_blocks, gran, k)
    up = t[..., half:, :].reshape(*batch, num_n_blocks, gran, k)
    return torch.stack((gate, up), dim=-3).reshape(*batch, num_n_blocks, BLOCK_N, k).view(dtype)


def _reshape_w(t: torch.Tensor) -> torch.Tensor:
    *batch, n, k = t.shape
    return t.reshape(*batch, n // BLOCK_N, BLOCK_N, k)


def _to_nz(t: torch.Tensor) -> torch.Tensor:
    shape = t.shape
    num_packed_cols = 16 if t.dtype == torch.int8 else 32
    blocks = t.view(torch.uint8).reshape(*shape[:-2], shape[-2], shape[-1] // num_packed_cols, num_packed_cols)
    return blocks.transpose(-3, -2).contiguous().view(shape).view(t.dtype)


def _scale_fp4_sf(sf: torch.Tensor) -> torch.Tensor:
    exp = sf.view(torch.uint8)
    exp = torch.where(exp == 255, exp, exp + 6)
    return exp.contiguous().view(torch.uint16)


def transform_weights_stage4(
    l1_weights: tuple[torch.Tensor, torch.Tensor],
    l2_weights: tuple[torch.Tensor, torch.Tensor],
):
    """Pure-PyTorch 1:1 equivalent of `deep_gemm.transform_weights_for_mega_moe`."""
    l1_w, l1_sf = l1_weights
    l2_w, l2_sf = l2_weights
    l1_w_t = _to_nz(_interleave_w(l1_w))
    l1_sf_t = _interleave_w(l1_sf).transpose(-1, -2).contiguous()
    l2_w_t = _to_nz(_reshape_w(l2_w))
    l2_sf_t = _reshape_w(l2_sf).transpose(-1, -2).contiguous()
    if l1_w.dtype == torch.int8:
        l1_sf_t = _scale_fp4_sf(l1_sf_t)
        l2_sf_t = _scale_fp4_sf(l2_sf_t)
    else:
        l1_sf_t = l1_sf_t.view(torch.uint16)
        l2_sf_t = l2_sf_t.view(torch.uint16)
    return (l1_w_t, l1_sf_t), (l2_w_t, l2_sf_t)


# ===========================================================================
# TileLang Vector SIMD Compute Macros (AIV0 Dequant + AIV1 In-Place SwiGLU+Quant)
# ===========================================================================


@T.macro
def tl_s4_dequant_fp4_to_fp8_ub(ub_fp4_i8, slot_idx, ub_nz, nz_idx, num_nz_stages: int, num_bytes: int):
    """Expand packed FP4 to 1/64-scaled FP8 NZ."""
    with T.SimdVF():
        mask_b8 = T.simd.pset(8)
        shift_left = T.reinterpret(T.simd.vdup(T.uint16(4), "uint16"), "int8x256")
        shift_right = T.simd.vdup(T.int8(2), "int8")
        fp8_mask = T.simd.vdup(T.int8(-100), "int8")  # 0x9c

        dst_flat = T.view(ub_nz, (num_nz_stages, num_bytes * 2), dtype="int8")

        src_ptr = T.simd.make_ubuf_ptr(T.access_ptr(ub_fp4_i8[slot_idx, 0], "r", extent=num_bytes), "int8")
        for blk in T.serial(num_bytes // 1024):
            for vec in T.unroll(8):
                # Load 128 packed bytes and duplicate each into the two nibble lanes.
                packed, src_ptr = T.simd.vld(src_ptr, dist="US_B8", post_inc=128)
                shifted = T.simd.vshr(T.simd.vshl(packed, shift_left, mask_b8), shift_right, mask_b8)
                fp8 = T.simd.vand(shifted, fp8_mask, mask_b8)
                T.simd.vsts(dst_flat[nz_idx, blk * 2048 + vec * 256], fp8, mask_b8, dist="NORM_B8")


@T.macro
def tl_s4_swiglu_quant_inplace_ub(ub_accum, stage_idx, ub_rw_f32, ub_sf_i16, valid_m, clamp_val, apply_weight: bool):
    """In-place SwiGLU + optional route_weight + 1x32 MXFP8 Quant directly inside `ub_accum[stage_idx]` (128, 256) BF16.

    Deduplicated 1x exponent rounding per SF pair + 2-row unrolled vector loop (hides vexp/vdiv latency).
    """
    with T.SimdVF():
        out_bytes = T.view(ub_accum, (2, 512, 128), dtype="uint8")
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
        hi_idx_u32 = T.simd.vadds(T.reinterpret(T.simd.vci(0, "int32"), "uint32x64"), T.uint32(32), mask32_f32)

        for row in T.serial(valid_m):
            row_mask = T.simd.vcmps(indices, T.uint16(row), mask16, op="eq")

            g_bf16 = T.simd.vld(ub_accum[stage_idx, row, 0])
            u_bf16 = T.simd.vld(ub_accum[stage_idx, row, 128])
            g0_raw, g1_raw = T.simd.vintlv(zero_bf16, g_bf16)
            u0_raw, u1_raw = T.simd.vintlv(zero_bf16, u_bf16)
            g0 = T.simd.vmins(T.reinterpret(g0_raw, "float32x64"), clamp_val, mask_f32)
            g1 = T.simd.vmins(T.reinterpret(g1_raw, "float32x64"), clamp_val, mask_f32)
            u0 = T.simd.vmaxs(T.simd.vmins(T.reinterpret(u0_raw, "float32x64"), clamp_val, mask_f32), -clamp_val, mask_f32)
            u1 = T.simd.vmaxs(T.simd.vmins(T.reinterpret(u1_raw, "float32x64"), clamp_val, mask_f32), -clamp_val, mask_f32)

            e0 = T.simd.vadds(T.simd.vexp(T.simd.vsub(zero_f32, g0, mask_f32), mask_f32), T.float32(1.0), mask_f32)
            e1 = T.simd.vadds(T.simd.vexp(T.simd.vsub(zero_f32, g1, mask_f32), mask_f32), T.float32(1.0), mask_f32)
            if apply_weight:
                w_vec = T.simd.vld(ub_rw_f32[row], "BRC_B32")
                v0 = T.simd.vmul(T.simd.vmul(T.simd.vdiv(g0, e0, mask_f32), u0, mask_f32), w_vec, mask_f32)
                v1 = T.simd.vmul(T.simd.vmul(T.simd.vdiv(g1, e1, mask_f32), u1, mask_f32), w_vec, mask_f32)
            else:
                v0 = T.simd.vmul(T.simd.vdiv(g0, e0, mask_f32), u0, mask_f32)
                v1 = T.simd.vmul(T.simd.vdiv(g1, e1, mask_f32), u1, mask_f32)

            # Pair 0 (cols 0..63): select first, then single exponent rounding pass
            abs0 = T.reinterpret(T.simd.vabs(v0, mask_f32), "uint32x64")
            lo0 = T.simd.vdupv(T.simd.vcmax(abs0, mask32_f32))
            hi0 = T.simd.vdupv(T.simd.vcmax(abs0, mask_hi32_f32))
            sel0 = T.simd.vsel(lo0, hi0, mask32_f32)
            exp0_bits = T.simd.vmins(
                T.simd.vsub(
                    T.simd.vand(
                        T.simd.vadds(T.simd.vmaxs(sel0, T.uint32(0x38D1B717), mask_f32), T.uint32(0x001FFFFF), mask_f32),
                        exp_mask,
                        mask_f32,
                    ),
                    sub8_exp,
                    mask_f32,
                ),
                T.uint32(0x7F000000),
                mask_f32,
            )
            inv0 = T.reinterpret(T.simd.vsub(inv_bias, exp0_bits, mask_f32), "float32x64")
            fp8_0 = T.simd.vcvt(T.simd.vmul(v0, inv0, mask_f32), "float8_e4m3fn", mask_f32)
            e0_sh = T.simd.vshrs(exp0_bits, 23, mask_f32)
            e0_hi = T.simd.vdupv(T.simd.vcmax(e0_sh, mask_hi32_f32))
            e0_lo = T.simd.vdupv(T.simd.vcmax(e0_sh, mask32_f32))
            sf0_u32 = T.simd.vor(e0_lo, T.simd.vshls(e0_hi, 8, mask_f32), mask_f32)
            sf0_dup = T.simd.vor(sf0_u32, T.simd.vshls(sf0_u32, 16, mask_f32), mask_f32)
            T.simd.vsts(ub_sf_i16[256 + stage_idx * 256], T.reinterpret(sf0_dup, "int16x128"), row_mask, "NORM_B16")

            # Pair 1 (cols 64..127)
            abs1 = T.reinterpret(T.simd.vabs(v1, mask_f32), "uint32x64")
            lo1 = T.simd.vdupv(T.simd.vcmax(abs1, mask32_f32))
            hi1 = T.simd.vdupv(T.simd.vcmax(abs1, mask_hi32_f32))
            sel1 = T.simd.vsel(lo1, hi1, mask32_f32)
            exp1_bits = T.simd.vmins(
                T.simd.vsub(
                    T.simd.vand(
                        T.simd.vadds(T.simd.vmaxs(sel1, T.uint32(0x38D1B717), mask_f32), T.uint32(0x001FFFFF), mask_f32),
                        exp_mask,
                        mask_f32,
                    ),
                    sub8_exp,
                    mask_f32,
                ),
                T.uint32(0x7F000000),
                mask_f32,
            )
            inv1 = T.reinterpret(T.simd.vsub(inv_bias, exp1_bits, mask_f32), "float32x64")
            fp8_1 = T.simd.vcvt(T.simd.vmul(v1, inv1, mask_f32), "float8_e4m3fn", mask_f32)
            e1_sh = T.simd.vshrs(exp1_bits, 23, mask_f32)
            e1_hi = T.simd.vdupv(T.simd.vcmax(e1_sh, mask_hi32_f32))
            e1_lo = T.simd.vdupv(T.simd.vcmax(e1_sh, mask32_f32))
            sf1_u32 = T.simd.vor(e1_lo, T.simd.vshls(e1_hi, 8, mask_f32), mask_f32)
            sf1_dup = T.simd.vor(sf1_u32, T.simd.vshls(sf1_u32, 16, mask_f32), mask_f32)
            T.simd.vsts(ub_sf_i16[256 + stage_idx * 256 + 128], T.reinterpret(sf1_dup, "int16x128"), row_mask, "NORM_B16")

            compact, _unused = T.simd.vdintlv(T.reinterpret(fp8_0, "uint16x128"), T.reinterpret(fp8_1, "uint16x128"))
            T.simd.vsts(out_bytes[stage_idx, row, 0], T.simd.vpack(compact), mask_fp8, "NORM_B8")


# ===========================================================================
# Stage 4 Manual-Schedule Persistent TileLang Megakernel Builder
# ===========================================================================


def build_mega_moe_stage4(
    num_ranks: int,
    num_experts: int,
    num_shared_experts: int,
    num_max_tokens_per_rank: int,
    num_topk: int,
    hidden: int,
    intermediate_hidden: int,
    has_rms_norm: bool = True,
    low_latency: bool = False,
):
    """Compile the Stage 4 1:1 AscendC-Parity TileLang Mega-MoE kernel (1 launch / rank, Prefill & Decode)."""
    if low_latency:
        assert num_max_tokens_per_rank <= K_NUM_FAST_SRC_SLOTS, (
            f"low_latency=True requires num_max_tokens_per_rank <= {K_NUM_FAST_SRC_SLOTS}, got {num_max_tokens_per_rank}"
        )
    ws_layout = Stage4WorkspaceLayout(
        num_ranks=num_ranks,
        num_experts=num_experts,
        num_shared_experts=num_shared_experts,
        num_max_tokens_per_rank=num_max_tokens_per_rank,
        num_topk=num_topk,
        hidden=hidden,
        intermediate_hidden=intermediate_hidden,
    )

    E_local = num_experts // num_ranks
    SI = num_shared_experts * intermediate_hidden if num_shared_experts > 0 else intermediate_hidden
    SF_H = hidden // MX_SF_DIVISOR
    SF_I = intermediate_hidden // MX_SF_DIVISOR
    SF_SI = SI // MX_SF_DIVISOR
    SF_CHUNK = 32
    MAD_M, MAD_N, MAD_K = 256, 128, 128
    NUM_FP4_STAGES = 4
    NUM_NZ_STAGES = 2 if low_latency else 1
    FP4_STAGE_BYTES = BLOCK_N * BLOCK_K // 2
    V_SCRATCH_BYTES = BLOCK_N * BLOCK_K

    N1_BLKS = intermediate_hidden // (BLOCK_N // 2)
    N2_BLKS = hidden // BLOCK_N
    SH_N1_BLKS = SI // (BLOCK_N // 2)
    RING_BLKS = ws_layout.num_ring_blocks
    RING_ROWS = ws_layout.num_ring_rows
    SH_M_BLKS = max(ws_layout.num_max_shared_m_blocks, 1)
    PADDED_SH_ROWS = max(ws_layout.num_padded_shared_rows, BLOCK_M)
    WS_BYTES = ws_layout.num_aligned_bytes

    header_src = (
        f"#define TL_S4_NUM_RANKS {num_ranks}\n"
        f"#define TL_S4_NUM_EXPERTS {num_experts}\n"
        f"#define TL_S4_NUM_SHARED_EXPERTS {num_shared_experts}\n"
        f"#define TL_S4_NUM_MAX_TOKENS {num_max_tokens_per_rank}\n"
        f"#define TL_S4_NUM_TOPK {num_topk}\n"
        f"#define TL_S4_HIDDEN {hidden}\n"
        f"#define TL_S4_INTERMEDIATE {intermediate_hidden}\n"
        f"#define TL_S4_HAS_RMS_NORM {1 if has_rms_norm else 0}\n"
        f"#define TL_S4_LOW_LATENCY {1 if low_latency else 0}\n"
        + STAGE4_COMM_SRC
    )

    @tilelang.jit(
        compile_flags=COMPILE_FLAGS
        + [
            "-std=c++20",
            "-fno-strict-aliasing",
            "-mllvm",
            "-enable-hiipu-vf-loop-unroll",
            "-mllvm",
            "-cce-aicore-dcpreload-args=false",
        ],
        pass_configs={"tl.enable_auto_schedule": False, "tl.disable_buffer_init_check": True},
    )
    def _jit_factory():
        # Zero-branch arithmetic stage helpers (1:1 AscendC layout: contiguous L1/L0 slots)
        @T.macro
        def copy_a_to_l1(src_mat, m0, k0, vm, vk, num_k_c, s_l1, l1a_0):
            T.call_extern("handle", "tl_mega_s4::aic_copy_a_stage", T.address_of(l1a_0[0, 0]), s_l1, T.address_of(src_mat[0, 0]), m0, k0, vm, vk, num_k_c)

        @T.macro
        def copy_sh_b_to_l1(sh_w, w_blk, k0, vk, num_k_val, reuse_sh, s_l1, l1b_0):
            T.call_extern("handle", "tl_mega_s4::aic_copy_shared_b_stage", T.address_of(l1b_0[0, 0]), s_l1, T.address_of(sh_w[0, 0, 0]), w_blk, k0, vk, num_k_val, reuse_sh)

        @T.macro
        def copy_sfa_row_to_l1(src_sf, m0, sf0, vm, cp, sf_total_c, s_sf, sfa0):
            T.call_extern("handle", "tl_mega_s4::aic_copy_sfa_row_stage", T.address_of(sfa0[0, 0]), s_sf, T.address_of(src_sf[0, 0]), m0, sf0, vm, cp, sf_total_c)

        @T.macro
        def copy_sfa_col_to_l1(src_sf_blk, blk, sf0, vm, cp, sf_total_c, s_sf, sfa0):
            T.call_extern("handle", "tl_mega_s4::aic_copy_sfa_col_stage", T.address_of(sfa0[0, 0]), s_sf, T.address_of(src_sf_blk[0, 0, 0]), blk, sf0, vm, cp, sf_total_c)

        @T.macro
        def copy_sfb_to_l1(src_bsf, w_blk, sf0, cp, sf_total_c, sf_reuse, s_sf, sfb0):
            T.call_extern("handle", "tl_mega_s4::aic_copy_sfb_stage", T.address_of(sfb0[0, 0]), s_sf, T.address_of(src_bsf[0, 0, 0]), w_blk, sf0, cp, sf_total_c, sf_reuse)

        @T.macro
        def load_l0a_and_sfa(am, km, sf_in, s_l1, s_sf, s_l0a, l1a_0, l1a_1, l1a_2, sfa0, sfa1, sfa2, sfa3, l0a_0, l0a_1, l0a_sf_0, l0a_sf_1, wait_sf):
            if s_l0a == 0:
                if s_l1 == 0:
                    T.copy(l1a_0[0:am, km : km + 128], l0a_0[0:am, 0:128])
                elif s_l1 == 1:
                    T.copy(l1a_1[0:am, km : km + 128], l0a_0[0:am, 0:128])
                else:
                    T.copy(l1a_2[0:am, km : km + 128], l0a_0[0:am, 0:128])
                if wait_sf:
                    T.ascend_wait_flag("MTE2_MTE1", 3 + T.min(T.max(s_sf, 0), 3))
                if s_sf == 0:
                    T.copy(sfa0[0:am, sf_in : sf_in + 2], l0a_sf_0[0:am, 0:2])
                elif s_sf == 1:
                    T.copy(sfa1[0:am, sf_in : sf_in + 2], l0a_sf_0[0:am, 0:2])
                elif s_sf == 2:
                    T.copy(sfa2[0:am, sf_in : sf_in + 2], l0a_sf_0[0:am, 0:2])
                else:
                    T.copy(sfa3[0:am, sf_in : sf_in + 2], l0a_sf_0[0:am, 0:2])
            else:
                if s_l1 == 0:
                    T.copy(l1a_0[0:am, km : km + 128], l0a_1[0:am, 0:128])
                elif s_l1 == 1:
                    T.copy(l1a_1[0:am, km : km + 128], l0a_1[0:am, 0:128])
                else:
                    T.copy(l1a_2[0:am, km : km + 128], l0a_1[0:am, 0:128])
                if wait_sf:
                    T.ascend_wait_flag("MTE2_MTE1", 3 + T.min(T.max(s_sf, 0), 3))
                if s_sf == 0:
                    T.copy(sfa0[0:am, sf_in : sf_in + 2], l0a_sf_1[0:am, 0:2])
                elif s_sf == 1:
                    T.copy(sfa1[0:am, sf_in : sf_in + 2], l0a_sf_1[0:am, 0:2])
                elif s_sf == 2:
                    T.copy(sfa2[0:am, sf_in : sf_in + 2], l0a_sf_1[0:am, 0:2])
                else:
                    T.copy(sfa3[0:am, sf_in : sf_in + 2], l0a_sf_1[0:am, 0:2])

        @T.macro
        def load_l0b_and_mad(am, n0, km, sf_in, s_l1, s_sf, s_l0a, s_l0b, is_first_k, is_last_k, l1b_0, l1b_1, l1b_2, sfb0, sfb1, sfb2, sfb3, l0a_0, l0a_1, l0a_sf_0, l0a_sf_1, l0b_0, l0b_1, l0b_sf_0, l0b_sf_1, l0c_cur):
            uf = T.Select(is_last_k, 3, 2)
            if s_l0b == 0:
                if s_l1 == 0:
                    T.copy(l1b_0[n0 : n0 + 128, km : km + 128], l0b_0[0:128, 0:128])
                elif s_l1 == 1:
                    T.copy(l1b_1[n0 : n0 + 128, km : km + 128], l0b_0[0:128, 0:128])
                else:
                    T.copy(l1b_2[n0 : n0 + 128, km : km + 128], l0b_0[0:128, 0:128])
                if s_sf == 0:
                    T.copy(sfb0[n0 : n0 + 128, sf_in : sf_in + 2], l0b_sf_0[0:128, 0:2])
                elif s_sf == 1:
                    T.copy(sfb1[n0 : n0 + 128, sf_in : sf_in + 2], l0b_sf_0[0:128, 0:2])
                elif s_sf == 2:
                    T.copy(sfb2[n0 : n0 + 128, sf_in : sf_in + 2], l0b_sf_0[0:128, 0:2])
                else:
                    T.copy(sfb3[n0 : n0 + 128, sf_in : sf_in + 2], l0b_sf_0[0:128, 0:2])
                T.ascend_set_flag("MTE1_M", 0)
                T.ascend_wait_flag("MTE1_M", 0)
                if s_l0a == 0:
                    if is_first_k:
                        T.gemm_blockscaled(l0a_0[0:am, 0:128], l0b_0[0:128, 0:128], l0c_cur[0:am, 0:128], l0a_sf_0[0:am, 0:2], l0b_sf_0[0:128, 0:2], transpose_B=True, clear_accum=True, unit_flag_ctrl=uf)
                    else:
                        T.gemm_blockscaled(l0a_0[0:am, 0:128], l0b_0[0:128, 0:128], l0c_cur[0:am, 0:128], l0a_sf_0[0:am, 0:2], l0b_sf_0[0:128, 0:2], transpose_B=True, clear_accum=False, unit_flag_ctrl=uf)
                else:
                    if is_first_k:
                        T.gemm_blockscaled(l0a_1[0:am, 0:128], l0b_0[0:128, 0:128], l0c_cur[0:am, 0:128], l0a_sf_1[0:am, 0:2], l0b_sf_0[0:128, 0:2], transpose_B=True, clear_accum=True, unit_flag_ctrl=uf)
                    else:
                        T.gemm_blockscaled(l0a_1[0:am, 0:128], l0b_0[0:128, 0:128], l0c_cur[0:am, 0:128], l0a_sf_1[0:am, 0:2], l0b_sf_0[0:128, 0:2], transpose_B=True, clear_accum=False, unit_flag_ctrl=uf)
                T.ascend_set_flag("M_MTE1", 0)
            else:
                if s_l1 == 0:
                    T.copy(l1b_0[n0 : n0 + 128, km : km + 128], l0b_1[0:128, 0:128])
                elif s_l1 == 1:
                    T.copy(l1b_1[n0 : n0 + 128, km : km + 128], l0b_1[0:128, 0:128])
                else:
                    T.copy(l1b_2[n0 : n0 + 128, km : km + 128], l0b_1[0:128, 0:128])
                if s_sf == 0:
                    T.copy(sfb0[n0 : n0 + 128, sf_in : sf_in + 2], l0b_sf_1[0:128, 0:2])
                elif s_sf == 1:
                    T.copy(sfb1[n0 : n0 + 128, sf_in : sf_in + 2], l0b_sf_1[0:128, 0:2])
                elif s_sf == 2:
                    T.copy(sfb2[n0 : n0 + 128, sf_in : sf_in + 2], l0b_sf_1[0:128, 0:2])
                else:
                    T.copy(sfb3[n0 : n0 + 128, sf_in : sf_in + 2], l0b_sf_1[0:128, 0:2])
                T.ascend_set_flag("MTE1_M", 1)
                T.ascend_wait_flag("MTE1_M", 1)
                if s_l0a == 0:
                    if is_first_k:
                        T.gemm_blockscaled(l0a_0[0:am, 0:128], l0b_1[0:128, 0:128], l0c_cur[0:am, 0:128], l0a_sf_0[0:am, 0:2], l0b_sf_1[0:128, 0:2], transpose_B=True, clear_accum=True, unit_flag_ctrl=uf)
                    else:
                        T.gemm_blockscaled(l0a_0[0:am, 0:128], l0b_1[0:128, 0:128], l0c_cur[0:am, 0:128], l0a_sf_0[0:am, 0:2], l0b_sf_1[0:128, 0:2], transpose_B=True, clear_accum=False, unit_flag_ctrl=uf)
                else:
                    if is_first_k:
                        T.gemm_blockscaled(l0a_1[0:am, 0:128], l0b_1[0:128, 0:128], l0c_cur[0:am, 0:128], l0a_sf_1[0:am, 0:2], l0b_sf_1[0:128, 0:2], transpose_B=True, clear_accum=True, unit_flag_ctrl=uf)
                    else:
                        T.gemm_blockscaled(l0a_1[0:am, 0:128], l0b_1[0:128, 0:128], l0c_cur[0:am, 0:128], l0a_sf_1[0:am, 0:2], l0b_sf_1[0:128, 0:2], transpose_B=True, clear_accum=False, unit_flag_ctrl=uf)
                T.ascend_set_flag("M_MTE1", 1)

        @T.macro
        def load_l0a_and_sfa_m128(am, sf_in, s_l1, s_sf, s_l0a, l1a_0, sfa0, l0a_0, wait_sf):
            m_fr = am // 16
            wsf = T.Select(wait_sf, 1, 0)
            ev_sf = 3 + s_sf
            T.call_extern(
                "handle",
                "tl_mega_s4::aic_load_l0a_m128_stage",
                T.address_of(l0a_0[0, 0]),
                s_l0a,
                T.address_of(l1a_0[0, 0]),
                s_l1,
                T.address_of(sfa0[0, 0]),
                s_sf,
                m_fr,
                sf_in,
                wsf,
                ev_sf,
            )

        @T.macro
        def load_l0b_and_mad_m128(am, n0, sf_in, s_l1, s_sf, s_l0a, s_l0b, is_first_k, is_last_k, l1b_0, sfb0, l0a_0, l0b_0, l0c_cur):
            uf = T.Select(is_last_k, 3, 2)
            clr = T.Select(is_first_k, 1, 0)
            T.call_extern(
                "handle",
                "tl_mega_s4::aic_load_l0b_and_mad_m128_stage",
                T.address_of(l0c_cur[0, 0]),
                T.address_of(l0a_0[0, 0]),
                s_l0a,
                T.address_of(l0b_0[0, 0]),
                s_l0b,
                T.address_of(l1b_0[0, 0]),
                s_l1,
                T.address_of(sfb0[0, 0]),
                s_sf,
                n0,
                sf_in,
                am,
                uf,
                clr,
            )

        @T.macro
        def run_aic_k_loop(
            is_l1_const: bool,
            is_m128_const: bool,
            num_k_blks_c: int,
            sf_total_c: int,
            is_shared,
            valid_m,
            aligned_m,
            pool_blk,
            n_blk,
            w_blk,
            sf_reuse,
            in_blk,
            num_sh_m_blks,
            num_l1_n_blks,
            reuse_sh,
            aic_stage,
            num_issued,
            ws_u8,
            rank_idx,
            in_x_cur,
            in_x_sf_row_cur,
            r_x_cur,
            r_x_sf_row_cur,
            sh_l2_x_cur,
            sh_l2_sf_col_cur,
            r_l2_x_cur,
            r_l2_sf_col_cur,
            sh_w_cur,
            sh_w_sf_cur,
            r_w_sf_cur,
            sh_out_cur,
            r_out_cur,
            ub_accum,
            l1a_0, l1a_1, l1a_2,
            l1b_0, l1b_1, l1b_2,
            l1_sfa_0, l1_sfa_1, l1_sfa_2, l1_sfa_3,
            l1_sfb_0, l1_sfb_1, l1_sfb_2, l1_sfb_3,
            l0a_0, l0a_1, l0a_sf_0, l0a_sf_1,
            l0b_0, l0b_1, l0b_sf_0, l0b_sf_1,
            l0c_0, l0c_1,
        ):
            in_blk_sh = T.min(T.max(in_blk, 0), SH_M_BLKS - 1)
            in_blk_r = T.min(T.max(in_blk, 0), RING_BLKS - 1)
            in_m0_sh = in_blk_sh * BLOCK_M
            in_m0_r = in_blk_r * BLOCK_M
            n_blk_c = T.min(T.max(n_blk, 0), N2_BLKS - 1)
            w_blk_sh = T.min(T.max(w_blk, 0), (SH_N1_BLKS if is_l1_const else N2_BLKS) - 1)
            w_blk_r = T.min(T.max(w_blk, 0), (E_local * (N1_BLKS if is_l1_const else N2_BLKS)) - 1)
            k_const_elems = num_k_blks_c * BLOCK_K
            s_l1 = T.alloc_var("int32", init=aic_stage[0])
            s_sf = T.alloc_var("int32", init=aic_stage[1])
            s_l0a = T.alloc_var("int32", init=aic_stage[2])
            s_l0b = T.alloc_var("int32", init=aic_stage[3])
            wait_l0a = T.alloc_var("int32", init=aic_stage[4])

            for kb in T.serial(num_k_blks_c):
                k0 = kb * BLOCK_K
                sf_pair = kb * 4
                num_cp = T.min(SF_CHUNK, sf_total_c - sf_pair)
                is_sf_load = (kb & 7) == 0
                ev_l1 = T.min(T.max(s_l1, 0), 2)
                ev_sf = 3 + T.min(T.max(s_sf, 0), 3)

                # 1. Shared B prefetch (before wait_for_block!)
                if is_shared == 1:
                    T.ascend_wait_flag("MTE1_MTE2", ev_l1)
                    copy_sh_b_to_l1(sh_w_cur, w_blk_sh, k0, BLOCK_K, k_const_elems, reuse_sh, s_l1, l1b_0)

                # 2. Weight SF prefetch (once per 32 SF-pairs = 8 K-blocks, before wait_for_block!)
                if is_sf_load:
                    T.ascend_wait_flag("MTE1_MTE2", ev_sf)
                    if is_shared == 1:
                        copy_sfb_to_l1(sh_w_sf_cur, w_blk_sh, sf_pair, num_cp, sf_total_c, sf_reuse, s_sf, l1_sfb_0)
                    else:
                        copy_sfb_to_l1(r_w_sf_cur, w_blk_r, sf_pair, num_cp, sf_total_c, sf_reuse, s_sf, l1_sfb_0)

                # 3. Wait for activation readiness on kb == 0 (after weights are already in flight!)
                if kb == 0:
                    if is_shared == 0 or (not is_l1_const):
                        T.call_extern(
                            "handle",
                            "tl_mega_s4::aic_wait_input",
                            T.address_of(ws_u8[0]),
                            rank_idx,
                            is_shared,
                            1 if is_l1_const else 0,
                            num_sh_m_blks,
                            pool_blk,
                            num_l1_n_blks,
                        )

                # 4. Activation A & SFA load
                if is_shared == 0:
                    T.ascend_wait_flag("MTE1_MTE2", ev_l1)
                if is_l1_const:
                    if is_shared == 1:
                        copy_a_to_l1(in_x_cur, in_m0_sh, k0, valid_m, BLOCK_K, k_const_elems, s_l1, l1a_0)
                    else:
                        copy_a_to_l1(r_x_cur, in_m0_r, k0, valid_m, BLOCK_K, k_const_elems, s_l1, l1a_0)
                else:
                    if is_shared == 1:
                        copy_a_to_l1(sh_l2_x_cur, in_m0_sh, k0, valid_m, BLOCK_K, k_const_elems, s_l1, l1a_0)
                    else:
                        copy_a_to_l1(r_l2_x_cur, in_m0_r, k0, valid_m, BLOCK_K, k_const_elems, s_l1, l1a_0)
                T.ascend_set_flag("MTE2_MTE1", ev_l1)

                if is_sf_load:
                    if is_l1_const:
                        if is_shared == 1:
                            copy_sfa_row_to_l1(in_x_sf_row_cur, in_m0_sh, sf_pair, valid_m, num_cp, sf_total_c, s_sf, l1_sfa_0)
                        else:
                            copy_sfa_row_to_l1(r_x_sf_row_cur, in_m0_r, sf_pair, valid_m, num_cp, sf_total_c, s_sf, l1_sfa_0)
                    else:
                        if is_shared == 1:
                            copy_sfa_col_to_l1(sh_l2_sf_col_cur, in_blk_sh, sf_pair, valid_m, num_cp, sf_total_c, s_sf, l1_sfa_0)
                        else:
                            copy_sfa_col_to_l1(r_l2_sf_col_cur, in_blk_r, sf_pair, valid_m, num_cp, sf_total_c, s_sf, l1_sfa_0)
                    T.ascend_set_flag("MTE2_MTE1", ev_sf)

                # 5. Wait for L1A + L1B
                T.ascend_wait_flag("MTE2_MTE1", ev_l1)
                if is_shared == 0:
                    T.ascend_cross_core_wait_flag(4, "PIPE_MTE1", ev_l1)

                # 6. Double-buffered L0A/L0B/MAD loop
                if is_m128_const:
                    # Fast path for valid_m <= 128: MAD_M=128, MAD_K=256 (1 K-substep instead of 2!)
                    am128 = T.min(aligned_m, 128)
                    vm128 = T.min(valid_m, 128)
                    sf_in = (kb & 7) * 4
                    is_first_k = kb == 0
                    is_last_k = kb == (num_k_blks_c - 1)

                    if wait_l0a == 1:
                        T.ascend_wait_flag("M_MTE1", T.min(T.max(s_l0b, 0), 1))
                    load_l0a_and_sfa_m128(
                        am128, sf_in, s_l1, s_sf, s_l0a,
                        l1a_0, l1_sfa_0, l0a_0,
                        is_sf_load,
                    )

                    for n_sub in T.serial(2):
                        n0 = n_sub * MAD_N
                        if n_sub != 0 or wait_l0a == 0:
                            T.ascend_wait_flag("M_MTE1", T.min(T.max(s_l0b, 0), 1))
                        if n_sub == 0:
                            load_l0b_and_mad_m128(
                                am128, 0, sf_in, s_l1, s_sf, s_l0a, s_l0b,
                                is_first_k, is_last_k,
                                l1b_0, l1_sfb_0, l0a_0, l0b_0, l0c_0,
                            )
                        else:
                            load_l0b_and_mad_m128(
                                am128, 128, sf_in, s_l1, s_sf, s_l0a, s_l0b,
                                is_first_k, is_last_k,
                                l1b_0, l1_sfb_0, l0a_0, l0b_0, l0c_1,
                            )
                        s_l0b = 1 - s_l0b

                        if is_last_k:
                            if (not is_l1_const) and n_sub == 0 and is_shared == 0:
                                T.call_extern(
                                    "handle",
                                    "tl_mega_s4::aic_wait_ring_output",
                                    T.address_of(ws_u8[0]),
                                    rank_idx,
                                    num_sh_m_blks,
                                    pool_blk,
                                )
                            if is_l1_const:
                                if n_sub == 0:
                                    T.ascend_cross_core_wait_flag(4, "PIPE_FIX", 16 + 0)
                                    T.copy(
                                        l0c_0[0:vm128, 0:MAD_N],
                                        ub_accum[0, 0:vm128, 0:MAD_N],
                                        l0_pitch=am128 // 16,
                                        unit_flag_ctrl=3,
                                        sub_blockid=1,
                                    )
                                else:
                                    T.copy(
                                        l0c_1[0:vm128, 0:MAD_N],
                                        ub_accum[0, 0:vm128, MAD_N : 2 * MAD_N],
                                        l0_pitch=am128 // 16,
                                        unit_flag_ctrl=3,
                                        sub_blockid=1,
                                    )
                                    T.ascend_cross_core_set_flag(4, "PIPE_FIX", 16 + 0)
                            else:
                                fix_s = num_issued & 1
                                if n_sub == 0:
                                    T.ascend_cross_core_wait_flag(4, "PIPE_FIX", 16 + 2 + fix_s)
                                out_col = n_blk_c * BLOCK_N + n0
                                if is_shared == 1:
                                    if n_sub == 0:
                                        T.copy(
                                            l0c_0[0:vm128, 0:MAD_N],
                                            sh_out_cur[in_m0_sh : in_m0_sh + vm128, out_col : out_col + MAD_N],
                                            l0_pitch=am128 // 16,
                                            unit_flag_ctrl=3,
                                            l2_cache_ctrl="NORMAL_FV",
                                        )
                                    else:
                                        T.copy(
                                            l0c_1[0:vm128, 0:MAD_N],
                                            sh_out_cur[in_m0_sh : in_m0_sh + vm128, out_col : out_col + MAD_N],
                                            l0_pitch=am128 // 16,
                                            unit_flag_ctrl=3,
                                            l2_cache_ctrl="NORMAL_FV",
                                        )
                                else:
                                    if n_sub == 0:
                                        T.copy(
                                            l0c_0[0:vm128, 0:MAD_N],
                                            r_out_cur[in_m0_r : in_m0_r + vm128, out_col : out_col + MAD_N],
                                            l0_pitch=am128 // 16,
                                            unit_flag_ctrl=3,
                                            l2_cache_ctrl="NORMAL_FV",
                                        )
                                    else:
                                        T.copy(
                                            l0c_1[0:vm128, 0:MAD_N],
                                            r_out_cur[in_m0_r : in_m0_r + vm128, out_col : out_col + MAD_N],
                                            l0_pitch=am128 // 16,
                                            unit_flag_ctrl=3,
                                            l2_cache_ctrl="NORMAL_FV",
                                        )
                                if n_sub == 1:
                                    T.ascend_cross_core_set_flag(4, "PIPE_FIX", 16 + 2 + fix_s)

                    wait_l0a = 0
                    s_l0a = 1 - s_l0a
                else:
                    # Full block path for valid_m > 128: MAD_M=256, MAD_K=128 (2 K-substeps of 128 x 2 N-substeps of 128)
                    for k_sub in T.serial(2):
                        km = k_sub * MAD_K
                        sf_in = (kb % 8) * 4 + k_sub * 2
                        is_first_k = (kb == 0) and (k_sub == 0)
                        is_last_k = (kb == num_k_blks_c - 1) and (k_sub == 1)

                        if wait_l0a == 1:
                            T.ascend_wait_flag("M_MTE1", T.min(T.max(s_l0b, 0), 1))
                        load_l0a_and_sfa(
                            aligned_m, km, sf_in, s_l1, s_sf, s_l0a,
                            l1a_0, l1a_1, l1a_2,
                            l1_sfa_0, l1_sfa_1, l1_sfa_2, l1_sfa_3,
                            l0a_0, l0a_1, l0a_sf_0, l0a_sf_1,
                            is_sf_load and (k_sub == 0),
                        )

                        for n_sub in T.serial(2):
                            n0 = n_sub * MAD_N
                            if n_sub != 0 or wait_l0a == 0:
                                T.ascend_wait_flag("M_MTE1", T.min(T.max(s_l0b, 0), 1))
                            if n_sub == 0:
                                load_l0b_and_mad(
                                    aligned_m, 0, km, sf_in, s_l1, s_sf, s_l0a, s_l0b,
                                    is_first_k, is_last_k,
                                    l1b_0, l1b_1, l1b_2,
                                    l1_sfb_0, l1_sfb_1, l1_sfb_2, l1_sfb_3,
                                    l0a_0, l0a_1, l0a_sf_0, l0a_sf_1,
                                    l0b_0, l0b_1, l0b_sf_0, l0b_sf_1,
                                    l0c_0,
                                )
                            else:
                                load_l0b_and_mad(
                                    aligned_m, 128, km, sf_in, s_l1, s_sf, s_l0a, s_l0b,
                                    is_first_k, is_last_k,
                                    l1b_0, l1b_1, l1b_2,
                                    l1_sfb_0, l1_sfb_1, l1_sfb_2, l1_sfb_3,
                                    l0a_0, l0a_1, l0a_sf_0, l0a_sf_1,
                                    l0b_0, l0b_1, l0b_sf_0, l0b_sf_1,
                                    l0c_1,
                                )
                            s_l0b = 1 - s_l0b

                            if is_last_k:
                                if (not is_l1_const) and n_sub == 0 and is_shared == 0:
                                    T.call_extern(
                                        "handle",
                                        "tl_mega_s4::aic_wait_ring_output",
                                        T.address_of(ws_u8[0]),
                                        rank_idx,
                                        num_sh_m_blks,
                                        pool_blk,
                                    )
                                if is_l1_const:
                                    step0 = T.min(STORE_BLOCK_M, valid_m)
                                    if n_sub == 0:
                                        T.ascend_cross_core_wait_flag(4, "PIPE_FIX", 16 + 0)
                                    if n_sub == 0:
                                        T.copy(
                                            l0c_0[0:step0, 0:MAD_N],
                                            ub_accum[0, 0:step0, 0:MAD_N],
                                            l0_pitch=aligned_m // 16,
                                            unit_flag_ctrl=3,
                                            sub_blockid=1,
                                        )
                                    else:
                                        T.copy(
                                            l0c_1[0:step0, 0:MAD_N],
                                            ub_accum[0, 0:step0, MAD_N : 2 * MAD_N],
                                            l0_pitch=aligned_m // 16,
                                            unit_flag_ctrl=3,
                                            sub_blockid=1,
                                        )
                                    if n_sub == 1:
                                        T.ascend_cross_core_set_flag(4, "PIPE_FIX", 16 + 0)
                                    if valid_m > STORE_BLOCK_M:
                                        step1 = valid_m - STORE_BLOCK_M
                                        if n_sub == 0:
                                            T.ascend_cross_core_wait_flag(4, "PIPE_FIX", 16 + 1)
                                            T.call_extern(
                                                "handle",
                                                "tl_mega_s4::aic_copy_l0c_to_ub_m128",
                                                T.address_of(ub_accum[1, 0, 0]),
                                                T.address_of(l0c_0[0, 0]),
                                                step1,
                                                aligned_m,
                                            )
                                        else:
                                            T.call_extern(
                                                "handle",
                                                "tl_mega_s4::aic_copy_l0c_to_ub_m128",
                                                T.address_of(ub_accum[1, 0, MAD_N]),
                                                T.address_of(l0c_1[0, 0]),
                                                step1,
                                                aligned_m,
                                            )
                                            T.ascend_cross_core_set_flag(4, "PIPE_FIX", 16 + 1)
                                else:
                                    fix_s = num_issued & 1
                                    if n_sub == 0:
                                        T.ascend_cross_core_wait_flag(4, "PIPE_FIX", 16 + 2 + fix_s)
                                    out_col = n_blk_c * BLOCK_N + n0
                                    if is_shared == 1:
                                        if n_sub == 0:
                                            T.copy(
                                                l0c_0[0:valid_m, 0:MAD_N],
                                                sh_out_cur[in_m0_sh : in_m0_sh + valid_m, out_col : out_col + MAD_N],
                                                l0_pitch=aligned_m // 16,
                                                unit_flag_ctrl=3,
                                                l2_cache_ctrl="NORMAL_FV",
                                            )
                                        else:
                                            T.copy(
                                                l0c_1[0:valid_m, 0:MAD_N],
                                                sh_out_cur[in_m0_sh : in_m0_sh + valid_m, out_col : out_col + MAD_N],
                                                l0_pitch=aligned_m // 16,
                                                unit_flag_ctrl=3,
                                                l2_cache_ctrl="NORMAL_FV",
                                            )
                                    else:
                                        if n_sub == 0:
                                            T.copy(
                                                l0c_0[0:valid_m, 0:MAD_N],
                                                r_out_cur[in_m0_r : in_m0_r + valid_m, out_col : out_col + MAD_N],
                                                l0_pitch=aligned_m // 16,
                                                unit_flag_ctrl=3,
                                                l2_cache_ctrl="NORMAL_FV",
                                            )
                                        else:
                                            T.copy(
                                                l0c_1[0:valid_m, 0:MAD_N],
                                                r_out_cur[in_m0_r : in_m0_r + valid_m, out_col : out_col + MAD_N],
                                                l0_pitch=aligned_m // 16,
                                                unit_flag_ctrl=3,
                                                l2_cache_ctrl="NORMAL_FV",
                                            )
                                    if n_sub == 1:
                                        T.ascend_cross_core_set_flag(4, "PIPE_FIX", 16 + 2 + fix_s)

                        wait_l0a = 0
                        s_l0a = 1 - s_l0a

                # 7. Release L1A / L1B / SF credits
                if is_shared == 0:
                    T.ascend_cross_core_set_flag(4, "PIPE_MTE1", ev_l1)
                T.ascend_set_flag("MTE1_MTE2", ev_l1)
                s_l1 = T.Select(s_l1 == 2, 0, s_l1 + 1)
                if ((kb & 7) == 7) or (kb == num_k_blks_c - 1):
                    T.ascend_set_flag("MTE1_MTE2", ev_sf)
                    s_sf = (s_sf + 1) & 3

            aic_stage[0] = s_l1
            aic_stage[1] = s_sf
            aic_stage[2] = s_l0a
            aic_stage[3] = s_l0b
            aic_stage[4] = wait_l0a

        @T.prim_func
        def kernel(
            ws_u8: T.Tensor((WS_BYTES,), "uint8"),
            peer_offsets: T.Tensor((num_ranks,), "int64"),
            in_x: T.Tensor((num_max_tokens_per_rank, hidden), "float8_e4m3fn"),
            in_x_sf: T.Tensor((num_max_tokens_per_rank, SF_H), "uint16"),
            r_l1_x: T.Tensor((RING_ROWS, hidden), "float8_e4m3fn"),
            r_l1_sf: T.Tensor((RING_ROWS, SF_H), "uint16"),
            r_l2_x: T.Tensor((RING_ROWS, intermediate_hidden), "float8_e4m3fn"),
            r_l2_sf: T.Tensor((RING_BLKS, SF_I, BLOCK_M), "uint16"),
            r_out: T.Tensor((RING_ROWS, hidden), "bfloat16"),
            sh_l2_x: T.Tensor((PADDED_SH_ROWS, SI), "float8_e4m3fn"),
            sh_l2_sf: T.Tensor((SH_M_BLKS, SF_SI, BLOCK_M), "uint16"),
            sh_out: T.Tensor((num_max_tokens_per_rank, hidden), "bfloat16"),
            w1_nz: T.Tensor((E_local * N1_BLKS, BLOCK_N, hidden // 2), "int8"),
            w1_sf: T.Tensor((E_local * N1_BLKS, SF_H, BLOCK_N), "uint16"),
            w2_nz: T.Tensor((E_local * N2_BLKS, BLOCK_N, intermediate_hidden // 2), "int8"),
            w2_sf: T.Tensor((E_local * N2_BLKS, SF_I, BLOCK_N), "uint16"),
            sh_w1_nz: T.Tensor((SH_N1_BLKS, BLOCK_N, hidden), "float8_e4m3fn"),
            sh_w1_sf: T.Tensor((SH_N1_BLKS, SF_H, BLOCK_N), "uint16"),
            sh_w2_nz: T.Tensor((N2_BLKS, BLOCK_N, SI), "float8_e4m3fn"),
            sh_w2_sf: T.Tensor((N2_BLKS, SF_SI, BLOCK_N), "uint16"),
            rms_weight: T.Tensor((hidden,), "bfloat16"),
            output: T.Tensor((num_max_tokens_per_rank, hidden), "bfloat16"),
            cum_stats: T.Tensor((E_local,), "int32"),
            num_tokens: T.int32,
            rank_idx: T.int32,
            activation_clamp: T.float32,
            rms_eps: T.float32,
        ):
            with T.Kernel(K_NUM_AI_CORES) as block_idx:
                T.import_source(header_src)

                # Keep TileLang's dynamic UB allocation at 192 KiB (ub_accum=128 KiB + ub_v_scratch=64 KiB)
                # for both Prefill and Decode to stay below ACL's 256 KiB static+dynamic UB cap.
                # During AIV0's weight loop, Decode addresses the full 256 KiB UB ([0..128K) = 4x32K FP4,
                # [128K..256K) = 2x64K NZ) via aiv0_*_stage helpers, matching AscendC 1:1.
                ub_accum = T.alloc_shared((2, STORE_BLOCK_M, BLOCK_N), "bfloat16")
                ub_v_scratch = T.alloc_shared((V_SCRATCH_BYTES,), "uint8")

                # L1 (exact 512 KiB): 3x64K A, 3x64K B, 4x16K SFA, 4x16K SFB
                l1a_0 = T.alloc_l1((BLOCK_M, BLOCK_K), "float8_e4m3fn")
                l1a_1 = T.alloc_l1((BLOCK_M, BLOCK_K), "float8_e4m3fn")
                l1a_2 = T.alloc_l1((BLOCK_M, BLOCK_K), "float8_e4m3fn")
                l1b_0 = T.alloc_l1((BLOCK_N, BLOCK_K), "float8_e4m3fn")
                l1b_1 = T.alloc_l1((BLOCK_N, BLOCK_K), "float8_e4m3fn")
                l1b_2 = T.alloc_l1((BLOCK_N, BLOCK_K), "float8_e4m3fn")
                l1_sfa_0 = T.alloc_l1((BLOCK_M, SF_CHUNK), "uint16")
                l1_sfa_1 = T.alloc_l1((BLOCK_M, SF_CHUNK), "uint16")
                l1_sfa_2 = T.alloc_l1((BLOCK_M, SF_CHUNK), "uint16")
                l1_sfa_3 = T.alloc_l1((BLOCK_M, SF_CHUNK), "uint16")
                l1_sfb_0 = T.alloc_l1((BLOCK_N, SF_CHUNK), "uint16")
                l1_sfb_1 = T.alloc_l1((BLOCK_N, SF_CHUNK), "uint16")
                l1_sfb_2 = T.alloc_l1((BLOCK_N, SF_CHUNK), "uint16")
                l1_sfb_3 = T.alloc_l1((BLOCK_N, SF_CHUNK), "uint16")

                # ===========================================================
                # AIC: Persistent Manual-Schedule 4-GEMM Pipeline
                # ===========================================================
                with T.Cube():
                    # Physical L0A (2x32 KiB), L0B (2x32 KiB), L0C (2x128 KiB) — reused across M128xK256 and M256xK128!
                    l0a_0 = T.alloc_l0a((MAD_M, MAD_K), "float8_e4m3fn")
                    l0a_1 = T.alloc_l0a((MAD_M, MAD_K), "float8_e4m3fn")
                    l0a_sf_0 = T.alloc_l0a_sf(l0a_0)
                    l0a_sf_1 = T.alloc_l0a_sf(l0a_1)
                    l0b_0 = T.alloc_l0b((128, 256), "float8_e4m3fn")
                    l0b_1 = T.alloc_l0b((128, 256), "float8_e4m3fn")
                    l0b_sf_0 = T.alloc_l0b_sf(l0b_0)
                    l0b_sf_1 = T.alloc_l0b_sf(l0b_1)
                    l0c_0 = T.alloc_l0c((BLOCK_M, MAD_N), "float32")
                    l0c_1 = T.alloc_l0c((BLOCK_M, MAD_N), "float32")

                    aic_st = T.alloc_local((16,), "int64")
                    meta = T.alloc_local((16,), "int32")
                    T.call_extern("handle", "tl_mega_s4::aic_init", T.address_of(aic_st[0]))

                    # Initial reuse credits (exact 1:1 with mega_moe.hpp lines 508-510)
                    T.ascend_set_flag("M_MTE1", 0)
                    T.ascend_set_flag("M_MTE1", 1)
                    T.ascend_set_flag("MTE1_MTE2", 0)
                    T.ascend_set_flag("MTE1_MTE2", 1)
                    T.ascend_set_flag("MTE1_MTE2", 2)
                    T.ascend_set_flag("MTE1_MTE2", 3)
                    T.ascend_set_flag("MTE1_MTE2", 4)
                    T.ascend_set_flag("MTE1_MTE2", 5)
                    T.ascend_set_flag("MTE1_MTE2", 6)

                    aic_stage = T.alloc_local((5,), "int32")
                    aic_stage[0] = 0  # s_l1
                    aic_stage[1] = 0  # s_sf
                    aic_stage[2] = 0  # s_l0a
                    aic_stage[3] = 0  # s_l0b
                    aic_stage[4] = 1  # wait_before_l0a
                    num_issued = T.alloc_var("int32", init=0)
                    has_task = T.alloc_var("int32", init=1)

                    while has_task == 1:
                        has_task = T.call_extern(
                            "int32",
                            "tl_mega_s4::aic_next_task",
                            T.address_of(ws_u8[0]),
                            T.address_of(aic_st[0]),
                            num_tokens,
                            block_idx,
                            T.address_of(meta[0]),
                        )
                        if has_task == 1:
                            is_shared = meta[0]
                            is_linear1 = meta[1]
                            valid_m = T.min(T.max(meta[2], 1), BLOCK_M)
                            m_fracs = T.min(T.max((valid_m + 15) // 16, 1), 16)
                            aligned_m = m_fracs * 16
                            num_k = meta[4]
                            num_sf_pairs = meta[5]
                            pool_blk = meta[6]
                            n_blk = meta[7]
                            w_blk = meta[8]
                            sf_reuse = meta[9]
                            in_blk = meta[10]
                            first_handoff = meta[11]
                            num_sh_m_blks = meta[12]
                            num_l1_n_blks = meta[13]
                            reuse_sh = meta[14]

                            # Hand L1B over to AIV0 on the first routed task
                            if first_handoff == 1:
                                aic_stage[0] = 0
                                T.ascend_cross_core_set_flag(4, "PIPE_MTE1", 0)
                                T.ascend_cross_core_set_flag(4, "PIPE_MTE1", 1)
                                T.ascend_cross_core_set_flag(4, "PIPE_MTE1", 2)

                            if is_linear1 == 1:
                                if valid_m <= 128:
                                    run_aic_k_loop(
                                        True, True, hidden // BLOCK_K, SF_H,
                                        is_shared, valid_m, aligned_m, pool_blk, n_blk, w_blk, sf_reuse, in_blk,
                                        num_sh_m_blks, num_l1_n_blks, reuse_sh,
                                        aic_stage, num_issued,
                                        ws_u8, rank_idx,
                                        in_x, in_x_sf, r_l1_x, r_l1_sf,
                                        sh_l2_x, sh_l2_sf, r_l2_x, r_l2_sf,
                                        sh_w1_nz, sh_w1_sf, w1_sf, sh_out, r_out, ub_accum,
                                        l1a_0, l1a_1, l1a_2, l1b_0, l1b_1, l1b_2,
                                        l1_sfa_0, l1_sfa_1, l1_sfa_2, l1_sfa_3,
                                        l1_sfb_0, l1_sfb_1, l1_sfb_2, l1_sfb_3,
                                        l0a_0, l0a_1, l0a_sf_0, l0a_sf_1,
                                        l0b_0, l0b_1, l0b_sf_0, l0b_sf_1, l0c_0, l0c_1,
                                    )
                                else:
                                    run_aic_k_loop(
                                        True, False, hidden // BLOCK_K, SF_H,
                                        is_shared, valid_m, aligned_m, pool_blk, n_blk, w_blk, sf_reuse, in_blk,
                                        num_sh_m_blks, num_l1_n_blks, reuse_sh,
                                        aic_stage, num_issued,
                                        ws_u8, rank_idx,
                                        in_x, in_x_sf, r_l1_x, r_l1_sf,
                                        sh_l2_x, sh_l2_sf, r_l2_x, r_l2_sf,
                                        sh_w1_nz, sh_w1_sf, w1_sf, sh_out, r_out, ub_accum,
                                        l1a_0, l1a_1, l1a_2, l1b_0, l1b_1, l1b_2,
                                        l1_sfa_0, l1_sfa_1, l1_sfa_2, l1_sfa_3,
                                        l1_sfb_0, l1_sfb_1, l1_sfb_2, l1_sfb_3,
                                        l0a_0, l0a_1, l0a_sf_0, l0a_sf_1,
                                        l0b_0, l0b_1, l0b_sf_0, l0b_sf_1, l0c_0, l0c_1,
                                    )
                            else:
                                if valid_m <= 128:
                                    run_aic_k_loop(
                                        False, True, intermediate_hidden // BLOCK_K, SF_I,
                                        is_shared, valid_m, aligned_m, pool_blk, n_blk, w_blk, sf_reuse, in_blk,
                                        num_sh_m_blks, num_l1_n_blks, reuse_sh,
                                        aic_stage, num_issued,
                                        ws_u8, rank_idx,
                                        in_x, in_x_sf, r_l1_x, r_l1_sf,
                                        sh_l2_x, sh_l2_sf, r_l2_x, r_l2_sf,
                                        sh_w2_nz, sh_w2_sf, w2_sf, sh_out, r_out, ub_accum,
                                        l1a_0, l1a_1, l1a_2, l1b_0, l1b_1, l1b_2,
                                        l1_sfa_0, l1_sfa_1, l1_sfa_2, l1_sfa_3,
                                        l1_sfb_0, l1_sfb_1, l1_sfb_2, l1_sfb_3,
                                        l0a_0, l0a_1, l0a_sf_0, l0a_sf_1,
                                        l0b_0, l0b_1, l0b_sf_0, l0b_sf_1, l0c_0, l0c_1,
                                    )
                                else:
                                    run_aic_k_loop(
                                        False, False, intermediate_hidden // BLOCK_K, SF_I,
                                        is_shared, valid_m, aligned_m, pool_blk, n_blk, w_blk, sf_reuse, in_blk,
                                        num_sh_m_blks, num_l1_n_blks, reuse_sh,
                                        aic_stage, num_issued,
                                        ws_u8, rank_idx,
                                        in_x, in_x_sf, r_l1_x, r_l1_sf,
                                        sh_l2_x, sh_l2_sf, r_l2_x, r_l2_sf,
                                        sh_w2_nz, sh_w2_sf, w2_sf, sh_out, r_out, ub_accum,
                                        l1a_0, l1a_1, l1a_2, l1b_0, l1b_1, l1b_2,
                                        l1_sfa_0, l1_sfa_1, l1_sfa_2, l1_sfa_3,
                                        l1_sfb_0, l1_sfb_1, l1_sfb_2, l1_sfb_3,
                                        l0a_0, l0a_1, l0a_sf_0, l0a_sf_1,
                                        l0b_0, l0b_1, l0b_sf_0, l0b_sf_1, l0c_0, l0c_1,
                                    )

                            num_issued = num_issued + 1
                            T.call_extern("handle", "tl_mega_s4::aic_store_issued", T.address_of(ws_u8[0]), block_idx, num_issued)

                    T.call_extern("handle", "tl_mega_s4::aic_cleanup", T.address_of(ws_u8[0]), block_idx, num_tokens, meta[15])

                # ===========================================================
                # AIV0 (sid == 0) & AIV1 (sid == 1)
                # ===========================================================
                with T.Vector() as sid:
                    if sid == 0:
                        # AIV0 UB (192 KiB dynamic alloc = zero ACL 107000; full 256 KiB used during weight loop):
                        #   Prefill: [0..128K)=4x32K FP4, [128K..192K)=1x64K NZ, [192K..256K)=early reduce
                        #   Decode : [0..128K)=4x32K FP4, [128K..256K)=2x64K NZ (1:1 AscendC full 4xFP4 + 2xNZ)
                        ub_nz = T.view(ub_v_scratch, (1, BLOCK_N, BLOCK_K), dtype="uint8")
                        ub_fp4_view = T.view(ub_accum, (NUM_FP4_STAGES, FP4_STAGE_BYTES), dtype="uint8")
                        ub_fp4_i8 = T.view(ub_accum, (NUM_FP4_STAGES, FP4_STAGE_BYTES), dtype="int8")

                        aiv0_st = T.alloc_local((64,), "int64")
                        v0_meta = T.alloc_local((4,), "int32")

                        num_routed_m_blks = T.call_extern(
                            "int32",
                            "tl_mega_s4::aiv0_init_and_metadata",
                            T.address_of(ws_u8[0]),
                            T.address_of(peer_offsets[0]),
                            T.address_of(cum_stats[0]),
                            T.address_of(aiv0_st[0]),
                            num_tokens,
                            rank_idx,
                            block_idx,
                        )

                        # Initialize UB reuse credits (4x FP4 stages for both Prefill & Decode; 2x NZ stages for Decode)
                        T.ascend_set_flag("V_MTE2", 0)
                        T.ascend_set_flag("V_MTE2", 1)
                        T.ascend_set_flag("V_MTE2", 2)
                        T.ascend_set_flag("V_MTE2", 3)
                        T.ascend_set_flag("MTE3_V", 0)
                        if low_latency:
                            T.ascend_set_flag("MTE3_V", 1)

                        s_fp4 = T.alloc_var("int32", init=0)
                        s_nz = T.alloc_var("int32", init=0)
                        s_l1b = T.alloc_var("int32", init=0)
                        v0_has_task = T.alloc_var("int32", init=1)

                        while v0_has_task == 1:
                            v0_has_task = T.call_extern(
                                "int32",
                                "tl_mega_s4::aiv0_next_task",
                                T.address_of(ws_u8[0]),
                                T.address_of(aiv0_st[0]),
                                num_tokens,
                                num_routed_m_blks,
                                block_idx,
                                T.address_of(v0_meta[0]),
                            )
                            if v0_has_task == 1:
                                v0_is_l1 = v0_meta[0]
                                v0_num_k = v0_meta[1]
                                v0_w_blk = v0_meta[2]
                                v0_l2_hint = v0_meta[3]
                                v0_k_blks = v0_num_k // BLOCK_K

                                for kb in T.serial(v0_k_blks):
                                    k0 = kb * BLOCK_K
                                    ev_fp4 = T.min(T.max(s_fp4, 0), 3)
                                    ev_nz = T.min(T.max(s_nz, 0), 1) if low_latency else 0
                                    ev_l1b = T.min(T.max(s_l1b, 0), 2)
                                    T.ascend_wait_flag("V_MTE2", ev_fp4)
                                    if low_latency:
                                        if v0_is_l1 == 1:
                                            T.call_extern(
                                                "handle",
                                                "tl_mega_s4::aiv0_load_fp4_stage",
                                                ev_fp4,
                                                T.address_of(w1_nz[0, 0, 0]),
                                                v0_w_blk,
                                                k0,
                                                BLOCK_K,
                                                hidden,
                                                v0_l2_hint,
                                            )
                                        else:
                                            T.call_extern(
                                                "handle",
                                                "tl_mega_s4::aiv0_load_fp4_stage",
                                                ev_fp4,
                                                T.address_of(w2_nz[0, 0, 0]),
                                                v0_w_blk,
                                                k0,
                                                BLOCK_K,
                                                intermediate_hidden,
                                                v0_l2_hint,
                                            )
                                    else:
                                        if v0_is_l1 == 1:
                                            T.call_extern(
                                                "handle",
                                                "tl_mega_s4::aiv0_load_fp4",
                                                T.address_of(ub_fp4_view[ev_fp4, 0]),
                                                T.address_of(w1_nz[0, 0, 0]),
                                                v0_w_blk,
                                                k0,
                                                BLOCK_K,
                                                hidden,
                                                v0_l2_hint,
                                            )
                                        else:
                                            T.call_extern(
                                                "handle",
                                                "tl_mega_s4::aiv0_load_fp4",
                                                T.address_of(ub_fp4_view[ev_fp4, 0]),
                                                T.address_of(w2_nz[0, 0, 0]),
                                                v0_w_blk,
                                                k0,
                                                BLOCK_K,
                                                intermediate_hidden,
                                                v0_l2_hint,
                                            )
                                    T.ascend_set_flag("MTE2_V", ev_fp4)

                                    T.ascend_wait_flag("MTE2_V", ev_fp4)
                                    T.ascend_wait_flag("MTE3_V", ev_nz)
                                    if low_latency:
                                        T.call_extern("handle", "tl_mega_s4::aiv0_dequant_fp4_to_nz", ev_fp4, ev_nz)
                                    else:
                                        tl_s4_dequant_fp4_to_fp8_ub(
                                            ub_fp4_i8, ev_fp4, ub_nz, 0, 1, FP4_STAGE_BYTES,
                                        )
                                    T.ascend_set_flag("V_MTE2", ev_fp4)
                                    T.ascend_set_flag("V_MTE3", ev_nz)

                                    T.ascend_wait_flag("V_MTE3", ev_nz)
                                    T.ascend_cross_core_wait_flag(4, "PIPE_MTE3", ev_l1b)
                                    if low_latency:
                                        T.call_extern("handle", "tl_mega_s4::aiv0_copy_nz_to_l1b_stage", T.address_of(l1b_0[0, 0]), s_l1b, ev_nz)
                                    else:
                                        if s_l1b == 0:
                                            T.call_extern("handle", "tl_mega_s4::aiv0_copy_nz_to_l1b", T.address_of(l1b_0[0, 0]), T.address_of(ub_nz[0, 0, 0]))
                                        elif s_l1b == 1:
                                            T.call_extern("handle", "tl_mega_s4::aiv0_copy_nz_to_l1b", T.address_of(l1b_1[0, 0]), T.address_of(ub_nz[0, 0, 0]))
                                        else:
                                            T.call_extern("handle", "tl_mega_s4::aiv0_copy_nz_to_l1b", T.address_of(l1b_2[0, 0]), T.address_of(ub_nz[0, 0, 0]))
                                    T.ascend_cross_core_set_flag(4, "PIPE_MTE3", ev_l1b)
                                    T.ascend_set_flag("MTE3_V", ev_nz)

                                    s_fp4 = (s_fp4 + 1) & 3
                                    if low_latency:
                                        s_nz = 1 - s_nz
                                    s_l1b = T.Select(s_l1b == 2, 0, s_l1b + 1)

                                    # Interleave 1 early streaming Combine Reduce + RMSNorm step per K-block (Prefill only)
                                    if not low_latency:
                                        T.call_extern(
                                            "handle",
                                            "tl_mega_s4::aiv0_early_reduce",
                                            T.address_of(ws_u8[0]),
                                            T.address_of(output[0, 0]),
                                            T.address_of(rms_weight[0]),
                                            T.address_of(aiv0_st[0]),
                                            num_tokens,
                                            rms_eps,
                                        )

                        if low_latency:
                            # Final reduction reuses the NZ storage after both L1 copies finish.
                            T.ascend_wait_flag("MTE3_V", 0)
                            T.ascend_wait_flag("MTE3_V", 1)
                        T.call_extern(
                            "handle",
                            "tl_mega_s4::aiv0_final_reduce",
                            T.address_of(ws_u8[0]),
                            T.address_of(output[0, 0]),
                            T.address_of(rms_weight[0]),
                            T.address_of(aiv0_st[0]),
                            num_tokens,
                            rank_idx,
                            block_idx,
                            rms_eps,
                        )
                    else:
                        # AIV1: UB [0..128K) = ub_accum, [128K..128.5K) = ub_rw_f32[0..127], [128.5K..129.5K) = ub_sf_i16[256..767]
                        ub_rw_f32 = T.view(ub_v_scratch, (V_SCRATCH_BYTES // 4,), dtype="float32")
                        ub_sf_i16 = T.view(ub_v_scratch, (V_SCRATCH_BYTES // 2,), dtype="int16")

                        aiv1_st = T.alloc_local((64,), "int64")
                        epi_meta = T.alloc_local((8,), "int32")

                        T.call_extern(
                            "handle",
                            "tl_mega_s4::aiv1_init",
                            T.address_of(ws_u8[0]),
                            T.address_of(peer_offsets[0]),
                            T.address_of(aiv1_st[0]),
                            num_tokens,
                            block_idx,
                        )

                        v1_done = T.alloc_var("int32", init=0)
                        while v1_done == 0:
                            epi_ready = T.call_extern(
                                "int32",
                                "tl_mega_s4::aiv1_poll_epilogue",
                                T.address_of(ws_u8[0]),
                                T.address_of(aiv1_st[0]),
                                num_tokens,
                                rank_idx,
                                block_idx,
                                T.address_of(epi_meta[0]),
                            )
                            if epi_ready == 1:
                                e_sh = epi_meta[0]
                                e_stg = epi_meta[1]
                                e_vm = epi_meta[2]
                                if e_sh == 1:
                                    tl_s4_swiglu_quant_inplace_ub(ub_accum, e_stg, ub_rw_f32, ub_sf_i16, e_vm, activation_clamp, False)
                                else:
                                    tl_s4_swiglu_quant_inplace_ub(ub_accum, e_stg, ub_rw_f32, ub_sf_i16, e_vm, activation_clamp, True)
                                T.call_extern(
                                    "handle",
                                    "tl_mega_s4::aiv1_finish_epilogue_stage",
                                    T.address_of(ws_u8[0]),
                                    T.address_of(aiv1_st[0]),
                                    block_idx,
                                    e_sh,
                                    e_stg,
                                    e_vm,
                                    epi_meta[3],
                                    epi_meta[4],
                                    epi_meta[5],
                                )
                            v1_done = T.call_extern(
                                "int32",
                                "tl_mega_s4::aiv1_tick_comm",
                                T.address_of(ws_u8[0]),
                                T.address_of(output[0, 0]),
                                T.address_of(rms_weight[0]),
                                T.address_of(aiv1_st[0]),
                                num_tokens,
                                rank_idx,
                                block_idx,
                                rms_eps,
                            )

                        T.call_extern(
                            "handle",
                            "tl_mega_s4::aiv1_final_reduce",
                            T.address_of(ws_u8[0]),
                            T.address_of(output[0, 0]),
                            T.address_of(rms_weight[0]),
                            T.address_of(aiv1_st[0]),
                            num_tokens,
                            rank_idx,
                            block_idx,
                            rms_eps,
                        )

        return kernel

    return _jit_factory(), ws_layout
