"""Stage 2 Single Persistent TileLang MixedKernel for Ascend 950DT Mega-MoE.

Closes all 5 Stage 2 gaps against `deep_gemm::mega_moe`:
  1. Single Persistent `T.MixedKernel(num_blocks)` fusing:
       - Optional Shared Expert FFN (FP8 x FP8 Linear1 + Clamp + SwiGLU + 1x32 MXFP8 Quant + Linear2)
       - Routed Expert FFN (FP8 x Packed FP4 Grouped Linear1 + Clamp + SwiGLU * topk_w + 1x32 MXFP8 Quant
         into Ring Buffer + Grouped Linear2 -> BF16)
       - Combine Reduce (+ optional fused RMSNorm) across K routed + optional 1 shared outputs
  2. Dynamic M-Block Consumption via `ProgressStage` (`kDispatched`, `kLinear1Ready`, `kLinear2Ready`,
     `kCombineSent`) with per-core sharded lock-free coherence (`mega_moe_sync_hooks.hpp`) and Ring Buffer
     wave reuse (`num_ring_blocks`).
  3. Shared Expert FFN + Combine Reduce (+ RMSNorm) unified inside the same persistent launch.
  4. Uses patched TileLang 8-bit NZ UB->L1B direct post-copy (`asc_copy_ub2l1`).
  5. AIV1 Non-blocking State Machine with `T.import_source` + `T.call_extern` Stage 3 communication hooks
     (`mm_aiv1_comm_tick_dispatch_pull`, `mm_aiv1_comm_tick_combine_push`) ready for 8-card Jetty/URMA.
"""

import sys
from pathlib import Path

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
from tilelang.layout import make_ascend_compact_nz_layout
from examples.ascend.deepgemm.config import GemmConfig, Major
from examples.ascend.deepgemm.kernels.common import COMPILE_FLAGS, MX_SF_DIVISOR
from examples.ascend.deepgemm.kernels.compute import make_compute
from examples.ascend.deepgemm.kernels.copy import make_gm_to_l1_copy, make_scale_copy

from combine_reduce_rmsnorm import (
    accum_bf16_to_f32_ub,
    cast_f32_to_bf16_ub,
    ref_combine_reduce_rmsnorm,
    zero_ub_f32,
)
from shared_expert_ffn import (
    interleave_shared_w1_gate_up,
    ref_mxfp8_matmul,
    ref_shared_swiglu_quant_torch,
    swiglu_quant_shared_ub,
)
import types
try:
    import deep_gemm  # noqa: F401
except Exception:
    sys.modules["deep_gemm"] = types.ModuleType("deep_gemm")

from tilelang_moe_ffn import (
    dequant_fp4_to_fp8_ub,
    interleave_w1_gate_up,
    scale_fp4_weight_sf,
    swiglu_weight_quant_ub,
    transform_fp4_weight_nz,
)


SYNC_HOOKS_PATH = Path(__file__).resolve().parent / "standalone_ops" / "mega_moe_sync_hooks.hpp"
SYNC_HOOKS_SRC = SYNC_HOOKS_PATH.read_text(encoding="utf-8")


def get_num_aic_cores() -> int:
    return int(torch.npu.get_device_properties(0).cube_core_num)


@T.macro
def rmsnorm_f32_inplace_to_bf16_ub(ub_acc, ub_w_inout, ub_sq, hidden: int, rms_eps: float):
    """Low-UB RMSNorm: reads weight from ub_w_inout (BF16) and writes BF16 result back into ub_w_inout."""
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
            w_bf16 = T.simd.vld(ub_w_inout[c * 128])
            w0_raw, w1_raw = T.simd.vintlv(zero_bf16, w_bf16)
            w0 = T.reinterpret(w0_raw, "float32x64")
            w1 = T.reinterpret(w1_raw, "float32x64")
            y0 = T.simd.vmul(T.simd.vmul(a0, inv_rms, mask_f32), w0, mask_f32)
            y1 = T.simd.vmul(T.simd.vmul(a1, inv_rms, mask_f32), w1, mask_f32)
            b0 = T.simd.vcvt(y0, "bfloat16", mask_f32)
            b1 = T.simd.vcvt(y1, "bfloat16", mask_f32)
            packed, _unused = T.simd.vdintlv(b0, b1)
            T.simd.vsts(ub_w_inout[c * 128], packed, mask16, "NORM_B16")


def build_routed_m_block_metadata(grouped_layout: torch.Tensor, block_m: int, align: int = 256):
    """Build per-M-block metadata tables (group_idx, m_start, actual_m) from psum grouped_layout."""
    layout_cpu = grouped_layout.cpu().tolist()
    E = len(layout_cpu)
    groups, starts, actuals = [], [], []
    for e in range(E):
        base = e * align
        # Support arbitrary padded stride deduced from layout
        if e == 0:
            m_e = layout_cpu[0]
            stride = align if m_e <= align else ((m_e + align - 1) // align) * align
            base = 0
        else:
            prev_end = layout_cpu[e - 1]
            base = ((prev_end + align - 1) // align) * align
            if base == 0 and prev_end == 0:
                base = e * align
            m_e = layout_cpu[e] - base
        if m_e <= 0:
            continue
        for off in range(0, m_e, block_m):
            groups.append(e)
            starts.append(base + off)
            actuals.append(min(block_m, m_e - off))
    device = grouped_layout.device
    return (
        torch.tensor(groups, dtype=torch.int32, device=device),
        torch.tensor(starts, dtype=torch.int32, device=device),
        torch.tensor(actuals, dtype=torch.int32, device=device),
    )


def init_progress_blocks(
    num_shared_m_blocks: int,
    num_routed_m_blocks: int,
    num_blocks: int,
    device: torch.device,
) -> torch.Tensor:
    """Allocate & initialize sharded ProgressStage table with `kDispatched=1` for Stage 2 local inputs."""
    total_prog = max(1, num_shared_m_blocks + num_routed_m_blocks)
    prog = torch.zeros((total_prog, 4, num_blocks), dtype=torch.int32, device=device)
    # In Stage 2 (local pre-dispatched inputs), shard 0 of kDispatched (stage=0) starts at 1.
    prog[:, 0, 0] = 1
    return prog.view(-1).contiguous()


@tilelang.jit(compile_flags=COMPILE_FLAGS)
def build_mega_moe_stage2_persistent(
    hidden: int,
    intermediate_hidden: int,
    shared_intermediate: int,
    num_topk: int,
    block_m: int = 256,
    mad_m: int = 128,
    mad_k: int = 256,
    num_ring_blocks: int = 32,
    has_shared: bool = True,
    enable_rmsnorm: bool = True,
    enable_combine_reduce: bool = True,
    enable_single_megakernel: bool = False,
    clamp_val: float = 7.0,
    rms_eps: float = 1e-6,
    num_blocks: int = 32,
):
    """Single Persistent T.MixedKernel fusing Shared FFN + Routed FFN (FP8xFP4) + optional Combine Reduce (+ RMSNorm).
    When `enable_single_megakernel=True` (Stage 3c), fuses 8-card Pull-Based Wave Dispatch (+ in-UB hardware
    `asc_transto5hd_b16` SF transpose), L1-gap/L2 Combine Push overlap, and Phase 3 Tail Combine + 2-Stage
    Reduce + Resident-W RMSNorm into ONE single kernel launch/rank."""
    block_n = 256
    block_k = 256
    mad_n = 128
    assert hidden % 256 == 0 and intermediate_hidden % 256 == 0
    if has_shared:
        assert shared_intermediate % 256 == 0

    num_tokens = T.dynamic("num_tokens")
    total_routed_m = T.dynamic("total_routed_m")
    num_groups = T.dynamic("num_groups")
    num_routed_m_blocks = T.dynamic("num_routed_m_blocks")
    num_prog_elems = T.dynamic("num_prog_elems")

    num_routed_l1_n_blocks = intermediate_hidden // 128
    num_l2_n_blocks = hidden // 256
    num_shared_l1_n_blocks = (shared_intermediate // 128) if has_shared else 1

    # Ascend 950DT 2-domain L2 locality partitioning (16 AICs per dielet -> each owns half of N-blocks)
    use_2_domains = (
        num_blocks % 2 == 0
        and num_routed_l1_n_blocks % 2 == 0
        and num_l2_n_blocks % 2 == 0
        and (not has_shared or num_shared_l1_n_blocks % 2 == 0)
    )
    num_domains = 2 if use_2_domains else 1
    cores_per_domain = num_blocks // num_domains
    local_routed_l1_n = num_routed_l1_n_blocks // num_domains
    local_l2_n = num_l2_n_blocks // num_domains
    local_shared_l1_n = num_shared_l1_n_blocks // num_domains if has_shared else 1

    num_k_blocks_h = hidden // block_k
    num_k_blocks_i = intermediate_hidden // block_k
    num_k_blocks_si = (shared_intermediate // block_k) if has_shared else 1

    shared_si_dim = shared_intermediate if has_shared else 256
    shared_n1 = 2 * shared_si_dim
    sf_k_h = hidden // MX_SF_DIVISOR
    sf_k_i = intermediate_hidden // MX_SF_DIVISOR
    sf_k_si = shared_si_dim // MX_SF_DIVISOR
    sf_k_blocks = min(4, min(num_k_blocks_h, num_k_blocks_i))
    sf_pairs_per_chunk = sf_k_blocks * (block_k // MX_SF_DIVISOR)

    fp4_tile_bytes = block_n * (block_k // 2)
    ring_rows = num_ring_blocks * block_m
    total_aivs = num_blocks * 2

    # Stage 3d L1 slot reuse (matches DeepGEMM-Ascend: kNumL1AStages=3, kNumL1BStages=3, kNumSFStages=4):
    # Shared FFN & Routed FFN reuse the SAME l1b buffer -> total L1 = 448 KiB <= 512 KiB,
    # MTE1_MTE2 flag count = 3 + 4 = 7 <= 8 (ZERO hardware flag spill, get_buf=0, rls_buf=0!)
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
        l2_ctrl_a=1,
        l2_ctrl_b=1,
        l2_ctrl_store_cd=0,
        num_blocks=num_blocks,
        direct_store=False,
    )

    num_mad_m_tiles = block_m // mad_m
    num_mad_n_tiles = block_n // mad_n  # 2
    copy_a = make_gm_to_l1_copy(Major.K, 1)
    copy_b = make_gm_to_l1_copy(Major.K, 1)
    copy_sfa = make_scale_copy(1)
    copy_sfb = make_scale_copy(1)
    compute_k_block = make_compute(config, Major.K, Major.K, blockscaled=True, operand_bits=8)

    @T.prim_func
    def kernel(
        # Routed inputs & FP4 weights
        gm_routed_x: T.Tensor((total_routed_m, hidden), "float8_e4m3fn"),
        gm_routed_x_sf: T.Tensor((sf_k_h, total_routed_m), "int16"),
        gm_routed_topk_w: T.Tensor((total_routed_m,), "float32"),
        gm_w1_nz: T.Tensor((num_groups, num_routed_l1_n_blocks, num_k_blocks_h, fp4_tile_bytes), "int8"),
        gm_w1_sf: T.Tensor((num_groups, sf_k_h, 2 * intermediate_hidden), "int16"),
        gm_w2_nz: T.Tensor((num_groups, num_l2_n_blocks, num_k_blocks_i, fp4_tile_bytes), "int8"),
        gm_w2_sf: T.Tensor((num_groups, sf_k_i, hidden), "int16"),
        # Routed M-block metadata
        gm_block_group: T.Tensor((num_routed_m_blocks,), "int32"),
        gm_block_m_start: T.Tensor((num_routed_m_blocks,), "int32"),
        gm_block_actual_m: T.Tensor((num_routed_m_blocks,), "int32"),
        # Shared Expert inputs & FP8 weights (dummy small tensors when has_shared=False)
        gm_shared_x: T.Tensor((num_tokens, hidden), "float8_e4m3fn"),
        gm_shared_x_sf: T.Tensor((sf_k_h, num_tokens), "int16"),
        gm_shared_w1: T.Tensor((shared_n1, hidden), "float8_e4m3fn"),
        gm_shared_w1_sf: T.Tensor((sf_k_h, shared_n1), "int16"),
        gm_shared_w2: T.Tensor((hidden, shared_si_dim), "float8_e4m3fn"),
        gm_shared_w2_sf: T.Tensor((sf_k_si, hidden), "int16"),
        # Workspace & Ring Buffer
        gm_shared_l2_x: T.Tensor((num_tokens, shared_si_dim), "float8_e4m3fn"),
        gm_shared_l2_sf: T.Tensor((sf_k_si, num_tokens), "int16"),
        gm_shared_out: T.Tensor((num_tokens, hidden), "bfloat16"),
        gm_ring_l2_x: T.Tensor((ring_rows, intermediate_hidden), "float8_e4m3fn"),
        gm_ring_l2_sf: T.Tensor((sf_k_i, ring_rows), "int16"),
        gm_routed_out: T.Tensor((total_routed_m, hidden), "bfloat16"),
        # ProgressStage & Stage 3 Comm Context
        gm_progress: T.Tensor((num_prog_elems,), "int32"),
        gm_comm_ctx: T.Tensor((24,), "int64"),
        # Combine Reduce & RMSNorm
        gm_token_routed_rows: T.Tensor((num_topk, num_tokens), "int32"),
        gm_rms_w: T.Tensor((hidden,), "bfloat16"),
        gm_final_out: T.Tensor((num_tokens, hidden), "bfloat16"),
        comm_epoch: T.int32,
    ):
        with T.MixedKernel(num_blocks) as (block_idx, sid):
            T.import_source(SYNC_HOOKS_SRC)
            # Unified Cube L1 / L0 buffers (Stage 3d: l1b reused across Shared FP8 & Routed FP4->FP8!)
            l1a = T.alloc_l1((block_m, block_k), "float8_e4m3fn")
            l1b = T.alloc_l1((block_n, block_k), "float8_e4m3fn")
            l1b_sh = l1b
            l1_sfa = T.alloc_l1((block_m, sf_pairs_per_chunk), "int16")
            l1_sfb = T.alloc_l1((block_n, sf_pairs_per_chunk), "int16")
            l0a = T.alloc_l0a((mad_m, mad_k), "float8_e4m3fn")
            l0b = T.alloc_l0b((mad_n, mad_k), "float8_e4m3fn")
            l0_sfa = T.alloc_l0a_sf(l0a, sf_dtype="int16")
            l0_sfb = T.alloc_l0b_sf(l0b, sf_dtype="int16")
            l0c = T.alloc_l0c((num_mad_m_tiles, num_mad_n_tiles, mad_m, mad_n), "float32")

            # AIV0 UB: FP4 -> FP8 NZ dequant
            ub_fp4 = T.alloc_shared((fp4_tile_bytes,), "int8")
            ub_fp8 = T.alloc_shared((block_n, block_k), "float8_e4m3fn")
            T.annotate_layout({ub_fp8: make_ascend_compact_nz_layout(ub_fp8)})

            # AIV1 UB: Gate/Up SwiGLU + Route Weight + MXFP8 Quant
            ub_gate = T.alloc_shared((mad_m, 128), "bfloat16")
            ub_up = T.alloc_shared((mad_m, 128), "bfloat16")
            ub_w = T.alloc_shared((mad_m,), "float32")
            ub_out_fp8 = T.alloc_shared((mad_m, 128), "float8_e4m3fn")
            ub_out_sf = T.alloc_shared((2, mad_m), "int16")

            # Phase 3 Combine Reduce (+ RMSNorm) compact UB OR In-Kernel Comm/Epilogue UB
            ub_sync_anchor = T.alloc_shared((16,), "int32")
            num_comb_push_stages = min(8, (84 * 1024) // (hidden * 2))
            aiv1_comm_bytes = num_comb_push_stages * hidden * 2
            aiv0_comm_bytes = 60 * 1024
            if enable_single_megakernel:
                ub_aiv0_comm = T.alloc_shared((aiv0_comm_bytes,), "uint8")
                ub_comb_push = T.alloc_shared((num_comb_push_stages * hidden,), "bfloat16")
            elif enable_combine_reduce:
                ub_red_buf = T.alloc_shared((hidden,), "bfloat16")
                ub_red_acc = T.alloc_shared((hidden,), "float32")
                ub_red_sq = T.alloc_shared((hidden // 128, 64), "float32")
            else:
                ub_comb_push = T.alloc_shared((num_comb_push_stages * hidden,), "bfloat16")

            ub_ver = 1 if (enable_combine_reduce and not enable_single_megakernel) else 2
            T.annotate_buffer_versions(
                {
                    l1a: 3,
                    l1b: 3,
                    l1_sfa: (4, "write_counter"),
                    l1_sfb: (4, "write_counter"),
                    l0a: 2,
                    l0b: 2,
                    ub_fp4: ub_ver,
                    ub_fp8: ub_ver,
                    ub_gate: (ub_ver, "auto"),
                    ub_up: (ub_ver, "auto"),
                    ub_w: (ub_ver, "auto"),
                    ub_out_fp8: (ub_ver, "auto"),
                    ub_out_sf: (ub_ver, "auto"),
                }
            )

            T.set_mmad_direction("n")
            domain_idx = block_idx // cores_per_domain
            local_core_idx = block_idx % cores_per_domain
            num_shared_m_blocks = T.ceildiv(num_tokens, block_m) if has_shared else 0

            # =====================================================================
            # PHASE 0 (Stage 3c): AIV0 Pull-Based Initial Waves Overlapped with Shared FFN!
            #   During Phase 1 Shared FFN (~365 us), AIV0 is 100% idle -> starts pulling
            #   Waves 0..aiv0_pull_waves-1 + in-UB hardware SF transpose immediately at t=0!
            # =====================================================================
            if enable_single_megakernel:
                if sid == 0:
                    T.evaluate(
                        T.call_extern(
                            "void",
                            "mega_moe_hooks::mm_stage3c_aiv0_pull_initial_waves",
                            T.address_of(gm_comm_ctx[0]),
                            T.address_of(gm_progress[0]),
                            T.address_of(ub_aiv0_comm[0]),
                            block_idx,
                            num_blocks,
                            aiv0_comm_bytes,
                        )
                    )

            # =====================================================================
            # PHASE 1: Shared Expert FFN (FP8 x FP8 Linear1+SwiGLU+Quant -> Linear2)
            #   N-Outer / M-Inner L2 swizzle: all 16 cores in each dielet broadcast-share
            #   the same weight N-block in lockstep while keeping each core's M-block hot!
            # =====================================================================
            if has_shared:
                total_sh_l1_dom = num_shared_m_blocks * local_shared_l1_n
                for t_it in T.serial(T.ceildiv(T.max(total_sh_l1_dom - local_core_idx, 0), cores_per_domain)):
                    local_task = local_core_idx + t_it * cores_per_domain
                    n_block_idx = domain_idx * local_shared_l1_n + (local_task // num_shared_m_blocks)
                    mb = local_task % num_shared_m_blocks
                    m_idx = mb * block_m
                    n_idx = n_block_idx * block_n
                    actual_m = T.min(T.max(num_tokens - m_idx, 1), block_m)
                    actual_n = block_n

                    for k_block_idx in range(num_k_blocks_h):
                        k_within_chunk = k_block_idx % sf_k_blocks
                        k_idx = k_block_idx * block_k
                        with T.Task():
                            copy_a(gm_shared_x, l1a, m_idx, k_idx, actual_m, block_k, 0)
                            copy_b(gm_shared_w1, l1b_sh, n_idx, k_idx, actual_n, block_k, 0)
                        if k_within_chunk == 0:
                            sf_pair_idx = k_idx // MX_SF_DIVISOR
                            chunk_sf_pairs = T.min(hidden - k_idx, sf_k_blocks * block_k) // MX_SF_DIVISOR
                            with T.Task():
                                copy_sfa(gm_shared_x_sf, l1_sfa, m_idx, sf_pair_idx, actual_m, chunk_sf_pairs, 0)
                                copy_sfb(gm_shared_w1_sf, l1_sfb, n_idx, sf_pair_idx, actual_n, chunk_sf_pairs, 0)
                        compute_k_block(
                            l1a, l1b_sh, l0a, l0b, l0c,
                            k_block_idx, num_k_blocks_h, actual_m, actual_n, block_k,
                            l1_sfa=l1_sfa, l1_sfb=l1_sfb, l0_sfa=l0_sfa, l0_sfb=l0_sfb,
                            k_within_chunk=k_within_chunk,
                        )
                    with T.Stage(0):
                        if sid == 1:
                            for m_mad_tile_idx in T.Unroll(num_mad_m_tiles, explicit=True):
                                m_mad_idx = m_mad_tile_idx * mad_m
                                if m_mad_idx < actual_m:
                                    eff_mad_m = T.min(actual_m - m_mad_idx, mad_m)
                                    for _ in T.serial(1):
                                        T.assume_no_conflict(gm_shared_l2_x)
                                        T.assume_no_conflict(gm_shared_l2_sf)
                                        T.copy(l0c[m_mad_tile_idx, 0, 0:eff_mad_m, 0:128], ub_gate[0:eff_mad_m, 0:128], unit_flag_ctrl=3)
                                        T.copy(l0c[m_mad_tile_idx, 1, 0:eff_mad_m, 0:128], ub_up[0:eff_mad_m, 0:128], unit_flag_ctrl=3)
                                        swiglu_quant_shared_ub(ub_gate, ub_up, ub_out_fp8, ub_out_sf, eff_mad_m, clamp_val)
                                        T.copy(
                                            ub_out_fp8[0:eff_mad_m, 0:128],
                                            gm_shared_l2_x[m_idx + m_mad_idx : m_idx + m_mad_idx + eff_mad_m, n_block_idx * 128 : n_block_idx * 128 + 128],
                                        )
                                        T.copy(
                                            ub_out_sf[0:2, 0:eff_mad_m],
                                            gm_shared_l2_sf[n_block_idx * 2 : n_block_idx * 2 + 2, m_idx + m_mad_idx : m_idx + m_mad_idx + eff_mad_m],
                                        )

                # Single wave-level handoff from Shared Linear1 (AIV1) -> Shared Linear2 (AIC)
                # In Stage 3c, AIV1 ALSO pulls Wave `aiv0_pull_waves` (e.g. Wave 2) during Shared Linear2!
                if sid == 1:
                    if enable_single_megakernel:
                        T.evaluate(
                            T.call_extern(
                                "void",
                                "mega_moe_hooks::mm_stage3c_aiv1_publish_shared_and_pull",
                                T.address_of(gm_comm_ctx[0]),
                                T.address_of(gm_progress[0]),
                                T.address_of(ub_comb_push[0]),
                                block_idx,
                                num_blocks,
                                aiv1_comm_bytes,
                            )
                        )
                    else:
                        T.evaluate(
                            T.call_extern(
                                "void",
                                "mega_moe_hooks::mm_wave_publish_aiv1",
                                T.address_of(ub_sync_anchor[0]),
                                T.address_of(gm_progress[0]),
                                0,  # slot 0 = Shared
                                1,  # kLinear1Ready
                                block_idx,
                                num_blocks,
                            )
                        )
                if not enable_single_megakernel:
                    T.evaluate(
                        T.call_extern(
                            "void",
                            "mega_moe_hooks::mm_wave_wait_all_aic",
                            T.address_of(gm_progress[0]),
                            0,  # slot 0 = Shared
                            1,  # kLinear1Ready
                            num_blocks,
                        )
                    )

                    # Shared Linear2 (non-megakernel mode: runs right after Shared Linear1)
                    total_sh_l2_dom = num_shared_m_blocks * local_l2_n
                    for t_it in T.serial(T.ceildiv(T.max(total_sh_l2_dom - local_core_idx, 0), cores_per_domain)):
                        local_task = local_core_idx + t_it * cores_per_domain
                        n_block_idx = domain_idx * local_l2_n + (local_task // num_shared_m_blocks)
                        mb = local_task % num_shared_m_blocks
                        m_idx = mb * block_m
                        n_idx = n_block_idx * block_n
                        actual_m = T.min(T.max(num_tokens - m_idx, 1), block_m)
                        actual_n = block_n

                        for k_block_idx in range(num_k_blocks_si):
                            k_within_chunk = k_block_idx % sf_k_blocks
                            k_idx = k_block_idx * block_k
                            with T.Task():
                                copy_a(gm_shared_l2_x, l1a, m_idx, k_idx, actual_m, block_k, 0)
                                copy_b(gm_shared_w2, l1b_sh, n_idx, k_idx, actual_n, block_k, 0)
                            if k_within_chunk == 0:
                                sf_pair_idx = k_idx // MX_SF_DIVISOR
                                chunk_sf_pairs = T.min(shared_si_dim - k_idx, sf_k_blocks * block_k) // MX_SF_DIVISOR
                                with T.Task():
                                    copy_sfa(gm_shared_l2_sf, l1_sfa, m_idx, sf_pair_idx, actual_m, chunk_sf_pairs, 0)
                                    copy_sfb(gm_shared_w2_sf, l1_sfb, n_idx, sf_pair_idx, actual_n, chunk_sf_pairs, 0)
                            compute_k_block(
                                l1a, l1b_sh, l0a, l0b, l0c,
                                k_block_idx, num_k_blocks_si, actual_m, actual_n, block_k,
                                l1_sfa=l1_sfa, l1_sfb=l1_sfb, l0_sfa=l0_sfa, l0_sfb=l0_sfb,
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
                                                gm_shared_out[m_idx + m_mad_idx : m_idx + m_mad_idx + eff_mad_m, n_idx + n_mad_idx : n_idx + n_mad_idx + eff_mad_n],
                                                unit_flag_ctrl=3,
                                            )

                    if enable_combine_reduce:
                        T.evaluate(
                            T.call_extern(
                                "void",
                                "mega_moe_hooks::mm_wave_publish_aic",
                                T.address_of(l0c[0, 0, 0, 0]),
                                T.address_of(gm_progress[0]),
                                0,  # slot 0 = Shared
                                2,  # kLinear2Ready
                                block_idx,
                                num_blocks,
                            )
                        )

            # =====================================================================
            # PHASE 2: Routed Expert FFN (FP8 x Packed FP4) in Ring-Buffer Waves
            #   with In-Kernel Pull Dispatch & Wave Combine Push Overlap!
            # =====================================================================
            if not enable_single_megakernel:
                T.evaluate(
                    T.call_extern(
                        "void",
                        "mega_moe_hooks::mm_wait_dispatched_aic",
                        T.address_of(gm_progress[0]),
                        0,  # kDispatched published by Phase 0
                        num_blocks,
                    )
                )
            num_waves = T.ceildiv(num_routed_m_blocks, num_ring_blocks)
            for wave in T.serial(num_waves):
                wave_start = wave * num_ring_blocks
                wave_m_blocks = T.min(num_routed_m_blocks - wave_start, num_ring_blocks)

                if enable_single_megakernel:
                    # Wait for per-wave kDispatched (already ready in 0 ns for overlapped waves!)
                    T.evaluate(
                        T.call_extern(
                            "void",
                            "mega_moe_hooks::mm_wave_wait_all_aic",
                            T.address_of(gm_progress[0]),
                            1 + wave,
                            0,  # kDispatched
                            num_blocks,
                        )
                    )

                # Sub-phase 2a: Routed Linear1 + Clamp + SwiGLU * topk_w + MXFP8 Quant -> Ring Buffer
                # N-Outer / M-Inner L2 swizzle: keeps each core's M-block hot across N-blocks while
                # consecutive cores (same expert) lockstep-share weights in dielet L2!
                wave_l1_tasks_dom = wave_m_blocks * local_routed_l1_n
                num_l1_tiles_core = T.ceildiv(T.max(wave_l1_tasks_dom - local_core_idx, 0), cores_per_domain)
                for t_it in T.serial(num_l1_tiles_core):
                    local_task = local_core_idx + t_it * cores_per_domain
                    n_block_idx = domain_idx * local_routed_l1_n + (local_task // wave_m_blocks)
                    local_mb = local_task % wave_m_blocks
                    mb = wave_start + local_mb
                    group_idx = gm_block_group[mb]
                    m_idx = gm_block_m_start[mb]
                    actual_m = T.min(T.max(gm_block_actual_m[mb], 1), block_m)
                    ring_m_idx = local_mb * block_m
                    n_idx = n_block_idx * block_n
                    actual_n = block_n

                    for k_block_idx in range(num_k_blocks_h):
                        k_within_chunk = k_block_idx % sf_k_blocks
                        k_idx = k_block_idx * block_k
                        if sid == 0:
                            T.copy(gm_w1_nz[group_idx, n_block_idx, k_block_idx, 0:fp4_tile_bytes], ub_fp4[0:fp4_tile_bytes], l2_cache_ctrl=0)
                            dequant_fp4_to_fp8_ub(ub_fp4, ub_fp8, fp4_tile_bytes)
                            T.copy(ub_fp8[0:block_n, 0:block_k], l1b[0:block_n, 0:block_k])
                        with T.Task():
                            copy_a(gm_routed_x, l1a, m_idx, k_idx, block_m, block_k, 0)
                        if k_within_chunk == 0:
                            sf_pair_idx = k_idx // MX_SF_DIVISOR
                            chunk_sf_pairs = T.min(hidden - k_idx, sf_k_blocks * block_k) // MX_SF_DIVISOR
                            with T.Task():
                                copy_sfa(gm_routed_x_sf, l1_sfa, m_idx, sf_pair_idx, block_m, chunk_sf_pairs, 0)
                                copy_sfb(gm_w1_sf, l1_sfb, n_idx, sf_pair_idx, actual_n, chunk_sf_pairs, group_idx)
                        compute_k_block(
                            l1a, l1b, l0a, l0b, l0c,
                            k_block_idx, num_k_blocks_h, block_m, actual_n, block_k,
                            l1_sfa=l1_sfa, l1_sfb=l1_sfb, l0_sfa=l0_sfa, l0_sfb=l0_sfb,
                            k_within_chunk=k_within_chunk,
                        )
                    with T.Stage(0):
                        if sid == 1:
                            for m_mad_tile_idx in T.Unroll(num_mad_m_tiles, explicit=True):
                                m_mad_idx = m_mad_tile_idx * mad_m
                                if m_mad_idx < actual_m:
                                    eff_mad_m = T.min(actual_m - m_mad_idx, mad_m)
                                    for _ in T.serial(1):
                                        T.assume_no_conflict(gm_ring_l2_x)
                                        T.assume_no_conflict(gm_ring_l2_sf)
                                        T.copy(l0c[m_mad_tile_idx, 0, 0:eff_mad_m, 0:128], ub_gate[0:eff_mad_m, 0:128], unit_flag_ctrl=3)
                                        T.copy(l0c[m_mad_tile_idx, 1, 0:eff_mad_m, 0:128], ub_up[0:eff_mad_m, 0:128], unit_flag_ctrl=3)
                                        T.copy(gm_routed_topk_w[m_idx + m_mad_idx : m_idx + m_mad_idx + eff_mad_m], ub_w[0:eff_mad_m])
                                        swiglu_weight_quant_ub(ub_gate, ub_up, ub_w, ub_out_fp8, ub_out_sf, eff_mad_m, clamp_val)
                                        T.copy(
                                            ub_out_fp8[0:eff_mad_m, 0:128],
                                            gm_ring_l2_x[ring_m_idx + m_mad_idx : ring_m_idx + m_mad_idx + eff_mad_m, n_block_idx * 128 : n_block_idx * 128 + 128],
                                        )
                                        T.copy(
                                            ub_out_sf[0:2, 0:eff_mad_m],
                                            gm_ring_l2_sf[n_block_idx * 2 : n_block_idx * 2 + 2, ring_m_idx + m_mad_idx : ring_m_idx + m_mad_idx + eff_mad_m],
                                        )

                    if enable_single_megakernel:
                        if sid == 1:
                            T.evaluate(
                                T.call_extern(
                                    "void",
                                    "mega_moe_hooks::mm_stage3c_aiv1_l1_tile_comm",
                                    T.address_of(ub_out_sf[0, 0]),
                                    T.address_of(gm_comm_ctx[0]),
                                    T.address_of(gm_progress[0]),
                                    T.address_of(ub_comb_push[0]),
                                    wave,
                                    t_it,
                                    block_idx,
                                    num_blocks,
                                    aiv1_comm_bytes,
                                )
                            )

                # Stage 3d: AIV0 fires first half of its cooperative Combine Push share for Wave `wave - 1`
                # asynchronously in the idle gap between Routed L1 end and Routed L2 start!
                if enable_single_megakernel:
                    if sid == 0:
                        T.evaluate(
                            T.call_extern(
                                "void",
                                "mega_moe_hooks::mm_stage3d_aiv0_coop_combine",
                                T.address_of(ub_fp4[0]),
                                T.address_of(gm_comm_ctx[0]),
                                T.address_of(gm_progress[0]),
                                T.address_of(ub_aiv0_comm[0]),
                                wave,
                                0,  # half 0 (post-L1)
                                block_idx,
                                num_blocks,
                                aiv0_comm_bytes,
                            )
                        )

                # Atomic-order wave handoff: FIRST publishes kLinear1Ready to release AIC for Wave `wave` Linear2,
                # THEN overlaps Dispatch Pull / Combine Push on idle AIV1 while AIC+AIV0 compute Linear2!
                if sid == 1:
                    if enable_single_megakernel:
                        T.evaluate(
                            T.call_extern(
                                "void",
                                "mega_moe_hooks::mm_stage3c_aiv1_publish_and_comm_wave",
                                T.address_of(gm_comm_ctx[0]),
                                T.address_of(gm_progress[0]),
                                T.address_of(ub_comb_push[0]),
                                wave,
                                num_l1_tiles_core,
                                block_idx,
                                num_blocks,
                                aiv1_comm_bytes,
                            )
                        )
                    elif not enable_combine_reduce:
                        ready_row_end = T.if_then_else(wave > 0, gm_block_m_start[wave * num_ring_blocks], 0)
                        T.evaluate(
                            T.call_extern(
                                "void",
                                "mega_moe_hooks::mm_aiv1_publish_and_push_wave",
                                T.address_of(gm_comm_ctx[0]),
                                T.address_of(gm_progress[0]),
                                T.address_of(ub_comb_push[0]),
                                wave,
                                ready_row_end,
                                block_idx,
                                num_blocks,
                                num_comb_push_stages,
                            )
                        )
                    else:
                        T.evaluate(
                            T.call_extern(
                                "void",
                                "mega_moe_hooks::mm_wave_publish_aiv1",
                                T.address_of(ub_sync_anchor[0]),
                                T.address_of(gm_progress[0]),
                                1 + wave,
                                1,  # kLinear1Ready
                                block_idx,
                                num_blocks,
                            )
                        )

                T.evaluate(
                    T.call_extern(
                        "void",
                        "mega_moe_hooks::mm_wave_wait_all_aic",
                        T.address_of(gm_progress[0]),
                        1 + wave,
                        1,  # kLinear1Ready
                        num_blocks,
                    )
                )

                # Sub-phase 2b: Routed Linear2 (FP8 x FP4 -> BF16), N-Outer / M-Inner L2 swizzle
                wave_l2_tasks_dom = wave_m_blocks * local_l2_n
                for t_it in T.serial(T.ceildiv(T.max(wave_l2_tasks_dom - local_core_idx, 0), cores_per_domain)):
                    local_task = local_core_idx + t_it * cores_per_domain
                    n_block_idx = domain_idx * local_l2_n + (local_task // wave_m_blocks)
                    local_mb = local_task % wave_m_blocks
                    mb = wave_start + local_mb
                    group_idx = gm_block_group[mb]
                    m_idx = gm_block_m_start[mb]
                    actual_m = T.min(T.max(gm_block_actual_m[mb], 1), block_m)
                    ring_m_idx = local_mb * block_m
                    n_idx = n_block_idx * block_n
                    actual_n = block_n

                    for k_block_idx in range(num_k_blocks_i):
                        k_within_chunk = k_block_idx % sf_k_blocks
                        k_idx = k_block_idx * block_k
                        if sid == 0:
                            T.copy(gm_w2_nz[group_idx, n_block_idx, k_block_idx, 0:fp4_tile_bytes], ub_fp4[0:fp4_tile_bytes], l2_cache_ctrl=0)
                            dequant_fp4_to_fp8_ub(ub_fp4, ub_fp8, fp4_tile_bytes)
                            T.copy(ub_fp8[0:block_n, 0:block_k], l1b[0:block_n, 0:block_k])
                        with T.Task():
                            copy_a(gm_ring_l2_x, l1a, ring_m_idx, k_idx, block_m, block_k, 0)
                        if k_within_chunk == 0:
                            sf_pair_idx = k_idx // MX_SF_DIVISOR
                            chunk_sf_pairs = T.min(intermediate_hidden - k_idx, sf_k_blocks * block_k) // MX_SF_DIVISOR
                            with T.Task():
                                copy_sfa(gm_ring_l2_sf, l1_sfa, ring_m_idx, sf_pair_idx, block_m, chunk_sf_pairs, 0)
                                copy_sfb(gm_w2_sf, l1_sfb, n_idx, sf_pair_idx, actual_n, chunk_sf_pairs, group_idx)
                        compute_k_block(
                            l1a, l1b, l0a, l0b, l0c,
                            k_block_idx, num_k_blocks_i, block_m, actual_n, block_k,
                            l1_sfa=l1_sfa, l1_sfb=l1_sfb, l0_sfa=l0_sfa, l0_sfb=l0_sfb,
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
                                            gm_routed_out[m_idx + m_mad_idx : m_idx + m_mad_idx + eff_mad_m, n_idx + n_mad_idx : n_idx + n_mad_idx + eff_mad_n],
                                            unit_flag_ctrl=3,
                                        )

                # Stage 3d: AIV0 fires second half of its cooperative Combine Push share for Wave `wave - 1`
                # asynchronously in the idle gap after Routed L2 exits (anchored on ub_fp4 so AutoSchedule never hoists)!
                if enable_single_megakernel:
                    if sid == 0:
                        T.evaluate(
                            T.call_extern(
                                "void",
                                "mega_moe_hooks::mm_stage3d_aiv0_coop_combine",
                                T.address_of(ub_fp4[0]),
                                T.address_of(gm_comm_ctx[0]),
                                T.address_of(gm_progress[0]),
                                T.address_of(ub_aiv0_comm[0]),
                                wave,
                                1,  # half 1 (post-L2)
                                block_idx,
                                num_blocks,
                                aiv0_comm_bytes,
                            )
                        )

                # Wave-level completion publish from AIC Linear2 -> AIV1 (anchored on float32 l0c so AutoSchedule never hoists!)
                T.evaluate(
                    T.call_extern(
                        "void",
                        "mega_moe_hooks::mm_wave_publish_aic",
                        T.address_of(l0c[0, 0, 0, 0]),
                        T.address_of(gm_progress[0]),
                        1 + wave,
                        2,  # kLinear2Ready
                        block_idx,
                        num_blocks,
                    )
                )
                if sid == 1:
                    if wave + 1 < num_waves:
                        T.evaluate(
                            T.call_extern(
                                "void",
                                "mega_moe_hooks::mm_wave_wait_all_aiv",
                                T.address_of(ub_sync_anchor[0]),
                                T.address_of(gm_progress[0]),
                                1 + wave,
                                2,  # kLinear2Ready
                                num_blocks,
                            )
                        )

            # =====================================================================
            # PHASE 3: Concurrent AIC Shared Linear2 + 64-AIV Tail Combine & Epilogue!
            #   - AIC runs Shared Linear2 (100% AIC-only FP8xFP8!) STRICTLY IN PARALLEL with
            #     all 64 AIVs pushing Final-Wave Combine + Peer Barrier (~200-260 us hidden!)
            #   - Then 64 AIVs wait Shared kLinear2Ready (0 ns if already done!) and execute
            #     2D-DMA unrolled FP32 Combine Reduce + Resident-W RMSNorm + Self-Reset!
            # =====================================================================
            if enable_single_megakernel:
                if has_shared:
                    T.evaluate(
                        T.call_extern(
                            "void",
                            "mega_moe_hooks::mm_wave_wait_all_aic",
                            T.address_of(gm_progress[0]),
                            0,  # slot 0 = Shared
                            1,  # kLinear1Ready (already ready since Phase 1!)
                            num_blocks,
                        )
                    )
                    total_sh_l2_dom = num_shared_m_blocks * local_l2_n
                    for t_it in T.serial(T.ceildiv(T.max(total_sh_l2_dom - local_core_idx, 0), cores_per_domain)):
                        local_task = local_core_idx + t_it * cores_per_domain
                        n_block_idx = domain_idx * local_l2_n + (local_task // num_shared_m_blocks)
                        mb = local_task % num_shared_m_blocks
                        m_idx = mb * block_m
                        n_idx = n_block_idx * block_n
                        actual_m = T.min(T.max(num_tokens - m_idx, 1), block_m)
                        actual_n = block_n

                        for k_block_idx in range(num_k_blocks_si):
                            k_within_chunk = k_block_idx % sf_k_blocks
                            k_idx = k_block_idx * block_k
                            with T.Task():
                                copy_a(gm_shared_l2_x, l1a, m_idx, k_idx, actual_m, block_k, 0)
                                copy_b(gm_shared_w2, l1b_sh, n_idx, k_idx, actual_n, block_k, 0)
                            if k_within_chunk == 0:
                                sf_pair_idx = k_idx // MX_SF_DIVISOR
                                chunk_sf_pairs = T.min(shared_si_dim - k_idx, sf_k_blocks * block_k) // MX_SF_DIVISOR
                                with T.Task():
                                    copy_sfa(gm_shared_l2_sf, l1_sfa, m_idx, sf_pair_idx, actual_m, chunk_sf_pairs, 0)
                                    copy_sfb(gm_shared_w2_sf, l1_sfb, n_idx, sf_pair_idx, actual_n, chunk_sf_pairs, 0)
                            compute_k_block(
                                l1a, l1b_sh, l0a, l0b, l0c,
                                k_block_idx, num_k_blocks_si, actual_m, actual_n, block_k,
                                l1_sfa=l1_sfa, l1_sfb=l1_sfb, l0_sfa=l0_sfa, l0_sfb=l0_sfb,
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
                                                gm_shared_out[m_idx + m_mad_idx : m_idx + m_mad_idx + eff_mad_m, n_idx + n_mad_idx : n_idx + n_mad_idx + eff_mad_n],
                                                unit_flag_ctrl=3,
                                            )
                    T.evaluate(
                        T.call_extern(
                            "void",
                            "mega_moe_hooks::mm_wave_publish_aic",
                            T.address_of(l0c[0, 0, 0, 0]),
                            T.address_of(gm_progress[0]),
                            0,  # slot 0 = Shared
                            2,  # kLinear2Ready
                            block_idx,
                            num_blocks,
                        )
                    )
                if sid == 0:
                    T.evaluate(
                        T.call_extern(
                            "void",
                            "mega_moe_hooks::mm_stage3c_epilogue_all",
                            T.address_of(gm_comm_ctx[0]),
                            T.address_of(gm_progress[0]),
                            T.address_of(ub_aiv0_comm[0]),
                            block_idx,
                            0,
                            num_blocks,
                            aiv0_comm_bytes,
                            comm_epoch,
                            T.float32(rms_eps),
                        )
                    )
                if sid == 1:
                    T.evaluate(
                        T.call_extern(
                            "void",
                            "mega_moe_hooks::mm_stage3c_epilogue_all",
                            T.address_of(gm_comm_ctx[0]),
                            T.address_of(gm_progress[0]),
                            T.address_of(ub_comb_push[0]),
                            block_idx,
                            1,
                            num_blocks,
                            aiv1_comm_bytes,
                            comm_epoch,
                            T.float32(rms_eps),
                        )
                    )
            elif enable_combine_reduce:
                vec_idx = block_idx * 2 + sid
                for it in T.serial(T.ceildiv(num_tokens, total_aivs)):
                    if it == 0:
                        if has_shared:
                            T.evaluate(
                                T.call_extern(
                                    "void",
                                    "mega_moe_hooks::mm_wave_wait_all_aiv",
                                    T.address_of(ub_red_buf[0]),
                                    T.address_of(gm_progress[0]),
                                    0,  # slot 0 = Shared
                                    2,  # kLinear2Ready
                                    num_blocks,
                                )
                            )
                        for w_wait in T.serial(num_waves):
                            T.evaluate(
                                T.call_extern(
                                    "void",
                                    "mega_moe_hooks::mm_wave_wait_all_aiv",
                                    T.address_of(ub_red_buf[0]),
                                    T.address_of(gm_progress[0]),
                                    1 + w_wait,
                                    2,  # kLinear2Ready
                                    num_blocks,
                                )
                            )
                    t = vec_idx + it * total_aivs
                    if t < num_tokens:
                        zero_ub_f32(ub_red_acc, hidden)
                        for k_slot in T.serial(num_topk):
                            row_id = gm_token_routed_rows[k_slot, t]
                            if row_id >= 0:
                                T.copy(gm_routed_out[row_id, 0:hidden], ub_red_buf[0:hidden])
                                accum_bf16_to_f32_ub(ub_red_buf, ub_red_acc, hidden)
                        if has_shared:
                            T.copy(gm_shared_out[t, 0:hidden], ub_red_buf[0:hidden])
                            accum_bf16_to_f32_ub(ub_red_buf, ub_red_acc, hidden)
                        if enable_rmsnorm:
                            T.copy(gm_rms_w[0:hidden], ub_red_buf[0:hidden])
                            rmsnorm_f32_inplace_to_bf16_ub(ub_red_acc, ub_red_buf, ub_red_sq, hidden, rms_eps)
                            T.copy(ub_red_buf[0:hidden], gm_final_out[t, 0:hidden])
                        else:
                            cast_f32_to_bf16_ub(ub_red_acc, ub_red_buf, hidden)
                            T.copy(ub_red_buf[0:hidden], gm_final_out[t, 0:hidden])

    return kernel


def bench_op(fn, warmup=5, repeat=20):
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
    import types
    sys.modules.setdefault("deep_gemm", types.ModuleType("deep_gemm"))
    from tilelang_moe_ffn import build_fp8_fp4_grouped_gemm1_swiglu_quant, build_fp8_fp4_grouped_gemm2
    from shared_expert_ffn import build_shared_gemm1_swiglu_quant, build_shared_gemm2
    from combine_reduce_rmsnorm import build_combine_reduce_rmsnorm

    device = torch.device("npu:0")
    torch.npu.set_device(device)
    tilelang.set_log_level("ERROR")
    try:
        import z3
        z3.set_param("timeout", 2000)
    except Exception:
        pass
    num_cores = get_num_aic_cores()

    # Stage 2 unified verification & benchmark configs:
    # (name, T_tok, E, K, H, I, SI, bm, mm, mk, ring_blocks, has_shared, enable_rms)
    configs = [
        ("T=256,  H=5120, I=2304, E=48, K=6 (NoShared)",   256,  48, 6, 5120, 2304, 2304, 256, 128, 256, 32, False, False),
        ("T=4096, H=5120, I=2304, E=48, K=6 (Shared+RMS)", 4096, 48, 6, 5120, 2304, 2304, 256, 128, 256, 32, True,  True),
        ("T=4096, H=5120, I=2304, E=48, K=6 (NoShared)",   4096, 48, 6, 5120, 2304, 2304, 256, 128, 256, 32, False, False),
        ("T=4096, H=7168, I=3072, E=48, K=6 (Shared+RMS)", 4096, 48, 6, 7168, 3072, 3072, 256, 128, 256, 32, True,  True),
    ]
    clamp_val = 7.0
    rms_eps = 1e-6

    print(f"=== Stage 2 Single Persistent MixedKernel Verification & Benchmark ({num_cores} AIC / {num_cores * 2} AIV) ===", flush=True)
    sel_idx = int(sys.argv[1]) if len(sys.argv) > 1 else -1
    for cfg_idx, (name, T_tok, E, K, H, I, SI, bm, mm, mk, ring_blks, has_sh, en_rms) in enumerate(configs):
        if sel_idx >= 0 and cfg_idx != sel_idx:
            continue
        torch.npu.manual_seed(42)
        m_g = (T_tok * K) // E
        align = 256
        padded = ((m_g + align - 1) // align) * align
        total_routed_m = E * padded
        layout = torch.tensor([g * padded + m_g for g in range(E)], dtype=torch.int32, device=device)

        # Build routed M-block metadata
        blk_group, blk_m_start, blk_actual_m = build_routed_m_block_metadata(layout, block_m=bm, align=align)
        num_routed_m_blks = int(blk_group.numel())
        num_shared_m_blks = ((T_tok + bm - 1) // bm) if has_sh else 0

        # Build deterministic token -> routed row mapping [K, T_tok]
        valid_rows_list = []
        for g in range(E):
            valid_rows_list.append(torch.arange(g * padded, g * padded + m_g, dtype=torch.int32, device=device))
        all_valid_rows = torch.cat(valid_rows_list, dim=0)  # length = E * m_g = T_tok * K
        token_routed_rows = all_valid_rows.view(K, T_tok).contiguous()

        # Routed inputs & FP4 weights
        rx = (torch.randn((total_routed_m, H), dtype=torch.bfloat16, device=device) * 2).to(torch.float8_e4m3fn)
        rx_sf_u8 = torch.randint(123, 130, (H // 32, total_routed_m), dtype=torch.uint8, device=device)
        rx_sf = (rx_sf_u8[0::2].to(torch.int16) | (rx_sf_u8[1::2].to(torch.int16) << 8)).contiguous()
        topk_w = torch.rand((total_routed_m,), dtype=torch.float32, device=device) * 0.5 + 0.1

        w1 = torch.randint(-128, 128, (E, 2 * I, H // 2), dtype=torch.int8, device=device)
        w1_sf_u8 = torch.randint(123, 129, (E, H // 32, 2 * I), dtype=torch.uint8, device=device)
        w1_sf = (w1_sf_u8[:, 0::2, :].to(torch.int16) | (w1_sf_u8[:, 1::2, :].to(torch.int16) << 8)).contiguous()
        w1_int, w1_sf_int = interleave_w1_gate_up(w1, w1_sf, block_n=256)
        w1_nz = transform_fp4_weight_nz(w1_int, block_n=256, block_k=256)
        w1_sf_scaled = scale_fp4_weight_sf(w1_sf_int)

        w2 = torch.randint(-128, 128, (E, H, I // 2), dtype=torch.int8, device=device)
        w2_sf_u8 = torch.randint(123, 129, (E, I // 32, H), dtype=torch.uint8, device=device)
        w2_sf = (w2_sf_u8[:, 0::2, :].to(torch.int16) | (w2_sf_u8[:, 1::2, :].to(torch.int16) << 8)).contiguous()
        w2_nz = transform_fp4_weight_nz(w2, block_n=256, block_k=256)
        w2_sf_scaled = scale_fp4_weight_sf(w2_sf)

        # Shared inputs & FP8 weights
        sh_x = (torch.randn((T_tok, H), dtype=torch.bfloat16, device=device) * 2).to(torch.float8_e4m3fn)
        sh_x_sf_u8 = torch.randint(123, 130, (H // 32, T_tok), dtype=torch.uint8, device=device)
        sh_x_sf = (sh_x_sf_u8[0::2].to(torch.int16) | (sh_x_sf_u8[1::2].to(torch.int16) << 8)).contiguous()
        sh_si_alloc = SI if has_sh else 256
        sh_w1 = (torch.randn((2 * sh_si_alloc, H), dtype=torch.bfloat16, device=device) * 2).to(torch.float8_e4m3fn)
        sh_w1_sf_u8 = torch.randint(123, 129, (H // 32, 2 * sh_si_alloc), dtype=torch.uint8, device=device)
        sh_w1_sf = (sh_w1_sf_u8[0::2].to(torch.int16) | (sh_w1_sf_u8[1::2].to(torch.int16) << 8)).contiguous()
        sh_w1_int, sh_w1_sf_int = interleave_shared_w1_gate_up(sh_w1, sh_w1_sf, block_n=256)
        sh_w2 = (torch.randn((H, sh_si_alloc), dtype=torch.bfloat16, device=device) * 2).to(torch.float8_e4m3fn)
        sh_w2_sf_u8 = torch.randint(123, 129, (sh_si_alloc // 32, H), dtype=torch.uint8, device=device)
        sh_w2_sf = (sh_w2_sf_u8[0::2].to(torch.int16) | (sh_w2_sf_u8[1::2].to(torch.int16) << 8)).contiguous()

        rms_w = (torch.randn((H,), dtype=torch.bfloat16, device=device) * 0.2 + 1.0).contiguous()

        # Workspace & Ring Buffer
        sh_l2_x = torch.empty((T_tok, sh_si_alloc), dtype=torch.float8_e4m3fn, device=device)
        sh_l2_sf = torch.empty((sh_si_alloc // 64, T_tok), dtype=torch.int16, device=device)
        sh_out = torch.empty((T_tok, H), dtype=torch.bfloat16, device=device)
        ring_l2_x = torch.empty((ring_blks * bm, I), dtype=torch.float8_e4m3fn, device=device)
        ring_l2_sf = torch.empty((I // 64, ring_blks * bm), dtype=torch.int16, device=device)
        routed_out = torch.empty((total_routed_m, H), dtype=torch.bfloat16, device=device)
        final_out = torch.empty((T_tok, H), dtype=torch.bfloat16, device=device)
        comm_ctx = torch.zeros((24,), dtype=torch.int64, device=device)

        # Build Persistent Stage 2 MixedKernel
        mega_kern = build_mega_moe_stage2_persistent(
            hidden=H,
            intermediate_hidden=I,
            shared_intermediate=SI,
            num_topk=K,
            block_m=bm,
            mad_m=mm,
            mad_k=mk,
            num_ring_blocks=ring_blks,
            has_shared=has_sh,
            enable_rmsnorm=en_rms,
            clamp_val=clamp_val,
            rms_eps=rms_eps,
            num_blocks=num_cores,
        )

        # Build Multi-Kernel Baseline (5 separate launches: Shared K1 + Shared K2 + Routed K1 + Routed K2 + Reduce)
        rk1 = build_fp8_fp4_grouped_gemm1_swiglu_quant(I, H, bm, mm, mk, clamp_val=clamp_val, num_blocks=num_cores)
        rk2_mm, rk2_mk = (256, 128) if bm == 256 else (mm, mk)
        rk2 = build_fp8_fp4_grouped_gemm2(H, I, bm, rk2_mm, rk2_mk, num_blocks=num_cores)
        sk1 = build_shared_gemm1_swiglu_quant(SI, H, bm, mm, mk, clamp_val=clamp_val, num_blocks=num_cores) if has_sh else None
        sk2 = build_shared_gemm2(H, SI, bm, rk2_mm, rk2_mk, num_blocks=num_cores) if has_sh else None
        num_comb_in = K + (1 if has_sh else 0)
        red_k = build_combine_reduce_rmsnorm(H, num_comb_in, enable_rmsnorm=en_rms, out_dtype="bfloat16", rms_eps=rms_eps, num_blocks=num_cores)

        ref_r_l2_x = torch.empty((total_routed_m, I), dtype=torch.float8_e4m3fn, device=device)
        ref_r_l2_sf = torch.empty((I // 64, total_routed_m), dtype=torch.int16, device=device)
        ref_r_out = torch.empty((total_routed_m, H), dtype=torch.bfloat16, device=device)
        ref_sh_l2_x = torch.empty((T_tok, sh_si_alloc), dtype=torch.float8_e4m3fn, device=device)
        ref_sh_l2_sf = torch.empty((sh_si_alloc // 64, T_tok), dtype=torch.int16, device=device)
        ref_sh_out = torch.empty((T_tok, H), dtype=torch.bfloat16, device=device)
        ref_comb_in = torch.empty((num_comb_in, T_tok, H), dtype=torch.bfloat16, device=device)
        ref_valid_mask = torch.ones((num_comb_in, T_tok), dtype=torch.int32, device=device)
        ref_final_out = torch.empty((T_tok, H), dtype=torch.bfloat16, device=device)

        def run_persistent():
            prog = init_progress_blocks(num_shared_m_blks, num_routed_m_blks, num_cores, device)
            mega_kern(
                rx, rx_sf, topk_w, w1_nz, w1_sf_scaled, w2_nz, w2_sf_scaled,
                blk_group, blk_m_start, blk_actual_m,
                sh_x, sh_x_sf, sh_w1_int, sh_w1_sf_int, sh_w2, sh_w2_sf,
                sh_l2_x, sh_l2_sf, sh_out, ring_l2_x, ring_l2_sf, routed_out,
                prog, comm_ctx, token_routed_rows, rms_w, final_out, 0,
            )

        def run_multikernel():
            if has_sh:
                sk1(sh_x, sh_w1_int, sh_x_sf, sh_w1_sf_int, ref_sh_l2_x, ref_sh_l2_sf)
                sk2(ref_sh_l2_x, sh_w2, ref_sh_l2_sf, sh_w2_sf, ref_sh_out)
            rk1(rx, w1_nz, rx_sf, w1_sf_scaled, topk_w, ref_r_l2_x, ref_r_l2_sf, layout)
            rk2(ref_r_l2_x, w2_nz, ref_r_l2_sf, w2_sf_scaled, ref_r_out, layout)
            ref_comb_in[:K] = ref_r_out[token_routed_rows]
            if has_sh:
                ref_comb_in[K] = ref_sh_out
            red_k(ref_comb_in, ref_valid_mask, rms_w, ref_final_out)

        # Run & verify accuracy
        prog_verify = init_progress_blocks(num_shared_m_blks, num_routed_m_blks, num_cores, device)
        mega_kern(
            rx, rx_sf, topk_w, w1_nz, w1_sf_scaled, w2_nz, w2_sf_scaled,
            blk_group, blk_m_start, blk_actual_m,
            sh_x, sh_x_sf, sh_w1_int, sh_w1_sf_int, sh_w2, sh_w2_sf,
            sh_l2_x, sh_l2_sf, sh_out, ring_l2_x, ring_l2_sf, routed_out,
            prog_verify, comm_ctx, token_routed_rows, rms_w, final_out,
        )
        run_multikernel()
        torch.npu.synchronize()

        diff_final = calc_diff(final_out, ref_final_out)
        valid_routed_p = torch.cat([routed_out[g * padded : g * padded + m_g] for g in range(E)], dim=0)
        valid_routed_r = torch.cat([ref_r_out[g * padded : g * padded + m_g] for g in range(E)], dim=0)
        diff_routed = calc_diff(valid_routed_p, valid_routed_r)
        diff_shared = calc_diff(sh_out, ref_sh_out) if has_sh else 0.0
        if diff_final > 1e-4 or diff_shared > 1e-4 or diff_routed > 1e-4:
            p_sum = prog_verify.view(-1, 4, num_cores).sum(dim=-1).cpu()
            print("  [DEBUG] progress_blocks sums[:8]:", p_sum[:8].tolist(), flush=True)

        # Pre-allocate reusable progress buffer for pure kernel timing (reset via zero + slice)
        prog_bench = init_progress_blocks(num_shared_m_blks, num_routed_m_blks, num_cores, device)
        prog_view = prog_bench.view(-1, 4, num_cores)

        def run_persistent_bench():
            prog_view.zero_()
            prog_view[:, 0, 0] = 1
            mega_kern(
                rx, rx_sf, topk_w, w1_nz, w1_sf_scaled, w2_nz, w2_sf_scaled,
                blk_group, blk_m_start, blk_actual_m,
                sh_x, sh_x_sf, sh_w1_int, sh_w1_sf_int, sh_w2, sh_w2_sf,
                sh_l2_x, sh_l2_sf, sh_out, ring_l2_x, ring_l2_sf, routed_out,
                prog_bench, comm_ctx, token_routed_rows, rms_w, final_out,
            )

        t_multi = bench_op(run_multikernel)
        t_pers = bench_op(run_persistent_bench)

        routed_flops = 6.0 * H * I * (T_tok * K)
        shared_flops = (6.0 * H * SI * T_tok) if has_sh else 0.0
        total_flops = routed_flops + shared_flops
        print(f"\n[{name}]", flush=True)
        print(f"  Accuracy : final_diff={diff_final:.2e} | routed_diff={diff_routed:.2e} | shared_diff={diff_shared:.2e}", flush=True)
        print(f"  Multi-Kernel Baseline (5 launches) : {t_multi:8.2f} us | {total_flops/t_multi/1e6:5.1f} TFLOPS", flush=True)
        print(f"  Stage 2 Persistent (1 MixedKernel) : {t_pers:8.2f} us | {total_flops/t_pers/1e6:5.1f} TFLOPS | speedup={t_multi/t_pers:.3f}x", flush=True)
