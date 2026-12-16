"""Adaptive Two-Stage Mega-Segmented WY KDA Prefill for Ascend 950DT (v3).

Architecture (Option A, zero-spill 1-row DINTLV_B32 v3):
  - Stage 1 (`kda_wy_stage1`): Persistent 32-AIC / 64-AIV kernel parallelized across
    all `(B, H, seg_chunks)` chunks. Each AIV owns a full 64-token chunk:
      * 1-row `(even, odd)` `NORM_B16` + `vld2("DINTLV_B32")` fused Half 0 & Half 1 VFs:
        loads 128 BF16 in 1 `VLD`, 128 FP32 in 1 `VLD2`, computes L2Norm (shared Q+K
        `vsqrt+vdiv`), `S.vexpdif` (when safe), and packs NZ (`vsstb`) & ND (`NORM_B16`)
        with ZERO `vdintlv`, ZERO `ep_ub/en_ub`, and ZERO scalar/vector register spills.
      * Zero-UB-cost MTE2 prefetch: fires `it + 1` Q/K/V/G/Beta load immediately after
        Half 1 finishes, overlapping 100% of HBM reads with Solve + Aqk + Akk_inv.
      * 2-row-forwarded 4-way SIMD parallel 16x16 diag inverse (64/64 lanes, 0 spills)
        + 2-way SIMD parallel 16x16 merge (32/64 lanes, 0 spills).
      * Separate L1 Score00/Score11/Score10 slots + 2-slot double-buffered L1 W/U/Akk_inv.
  - Stage 2 (`kda_wy_stage2`): Ultra-lean recurrent FwdH + Output per `(B, H, panel)`:
      * 3-slot Cube MTE2 prefetch ring (`L1_w/qg/kg/aqk` direct GM->L1 ND2NZ).
      * 2-slot double-buffered `l0c_o`, with configurable `Y` writeback path
        (contiguous `L0C->UB` + 89%-idle `AIV MTE3` by default to eliminate strided
        `L0C->GM` Fixpipe contention; `KDA_S2_DIRECT_Y=1` selects direct `L0C->GM`).
      * Overlapped `L1_h` / `L1_vnew` MTE3 handshakes.
  - Mega-Segment Driver (`run_wy_twostage`): Loops over 64-aligned segments capped at
    <= ~1.5 GiB workspace (reused across segments), preserving 0.00e+00 bit-exact
    64-aligned CP invariance, 0.00e+00 bit-exact TP invariance across P=1/P=2, and
    int64 indexing up to T=1M+.
"""

from functools import lru_cache
import os

import torch

import tilelang
import tilelang.ascend.language as T
from tilelang.ascend.language import simd as S
from tilelang.layout import make_ascend_compact_nz_layout


@T.macro
def _sigmoid_f32_fast(x, mask):
    one = S.vdup(T.float32(1), "float32", mask)
    nx = S.vmins(S.vneg(x, mask), T.float32(80.0), mask)
    return S.vdiv(one, S.vadds(S.vexp(nx, mask), T.float32(1), mask), mask, precision="ftz_true")


@lru_cache(maxsize=64)
def wy_stage1(
    dtype,
    scale,
    D=128,
    Vdim=128,
    *,
    use_gate=False,
    lower_bound=0.0,
    has_a_log=False,
    has_dt_bias=False,
    beta_is_logit=False,
):
    """Stage 1 v3: Zero-spill 1-row DINTLV_B32 fused Half0/Half1 + overlapped MTE2 + 4-way Solve."""
    if D != 128 or Vdim != 128 or dtype != "bfloat16":
        raise ValueError(f"wy_stage1 requires D=V=128 and bfloat16, got D={D}, V={Vdim}, dtype={dtype}")
    C = 64
    H_C = 32
    B = T.dynamic("batch", "int64")
    L = T.dynamic("length", "int64")
    H = T.dynamic("heads", "int64")
    total_tasks = T.dynamic("total_tasks", "int64")
    n_pairs = (total_tasks + 1) // 2
    grid = T.cast(T.min(T.cast(32, "int64"), n_pairs), "int32")
    safe_vexpdif = bool(use_gate and lower_bound >= -5.0 and lower_bound <= 0.0)

    @T.macro
    def clamp_exp_neg(x, m32):
        return S.vexp(S.vmaxs(x, T.float32(-88.0), m32), m32)

    @T.macro
    def pack_bf16_128_row_nz(ev, od, dst, row, pitch, m32, m16):
        v_row = S.vadd(S.vcvt(ev, "bfloat16", m32, part=0), S.vcvt(od, "bfloat16", m32, part=1), m16)
        S.vsstb(v_row, dst[row, 0], pitch << 16, m16)

    @T.macro
    def pack_bf16_128_row_nd(ev, od, dst, row, m32, m16):
        v_row = S.vadd(S.vcvt(ev, "bfloat16", m32, part=0), S.vcvt(od, "bfloat16", m32, part=1), m16)
        S.vsts(dst[row, 0], v_row, m16, "NORM_B16")

    @T.macro
    def pack_bf16_64_pair_nz(r0, r1, dst, row0, pitch, m32, m16, m16_64, zero_bf16):
        m0 = S.vadd(S.vcvt(r0, "bfloat16", m32, part=0), S.vcvt(r1, "bfloat16", m32, part=1), m16)
        v0, v1 = S.vdintlv(m0, zero_bf16)
        S.vsstb(v0, dst[row0, 0], pitch << 16, m16_64)
        S.vsstb(v1, dst[row0 + 1, 0], pitch << 16, m16_64)

    @T.macro
    def sync(event, flag):
        T.ascend_set_flag(event, flag)
        T.ascend_wait_flag(event, flag)

    @T.macro
    def prefetch_task(t_idx, b_slot, Q, K, V, G, Beta, ALog, DTBias, q_ub, k_ub, v_ub, g_ub, beta_ub, dt_b, a_log_ub, seg_tok_off_arg, seg_chunks_arg, L, H):
        bh_p = t_idx // seg_chunks_arg
        c_loc_p = t_idx % seg_chunks_arg
        b_p = bh_p // H
        h_p = bh_p % H
        ts_p = seg_tok_off_arg + c_loc_p * C
        nt_p = T.cast(T.max(T.min(T.cast(C, "int64"), L - ts_p), T.cast(0, "int64")), "int32")
        if has_dt_bias:
            T.copy(DTBias[h_p, :], dt_b[b_slot, :])
        if has_a_log:
            T.copy(ALog[h_p : h_p + 1], a_log_ub[b_slot, :1])
        if nt_p > 0:
            T.copy(Q[b_p, ts_p : ts_p + nt_p, h_p, :], q_ub[:nt_p, :])
            T.copy(K[b_p, ts_p : ts_p + nt_p, h_p, :], k_ub[:nt_p, :])
            T.copy(V[b_p, ts_p : ts_p + nt_p, h_p, :], v_ub[:nt_p, :])
            T.copy(G[b_p, ts_p : ts_p + nt_p, h_p, :], g_ub[:nt_p, :])
            T.copy(Beta[b_p, ts_p : ts_p + nt_p, h_p : h_p + 1], beta_ub[b_slot, :nt_p, :1])
        T.ascend_set_flag("MTE2_V", b_slot)

    @T.prim_func
    def kda_wy_stage1(
        Q: T.Tensor((B, L, H, D), dtype),
        K: T.Tensor((B, L, H, D), dtype),
        V: T.Tensor((B, L, H, Vdim), dtype),
        G: T.Tensor((B, L, H, D), "float32"),
        Beta: T.Tensor((B, L, H), "float32"),
        ALog: T.Tensor((H,), "float32"),
        DTBias: T.Tensor((H, D), "float32"),
        W_ws: T.Tensor((total_tasks, C, D), dtype),
        U_ws: T.Tensor((total_tasks, C, Vdim), dtype),
        QG_ws: T.Tensor((total_tasks, C, D), dtype),
        KG_ws: T.Tensor((total_tasks, C, D), dtype),
        Aqk_ws: T.Tensor((total_tasks, C, C), dtype),
        Gdec_ws: T.Tensor((total_tasks, D), "float32"),
        seg_tok_off_arg: T.int64,
        seg_chunks_arg: T.int64,
    ):
        with T.Kernel(grid) as bid:
            bid64 = T.cast(bid, "int64")
            grid64 = T.cast(grid, "int64")
            n_iters = T.cast((n_pairs - bid64 + grid64 - 1) // grid64, "int32")

            # Per-AIV UB (~241 KiB / 248 KiB)
            q_ub = T.alloc_shared((C, D), dtype)
            k_ub = T.alloc_shared((C, D), dtype)
            v_ub = T.alloc_shared((C, Vdim), dtype)
            g_ub = T.alloc_shared((C, D), "float32")
            nz_64x128 = T.alloc_shared((65, D), dtype)
            nz_s10a = T.alloc_shared((65, D), dtype)  # Half0: [:32]=Score10_b; Half1: [:64]=Score10_a
            nz_32a = T.alloc_shared((33, D), dtype)
            nz_w = T.alloc_shared((33, D), dtype)
            nz_u = T.alloc_shared((33, Vdim), dtype)
            nd_64x128_a = T.alloc_shared((C, D), dtype)
            nd_64x128_b = T.alloc_shared((C, D), dtype)
            nz_64x64 = T.alloc_shared((65, C), dtype)
            nd_64x64 = T.alloc_shared((C, C), dtype)
            score_ub = T.alloc_shared((3, 65, 32), "float32")
            ai_diag = T.alloc_shared((16, 64), "float32")
            ai_00 = T.alloc_shared((33, 32), "float32")
            ai_11 = T.alloc_shared((33, 32), "float32")
            ai_10 = T.alloc_shared((33, 32), "float32")
            solve_nz_a = T.alloc_shared((33, 32), "float32")
            solve_nz_b = T.alloc_shared((33, 32), "float32")
            beta_ub = T.alloc_shared((2, C, 8), "float32")
            g_ref0 = T.alloc_shared((1, D), "float32")
            g_half0 = T.alloc_shared((1, D), "float32")
            g_ref1 = T.alloc_shared((1, D), "float32")
            gk_last = T.alloc_shared((1, D), "float32")
            gdec_ub = T.alloc_shared((1, D), "float32")
            if has_dt_bias:
                dt_b = T.alloc_shared((2, D), "float32")
            else:
                dt_b = g_ref0
            if has_a_log:
                a_log_ub = T.alloc_shared((2, 8), "float32")
            else:
                a_log_ub = g_ref0

            T.annotate_layout(
                {
                    nz_64x128: make_ascend_compact_nz_layout(nz_64x128),
                    nz_s10a: make_ascend_compact_nz_layout(nz_s10a),
                    nz_32a: make_ascend_compact_nz_layout(nz_32a),
                    nz_w: make_ascend_compact_nz_layout(nz_w),
                    nz_u: make_ascend_compact_nz_layout(nz_u),
                    nz_64x64: make_ascend_compact_nz_layout(nz_64x64),
                    solve_nz_a: make_ascend_compact_nz_layout(solve_nz_a),
                    solve_nz_b: make_ascend_compact_nz_layout(solve_nz_b),
                }
            )

            # L1 buffers (~328 KiB / 512 KiB)
            L1_score00_a = T.alloc_l1((2, 64, D), dtype)
            L1_score00_b = T.alloc_l1((2, 32, D), dtype)
            L1_score11_a = T.alloc_l1((2, 64, D), dtype)
            L1_score11_b = T.alloc_l1((2, 32, D), dtype)
            L1_score10_a = T.alloc_l1((2, 64, D), dtype)
            L1_score10_b = T.alloc_l1((2, 32, D), dtype)
            L1_w_seed = T.alloc_l1((2, 2, C, D), dtype)
            L1_u_seed = T.alloc_l1((2, 2, C, Vdim), dtype)
            L1_akk_inv = T.alloc_l1((2, 2, C, C), dtype)
            L1_solve_a = T.alloc_l1((2, 32, 32), "float32")
            L1_solve_b = T.alloc_l1((2, 32, 32), "float32")
            L1_solve_c = T.alloc_l1((2, 32, 32), "float32")

            l0a_64x128 = T.alloc_l0a((64, D), dtype)
            l0a_64x64 = T.alloc_l0a((C, C), dtype)
            l0a_solve = T.alloc_l0a((32, 32), "float32")
            l0b_score = T.alloc_l0b((32, D), dtype)
            l0b_wu = T.alloc_l0b((128, C), dtype)
            l0b_solve = T.alloc_l0b((32, 32), "float32")
            l0c_score0 = T.alloc_l0c((64, 32), "float32")
            l0c_score1 = T.alloc_l0c((64, 32), "float32")
            l0c_solve0 = T.alloc_l0c((32, 32), "float32")
            l0c_solve1 = T.alloc_l0c((32, 32), "float32")
            l0c_w = T.alloc_l0c((C, D), "float32")
            l0c_u = T.alloc_l0c((C, Vdim), "float32")

            with T.Cube():
                T.set_hf32_mode(None)
                for it in T.serial(n_iters):
                    buf = it % 2
                    pair_idx = bid64 + T.cast(it, "int64") * grid64
                    t0 = pair_idx * 2
                    t1 = t0 + 1

                    # 1. Score00(0) & Score00(1)
                    T.ascend_cross_core_wait_flag(4, "PIPE_MTE1", 0)
                    T.copy(L1_score00_a[0, :, :], l0a_64x128)
                    T.copy(L1_score00_b[0, :, :], l0b_score)
                    sync("MTE1_M", 0)
                    T.gemm(l0a_64x128, l0b_score, l0c_score0, transpose_B=True, clear_accum=True)
                    T.ascend_set_flag("M_FIX", 0)
                    sync("M_MTE1", 0)

                    if t1 < total_tasks:
                        T.ascend_cross_core_wait_flag(4, "PIPE_MTE1", 0 + 16)
                        T.copy(L1_score00_a[1, :, :], l0a_64x128)
                        T.copy(L1_score00_b[1, :, :], l0b_score)
                        T.ascend_wait_flag("M_FIX", 0)
                        T.copy(l0c_score0, score_ub[0, :64, :], sub_blockid=0)
                        T.ascend_cross_core_set_flag(4, "PIPE_FIX", 8)
                        T.ascend_set_flag("FIX_M", 0)
                        sync("MTE1_M", 0)
                        T.gemm(l0a_64x128, l0b_score, l0c_score1, transpose_B=True, clear_accum=True)
                        sync("M_FIX", 1)
                        sync("M_MTE1", 0)
                        T.copy(l0c_score1, score_ub[0, :64, :], sub_blockid=1)
                        T.ascend_cross_core_set_flag(4, "PIPE_FIX", 8 + 16)
                        T.ascend_wait_flag("FIX_M", 0)
                        sync("FIX_M", 1)
                    else:
                        T.ascend_wait_flag("M_FIX", 0)
                        T.copy(l0c_score0, score_ub[0, :64, :], sub_blockid=0)
                        T.ascend_cross_core_set_flag(4, "PIPE_FIX", 8)
                        sync("FIX_M", 0)

                    # 2. Score11(0/1) & Score10(0/1)
                    T.ascend_cross_core_wait_flag(4, "PIPE_MTE1", 1)
                    T.copy(L1_score11_a[0, :, :], l0a_64x128)
                    T.copy(L1_score11_b[0, :, :], l0b_score)
                    sync("MTE1_M", 0)
                    T.gemm(l0a_64x128, l0b_score, l0c_score0, transpose_B=True, clear_accum=True)
                    T.ascend_set_flag("M_FIX", 0)
                    sync("M_MTE1", 0)

                    if t1 < total_tasks:
                        T.ascend_cross_core_wait_flag(4, "PIPE_MTE1", 1 + 16)
                        T.copy(L1_score11_a[1, :, :], l0a_64x128)
                        T.copy(L1_score11_b[1, :, :], l0b_score)
                        T.ascend_wait_flag("M_FIX", 0)
                        T.copy(l0c_score0, score_ub[1, :64, :], sub_blockid=0)
                        T.ascend_cross_core_set_flag(4, "PIPE_FIX", 9)
                        T.ascend_set_flag("FIX_M", 0)
                        sync("MTE1_M", 0)
                        T.gemm(l0a_64x128, l0b_score, l0c_score1, transpose_B=True, clear_accum=True)
                        T.ascend_set_flag("M_FIX", 1)
                        sync("M_MTE1", 0)

                        T.copy(L1_score10_a[0, :, :], l0a_64x128)
                        T.copy(L1_score10_b[0, :, :], l0b_score)
                        T.ascend_wait_flag("M_FIX", 1)
                        T.copy(l0c_score1, score_ub[1, :64, :], sub_blockid=1)
                        T.ascend_cross_core_set_flag(4, "PIPE_FIX", 9 + 16)
                        T.ascend_set_flag("FIX_M", 1)
                        T.ascend_wait_flag("FIX_M", 0)
                        sync("MTE1_M", 0)
                        T.gemm(l0a_64x128, l0b_score, l0c_score0, transpose_B=True, clear_accum=True)
                        T.ascend_set_flag("M_FIX", 0)
                        sync("M_MTE1", 0)

                        T.copy(L1_score10_a[1, :, :], l0a_64x128)
                        T.copy(L1_score10_b[1, :, :], l0b_score)
                        T.ascend_wait_flag("M_FIX", 0)
                        T.copy(l0c_score0, score_ub[2, :64, :], sub_blockid=0)
                        T.ascend_cross_core_set_flag(4, "PIPE_FIX", 10)
                        T.ascend_set_flag("FIX_M", 0)
                        T.ascend_wait_flag("FIX_M", 1)
                        sync("MTE1_M", 0)
                        T.gemm(l0a_64x128, l0b_score, l0c_score1, transpose_B=True, clear_accum=True)
                        sync("M_FIX", 1)
                        sync("M_MTE1", 0)
                        T.copy(l0c_score1, score_ub[2, :64, :], sub_blockid=1)
                        T.ascend_cross_core_set_flag(4, "PIPE_FIX", 10 + 16)
                        T.ascend_wait_flag("FIX_M", 0)
                        sync("FIX_M", 1)
                    else:
                        T.ascend_wait_flag("M_FIX", 0)
                        T.copy(l0c_score0, score_ub[1, :64, :], sub_blockid=0)
                        T.ascend_cross_core_set_flag(4, "PIPE_FIX", 9)
                        sync("FIX_M", 0)
                        T.copy(L1_score10_a[0, :, :], l0a_64x128)
                        T.copy(L1_score10_b[0, :, :], l0b_score)
                        sync("MTE1_M", 0)
                        T.gemm(l0a_64x128, l0b_score, l0c_score0, transpose_B=True, clear_accum=True)
                        sync("M_FIX", 0)
                        sync("M_MTE1", 0)
                        T.copy(l0c_score0, score_ub[2, :64, :], sub_blockid=0)
                        T.ascend_cross_core_set_flag(4, "PIPE_FIX", 10)
                        sync("FIX_M", 0)

                    # 2b. IEEE FP32 Merge1 (overlapped sid=0/sid=1 via l0c_solve0/1!)
                    T.ascend_cross_core_wait_flag(4, "PIPE_MTE1", 2)
                    T.copy(L1_solve_a[0, :, :], l0a_solve)
                    T.copy(L1_solve_c[0, :, :], l0b_solve, transpose=True)
                    sync("MTE1_M", 0)
                    T.gemm(l0a_solve, l0b_solve, l0c_solve0, transpose_B=True, clear_accum=True)
                    T.ascend_set_flag("M_FIX", 0)
                    sync("M_MTE1", 0)

                    if t1 < total_tasks:
                        T.ascend_cross_core_wait_flag(4, "PIPE_MTE1", 2 + 16)
                        T.copy(L1_solve_a[1, :, :], l0a_solve)
                        T.copy(L1_solve_c[1, :, :], l0b_solve, transpose=True)
                        T.ascend_wait_flag("M_FIX", 0)
                        T.copy(l0c_solve0, ai_10[:32, :], sub_blockid=0)
                        T.ascend_cross_core_set_flag(4, "PIPE_FIX", 6)
                        T.ascend_set_flag("FIX_M", 0)
                        sync("MTE1_M", 0)
                        T.gemm(l0a_solve, l0b_solve, l0c_solve1, transpose_B=True, clear_accum=True)
                        sync("M_FIX", 1)
                        sync("M_MTE1", 0)
                        T.copy(l0c_solve1, ai_10[:32, :], sub_blockid=1)
                        T.ascend_cross_core_set_flag(4, "PIPE_FIX", 6 + 16)
                        T.ascend_wait_flag("FIX_M", 0)
                        sync("FIX_M", 1)
                    else:
                        T.ascend_wait_flag("M_FIX", 0)
                        T.copy(l0c_solve0, ai_10[:32, :], sub_blockid=0)
                        T.ascend_cross_core_set_flag(4, "PIPE_FIX", 6)
                        sync("FIX_M", 0)

                    # 2c. IEEE FP32 Merge2 (overlapped sid=0/sid=1)
                    T.ascend_cross_core_wait_flag(4, "PIPE_MTE1", 7)
                    T.copy(L1_solve_a[0, :, :], l0a_solve)
                    T.copy(L1_solve_b[0, :, :], l0b_solve, transpose=True)
                    sync("MTE1_M", 0)
                    T.gemm(l0a_solve, l0b_solve, l0c_solve0, transpose_B=True, clear_accum=True)
                    T.ascend_set_flag("M_FIX", 0)
                    sync("M_MTE1", 0)

                    if t1 < total_tasks:
                        T.ascend_cross_core_wait_flag(4, "PIPE_MTE1", 7 + 16)
                        T.copy(L1_solve_a[1, :, :], l0a_solve)
                        T.copy(L1_solve_b[1, :, :], l0b_solve, transpose=True)
                        T.ascend_wait_flag("M_FIX", 0)
                        T.copy(l0c_solve0, ai_10[:32, :], sub_blockid=0)
                        T.ascend_cross_core_set_flag(4, "PIPE_FIX", 14)
                        T.ascend_set_flag("FIX_M", 0)
                        sync("MTE1_M", 0)
                        T.gemm(l0a_solve, l0b_solve, l0c_solve1, transpose_B=True, clear_accum=True)
                        sync("M_FIX", 1)
                        sync("M_MTE1", 0)
                        T.copy(l0c_solve1, ai_10[:32, :], sub_blockid=1)
                        T.ascend_cross_core_set_flag(4, "PIPE_FIX", 14 + 16)
                        T.ascend_wait_flag("FIX_M", 0)
                        sync("FIX_M", 1)
                    else:
                        T.ascend_wait_flag("M_FIX", 0)
                        T.copy(l0c_solve0, ai_10[:32, :], sub_blockid=0)
                        T.ascend_cross_core_set_flag(4, "PIPE_FIX", 14)
                        sync("FIX_M", 0)

                    # 3. IEEE FP32 Solve1 (overlapped sid=0/sid=1)
                    T.ascend_cross_core_wait_flag(4, "PIPE_MTE1", 3)
                    T.copy(L1_solve_a[0, :, :], l0a_solve)
                    T.copy(L1_solve_c[0, :, :], l0b_solve, transpose=True)
                    sync("MTE1_M", 0)
                    T.gemm(l0a_solve, l0b_solve, l0c_solve0, transpose_B=True, clear_accum=True)
                    T.ascend_set_flag("M_FIX", 0)
                    sync("M_MTE1", 0)

                    if t1 < total_tasks:
                        T.ascend_cross_core_wait_flag(4, "PIPE_MTE1", 3 + 16)
                        T.copy(L1_solve_a[1, :, :], l0a_solve)
                        T.copy(L1_solve_c[1, :, :], l0b_solve, transpose=True)
                        T.ascend_wait_flag("M_FIX", 0)
                        T.copy(l0c_solve0, ai_10[:32, :], sub_blockid=0)
                        T.ascend_cross_core_set_flag(4, "PIPE_FIX", 11)
                        T.ascend_set_flag("FIX_M", 0)
                        sync("MTE1_M", 0)
                        T.gemm(l0a_solve, l0b_solve, l0c_solve1, transpose_B=True, clear_accum=True)
                        sync("M_FIX", 1)
                        sync("M_MTE1", 0)
                        T.copy(l0c_solve1, ai_10[:32, :], sub_blockid=1)
                        T.ascend_cross_core_set_flag(4, "PIPE_FIX", 11 + 16)
                        T.ascend_wait_flag("FIX_M", 0)
                        sync("FIX_M", 1)
                    else:
                        T.ascend_wait_flag("M_FIX", 0)
                        T.copy(l0c_solve0, ai_10[:32, :], sub_blockid=0)
                        T.ascend_cross_core_set_flag(4, "PIPE_FIX", 11)
                        sync("FIX_M", 0)

                    # 4. IEEE FP32 Solve2 (overlapped sid=0/sid=1)
                    T.ascend_cross_core_wait_flag(4, "PIPE_MTE1", 4)
                    T.copy(L1_solve_a[0, :, :], l0a_solve)
                    T.copy(L1_solve_b[0, :, :], l0b_solve, transpose=True)
                    sync("MTE1_M", 0)
                    T.gemm(l0a_solve, l0b_solve, l0c_solve0, transpose_B=True, clear_accum=True)
                    T.ascend_set_flag("M_FIX", 0)
                    sync("M_MTE1", 0)

                    if t1 < total_tasks:
                        T.ascend_cross_core_wait_flag(4, "PIPE_MTE1", 4 + 16)
                        T.copy(L1_solve_a[1, :, :], l0a_solve)
                        T.copy(L1_solve_b[1, :, :], l0b_solve, transpose=True)
                        T.ascend_wait_flag("M_FIX", 0)
                        T.copy(l0c_solve0, ai_10[:32, :], sub_blockid=0)
                        T.ascend_cross_core_set_flag(4, "PIPE_FIX", 12)
                        T.ascend_set_flag("FIX_M", 0)
                        sync("MTE1_M", 0)
                        T.gemm(l0a_solve, l0b_solve, l0c_solve1, transpose_B=True, clear_accum=True)
                        sync("M_FIX", 1)
                        sync("M_MTE1", 0)
                        T.copy(l0c_solve1, ai_10[:32, :], sub_blockid=1)
                        T.ascend_cross_core_set_flag(4, "PIPE_FIX", 12 + 16)
                        T.ascend_wait_flag("FIX_M", 0)
                        sync("FIX_M", 1)
                    else:
                        T.ascend_wait_flag("M_FIX", 0)
                        T.copy(l0c_solve0, ai_10[:32, :], sub_blockid=0)
                        T.ascend_cross_core_set_flag(4, "PIPE_FIX", 12)
                        sync("FIX_M", 0)

                    # 5. WY W_neg & U -> DIRECT L0C(FP32) -> GM(BF16); release buf via PIPE_MTE1!
                    T.ascend_cross_core_wait_flag(4, "PIPE_MTE1", 5)
                    T.copy(L1_akk_inv[buf, 0, :, :], l0a_64x64)
                    T.copy(L1_w_seed[buf, 0, :, :], l0b_wu, transpose=True)
                    sync("MTE1_M", 0)
                    T.gemm(l0a_64x64, l0b_wu, l0c_w, transpose_B=True, clear_accum=True)
                    T.ascend_set_flag("M_FIX", 0)
                    sync("M_MTE1", 0)
                    T.copy(L1_u_seed[buf, 0, :, :], l0b_wu, transpose=True)
                    T.ascend_cross_core_set_flag(4, "PIPE_MTE1", 13)
                    T.ascend_wait_flag("M_FIX", 0)
                    T.copy(l0c_w, W_ws[t0, :, :])
                    T.ascend_set_flag("FIX_M", 0)
                    sync("MTE1_M", 0)
                    T.gemm(l0a_64x64, l0b_wu, l0c_u, transpose_B=True, clear_accum=True)
                    sync("M_FIX", 1)
                    sync("M_MTE1", 0)
                    T.copy(l0c_u, U_ws[t0, :, :])
                    T.ascend_wait_flag("FIX_M", 0)
                    sync("FIX_M", 1)

                    if t1 < total_tasks:
                        T.ascend_cross_core_wait_flag(4, "PIPE_MTE1", 5 + 16)
                        T.copy(L1_akk_inv[buf, 1, :, :], l0a_64x64)
                        T.copy(L1_w_seed[buf, 1, :, :], l0b_wu, transpose=True)
                        sync("MTE1_M", 0)
                        T.gemm(l0a_64x64, l0b_wu, l0c_w, transpose_B=True, clear_accum=True)
                        T.ascend_set_flag("M_FIX", 0)
                        sync("M_MTE1", 0)
                        T.copy(L1_u_seed[buf, 1, :, :], l0b_wu, transpose=True)
                        T.ascend_cross_core_set_flag(4, "PIPE_MTE1", 13 + 16)
                        T.ascend_wait_flag("M_FIX", 0)
                        T.copy(l0c_w, W_ws[t1, :, :])
                        T.ascend_set_flag("FIX_M", 0)
                        sync("MTE1_M", 0)
                        T.gemm(l0a_64x64, l0b_wu, l0c_u, transpose_B=True, clear_accum=True)
                        sync("M_FIX", 1)
                        sync("M_MTE1", 0)
                        T.copy(l0c_u, U_ws[t1, :, :])
                        T.ascend_wait_flag("FIX_M", 0)
                        sync("FIX_M", 1)

            with T.Vector() as sid:
                if n_iters > 0:
                    t_init = bid64 * 2 + T.cast(sid, "int64")
                    if t_init < total_tasks:
                        prefetch_task(
                            t_init, 0, Q, K, V, G, Beta, ALog, DTBias,
                            q_ub, k_ub, v_ub, g_ub, beta_ub, dt_b, a_log_ub,
                            seg_tok_off_arg, seg_chunks_arg, L, H,
                        )

                for it in T.serial(n_iters):
                    buf = it % 2
                    b_nxt = (it + 1) % 2
                    pair_idx = bid64 + T.cast(it, "int64") * grid64
                    task = pair_idx * 2 + T.cast(sid, "int64")
                    if task < total_tasks:
                        c_loc = task % seg_chunks_arg
                        tok_start = seg_tok_off_arg + c_loc * C
                        n_tok = T.cast(T.max(T.min(T.cast(C, "int64"), L - tok_start), T.cast(0, "int64")), "int32")

                        T.ascend_wait_flag("MTE2_V", buf)

                        # 1. Single-pass 64-row gate activation + cumsum + g_decay
                        if n_tok == C:
                            with T.SimdVF():
                                m32 = S.pset(32)
                                z = S.vdup(T.float32(0), "float32", m32)
                                if beta_is_logit:
                                    lane = S.vci(0, "int32")
                                    is_col0 = S.vcmps(S.vand(lane, S.vdup(7, "int32", m32), m32), 0, m32, "eq")
                                    for b_blk in T.unroll(8):
                                        bx = S.vsel(S.vld(beta_ub[buf, b_blk * 8, 0]), z, is_col0)
                                        S.vsts(beta_ub[buf, b_blk * 8, 0], _sigmoid_f32_fast(bx, m32), m32, "NORM_B32")
                                acc = S.alloc_local((2,), "float32")
                                acc[0] = z
                                acc[1] = z
                                if use_gate and has_a_log:
                                    a_scale = S.vexp(S.vld(a_log_ub[buf, 0], "BRC_B32"), m32)
                                if use_gate and has_dt_bias:
                                    db0 = S.vld(dt_b[buf, 0])
                                    db1 = S.vld(dt_b[buf, 64])
                                for i in T.serial(16):
                                    g0 = S.vld(g_ub[i, 0])
                                    g1 = S.vld(g_ub[i, 64])
                                    if use_gate:
                                        if has_dt_bias:
                                            g0 = S.vadd(g0, db0, m32)
                                            g1 = S.vadd(g1, db1, m32)
                                        if has_a_log:
                                            g0 = S.vmul(g0, a_scale, m32)
                                            g1 = S.vmul(g1, a_scale, m32)
                                        g0 = S.vmuls(_sigmoid_f32_fast(g0, m32), T.float32(lower_bound), m32)
                                        g1 = S.vmuls(_sigmoid_f32_fast(g1, m32), T.float32(lower_bound), m32)
                                    acc[0] = S.vadd(acc[0], g0, m32)
                                    acc[1] = S.vadd(acc[1], g1, m32)
                                    S.vsts(g_ub[i, 0], acc[0], m32, "NORM_B32")
                                    S.vsts(g_ub[i, 64], acc[1], m32, "NORM_B32")
                                S.vsts(g_ref0[0, 0], acc[0], m32, "NORM_B32")
                                S.vsts(g_ref0[0, 64], acc[1], m32, "NORM_B32")
                                for i in T.serial(16, 32):
                                    g0 = S.vld(g_ub[i, 0])
                                    g1 = S.vld(g_ub[i, 64])
                                    if use_gate:
                                        if has_dt_bias:
                                            g0 = S.vadd(g0, db0, m32)
                                            g1 = S.vadd(g1, db1, m32)
                                        if has_a_log:
                                            g0 = S.vmul(g0, a_scale, m32)
                                            g1 = S.vmul(g1, a_scale, m32)
                                        g0 = S.vmuls(_sigmoid_f32_fast(g0, m32), T.float32(lower_bound), m32)
                                        g1 = S.vmuls(_sigmoid_f32_fast(g1, m32), T.float32(lower_bound), m32)
                                    acc[0] = S.vadd(acc[0], g0, m32)
                                    acc[1] = S.vadd(acc[1], g1, m32)
                                    S.vsts(g_ub[i, 0], acc[0], m32, "NORM_B32")
                                    S.vsts(g_ub[i, 64], acc[1], m32, "NORM_B32")
                                S.vsts(g_half0[0, 0], acc[0], m32, "NORM_B32")
                                S.vsts(g_half0[0, 64], acc[1], m32, "NORM_B32")
                                for i in T.serial(32, 48):
                                    g0 = S.vld(g_ub[i, 0])
                                    g1 = S.vld(g_ub[i, 64])
                                    if use_gate:
                                        if has_dt_bias:
                                            g0 = S.vadd(g0, db0, m32)
                                            g1 = S.vadd(g1, db1, m32)
                                        if has_a_log:
                                            g0 = S.vmul(g0, a_scale, m32)
                                            g1 = S.vmul(g1, a_scale, m32)
                                        g0 = S.vmuls(_sigmoid_f32_fast(g0, m32), T.float32(lower_bound), m32)
                                        g1 = S.vmuls(_sigmoid_f32_fast(g1, m32), T.float32(lower_bound), m32)
                                    acc[0] = S.vadd(acc[0], g0, m32)
                                    acc[1] = S.vadd(acc[1], g1, m32)
                                    S.vsts(g_ub[i, 0], acc[0], m32, "NORM_B32")
                                    S.vsts(g_ub[i, 64], acc[1], m32, "NORM_B32")
                                S.vsts(g_ref1[0, 0], acc[0], m32, "NORM_B32")
                                S.vsts(g_ref1[0, 64], acc[1], m32, "NORM_B32")
                                for i in T.serial(48, C):
                                    g0 = S.vld(g_ub[i, 0])
                                    g1 = S.vld(g_ub[i, 64])
                                    if use_gate:
                                        if has_dt_bias:
                                            g0 = S.vadd(g0, db0, m32)
                                            g1 = S.vadd(g1, db1, m32)
                                        if has_a_log:
                                            g0 = S.vmul(g0, a_scale, m32)
                                            g1 = S.vmul(g1, a_scale, m32)
                                        g0 = S.vmuls(_sigmoid_f32_fast(g0, m32), T.float32(lower_bound), m32)
                                        g1 = S.vmuls(_sigmoid_f32_fast(g1, m32), T.float32(lower_bound), m32)
                                    acc[0] = S.vadd(acc[0], g0, m32)
                                    acc[1] = S.vadd(acc[1], g1, m32)
                                    S.vsts(g_ub[i, 0], acc[0], m32, "NORM_B32")
                                    S.vsts(g_ub[i, 64], acc[1], m32, "NORM_B32")
                                S.vsts(gk_last[0, 0], acc[0], m32, "NORM_B32")
                                S.vsts(gk_last[0, 64], acc[1], m32, "NORM_B32")
                                S.vsts(gdec_ub[0, 0], clamp_exp_neg(acc[0], m32), m32, "NORM_B32")
                                S.vsts(gdec_ub[0, 64], clamp_exp_neg(acc[1], m32), m32, "NORM_B32")
                                S.mem_bar("VST_VLD")
                        else:
                            with T.SimdVF():
                                m32 = S.pset(32)
                                m16 = S.pset(16)
                                m32_1 = S.pset(32, "PAT_VL1")
                                z = S.vdup(T.float32(0), "float32", m32)
                                z_b16 = S.vcvt(z, "bfloat16", m32, part=0)
                                acc = S.alloc_local((2,), "float32")
                                acc[0] = z
                                acc[1] = z
                                if use_gate and has_a_log:
                                    a_scale = S.vexp(S.vld(a_log_ub[buf, 0], "BRC_B32"), m32)
                                for i in T.serial(C):
                                    if i < n_tok:
                                        for j in T.unroll(2):
                                            gv = S.vld(g_ub[i, j * 64])
                                            if use_gate:
                                                if has_dt_bias:
                                                    gv = S.vadd(gv, S.vld(dt_b[buf, j * 64]), m32)
                                                if has_a_log:
                                                    gv = S.vmul(gv, a_scale, m32)
                                                gv = S.vmuls(_sigmoid_f32_fast(gv, m32), T.float32(lower_bound), m32)
                                            acc[j] = S.vadd(acc[j], gv, m32)
                                            S.vsts(g_ub[i, j * 64], acc[j], m32, "NORM_B32")
                                        if beta_is_logit:
                                            bv = _sigmoid_f32_fast(S.vld(beta_ub[buf, i, 0], "BRC_B32"), m32)
                                            S.vsts(beta_ub[buf, i, 0], bv, m32_1, "NORM_B32", extent=8)
                                    else:
                                        for j in T.unroll(2):
                                            S.vsts(g_ub[i, j * 64], acc[j], m32, "NORM_B32")
                                        S.vsts(beta_ub[buf, i, 0], z, m32_1, "NORM_B32", extent=8)
                                        S.vsts(q_ub[i, 0], z_b16, m16, "NORM_B16")
                                        S.vsts(k_ub[i, 0], z_b16, m16, "NORM_B16")
                                        S.vsts(v_ub[i, 0], z_b16, m16, "NORM_B16")
                                    if i == 15:
                                        S.vsts(g_ref0[0, 0], acc[0], m32, "NORM_B32")
                                        S.vsts(g_ref0[0, 64], acc[1], m32, "NORM_B32")
                                    if i == 31:
                                        S.vsts(g_half0[0, 0], acc[0], m32, "NORM_B32")
                                        S.vsts(g_half0[0, 64], acc[1], m32, "NORM_B32")
                                    if i == 47:
                                        S.vsts(g_ref1[0, 0], acc[0], m32, "NORM_B32")
                                        S.vsts(g_ref1[0, 64], acc[1], m32, "NORM_B32")
                                S.vsts(gk_last[0, 0], acc[0], m32, "NORM_B32")
                                S.vsts(gk_last[0, 64], acc[1], m32, "NORM_B32")
                                S.vsts(gdec_ub[0, 0], clamp_exp_neg(acc[0], m32), m32, "NORM_B32")
                                S.vsts(gdec_ub[0, 64], clamp_exp_neg(acc[1], m32), m32, "NORM_B32")
                                S.mem_bar("VST_VLD")
                        sync("V_MTE3", 0)
                        T.copy(gdec_ub[0, :], Gdec_ws[task, :])

                        if it > 0:
                            T.ascend_wait_flag("MTE3_V", 2)

                        # 2. ZERO-SPILL 1-ROW FUSED HALF 0 (rows 0..31):
                        #    vld("NORM_B16") + vld2("DINTLV_B32") + shared Q/K L2Norm + vexpdif + NZ/ND!
                        with T.SimdVF():
                            m32 = S.pset(32)
                            m16 = S.pset(16)
                            one = S.vdup(T.float32(1), "float32", m32)
                            lane = S.vci(0, "int32")
                            is_l0 = S.vcmps(lane, 0, m32, "eq")
                            idx0 = S.vdup(0, "int32", m32)
                            idx1 = S.vdup(1, "int32", m32)
                            gr_ev, gr_od = S.vld2(g_ref0[0, 0], "DINTLV_B32")
                            gh_ev, gh_od = S.vld2(g_half0[0, 0], "DINTLV_B32")
                            gl_ev, gl_od = S.vld2(gk_last[0, 0], "DINTLV_B32")
                            er_ev = clamp_exp_neg(gr_ev, m32)
                            er_od = clamp_exp_neg(gr_od, m32)
                            ers_ev = S.vmuls(er_ev, T.float32(scale), m32)
                            ers_od = S.vmuls(er_od, T.float32(scale), m32)
                            eb_ev = clamp_exp_neg(S.vsub(gh_ev, gr_ev, m32), m32)
                            eb_od = clamp_exp_neg(S.vsub(gh_od, gr_od, m32), m32)
                            ek_ev = clamp_exp_neg(S.vsub(gl_ev, gr_ev, m32), m32)
                            ek_od = clamp_exp_neg(S.vsub(gl_od, gr_od, m32), m32)
                            nrm = S.alloc_local((2,), "float32")
                            for r in T.serial(H_C):
                                # Start Q/K L2Norm vsqrt+vdiv FIRST, then hide its latency behind U_seed + vexpdif!
                                q_raw = S.vld(q_ub[r, 0], "NORM_B16")
                                q_ev = S.vcvt(q_raw, "float32", part=0)
                                q_od = S.vcvt(q_raw, "float32", part=1)
                                k_raw = S.vld(k_ub[r, 0], "NORM_B16")
                                k_ev = S.vcvt(k_raw, "float32", part=0)
                                k_od = S.vcvt(k_raw, "float32", part=1)
                                nrm[0] = S.vmul(q_ev, q_ev, m32)
                                S.vmula(nrm[0], q_od, q_od, m32)
                                nrm[1] = S.vmul(k_ev, k_ev, m32)
                                S.vmula(nrm[1], k_od, k_od, m32)
                                qk_nrm = S.vsel(S.vdupv(S.vcadd(nrm[0], m32), m32), S.vdupv(S.vcadd(nrm[1], m32), m32), is_l0)
                                qk_inv = S.vdiv(one, S.vsqrt(S.vadds(qk_nrm, T.float32(1e-6), m32), m32), m32, precision="ftz_true")
                                # Hide vsqrt+vdiv latency behind U_seed and vexpdif!
                                bv = S.vld(beta_ub[buf, r, 0], "BRC_B32")
                                v_raw = S.vld(v_ub[r, 0], "NORM_B16")
                                pack_bf16_128_row_nz(
                                    S.vmul(S.vcvt(v_raw, "float32", part=0), bv, m32),
                                    S.vmul(S.vcvt(v_raw, "float32", part=1), bv, m32),
                                    nz_u, r, 33, m32, m16,
                                )
                                g_ev, g_od = S.vld2(g_ub[r, 0], "DINTLV_B32")
                                if safe_vexpdif:
                                    ep_ev = S.vexpdif(g_ev, gr_ev, m32)
                                    ep_od = S.vexpdif(g_od, gr_od, m32)
                                    en_ev = S.vexpdif(gr_ev, g_ev, m32)
                                    en_od = S.vexpdif(gr_od, g_od, m32)
                                else:
                                    d_ev = S.vmins(S.vmaxs(S.vsub(g_ev, gr_ev, m32), T.float32(-80.0), m32), T.float32(80.0), m32)
                                    d_od = S.vmins(S.vmaxs(S.vsub(g_od, gr_od, m32), T.float32(-80.0), m32), T.float32(80.0), m32)
                                    ep_ev = S.vexp(d_ev, m32)
                                    ep_od = S.vexp(d_od, m32)
                                    en_ev = S.vexp(S.vneg(d_ev, m32), m32)
                                    en_od = S.vexp(S.vneg(d_od, m32), m32)
                                qi = S.vselr(qk_inv, idx0)
                                ki = S.vselr(qk_inv, idx1)
                                # Q outputs: Score00_a[r] (NZ) + QG[r] (ND NORM_B16)
                                qe_ev = S.vmul(S.vmul(q_ev, qi, m32), ep_ev, m32)
                                qe_od = S.vmul(S.vmul(q_od, qi, m32), ep_od, m32)
                                pack_bf16_128_row_nz(qe_ev, qe_od, nz_64x128, r, 65, m32, m16)
                                pack_bf16_128_row_nd(S.vmul(qe_ev, ers_ev, m32), S.vmul(qe_od, ers_od, m32), nd_64x128_a, r, m32, m16)
                                # K outputs: Score00_a[32+r], -W_seed, Score00_b, Score10_b, KG
                                k_ev = S.vmul(k_ev, ki, m32)
                                k_od = S.vmul(k_od, ki, m32)
                                nbv = S.vneg(bv, m32)
                                ke_ev = S.vmul(k_ev, ep_ev, m32)
                                ke_od = S.vmul(k_od, ep_od, m32)
                                pack_bf16_128_row_nz(ke_ev, ke_od, nz_64x128, H_C + r, 65, m32, m16)
                                pack_bf16_128_row_nz(
                                    S.vmul(ke_ev, S.vmul(er_ev, nbv, m32), m32),
                                    S.vmul(ke_od, S.vmul(er_od, nbv, m32), m32),
                                    nz_w, r, 33, m32, m16,
                                )
                                kn_ev = S.vmul(k_ev, en_ev, m32)
                                kn_od = S.vmul(k_od, en_od, m32)
                                pack_bf16_128_row_nz(kn_ev, kn_od, nz_32a, r, 33, m32, m16)
                                pack_bf16_128_row_nz(S.vmul(kn_ev, eb_ev, m32), S.vmul(kn_od, eb_od, m32), nz_s10a, r, 65, m32, m16)
                                pack_bf16_128_row_nd(S.vmul(kn_ev, ek_ev, m32), S.vmul(kn_od, ek_od, m32), nd_64x128_b, r, m32, m16)
                        sync("V_MTE3", 0)
                        # Zero GM MTE3 in Half 0! Only fast UB->L1 copies!
                        T.copy(nz_64x128[:64, :], L1_score00_a[sid, :, :])
                        T.copy(nz_32a[:32, :], L1_score00_b[sid, :, :])
                        T.ascend_cross_core_set_flag(4, "PIPE_MTE3", 0)
                        T.copy(nz_s10a[:32, :], L1_score10_b[sid, :, :])
                        if it >= 2:
                            T.ascend_cross_core_wait_flag(4, "PIPE_MTE3", 13)
                        T.copy(nz_w[:32, :], L1_w_seed[buf, sid, :32, :])
                        T.copy(nz_u[:32, :], L1_u_seed[buf, sid, :32, :])
                        sync("MTE3_V", 0)

                        # 3. ZERO-SPILL 1-ROW FUSED HALF 1 (rows 32..63): NO WAIT FOR SCORE00!
                        with T.SimdVF():
                            m32 = S.pset(32)
                            m16 = S.pset(16)
                            one = S.vdup(T.float32(1), "float32", m32)
                            lane = S.vci(0, "int32")
                            is_l0 = S.vcmps(lane, 0, m32, "eq")
                            idx0 = S.vdup(0, "int32", m32)
                            idx1 = S.vdup(1, "int32", m32)
                            gr_ev, gr_od = S.vld2(g_ref1[0, 0], "DINTLV_B32")
                            gh_ev, gh_od = S.vld2(g_half0[0, 0], "DINTLV_B32")
                            gl_ev, gl_od = S.vld2(gk_last[0, 0], "DINTLV_B32")
                            er_ev = clamp_exp_neg(gr_ev, m32)
                            er_od = clamp_exp_neg(gr_od, m32)
                            ers_ev = S.vmuls(er_ev, T.float32(scale), m32)
                            ers_od = S.vmuls(er_od, T.float32(scale), m32)
                            eb1_ev = clamp_exp_neg(S.vsub(gr_ev, gh_ev, m32), m32)
                            eb1_od = clamp_exp_neg(S.vsub(gr_od, gh_od, m32), m32)
                            ek_ev = clamp_exp_neg(S.vsub(gl_ev, gr_ev, m32), m32)
                            ek_od = clamp_exp_neg(S.vsub(gl_od, gr_od, m32), m32)
                            nrm = S.alloc_local((2,), "float32")
                            for r in T.serial(H_C):
                                rr = H_C + r
                                q_raw = S.vld(q_ub[rr, 0], "NORM_B16")
                                q_ev = S.vcvt(q_raw, "float32", part=0)
                                q_od = S.vcvt(q_raw, "float32", part=1)
                                k_raw = S.vld(k_ub[rr, 0], "NORM_B16")
                                k_ev = S.vcvt(k_raw, "float32", part=0)
                                k_od = S.vcvt(k_raw, "float32", part=1)
                                nrm[0] = S.vmul(q_ev, q_ev, m32)
                                S.vmula(nrm[0], q_od, q_od, m32)
                                nrm[1] = S.vmul(k_ev, k_ev, m32)
                                S.vmula(nrm[1], k_od, k_od, m32)
                                qk_nrm = S.vsel(S.vdupv(S.vcadd(nrm[0], m32), m32), S.vdupv(S.vcadd(nrm[1], m32), m32), is_l0)
                                qk_inv = S.vdiv(one, S.vsqrt(S.vadds(qk_nrm, T.float32(1e-6), m32), m32), m32, precision="ftz_true")
                                bv = S.vld(beta_ub[buf, rr, 0], "BRC_B32")
                                v_raw = S.vld(v_ub[rr, 0], "NORM_B16")
                                pack_bf16_128_row_nz(
                                    S.vmul(S.vcvt(v_raw, "float32", part=0), bv, m32),
                                    S.vmul(S.vcvt(v_raw, "float32", part=1), bv, m32),
                                    nz_u, r, 33, m32, m16,
                                )
                                g_ev, g_od = S.vld2(g_ub[rr, 0], "DINTLV_B32")
                                if safe_vexpdif:
                                    ep_ev = S.vexpdif(g_ev, gr_ev, m32)
                                    ep_od = S.vexpdif(g_od, gr_od, m32)
                                    en_ev = S.vexpdif(gr_ev, g_ev, m32)
                                    en_od = S.vexpdif(gr_od, g_od, m32)
                                else:
                                    d_ev = S.vmins(S.vmaxs(S.vsub(g_ev, gr_ev, m32), T.float32(-80.0), m32), T.float32(80.0), m32)
                                    d_od = S.vmins(S.vmaxs(S.vsub(g_od, gr_od, m32), T.float32(-80.0), m32), T.float32(80.0), m32)
                                    ep_ev = S.vexp(d_ev, m32)
                                    ep_od = S.vexp(d_od, m32)
                                    en_ev = S.vexp(S.vneg(d_ev, m32), m32)
                                    en_od = S.vexp(S.vneg(d_od, m32), m32)
                                qi = S.vselr(qk_inv, idx0)
                                ki = S.vselr(qk_inv, idx1)
                                # Q outputs: Score11_a[r] + Score10_a[r] + QG[32+r]
                                qe_ev = S.vmul(S.vmul(q_ev, qi, m32), ep_ev, m32)
                                qe_od = S.vmul(S.vmul(q_od, qi, m32), ep_od, m32)
                                pack_bf16_128_row_nz(qe_ev, qe_od, nz_64x128, r, 65, m32, m16)
                                pack_bf16_128_row_nz(S.vmul(qe_ev, eb1_ev, m32), S.vmul(qe_od, eb1_od, m32), nz_s10a, r, 65, m32, m16)
                                pack_bf16_128_row_nd(S.vmul(qe_ev, ers_ev, m32), S.vmul(qe_od, ers_od, m32), nd_64x128_a, rr, m32, m16)
                                # K outputs: Score11_a[32+r] + Score10_a[32+r] + -W_seed + Score11_b + KG
                                k_ev = S.vmul(k_ev, ki, m32)
                                k_od = S.vmul(k_od, ki, m32)
                                nbv = S.vneg(bv, m32)
                                ke_ev = S.vmul(k_ev, ep_ev, m32)
                                ke_od = S.vmul(k_od, ep_od, m32)
                                pack_bf16_128_row_nz(ke_ev, ke_od, nz_64x128, H_C + r, 65, m32, m16)
                                pack_bf16_128_row_nz(S.vmul(ke_ev, eb1_ev, m32), S.vmul(ke_od, eb1_od, m32), nz_s10a, H_C + r, 65, m32, m16)
                                pack_bf16_128_row_nz(
                                    S.vmul(ke_ev, S.vmul(er_ev, nbv, m32), m32),
                                    S.vmul(ke_od, S.vmul(er_od, nbv, m32), m32),
                                    nz_w, r, 33, m32, m16,
                                )
                                kn_ev = S.vmul(k_ev, en_ev, m32)
                                kn_od = S.vmul(k_od, en_od, m32)
                                pack_bf16_128_row_nz(kn_ev, kn_od, nz_32a, r, 33, m32, m16)
                                pack_bf16_128_row_nd(S.vmul(kn_ev, ek_ev, m32), S.vmul(kn_od, ek_od, m32), nd_64x128_b, rr, m32, m16)
                        sync("V_MTE3", 0)
                        # ZERO-UB-COST MTE2 PREFETCH for it + 1!
                        sync("V_MTE2", 0)
                        if it + 1 < n_iters:
                            nxt_task = (bid64 + T.cast(it + 1, "int64") * grid64) * 2 + T.cast(sid, "int64")
                            if nxt_task < total_tasks:
                                prefetch_task(
                                    nxt_task, b_nxt, Q, K, V, G, Beta, ALog, DTBias,
                                    q_ub, k_ub, v_ub, g_ub, beta_ub, dt_b, a_log_ub,
                                    seg_tok_off_arg, seg_chunks_arg, L, H,
                                )

                        T.copy(nz_64x128[:64, :], L1_score11_a[sid, :, :])
                        T.copy(nz_32a[:32, :], L1_score11_b[sid, :, :])
                        T.copy(nz_s10a[:64, :], L1_score10_a[sid, :, :])
                        T.ascend_cross_core_set_flag(4, "PIPE_MTE3", 1)
                        T.copy(nz_w[:32, :], L1_w_seed[buf, sid, 32:64, :])
                        T.copy(nz_u[:32, :], L1_u_seed[buf, sid, 32:64, :])
                        sync("MTE3_V", 0)

                        # 4. ZERO-SPILL 4-WAY SIMD 16x16 DIAG INVERSE (64/64 lanes)
                        #    + CUBE IEEE FP32 MERGE1/MERGE2 (replaces 1500-insn Vector merge)!
                        T.ascend_cross_core_wait_flag(4, "PIPE_V", 8)
                        T.ascend_cross_core_wait_flag(4, "PIPE_V", 9)
                        with T.SimdVF():
                            m32 = S.pset(32)
                            m32_32 = S.pset(32, "PAT_VL32")
                            lane = S.vci(0, "int32")
                            z = S.vdup(T.float32(0), "float32", m32)
                            one = S.vdup(T.float32(1), "float32", m32)
                            is_lo32 = S.vcmps(lane, 32, m32, "lt")
                            is_even16 = S.vcmps(S.vand(lane, S.vdup(16, "int32", m32), m32), 0, m32, "eq")
                            lane_m16 = S.vand(lane, S.vdup(15, "int32", m32), m32)
                            for r in T.serial(H_C):
                                is_lt_r = S.vcmps(lane, r, m32, "lt")
                                b0_v = S.vld(beta_ub[buf, r, 0], "BRC_B32")
                                b1_v = S.vld(beta_ub[buf, H_C + r, 0], "BRC_B32")
                                S.vsts(score_ub[0, H_C + r, 0], S.vsel(S.vmul(S.vld(score_ub[0, H_C + r, 0]), b0_v, m32), z, is_lt_r), m32_32, "NORM_B32")
                                S.vsts(score_ub[1, H_C + r, 0], S.vsel(S.vmul(S.vld(score_ub[1, H_C + r, 0]), b1_v, m32), z, is_lt_r), m32_32, "NORM_B32")
                            S.mem_bar("VST_VLD")

                            acc = S.alloc_local((2,), "float32")
                            for pair in T.serial(8):
                                r0 = pair * 2
                                acc[0] = z
                                acc[1] = z
                                for k in T.serial(r0):
                                    aik = S.vld(ai_diag[k, 0])
                                    a0 = S.vld(score_ub[0, H_C + r0, k], "BRC_B32")
                                    a1 = S.vld(score_ub[0, H_C + 16 + r0, 16 + k], "BRC_B32")
                                    a2 = S.vld(score_ub[1, H_C + r0, k], "BRC_B32")
                                    a3 = S.vld(score_ub[1, H_C + 16 + r0, 16 + k], "BRC_B32")
                                    S.vmula(acc[0], S.vsel(S.vsel(a0, a1, is_even16), S.vsel(a2, a3, is_even16), is_lo32), aik, m32)
                                    b0 = S.vld(score_ub[0, H_C + r0 + 1, k], "BRC_B32")
                                    b1 = S.vld(score_ub[0, H_C + 16 + r0 + 1, 16 + k], "BRC_B32")
                                    b2 = S.vld(score_ub[1, H_C + r0 + 1, k], "BRC_B32")
                                    b3 = S.vld(score_ub[1, H_C + 16 + r0 + 1, 16 + k], "BRC_B32")
                                    S.vmula(acc[1], S.vsel(S.vsel(b0, b1, is_even16), S.vsel(b2, b3, is_even16), is_lo32), aik, m32)
                                v0 = S.vsel(one, S.vneg(acc[0], m32), S.vcmps(lane_m16, r0, m32, "eq"))
                                S.vsts(ai_diag[r0, 0], v0, m32, "NORM_B32")
                                b0 = S.vld(score_ub[0, H_C + r0 + 1, r0], "BRC_B32")
                                b1 = S.vld(score_ub[0, H_C + 16 + r0 + 1, 16 + r0], "BRC_B32")
                                b2 = S.vld(score_ub[1, H_C + r0 + 1, r0], "BRC_B32")
                                b3 = S.vld(score_ub[1, H_C + 16 + r0 + 1, 16 + r0], "BRC_B32")
                                S.vmula(acc[1], S.vsel(S.vsel(b0, b1, is_even16), S.vsel(b2, b3, is_even16), is_lo32), v0, m32)
                                v1 = S.vsel(one, S.vneg(acc[1], m32), S.vcmps(lane_m16, r0 + 1, m32, "eq"))
                                S.vsts(ai_diag[r0 + 1, 0], v1, m32, "NORM_B32")
                                S.mem_bar("VST_VLD")

                        # Pack block-diagonal Merge1 inputs: M_hi = diag(-D1^{-1}, -D3^{-1}), M_B = diag(B0, B1)
                        with T.SimdVF():
                            m32 = S.pset(32)
                            m32_32 = S.pset(32, "PAT_VL32")
                            lane = S.vci(0, "int32")
                            z = S.vdup(T.float32(0), "float32", m32)
                            is_lo16 = S.vcmps(lane, 16, m32, "lt")
                            sh_m16 = S.vsub(lane, S.vdup(16, "int32", m32), m32)
                            sh_p16 = S.vadd(lane, S.vdup(16, "int32", m32), m32)
                            sh_p32 = S.vadd(lane, S.vdup(32, "int32", m32), m32)
                            for r in T.serial(16):
                                dr = S.vld(ai_diag[r, 0])
                                S.vsstb(S.vsel(S.vneg(S.vselr(dr, sh_p16), m32_32), z, is_lo16), solve_nz_a[r, 0], 33 << 16, m32_32)
                                S.vsstb(S.vsel(z, S.vneg(S.vselr(dr, sh_p32), m32_32), is_lo16), solve_nz_a[16 + r, 0], 33 << 16, m32_32)
                                S.vsstb(S.vsel(S.vld(score_ub[0, H_C + 16 + r, 0]), z, is_lo16), solve_nz_b[r, 0], 33 << 16, m32_32)
                                S.vsstb(S.vsel(z, S.vselr(S.vld(score_ub[1, H_C + 16 + r, 0]), sh_m16), is_lo16), solve_nz_b[16 + r, 0], 33 << 16, m32_32)
                        sync("V_MTE3", 1)
                        T.copy(solve_nz_a[:32, :], L1_solve_a[sid, :, :])
                        T.copy(solve_nz_b[:32, :], L1_solve_c[sid, :, :])
                        T.ascend_cross_core_set_flag(4, "PIPE_MTE3", 2)
                        sync("MTE3_V", 1)

                        # While Cube computes Merge1, pack M_lo = diag(D0^{-1}, D2^{-1}) AND full 64x64 Aqk -> GM!
                        with T.SimdVF():
                            m32 = S.pset(32)
                            m32_32 = S.pset(32, "PAT_VL32")
                            lane = S.vci(0, "int32")
                            z = S.vdup(T.float32(0), "float32", m32)
                            is_lo16 = S.vcmps(lane, 16, m32, "lt")
                            sh_p16 = S.vadd(lane, S.vdup(16, "int32", m32), m32)
                            for r in T.serial(16):
                                dr = S.vld(ai_diag[r, 0])
                                S.vsstb(S.vsel(dr, z, is_lo16), solve_nz_a[r, 0], 33 << 16, m32_32)
                                S.vsstb(S.vsel(z, S.vselr(dr, sh_p16), is_lo16), solve_nz_a[16 + r, 0], 33 << 16, m32_32)
                        sync("V_MTE3", 1)
                        T.copy(solve_nz_a[:32, :], L1_solve_b[sid, :, :])
                        sync("MTE3_V", 1)

                        T.ascend_cross_core_wait_flag(4, "PIPE_V", 10)
                        with T.SimdVF():
                            m32 = S.pset(32)
                            lane = S.vci(0, "int32")
                            z = S.vdup(T.float32(0), "float32", m32)
                            is_lo32 = S.vcmps(lane, 32, m32, "lt")
                            sh_lo32 = S.vsub(lane, S.vdup(32, "int32", m32), m32)
                            for r in T.serial(H_C):
                                d0 = S.vld(score_ub[0, r, 0])
                                c0 = S.vsel(S.vmuls(d0, T.float32(scale), m32), z, S.vcmps(lane, r, m32, "le"))
                                S.vsts(nd_64x64[r, 0], S.vcvt(c0, "bfloat16", m32), m32, "PK_B32")
                            for r in T.serial(H_C):
                                d1 = S.vld(score_ub[1, r, 0])
                                o1 = S.vld(score_ub[2, r, 0])
                                d1_hi = S.vsel(S.vselr(d1, sh_lo32), z, S.vcmps(sh_lo32, r, m32, "le"))
                                c1 = S.vmuls(S.vsel(o1, d1_hi, is_lo32), T.float32(scale), m32)
                                S.vsts(nd_64x64[H_C + r, 0], S.vcvt(c1, "bfloat16", m32), m32, "PK_B32")

                        # Wait Merge1 (flag 6) -> repack M_T -> Cube Merge2 (flag 7)!
                        T.ascend_cross_core_wait_flag(4, "PIPE_V", 6)
                        with T.SimdVF():
                            m32_32 = S.pset(32, "PAT_VL32")
                            for r in T.serial(H_C):
                                S.vsstb(S.vld(ai_10[r, 0]), solve_nz_a[r, 0], 33 << 16, m32_32)
                        sync("V_MTE3", 1)
                        T.copy(solve_nz_a[:32, :], L1_solve_a[sid, :, :])
                        T.ascend_cross_core_set_flag(4, "PIPE_MTE3", 7)
                        sync("MTE3_V", 1)

                        # While Cube runs Merge2, pack A_10 -> L1_solve_c!
                        with T.SimdVF():
                            m32_32 = S.pset(32, "PAT_VL32")
                            for r in T.serial(H_C):
                                bv = S.vld(beta_ub[buf, H_C + r, 0], "BRC_B32")
                                S.vsstb(S.vmul(S.vld(score_ub[2, H_C + r, 0]), bv, m32_32), solve_nz_b[r, 0], 33 << 16, m32_32)
                        sync("V_MTE3", 1)
                        T.copy(solve_nz_b[:32, :], L1_solve_c[sid, :, :])
                        sync("MTE3_V", 1)

                        # 5. Wait Merge2 (flag 14) -> assemble Ai_00 & Ai_11 + pack Solve1 inputs -> Cube Solve1!
                        T.ascend_cross_core_wait_flag(4, "PIPE_V", 14)
                        with T.SimdVF():
                            m32 = S.pset(32)
                            m32_32 = S.pset(32, "PAT_VL32")
                            lane = S.vci(0, "int32")
                            z = S.vdup(T.float32(0), "float32", m32)
                            is_lo16 = S.vcmps(lane, 16, m32, "lt")
                            sh_p16 = S.vadd(lane, S.vdup(16, "int32", m32), m32)
                            sh_p32 = S.vadd(lane, S.vdup(32, "int32", m32), m32)
                            for r in T.serial(16):
                                dr = S.vld(ai_diag[r, 0])
                                a00_top = S.vsel(dr, z, is_lo16)
                                a11_top = S.vsel(S.vselr(dr, sh_p32), z, is_lo16)
                                S.vsts(ai_00[r, 0], a00_top, m32_32, "NORM_B32")
                                S.vsts(ai_11[r, 0], a11_top, m32_32, "NORM_B32")
                                S.vsstb(S.vneg(a11_top, m32_32), solve_nz_a[r, 0], 33 << 16, m32_32)
                                S.vsstb(a00_top, solve_nz_b[r, 0], 33 << 16, m32_32)
                                a00_bot = S.vsel(S.vld(ai_10[r, 0]), dr, is_lo16)
                                a11_bot = S.vsel(S.vselr(S.vld(ai_10[16 + r, 0]), sh_p16), S.vselr(dr, sh_p32), is_lo16)
                                S.vsts(ai_00[16 + r, 0], a00_bot, m32_32, "NORM_B32")
                                S.vsts(ai_11[16 + r, 0], a11_bot, m32_32, "NORM_B32")
                                S.vsstb(S.vneg(a11_bot, m32_32), solve_nz_a[16 + r, 0], 33 << 16, m32_32)
                                S.vsstb(a00_bot, solve_nz_b[16 + r, 0], 33 << 16, m32_32)
                        sync("V_MTE3", 1)
                        T.copy(solve_nz_a[:32, :], L1_solve_a[sid, :, :])
                        T.copy(solve_nz_b[:32, :], L1_solve_b[sid, :, :])
                        T.ascend_cross_core_set_flag(4, "PIPE_MTE3", 3)
                        sync("MTE3_V", 1)

                        # 6. Wait Solve1 -> repack -> Cube Solve2
                        T.ascend_cross_core_wait_flag(4, "PIPE_V", 11)
                        with T.SimdVF():
                            m32_32 = S.pset(32, "PAT_VL32")
                            for r in T.serial(H_C):
                                S.vsstb(S.vld(ai_10[r, 0]), solve_nz_a[r, 0], 33 << 16, m32_32)
                        sync("V_MTE3", 1)
                        T.copy(solve_nz_a[:32, :], L1_solve_a[sid, :, :])
                        T.ascend_cross_core_set_flag(4, "PIPE_MTE3", 4)
                        sync("MTE3_V", 1)

                        # 6b. Pack Akk_inv[:32] while Cube runs Solve2
                        with T.SimdVF():
                            m32 = S.pset(32)
                            m16 = S.pset(16)
                            m16_64 = S.pset(16, "PAT_VL64")
                            lane = S.vci(0, "int32")
                            z = S.vdup(T.float32(0), "float32", m32)
                            z_bf16 = S.vcvt(z, "bfloat16", m32, part=0)
                            is_lo32 = S.vcmps(lane, 32, m32, "lt")
                            for pair in T.serial(H_C // 2):
                                r0 = pair * 2
                                r1 = r0 + 1
                                v0 = S.vsel(S.vld(ai_00[r0, 0]), z, is_lo32)
                                v1 = S.vsel(S.vld(ai_00[r1, 0]), z, is_lo32)
                                pack_bf16_64_pair_nz(v0, v1, nz_64x64, r0, 65, m32, m16, m16_64, z_bf16)

                        # 7. Wait Solve2 -> pack Akk_inv[32:64] -> Cube WY
                        T.ascend_cross_core_wait_flag(4, "PIPE_V", 12)
                        with T.SimdVF():
                            m32 = S.pset(32)
                            m16 = S.pset(16)
                            m16_64 = S.pset(16, "PAT_VL64")
                            lane = S.vci(0, "int32")
                            z = S.vdup(T.float32(0), "float32", m32)
                            z_bf16 = S.vcvt(z, "bfloat16", m32, part=0)
                            is_lo32 = S.vcmps(lane, 32, m32, "lt")
                            sh_lo32 = S.vsub(lane, S.vdup(32, "int32", m32), m32)
                            for pair in T.serial(H_C // 2):
                                r0 = pair * 2
                                r1 = r0 + 1
                                c0 = S.vsel(S.vld(ai_10[r0, 0]), S.vselr(S.vld(ai_11[r0, 0]), sh_lo32), is_lo32)
                                c1 = S.vsel(S.vld(ai_10[r1, 0]), S.vselr(S.vld(ai_11[r1, 0]), sh_lo32), is_lo32)
                                pack_bf16_64_pair_nz(c0, c1, nz_64x64, H_C + r0, 65, m32, m16, m16_64, z_bf16)
                        sync("V_MTE3", 1)
                        T.copy(nz_64x64[:64, :], L1_akk_inv[buf, sid, :, :])
                        T.ascend_cross_core_set_flag(4, "PIPE_MTE3", 5)
                        sync("MTE3_V", 1)
                        # Defer all HBM workspace writes (QG, KG, Aqk) AFTER all UB->L1 Solve/WY copies
                        # so PIPE_MTE3 FIFO never stalls Cube handshakes and HBM writes overlap with it+1 vf_0!
                        T.copy(nd_64x128_a, QG_ws[task, :, :])
                        T.copy(nd_64x128_b, KG_ws[task, :, :])
                        T.copy(nd_64x64, Aqk_ws[task, :, :])
                        T.ascend_set_flag("MTE3_V", 2)

                if n_iters > 0:
                    t0_v = bid64 * 2 + T.cast(sid, "int64")
                    if t0_v < total_tasks:
                        T.ascend_wait_flag("MTE3_V", 2)
                        T.ascend_cross_core_wait_flag(4, "PIPE_MTE3", 13)
                    if n_iters > 1:
                        t1_v = (bid64 + grid64) * 2 + T.cast(sid, "int64")
                        if t1_v < total_tasks:
                            T.ascend_cross_core_wait_flag(4, "PIPE_MTE3", 13)

    return tilelang.compile(
        kda_wy_stage1,
        target="ascend",
        pass_configs={
            tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True,
            "tl.enable_auto_schedule": False,
            "tl.disable_shared_memory_reuse": True,
        },
        out_idx=[],
    )


@lru_cache(maxsize=32)
def wy_stage2(dtype, D=128, Vdim=128, *, full_head_mode=True):
    """Stage 2: 3-slot Cube MTE2 ring + 2-slot l0c_o direct L0C->GM Y write + lean AIV."""
    direct_y_l0c2gm = True
    if D != 128 or Vdim != 128 or dtype != "bfloat16":
        raise ValueError(f"wy_stage2 requires D=V=128 and bfloat16, got D={D}, V={Vdim}, dtype={dtype}")
    C = 64
    H_C = 32
    panel = 128 if full_head_mode else 64
    panels = Vdim // panel
    B = T.dynamic("batch", "int64")
    L = T.dynamic("length", "int64")
    H = T.dynamic("heads", "int64")
    total_tasks = T.dynamic("total_tasks", "int64")

    @T.macro
    def load_bf16_64(buf, slot, row, col):
        return S.vcvt(S.vld(buf[slot, row, col], "UNPK_B16"), "float32", part=0)

    @T.macro
    def pack_bf16_128_pair(r0_lo, r0_hi, r1_lo, r1_hi, dst, row0, pitch, m32, m16):
        m0 = S.vadd(S.vcvt(r0_lo, "bfloat16", m32, part=0), S.vcvt(r1_lo, "bfloat16", m32, part=1), m16)
        m1 = S.vadd(S.vcvt(r0_hi, "bfloat16", m32, part=0), S.vcvt(r1_hi, "bfloat16", m32, part=1), m16)
        v0, v1 = S.vdintlv(m0, m1)
        S.vsstb(v0, dst[row0, 0], pitch << 16, m16)
        S.vsstb(v1, dst[row0 + 1, 0], pitch << 16, m16)

    @T.macro
    def pack_bf16_64_pair(r0, r1, dst, row0, pitch, m32, m16, m16_64, zero_bf16):
        m0 = S.vadd(S.vcvt(r0, "bfloat16", m32, part=0), S.vcvt(r1, "bfloat16", m32, part=1), m16)
        v0, v1 = S.vdintlv(m0, zero_bf16)
        S.vsstb(v0, dst[row0, 0], pitch << 16, m16_64)
        S.vsstb(v1, dst[row0 + 1, 0], pitch << 16, m16_64)

    @T.macro
    def pair_wait(pipe, flag):
        T.ascend_cross_core_wait_flag(4, pipe, flag)
        T.ascend_cross_core_wait_flag(4, pipe, flag + 16)

    @T.macro
    def pair_set(pipe, flag):
        T.ascend_cross_core_set_flag(4, pipe, flag)
        T.ascend_cross_core_set_flag(4, pipe, flag + 16)

    @T.macro
    def sync(event, flag):
        T.ascend_set_flag(event, flag)
        T.ascend_wait_flag(event, flag)

    @T.prim_func
    def kda_wy_stage2(
        W_ws: T.Tensor((total_tasks, C, D), dtype),
        U_ws: T.Tensor((total_tasks, C, Vdim), dtype),
        QG_ws: T.Tensor((total_tasks, C, D), dtype),
        KG_ws: T.Tensor((total_tasks, C, D), dtype),
        Aqk_ws: T.Tensor((total_tasks, C, C), dtype),
        Gdec_ws: T.Tensor((total_tasks, D), "float32"),
        Init: T.Tensor((B, H, D, Vdim), "float32"),
        Y: T.Tensor((B, L, H, Vdim), dtype),
        Final: T.Tensor((B, H, D, Vdim), "float32"),
        seg_tok_off_arg: T.int64,
        seg_chunks_arg: T.int64,
    ):
        with T.Kernel(T.cast(B * H * panels, "int32")) as bid:
            bid64 = T.cast(bid, "int64")
            bh = bid64 // panels
            b = bh // H
            h = bh % H
            start_v = (bid % panels) * panel
            task_base = bh * seg_chunks_arg
            n_chunks = T.cast(seg_chunks_arg, "int32")

            # Lean AIV UB (~131 KiB / 248 KiB)
            state_fp32 = T.alloc_shared((64, panel), "float32")
            upd_ub = T.alloc_shared((64, panel), "float32")
            wh_ub = T.alloc_shared((H_C, panel), "float32")
            o_ub = T.alloc_shared((H_C, panel), "float32")
            u_bf16 = T.alloc_shared((2, H_C, panel), dtype)
            gdec_ub = T.alloc_shared((2, 64), "float32")
            nz_state = T.alloc_shared((65, panel), dtype)
            nz_vnew = T.alloc_shared((33, panel), dtype)
            y_ub = T.alloc_shared((H_C, panel), dtype)

            T.annotate_layout(
                {
                    nz_state: make_ascend_compact_nz_layout(nz_state),
                    nz_vnew: make_ascend_compact_nz_layout(nz_vnew),
                }
            )

            L1_w = T.alloc_l1((3, C, D), dtype)
            L1_qg = T.alloc_l1((3, C, D), dtype)
            L1_kg = T.alloc_l1((3, C, D), dtype)
            L1_aqk = T.alloc_l1((3, C, C), dtype)
            L1_h = T.alloc_l1((D, panel), dtype)
            L1_vnew = T.alloc_l1((C, panel), dtype)

            l0a_64x128 = T.alloc_l0a((C, D), dtype)
            l0a_128x64 = T.alloc_l0a((D, C), dtype)
            l0a_64x64 = T.alloc_l0a((C, C), dtype)
            l0b_h = T.alloc_l0b((panel, D), dtype)
            l0b_vnew = T.alloc_l0b((panel, C), dtype)
            l0c_wh = T.alloc_l0c((C, panel), "float32")
            l0c_o = T.alloc_l0c((2, C, panel), "float32")
            l0c_upd = T.alloc_l0c((D, panel), "float32")

            with T.Cube():
                T.set_hf32_mode(None)
                T.copy(W_ws[task_base, :, :], L1_w[0, :, :])
                T.copy(QG_ws[task_base, :, :], L1_qg[0, :, :])
                T.copy(KG_ws[task_base, :, :], L1_kg[0, :, :])
                T.copy(Aqk_ws[task_base, :, :], L1_aqk[0, :, :])
                T.ascend_set_flag("MTE2_MTE1", 0)
                if n_chunks > 1:
                    t1 = task_base + T.cast(1, "int64")
                    T.copy(W_ws[t1, :, :], L1_w[1, :, :])
                    T.copy(QG_ws[t1, :, :], L1_qg[1, :, :])
                    T.copy(KG_ws[t1, :, :], L1_kg[1, :, :])
                    T.copy(Aqk_ws[t1, :, :], L1_aqk[1, :, :])
                    T.ascend_set_flag("MTE2_MTE1", 1)
                T.ascend_set_flag("MTE1_MTE2", 2)

                for c in T.serial(n_chunks):
                    cur = c % 3
                    p_slot = (c + 2) % 3
                    o_slot = c % 2
                    tok_base = seg_tok_off_arg + T.cast(c, "int64") * C

                    if c + 2 < n_chunks:
                        T.ascend_wait_flag("MTE1_MTE2", p_slot)
                        p_task = task_base + T.cast(c + 2, "int64")
                        T.copy(W_ws[p_task, :, :], L1_w[p_slot, :, :])
                        T.copy(QG_ws[p_task, :, :], L1_qg[p_slot, :, :])
                        T.copy(KG_ws[p_task, :, :], L1_kg[p_slot, :, :])
                        T.copy(Aqk_ws[p_task, :, :], L1_aqk[p_slot, :, :])
                        T.ascend_set_flag("MTE2_MTE1", p_slot)

                    T.ascend_wait_flag("MTE2_MTE1", cur)
                    pair_wait("PIPE_MTE1", 0)
                    # 1. WH_neg = (-W) @ H -> wh_ub
                    T.copy(L1_w[cur, :, :], l0a_64x128)
                    T.copy(L1_h, l0b_h, transpose=True)
                    sync("MTE1_M", 0)
                    T.gemm(l0a_64x128, l0b_h, l0c_wh, transpose_B=True, clear_accum=True, unit_flag_ctrl=3)
                    T.dual_copy(l0c_wh, wh_ub, unit_flag_ctrl=3)
                    pair_set("PIPE_FIX", 8)
                    sync("M_MTE1", 0)

                    # 2. O_inter = QG @ H -> l0c_o[o_slot]
                    T.copy(L1_qg[cur, :, :], l0a_64x128)
                    if c >= 2:
                        T.ascend_wait_flag("FIX_M", o_slot)
                    sync("MTE1_M", 0)
                    T.gemm(l0a_64x128, l0b_h, l0c_o[o_slot, :, :], transpose_B=True, clear_accum=True)
                    sync("M_MTE1", 0)

                    # 3. Wait V_new -> Upd = KG^T @ V_new -> upd_ub
                    pair_wait("PIPE_MTE1", 1)
                    T.copy(L1_kg[cur, :, :], l0a_128x64, transpose=True)
                    T.copy(L1_vnew, l0b_vnew, transpose=True)
                    sync("MTE1_M", 0)
                    T.gemm(l0a_128x64, l0b_vnew, l0c_upd, transpose_B=True, clear_accum=True, unit_flag_ctrl=3)
                    T.dual_copy(l0c_upd, upd_ub, unit_flag_ctrl=3)
                    pair_set("PIPE_FIX", 9)
                    sync("M_MTE1", 0)

                    # 4. O = O_inter + Aqk @ V_new fused in l0c_o[o_slot]
                    T.copy(L1_aqk[cur, :, :], l0a_64x64)
                    T.ascend_set_flag("MTE1_MTE2", cur)
                    sync("MTE1_M", 0)
                    T.gemm(l0a_64x64, l0b_vnew, l0c_o[o_slot, :, :], transpose_B=True, clear_accum=False)
                    sync("M_FIX", o_slot)
                    sync("M_MTE1", 0)
                    if direct_y_l0c2gm:
                        if tok_base + C <= L:
                            T.copy(l0c_o[o_slot, :, :], Y[b, tok_base : tok_base + C, h, start_v : start_v + panel])
                        else:
                            T.dual_copy(l0c_o[o_slot, :, :], o_ub)
                            pair_set("PIPE_FIX", 10)
                    else:
                        if c > 0:
                            pair_wait("PIPE_FIX", 2)
                        T.dual_copy(l0c_o[o_slot, :, :], o_ub)
                        pair_set("PIPE_FIX", 10)
                    T.ascend_set_flag("FIX_M", o_slot)

                if not direct_y_l0c2gm:
                    pair_wait("PIPE_FIX", 2)
                T.ascend_wait_flag("FIX_M", 0)
                if n_chunks > 1:
                    T.ascend_wait_flag("FIX_M", 1)
                T.ascend_wait_flag("MTE1_MTE2", 0)
                T.ascend_wait_flag("MTE1_MTE2", 2)
                if n_chunks > 1:
                    T.ascend_wait_flag("MTE1_MTE2", 1)

            with T.Vector() as sid:
                start_k = sid * 64
                row_off = sid * H_C
                T.copy(Init[b, h, start_k : start_k + 64, start_v : start_v + panel], state_fp32)
                T.copy(U_ws[task_base, row_off : row_off + H_C, start_v : start_v + panel], u_bf16[0, :, :])
                T.copy(Gdec_ws[task_base, start_k : start_k + 64], gdec_ub[0, :])
                T.ascend_set_flag("MTE2_V", 0)
                T.ascend_set_flag("V_MTE2", 1)

                T.ascend_wait_flag("MTE2_V", 0)
                with T.SimdVF():
                    m32 = S.pset(32)
                    m16 = S.pset(16)
                    m16_64 = S.pset(16, "PAT_VL64")
                    z = S.vdup(T.float32(0), "float32", m32)
                    z_bf16 = S.vcvt(z, "bfloat16", m32, part=0)
                    for pair in T.serial(32):
                        r0 = pair * 2
                        r1 = r0 + 1
                        if panel == 128:
                            pack_bf16_128_pair(
                                S.vld(state_fp32[r0, 0]), S.vld(state_fp32[r0, 64]),
                                S.vld(state_fp32[r1, 0]), S.vld(state_fp32[r1, 64]),
                                nz_state, r0, 65, m32, m16,
                            )
                        else:
                            pack_bf16_64_pair(
                                S.vld(state_fp32[r0, 0]), S.vld(state_fp32[r1, 0]),
                                nz_state, r0, 65, m32, m16, m16_64, z_bf16,
                            )
                sync("V_MTE3", 0)
                T.dual_copy(nz_state[:64, :], L1_h)
                T.ascend_cross_core_set_flag(4, "PIPE_MTE3", 0)
                T.ascend_set_flag("MTE3_V", 0)

                for c in T.serial(n_chunks):
                    cur = c % 2
                    nxt = (c + 1) % 2
                    tok_base = seg_tok_off_arg + T.cast(c, "int64") * C
                    row_start = tok_base + T.cast(sid, "int64") * H_C
                    n_own = T.cast(T.max(T.min(T.cast(H_C, "int64"), L - row_start), T.cast(0, "int64")), "int32")

                    if c > 0:
                        T.ascend_wait_flag("MTE2_V", cur)

                    if c + 1 < n_chunks:
                        T.ascend_wait_flag("V_MTE2", nxt)
                        nxt_task = task_base + T.cast(c + 1, "int64")
                        T.copy(U_ws[nxt_task, row_off : row_off + H_C, start_v : start_v + panel], u_bf16[nxt, :, :])
                        T.copy(Gdec_ws[nxt_task, start_k : start_k + 64], gdec_ub[nxt, :])
                        T.ascend_set_flag("MTE2_V", nxt)

                    # 1. Wait WH_neg -> V_new = U + WH_neg -> L1_vnew
                    T.ascend_cross_core_wait_flag(4, "PIPE_V", 8)
                    if c > 0:
                        T.ascend_wait_flag("MTE3_V", 1)
                    if n_own == H_C:
                        with T.SimdVF():
                            m32 = S.pset(32)
                            m16 = S.pset(16)
                            m16_64 = S.pset(16, "PAT_VL64")
                            z = S.vdup(T.float32(0), "float32", m32)
                            z_bf16 = S.vcvt(z, "bfloat16", m32, part=0)
                            for pair in T.serial(H_C // 2):
                                r0 = pair * 2
                                r1 = r0 + 1
                                if panel == 128:
                                    pack_bf16_128_pair(
                                        S.vadd(load_bf16_64(u_bf16, cur, r0, 0), S.vld(wh_ub[r0, 0]), m32),
                                        S.vadd(load_bf16_64(u_bf16, cur, r0, 64), S.vld(wh_ub[r0, 64]), m32),
                                        S.vadd(load_bf16_64(u_bf16, cur, r1, 0), S.vld(wh_ub[r1, 0]), m32),
                                        S.vadd(load_bf16_64(u_bf16, cur, r1, 64), S.vld(wh_ub[r1, 64]), m32),
                                        nz_vnew, r0, 33, m32, m16,
                                    )
                                else:
                                    pack_bf16_64_pair(
                                        S.vadd(load_bf16_64(u_bf16, cur, r0, 0), S.vld(wh_ub[r0, 0]), m32),
                                        S.vadd(load_bf16_64(u_bf16, cur, r1, 0), S.vld(wh_ub[r1, 0]), m32),
                                        nz_vnew, r0, 33, m32, m16, m16_64, z_bf16,
                                    )
                    else:
                        with T.SimdVF():
                            m32 = S.pset(32)
                            m16 = S.pset(16)
                            m16_64 = S.pset(16, "PAT_VL64")
                            z = S.vdup(T.float32(0), "float32", m32)
                            z_bf16 = S.vcvt(z, "bfloat16", m32, part=0)
                            for pair in T.serial(H_C // 2):
                                r0 = pair * 2
                                r1 = r0 + 1
                                v0_ok = S.vcmps(S.vdup(r0, "int32", m32), n_own, m32, "lt")
                                v1_ok = S.vcmps(S.vdup(r1, "int32", m32), n_own, m32, "lt")
                                if panel == 128:
                                    pack_bf16_128_pair(
                                        S.vsel(S.vadd(load_bf16_64(u_bf16, cur, r0, 0), S.vld(wh_ub[r0, 0]), m32), z, v0_ok),
                                        S.vsel(S.vadd(load_bf16_64(u_bf16, cur, r0, 64), S.vld(wh_ub[r0, 64]), m32), z, v0_ok),
                                        S.vsel(S.vadd(load_bf16_64(u_bf16, cur, r1, 0), S.vld(wh_ub[r1, 0]), m32), z, v1_ok),
                                        S.vsel(S.vadd(load_bf16_64(u_bf16, cur, r1, 64), S.vld(wh_ub[r1, 64]), m32), z, v1_ok),
                                        nz_vnew, r0, 33, m32, m16,
                                    )
                                else:
                                    pack_bf16_64_pair(
                                        S.vsel(S.vadd(load_bf16_64(u_bf16, cur, r0, 0), S.vld(wh_ub[r0, 0]), m32), z, v0_ok),
                                        S.vsel(S.vadd(load_bf16_64(u_bf16, cur, r1, 0), S.vld(wh_ub[r1, 0]), m32), z, v1_ok),
                                        nz_vnew, r0, 33, m32, m16, m16_64, z_bf16,
                                    )
                    sync("V_MTE3", 1)
                    T.dual_copy(nz_vnew[:32, :], L1_vnew)
                    T.ascend_cross_core_set_flag(4, "PIPE_MTE3", 1)
                    T.ascend_set_flag("MTE3_V", 1)

                    # 2. Wait Upd -> fused FP32 state update + pack next L1_h!
                    T.ascend_cross_core_wait_flag(4, "PIPE_V", 9)
                    T.ascend_wait_flag("MTE3_V", 0)
                    if c + 1 < n_chunks:
                        with T.SimdVF():
                            m32 = S.pset(32)
                            m16 = S.pset(16)
                            m16_64 = S.pset(16, "PAT_VL64")
                            z = S.vdup(T.float32(0), "float32", m32)
                            z_bf16 = S.vcvt(z, "bfloat16", m32, part=0)
                            for pair in T.serial(32):
                                r0 = pair * 2
                                r1 = r0 + 1
                                d0 = S.vld(gdec_ub[cur, r0], "BRC_B32")
                                d1 = S.vld(gdec_ub[cur, r1], "BRC_B32")
                                if panel == 128:
                                    s0_lo = S.vadd(S.vmul(S.vld(state_fp32[r0, 0]), d0, m32), S.vld(upd_ub[r0, 0]), m32)
                                    s0_hi = S.vadd(S.vmul(S.vld(state_fp32[r0, 64]), d0, m32), S.vld(upd_ub[r0, 64]), m32)
                                    s1_lo = S.vadd(S.vmul(S.vld(state_fp32[r1, 0]), d1, m32), S.vld(upd_ub[r1, 0]), m32)
                                    s1_hi = S.vadd(S.vmul(S.vld(state_fp32[r1, 64]), d1, m32), S.vld(upd_ub[r1, 64]), m32)
                                    S.vsts(state_fp32[r0, 0], s0_lo, m32, "NORM_B32")
                                    S.vsts(state_fp32[r0, 64], s0_hi, m32, "NORM_B32")
                                    S.vsts(state_fp32[r1, 0], s1_lo, m32, "NORM_B32")
                                    S.vsts(state_fp32[r1, 64], s1_hi, m32, "NORM_B32")
                                    pack_bf16_128_pair(s0_lo, s0_hi, s1_lo, s1_hi, nz_state, r0, 65, m32, m16)
                                else:
                                    s0_lo = S.vadd(S.vmul(S.vld(state_fp32[r0, 0]), d0, m32), S.vld(upd_ub[r0, 0]), m32)
                                    s1_lo = S.vadd(S.vmul(S.vld(state_fp32[r1, 0]), d1, m32), S.vld(upd_ub[r1, 0]), m32)
                                    S.vsts(state_fp32[r0, 0], s0_lo, m32, "NORM_B32")
                                    S.vsts(state_fp32[r1, 0], s1_lo, m32, "NORM_B32")
                                    pack_bf16_64_pair(s0_lo, s1_lo, nz_state, r0, 65, m32, m16, m16_64, z_bf16)
                        T.ascend_set_flag("V_MTE2", cur)
                        sync("V_MTE3", 0)
                        T.dual_copy(nz_state[:64, :], L1_h)
                        T.ascend_cross_core_set_flag(4, "PIPE_MTE3", 0)
                        T.ascend_set_flag("MTE3_V", 0)
                    else:
                        with T.SimdVF():
                            m32 = S.pset(32)
                            for pair in T.serial(32):
                                r0 = pair * 2
                                r1 = r0 + 1
                                d0 = S.vld(gdec_ub[cur, r0], "BRC_B32")
                                d1 = S.vld(gdec_ub[cur, r1], "BRC_B32")
                                if panel == 128:
                                    S.vsts(state_fp32[r0, 0], S.vadd(S.vmul(S.vld(state_fp32[r0, 0]), d0, m32), S.vld(upd_ub[r0, 0]), m32), m32, "NORM_B32")
                                    S.vsts(state_fp32[r0, 64], S.vadd(S.vmul(S.vld(state_fp32[r0, 64]), d0, m32), S.vld(upd_ub[r0, 64]), m32), m32, "NORM_B32")
                                    S.vsts(state_fp32[r1, 0], S.vadd(S.vmul(S.vld(state_fp32[r1, 0]), d1, m32), S.vld(upd_ub[r1, 0]), m32), m32, "NORM_B32")
                                    S.vsts(state_fp32[r1, 64], S.vadd(S.vmul(S.vld(state_fp32[r1, 64]), d1, m32), S.vld(upd_ub[r1, 64]), m32), m32, "NORM_B32")
                                else:
                                    S.vsts(state_fp32[r0, 0], S.vadd(S.vmul(S.vld(state_fp32[r0, 0]), d0, m32), S.vld(upd_ub[r0, 0]), m32), m32, "NORM_B32")
                                    S.vsts(state_fp32[r1, 0], S.vadd(S.vmul(S.vld(state_fp32[r1, 0]), d1, m32), S.vld(upd_ub[r1, 0]), m32), m32, "NORM_B32")
                        T.ascend_set_flag("V_MTE2", cur)

                    # 3. Output Y writeback via AIV MTE3 (or tail-only when direct_y_l0c2gm=True)
                    if (not direct_y_l0c2gm) or (tok_base + C > L):
                        T.ascend_cross_core_wait_flag(4, "PIPE_V", 10)
                        if (not direct_y_l0c2gm) and c > 0:
                            T.ascend_wait_flag("MTE3_V", 2)
                        with T.SimdVF():
                            m32 = S.pset(32)
                            m16 = S.pset(16)
                            for r in T.serial(H_C):
                                if panel == 128:
                                    o_ev, o_od = S.vld2(o_ub[r, 0], "DINTLV_B32")
                                    v_row = S.vadd(
                                        S.vcvt(o_ev, "bfloat16", m32, part=0),
                                        S.vcvt(o_od, "bfloat16", m32, part=1),
                                        m16,
                                    )
                                    S.vsts(y_ub[r, 0], v_row, m16, "NORM_B16")
                                else:
                                    S.vsts(y_ub[r, 0], S.vcvt(S.vld(o_ub[r, 0]), "bfloat16", m32), m32, "PK_B32")
                        if not direct_y_l0c2gm:
                            T.ascend_cross_core_set_flag(4, "PIPE_V", 2)
                        sync("V_MTE3", 2)
                        if n_own > 0:
                            T.copy(y_ub[:n_own, :], Y[b, row_start : row_start + n_own, h, start_v : start_v + panel])
                        if not direct_y_l0c2gm:
                            T.ascend_set_flag("MTE3_V", 2)
                        else:
                            sync("MTE3_V", 2)

                if not direct_y_l0c2gm:
                    T.ascend_wait_flag("MTE3_V", 2)
                T.ascend_wait_flag("MTE3_V", 1)
                T.ascend_wait_flag("V_MTE2", 0)
                T.ascend_wait_flag("V_MTE2", 1)
                sync("V_MTE3", 0)
                T.copy(state_fp32, Final[b, h, start_k : start_k + 64, start_v : start_v + panel])
                sync("MTE3_V", 0)

    return tilelang.compile(
        kda_wy_stage2,
        target="ascend",
        pass_configs={
            tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True,
            "tl.enable_auto_schedule": False,
            "tl.disable_shared_memory_reuse": True,
        },
        out_idx=[],
    )


_WS_CACHE = {}


def _get_workspace(device, n_tasks, D=128, Vdim=128):
    C = 64
    sz_w = n_tasks * C * D * 2
    sz_u = n_tasks * C * Vdim * 2
    sz_qg = n_tasks * C * D * 2
    sz_kg = n_tasks * C * D * 2
    sz_aqk = n_tasks * C * C * 2
    sz_gdec = n_tasks * D * 4
    total_bytes = sz_w + sz_u + sz_qg + sz_kg + sz_aqk + sz_gdec
    key = str(device)
    buf = _WS_CACHE.get(key)
    if buf is None or buf.numel() < total_bytes:
        buf = torch.empty(total_bytes, dtype=torch.uint8, device=device)
        _WS_CACHE[key] = buf
    off = 0
    W_ws = buf[off : off + sz_w].view(torch.bfloat16).view(n_tasks, C, D)
    off += sz_w
    U_ws = buf[off : off + sz_u].view(torch.bfloat16).view(n_tasks, C, Vdim)
    off += sz_u
    QG_ws = buf[off : off + sz_qg].view(torch.bfloat16).view(n_tasks, C, D)
    off += sz_qg
    KG_ws = buf[off : off + sz_kg].view(torch.bfloat16).view(n_tasks, C, D)
    off += sz_kg
    Aqk_ws = buf[off : off + sz_aqk].view(torch.bfloat16).view(n_tasks, C, C)
    off += sz_aqk
    Gdec_ws = buf[off : off + sz_gdec].view(torch.float32).view(n_tasks, D)
    return W_ws, U_ws, QG_ws, KG_ws, Aqk_ws, Gdec_ws


def run_wy_twostage(
    q,
    k,
    v,
    g,
    beta,
    init_state,
    a_log_t,
    dt_bias_t,
    *,
    scale,
    use_gate,
    lower_bound,
    has_a_log,
    has_dt_bias,
    beta_is_logit,
    max_ws_bytes=None,
):
    """Execute Adaptive Two-Stage Mega-Segmented WY KDA Prefill."""
    B, L, H, D = q.shape
    Vdim = v.shape[-1]
    C = 64
    dtype_str = "bfloat16"
    total_chunks = (L + C - 1) // C
    if max_ws_bytes is None:
        env_mb = os.environ.get("KDA_WY_MAX_WS_MB")
        max_ws_bytes = int(env_mb) * 1024 * 1024 if env_mb else 1600 * 1024 * 1024
    bytes_per_task = (4 * C * D + C * C) * 2 + D * 4
    max_tasks = max(B * H, max_ws_bytes // bytes_per_task)
    seg_chunks_cap = max(1, max_tasks // (B * H))

    y = torch.empty((B, L, H, Vdim), dtype=q.dtype, device=q.device)
    final_state = torch.empty((B, H, D, Vdim), dtype=torch.float32, device=q.device)

    k1 = wy_stage1(
        dtype_str,
        scale,
        D,
        Vdim,
        use_gate=use_gate,
        lower_bound=lower_bound,
        has_a_log=has_a_log,
        has_dt_bias=has_dt_bias,
        beta_is_logit=beta_is_logit,
    )
    full_head = (B * H > 16)
    k2 = wy_stage2(dtype_str, D, Vdim, full_head_mode=full_head)

    if total_chunks <= seg_chunks_cap:
        n_tasks = B * H * total_chunks
        W_ws, U_ws, QG_ws, KG_ws, Aqk_ws, Gdec_ws = _get_workspace(q.device, n_tasks, D, Vdim)
        k1(q, k, v, g, beta, a_log_t, dt_bias_t, W_ws, U_ws, QG_ws, KG_ws, Aqk_ws, Gdec_ws, 0, total_chunks)
        k2(W_ws, U_ws, QG_ws, KG_ws, Aqk_ws, Gdec_ws, init_state, y, final_state, 0, total_chunks)
        return y, final_state

    cur_state = init_state
    for c_start in range(0, total_chunks, seg_chunks_cap):
        seg_c = min(seg_chunks_cap, total_chunks - c_start)
        n_tasks = B * H * seg_c
        W_ws, U_ws, QG_ws, KG_ws, Aqk_ws, Gdec_ws = _get_workspace(q.device, n_tasks, D, Vdim)
        tok_off = c_start * C
        k1(q, k, v, g, beta, a_log_t, dt_bias_t, W_ws, U_ws, QG_ws, KG_ws, Aqk_ws, Gdec_ws, tok_off, seg_c)
        k2(W_ws, U_ws, QG_ws, KG_ws, Aqk_ws, Gdec_ws, cur_state, y, final_state, tok_off, seg_c)
        cur_state = final_state
    return y, final_state
