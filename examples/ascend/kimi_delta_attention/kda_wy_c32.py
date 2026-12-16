"""Experimental Single-Kernel C=32 Midpoint-Anchored BF16 WY KDA Prefill (Zero Workspace).

Route 3 (Experimental, selected via KDA_WY_MODE=c32):
  - Midpoint-anchored state H_mid = diag(exp(G_15)) @ H_{c-1} over C=32 chunks
    (identical overflow-free exponent range p_t = G_t - G_15 in [-80, +75] to FP32 kda_ring).
  - Eliminates 5 of 8 32x128 Vector-packed matrices per chunk (QG, W_seed, KG, S10_a, S10_b),
    leaving only [Q_pos, K_pos, K_neg].
  - Pair-of-32 execution: AIV0 prepares chunk 2k and AIV1 prepares chunk 2k+1 in parallel
    with ZERO duplicate gate activation and 100% symmetric Vector load.
  - Raw V loaded directly GM -> L1 via idle AIC MTE2 (hardware ND2NZ); beta folded into
    M = (I + A_kk)^-1 @ diag(beta).
  - Block-diagonal 32x32 IEEE FP32 Cube Merge1 -> FIX_L0C_TO_L1 -> Merge2 merges BOTH chunks'
    16x16 diagonal inverses simultaneously with zero AIV round-trip.
  - Direct FIX_L0C_TO_L1 for -W, full-chunk V_new, and Merge1; L0C->GM for full-chunk Y.
"""

from functools import lru_cache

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
def wy_c32(
    dtype,
    scale,
    D=128,
    Vdim=128,
    *,
    full_head_mode=True,
    use_gate=False,
    lower_bound=0.0,
    has_a_log=False,
    has_dt_bias=False,
    beta_is_logit=False,
):
    """Single-kernel C=32 midpoint-anchored BF16 WY prefill (zero GM workspace)."""
    if D != 128 or Vdim != 128 or dtype != "bfloat16":
        raise ValueError(f"wy_c32 requires D=V=128 and bfloat16, got D={D}, V={Vdim}, dtype={dtype}")
    C = 32
    panel = 128 if full_head_mode else 64
    panels = Vdim // panel
    B = T.dynamic("batch", "int64")
    L = T.dynamic("length", "int64")
    H = T.dynamic("heads", "int64")
    shape = (B, L, H, D)
    output_shape = (B, L, H, Vdim)
    state_shape = (B, H, D, Vdim)
    n32_64 = (L + C - 1) // C
    npairs_64 = (n32_64 + 1) // 2
    safe_vexpdif = bool(use_gate and lower_bound >= -5.0 and lower_bound <= 0.0)

    @T.macro
    def clamp_exp_neg(x, m32):
        return S.vexp(S.vmaxs(x, T.float32(-88.0), m32), m32)

    @T.macro
    def pack_bf16_128_row_nz(ev, od, dst, row, pitch, m32, m16):
        v_row = S.vadd(S.vcvt(ev, "bfloat16", m32, part=0), S.vcvt(od, "bfloat16", m32, part=1), m16)
        S.vsstb(v_row, dst[row, 0], pitch << 16, m16)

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
    def pack_bf16_32_pair(r0, r1, dst, row0, pitch, m32, m16, m16_32, zero_bf16):
        m0 = S.vadd(S.vcvt(r0, "bfloat16", m32, part=0), S.vcvt(r1, "bfloat16", m32, part=1), m16)
        v0, v1 = S.vdintlv(m0, zero_bf16)
        S.vsstb(v0, dst[row0, 0], pitch << 16, m16_32)
        S.vsstb(v1, dst[row0 + 1, 0], pitch << 16, m16_32)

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

    @T.macro
    def l0c_to_l1_bf16(dst_l1, src_l0c, m_size, n_size, unit_flag=0):
        T.call_extern("void", "asc_set_l0c_copy_nz_para", 1, 0, 0)
        T.call_extern(
            "void",
            "asc_copy_l0c2l1",
            dst_l1.access_ptr("w"),
            src_l0c.access_ptr("r"),
            n_size,
            m_size,
            m_size * 16,
            m_size,
            0,
            unit_flag,
            16,  # QuantMode_t::F322BF16
            0,
            False,
            False,
            0,
            0,
            False,
            0,
            0,
            False,
        )

    @T.macro
    def l0c_to_l1_fp32(dst_l1, src_l0c, m_size, n_size, unit_flag=0):
        T.call_extern("void", "asc_set_l0c_copy_nz_para", 1, 0, 0)
        T.call_extern(
            "void",
            "asc_copy_l0c2l1",
            dst_l1.access_ptr("w"),
            src_l0c.access_ptr("r"),
            n_size,
            m_size,
            m_size * 8,
            m_size,
            0,
            unit_flag,
            0,  # QuantMode_t::NoQuant
            0,
            True,  # channel_split for 16x8 FP32 NZ in L1
            False,
            0,
            0,
            False,
            0,
            0,
            False,
        )

    @T.macro
    def prepare_c32_part1(
        q_ub,
        k_ub,
        v_tail_ub,
        g_ub,
        beta_ub,
        dt_b,
        a_log_ub,
        n_tok,
        sid,
        slot,
        g_ref,
        e_mid_self,
        e_end_self,
        e_pack_out,
        e_ex_nz,
    ):
        # Part 1 (~0.45 us): Activate G (32 rows ONLY!) + cumsum -> g_ref, e_mid/e_end, pack e_ex_nz + beta sigmoid.
        # Runs IMMEDIATELY after PackAqk(p_sol) to fill the 0.45 us wait on Cube Rec c0 (flag 12)!
        if n_tok == C:
            with T.SimdVF():
                m32 = S.pset(32)
                m32_16 = S.pset(32, "PAT_VL16")
                z = S.vdup(T.float32(0), "float32", m32)
                if beta_is_logit:
                    lane = S.vci(0, "int32")
                    is_col0 = S.vcmps(S.vand(lane, S.vdup(7, "int32", m32), m32), 0, m32, "eq")
                    for b_blk in T.unroll(4):
                        bx = S.vsel(S.vld(beta_ub[slot, b_blk * 8, 0]), z, is_col0)
                        S.vsts(beta_ub[slot, b_blk * 8, 0], _sigmoid_f32_fast(bx, m32), m32, "NORM_B32")
                acc = S.alloc_local((2,), "float32")
                acc[0] = z
                acc[1] = z
                if use_gate and has_a_log:
                    a_scale = S.vexp(S.vld(a_log_ub[0], "BRC_B32"), m32)
                if use_gate and has_dt_bias:
                    db0 = S.vld(dt_b[0, 0])
                    db1 = S.vld(dt_b[0, 64])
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
                gm0 = acc[0]
                gm1 = acc[1]
                S.vsts(g_ref[0, 0], gm0, m32, "NORM_B32")
                S.vsts(g_ref[0, 64], gm1, m32, "NORM_B32")
                em0 = clamp_exp_neg(gm0, m32)
                em1 = clamp_exp_neg(gm1, m32)
                for i in T.serial(16, C):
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
                ee0 = clamp_exp_neg(S.vsub(acc[0], gm0, m32), m32)
                ee1 = clamp_exp_neg(S.vsub(acc[1], gm1, m32), m32)
                if sid == 0:
                    S.vsts(e_mid_self[slot, 0], em0, m32, "NORM_B32")
                    S.vsts(e_end_self[slot, 0], ee0, m32, "NORM_B32")
                    S.vsts(e_pack_out[0, 0], em1, m32, "NORM_B32")
                    S.vsts(e_pack_out[4, 0], ee1, m32, "NORM_B32")
                else:
                    S.vsts(e_mid_self[slot, 0], em1, m32, "NORM_B32")
                    S.vsts(e_end_self[slot, 0], ee1, m32, "NORM_B32")
                    S.vsts(e_pack_out[0, 0], em0, m32, "NORM_B32")
                    S.vsts(e_pack_out[4, 0], ee0, m32, "NORM_B32")
                S.mem_bar("VST_VLD")
                for r_e in T.unroll(8):
                    S.vsstb(S.vld(e_pack_out[r_e, 0]), e_ex_nz[r_e, 0], 17 << 16, m32_16)
                for r_e in T.unroll(8, 16):
                    S.vsstb(z, e_ex_nz[r_e, 0], 17 << 16, m32_16)
        else:
            with T.SimdVF():
                m32 = S.pset(32)
                m32_16 = S.pset(32, "PAT_VL16")
                m16 = S.pset(16)
                m16_64 = S.pset(16, "PAT_VL64")
                m32_1 = S.pset(32, "PAT_VL1")
                z = S.vdup(T.float32(0), "float32", m32)
                z_b16 = S.vcvt(z, "bfloat16", m32, part=0)
                acc = S.alloc_local((2,), "float32")
                acc[0] = z
                acc[1] = z
                if use_gate and has_a_log:
                    a_scale = S.vexp(S.vld(a_log_ub[0], "BRC_B32"), m32)
                for i in T.serial(C):
                    if i < n_tok:
                        for j in T.unroll(2):
                            gv = S.vld(g_ub[i, j * 64])
                            if use_gate:
                                if has_dt_bias:
                                    gv = S.vadd(gv, S.vld(dt_b[0, j * 64]), m32)
                                if has_a_log:
                                    gv = S.vmul(gv, a_scale, m32)
                                gv = S.vmuls(_sigmoid_f32_fast(gv, m32), T.float32(lower_bound), m32)
                            acc[j] = S.vadd(acc[j], gv, m32)
                            S.vsts(g_ub[i, j * 64], acc[j], m32, "NORM_B32")
                        if beta_is_logit:
                            bv = _sigmoid_f32_fast(S.vld(beta_ub[slot, i, 0], "BRC_B32"), m32)
                            S.vsts(beta_ub[slot, i, 0], bv, m32_1, "NORM_B32", extent=8)
                    else:
                        for j in T.unroll(2):
                            S.vsts(g_ub[i, j * 64], acc[j], m32, "NORM_B32")
                        S.vsts(beta_ub[slot, i, 0], z, m32_1, "NORM_B32", extent=8)
                        S.vsts(q_ub[i, 0], z_b16, m16, "NORM_B16")
                        S.vsts(k_ub[i, 0], z_b16, m16, "NORM_B16")
                        if panel == 128:
                            S.vsts(v_tail_ub[i, 0], z_b16, m16, "NORM_B16")
                        else:
                            S.vsts(v_tail_ub[i, 0], z_b16, m16_64, "NORM_B16", extent=64)
                    if i == 15:
                        S.vsts(g_ref[0, 0], acc[0], m32, "NORM_B32")
                        S.vsts(g_ref[0, 64], acc[1], m32, "NORM_B32")
                S.mem_bar("VST_VLD")
                gm0 = S.vld(g_ref[0, 0])
                gm1 = S.vld(g_ref[0, 64])
                em0 = clamp_exp_neg(gm0, m32)
                em1 = clamp_exp_neg(gm1, m32)
                ee0 = clamp_exp_neg(S.vsub(acc[0], gm0, m32), m32)
                ee1 = clamp_exp_neg(S.vsub(acc[1], gm1, m32), m32)
                if sid == 0:
                    S.vsts(e_mid_self[slot, 0], em0, m32, "NORM_B32")
                    S.vsts(e_end_self[slot, 0], ee0, m32, "NORM_B32")
                    S.vsts(e_pack_out[0, 0], em1, m32, "NORM_B32")
                    S.vsts(e_pack_out[4, 0], ee1, m32, "NORM_B32")
                else:
                    S.vsts(e_mid_self[slot, 0], em1, m32, "NORM_B32")
                    S.vsts(e_end_self[slot, 0], ee1, m32, "NORM_B32")
                    S.vsts(e_pack_out[0, 0], em0, m32, "NORM_B32")
                    S.vsts(e_pack_out[4, 0], ee0, m32, "NORM_B32")
                S.mem_bar("VST_VLD")
                for r_e in T.unroll(8):
                    S.vsstb(S.vld(e_pack_out[r_e, 0]), e_ex_nz[r_e, 0], 17 << 16, m32_16)
                for r_e in T.unroll(8, 16):
                    S.vsstb(z, e_ex_nz[r_e, 0], 17 << 16, m32_16)

    @T.macro
    def prepare_c32_part2(
        q_ub,
        k_ub,
        v_tail_ub,
        g_ub,
        n_tok,
        sid,
        slot,
        g_ref,
        e_ex_nz,
        nz_64x128,
        nz_32a,
        L1_score_a,
        L1_score_b,
        L1_e_ex,
        L1_v,
    ):
        # Part 2 (~1.00 us): Build ONLY 3 BF16 NZ matrices: Q_pos (with scale folded!), K_pos, K_neg!
        with T.SimdVF():
            m32 = S.pset(32)
            m16 = S.pset(16)
            one = S.vdup(T.float32(1), "float32", m32)
            lane = S.vci(0, "int32")
            is_l0 = S.vcmps(lane, 0, m32, "eq")
            idx0 = S.vdup(0, "int32", m32)
            idx1 = S.vdup(1, "int32", m32)
            gr_ev, gr_od = S.vld2(g_ref[0, 0], "DINTLV_B32")
            nrm = S.alloc_local((2,), "float32")
            for r in T.serial(C):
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
                qi = S.vmuls(S.vselr(qk_inv, idx0), T.float32(scale), m32)
                ki = S.vselr(qk_inv, idx1)
                pack_bf16_128_row_nz(
                    S.vmul(S.vmul(q_ev, qi, m32), ep_ev, m32),
                    S.vmul(S.vmul(q_od, qi, m32), ep_od, m32),
                    nz_64x128,
                    r,
                    65,
                    m32,
                    m16,
                )
                k_ev = S.vmul(k_ev, ki, m32)
                k_od = S.vmul(k_od, ki, m32)
                pack_bf16_128_row_nz(
                    S.vmul(k_ev, ep_ev, m32),
                    S.vmul(k_od, ep_od, m32),
                    nz_64x128,
                    C + r,
                    65,
                    m32,
                    m16,
                )
                pack_bf16_128_row_nz(
                    S.vmul(k_ev, en_ev, m32),
                    S.vmul(k_od, en_od, m32),
                    nz_32a,
                    r,
                    33,
                    m32,
                    m16,
                )
        sync("V_MTE3", 0)
        T.copy(nz_64x128[:64, :], L1_score_a[slot, sid, :, :])
        T.copy(nz_32a[:32, :], L1_score_b[slot, sid, :, :])
        T.copy(e_ex_nz[:16, :], L1_e_ex[sid, :, :])
        T.ascend_cross_core_set_flag(4, "PIPE_MTE3", 0)
        T.ascend_set_flag("MTE3_V", 0)

        # Tail chunk only (0 < n_tok < 32): zero-padded V -> L1_v[slot, sid] so Cube never sees garbage/NaN
        if n_tok > 0 and n_tok < C:
            T.ascend_wait_flag("MTE3_V", 0)
            with T.SimdVF():
                m32 = S.pset(32)
                m16 = S.pset(16)
                m16_64 = S.pset(16, "PAT_VL64")
                z_bf16 = S.vcvt(S.vdup(T.float32(0), "float32", m32), "bfloat16", m32, part=0)
                if panel == 128:
                    for r in T.serial(C):
                        v_raw = S.vld(v_tail_ub[r, 0], "NORM_B16")
                        S.vsstb(v_raw, nz_32a[r, 0], 33 << 16, m16)
                else:
                    for pair in T.serial(C // 2):
                        r0 = pair * 2
                        r1 = r0 + 1
                        v0 = S.vcvt(S.vld(v_tail_ub[r0, 0], "UNPK_B16"), "float32", part=0)
                        v1 = S.vcvt(S.vld(v_tail_ub[r1, 0], "UNPK_B16"), "float32", part=0)
                        pack_bf16_64_pair(v0, v1, nz_32a, r0, 33, m32, m16, m16_64, z_bf16)
            sync("V_MTE3", 0)
            T.copy(nz_32a[:32, :panel], L1_v[slot, sid, :, :])
            T.ascend_set_flag("MTE3_V", 0)

    @T.macro
    def solve_16x16_and_emit_merge(
        score_ub,
        beta_ub,
        sid,
        slot,
        ai_diag,
        merge_nz_a,
        merge_nz_b,
        merge_nz_c,
        L1_merge_a,
        L1_merge_b,
        L1_merge_c,
    ):
        # 1. Mask Akk = beta * score_ub[32:64] (strict lower tri) + solve BOTH 16x16 diag blocks (4-row forwarding)
        with T.SimdVF():
            m32 = S.pset(32)
            m32_32 = S.pset(32, "PAT_VL32")
            lane = S.vci(0, "int32")
            z = S.vdup(T.float32(0), "float32", m32)
            one = S.vdup(T.float32(1), "float32", m32)
            is_lo16 = S.vcmps(lane, 16, m32, "lt")
            is_lo32 = S.vcmps(lane, 32, m32, "lt")
            for r in T.serial(C):
                bv = S.vld(beta_ub[slot, r, 0], "BRC_B32")
                row_a = S.vsel(S.vmul(S.vld(score_ub[C + r, 0]), bv, m32), z, S.vcmps(lane, r, m32, "lt"))
                S.vsts(score_ub[C + r, 0], row_a, m32_32, "NORM_B32")
            S.mem_bar("VST_VLD")

            acc = S.alloc_local((4,), "float32")
            for quad in T.serial(4):
                r0 = quad * 4
                acc[0] = z
                acc[1] = z
                acc[2] = z
                acc[3] = z
                for k in T.serial(r0):
                    aik = S.vld(ai_diag[k, 0])
                    for u in T.unroll(4):
                        a_lo = S.vld(score_ub[C + r0 + u, k], "BRC_B32")
                        a_hi = S.vld(score_ub[C + 16 + r0 + u, 16 + k], "BRC_B32")
                        S.vmula(acc[u], S.vsel(a_lo, a_hi, is_lo16), aik, m32)
                d0 = S.vor(S.vcmps(lane, r0, m32, "eq"), S.vcmps(lane, 16 + r0, m32, "eq"), m32)
                v0 = S.vsel(S.vsel(one, S.vneg(acc[0], m32), d0), z, is_lo32)
                S.vsts(ai_diag[r0, 0], v0, m32_32, "NORM_B32")
                for u in T.unroll(1, 4):
                    a_lo = S.vld(score_ub[C + r0 + u, r0], "BRC_B32")
                    a_hi = S.vld(score_ub[C + 16 + r0 + u, 16 + r0], "BRC_B32")
                    S.vmula(acc[u], S.vsel(a_lo, a_hi, is_lo16), v0, m32)
                d1 = S.vor(S.vcmps(lane, r0 + 1, m32, "eq"), S.vcmps(lane, 16 + r0 + 1, m32, "eq"), m32)
                v1 = S.vsel(S.vsel(one, S.vneg(acc[1], m32), d1), z, is_lo32)
                S.vsts(ai_diag[r0 + 1, 0], v1, m32_32, "NORM_B32")
                for u in T.unroll(2, 4):
                    a_lo = S.vld(score_ub[C + r0 + u, r0 + 1], "BRC_B32")
                    a_hi = S.vld(score_ub[C + 16 + r0 + u, 16 + r0 + 1], "BRC_B32")
                    S.vmula(acc[u], S.vsel(a_lo, a_hi, is_lo16), v1, m32)
                d2 = S.vor(S.vcmps(lane, r0 + 2, m32, "eq"), S.vcmps(lane, 16 + r0 + 2, m32, "eq"), m32)
                v2 = S.vsel(S.vsel(one, S.vneg(acc[2], m32), d2), z, is_lo32)
                S.vsts(ai_diag[r0 + 2, 0], v2, m32_32, "NORM_B32")
                a_lo = S.vld(score_ub[C + r0 + 3, r0 + 2], "BRC_B32")
                a_hi = S.vld(score_ub[C + 16 + r0 + 3, 16 + r0 + 2], "BRC_B32")
                S.vmula(acc[3], S.vsel(a_lo, a_hi, is_lo16), v2, m32)
                d3 = S.vor(S.vcmps(lane, r0 + 3, m32, "eq"), S.vcmps(lane, 16 + r0 + 3, m32, "eq"), m32)
                v3 = S.vsel(S.vsel(one, S.vneg(acc[3], m32), d3), z, is_lo32)
                S.vsts(ai_diag[r0 + 3, 0], v3, m32_32, "NORM_B32")
                S.mem_bar("VST_VLD")

            # 2. Pack this AIV's 16x32 block-diagonal slice for Cube IEEE FP32 Merge1/Merge2:
            #    sid=0 occupies cols 0..15 (rows 0..15 of L1_merge_*); sid=1 occupies cols 16..31 (rows 16..31)!
            sh_p16 = S.vadd(lane, S.vdup(16, "int32", m32), m32)
            sh_m16 = S.vsub(lane, S.vdup(16, "int32", m32), m32)
            if sid == 0:
                for r in T.serial(16):
                    dr = S.vld(ai_diag[r, 0])
                    S.vsstb(S.vsel(S.vneg(S.vselr(dr, sh_p16), m32_32), z, is_lo16), merge_nz_a[r, 0], 17 << 16, m32_32)
                    S.vsstb(S.vsel(dr, z, is_lo16), merge_nz_b[r, 0], 17 << 16, m32_32)
                    S.vsstb(S.vsel(S.vld(score_ub[C + 16 + r, 0]), z, is_lo16), merge_nz_c[r, 0], 17 << 16, m32_32)
            else:
                for r in T.serial(16):
                    dr = S.vld(ai_diag[r, 0])
                    S.vsstb(S.vsel(z, S.vneg(dr, m32_32), is_lo16), merge_nz_a[r, 0], 17 << 16, m32_32)
                    S.vsstb(S.vsel(z, S.vselr(dr, sh_m16), is_lo16), merge_nz_b[r, 0], 17 << 16, m32_32)
                    S.vsstb(
                        S.vsel(z, S.vselr(S.vld(score_ub[C + 16 + r, 0]), sh_m16), is_lo16),
                        merge_nz_c[r, 0],
                        17 << 16,
                        m32_32,
                    )
        sync("V_MTE3", 4)
        T.dual_copy(merge_nz_a[:16, :], L1_merge_a)
        T.dual_copy(merge_nz_b[:16, :], L1_merge_b)
        T.dual_copy(merge_nz_c[:16, :], L1_merge_c)
        T.ascend_cross_core_set_flag(4, "PIPE_MTE3", 2)
        T.ascend_set_flag("MTE3_V", 4)

    @T.macro
    def pack_aqk_32(score_ub, sid, slot, nz_aqk, L1_aqk):
        # score_ub[0:32, 0:32] is ALREADY scaled by scale (folded into Q_pos!)
        with T.SimdVF():
            m32 = S.pset(32)
            m16 = S.pset(16)
            m16_32 = S.pset(16, "PAT_VL32")
            lane = S.vci(0, "int32")
            z = S.vdup(T.float32(0), "float32", m32)
            z_bf16 = S.vcvt(z, "bfloat16", m32, part=0)
            for pair in T.serial(C // 2):
                r0 = pair * 2
                r1 = r0 + 1
                c0 = S.vsel(S.vld(score_ub[r0, 0]), z, S.vcmps(lane, r0, m32, "le"))
                c1 = S.vsel(S.vld(score_ub[r1, 0]), z, S.vcmps(lane, r1, m32, "le"))
                pack_bf16_32_pair(c0, c1, nz_aqk, r0, 33, m32, m16, m16_32, z_bf16)
        sync("V_MTE3", 1)
        T.copy(nz_aqk[:32, :], L1_aqk[slot, sid, :, :])
        T.ascend_set_flag("MTE3_V", 1)

    @T.macro
    def pack_m_pos_neg(ai_diag, ai_21, beta_ub, sid, b_slot, l1_slot, nz_m_pos, nz_m_neg, L1_m_pos, L1_m_neg):
        # Assemble 32x32 M = (I + Akk)^-1 @ diag(beta) and -M -> L1_m_pos / L1_m_neg!
        # First pack beta[0..31] into a 32-lane FP32 vector for fast column-wise S.vmul!
        with T.SimdVF():
            m32 = S.pset(32)
            m16 = S.pset(16)
            m16_32 = S.pset(16, "PAT_VL32")
            lane = S.vci(0, "int32")
            z = S.vdup(T.float32(0), "float32", m32)
            z_bf16 = S.vcvt(z, "bfloat16", m32, part=0)
            is_lo16 = S.vcmps(lane, 16, m32, "lt")
            sh_p16 = S.vadd(lane, S.vdup(16, "int32", m32), m32)
            # Gather 32 beta scalars (stride 8 in beta_ub) into 32 contiguous lanes via 4x vselr
            b_m8 = S.vand(lane, S.vdup(7, "int32", m32), m32)
            b_m8_2 = S.vadd(b_m8, b_m8, m32)
            b_m8_4 = S.vadd(b_m8_2, b_m8_2, m32)
            b_idx = S.vadd(b_m8_4, b_m8_4, m32)
            b0 = S.vselr(S.vld(beta_ub[b_slot, 0, 0]), b_idx)
            b1 = S.vselr(S.vld(beta_ub[b_slot, 8, 0]), b_idx)
            b2 = S.vselr(S.vld(beta_ub[b_slot, 16, 0]), b_idx)
            b3 = S.vselr(S.vld(beta_ub[b_slot, 24, 0]), b_idx)
            b_lo16 = S.vsel(b0, b1, S.vcmps(lane, 8, m32, "lt"))
            b_hi16 = S.vsel(b2, b3, S.vcmps(lane, 24, m32, "lt"))
            b_vec = S.vsel(b_lo16, b_hi16, is_lo16)

            # Rows 0..15: [D0^{-1} | 0] * diag(beta)
            for pair in T.serial(8):
                r0 = pair * 2
                r1 = r0 + 1
                v0 = S.vmul(S.vsel(S.vld(ai_diag[r0, 0]), z, is_lo16), b_vec, m32)
                v1 = S.vmul(S.vsel(S.vld(ai_diag[r1, 0]), z, is_lo16), b_vec, m32)
                pack_bf16_32_pair(v0, v1, nz_m_pos, r0, 33, m32, m16, m16_32, z_bf16)
                pack_bf16_32_pair(S.vneg(v0, m32), S.vneg(v1, m32), nz_m_neg, r0, 33, m32, m16, m16_32, z_bf16)
            # Rows 16..31: [Ai_21 | D1^{-1}] * diag(beta)
            if sid == 0:
                for pair in T.serial(8):
                    r0 = pair * 2
                    r1 = r0 + 1
                    v0 = S.vmul(S.vsel(S.vld(ai_21[r0, 0]), S.vld(ai_diag[r0, 0]), is_lo16), b_vec, m32)
                    v1 = S.vmul(S.vsel(S.vld(ai_21[r1, 0]), S.vld(ai_diag[r1, 0]), is_lo16), b_vec, m32)
                    pack_bf16_32_pair(v0, v1, nz_m_pos, 16 + r0, 33, m32, m16, m16_32, z_bf16)
                    pack_bf16_32_pair(S.vneg(v0, m32), S.vneg(v1, m32), nz_m_neg, 16 + r0, 33, m32, m16, m16_32, z_bf16)
            else:
                for pair in T.serial(8):
                    r0 = pair * 2
                    r1 = r0 + 1
                    a0 = S.vselr(S.vld(ai_21[r0, 0]), sh_p16)
                    a1 = S.vselr(S.vld(ai_21[r1, 0]), sh_p16)
                    v0 = S.vmul(S.vsel(a0, S.vld(ai_diag[r0, 0]), is_lo16), b_vec, m32)
                    v1 = S.vmul(S.vsel(a1, S.vld(ai_diag[r1, 0]), is_lo16), b_vec, m32)
                    pack_bf16_32_pair(v0, v1, nz_m_pos, 16 + r0, 33, m32, m16, m16_32, z_bf16)
                    pack_bf16_32_pair(S.vneg(v0, m32), S.vneg(v1, m32), nz_m_neg, 16 + r0, 33, m32, m16, m16_32, z_bf16)
        sync("V_MTE3", 3)
        T.copy(nz_m_pos[:32, :], L1_m_pos[l1_slot, sid, :, :])
        T.copy(nz_m_neg[:32, :], L1_m_neg[l1_slot, sid, :, :])
        T.ascend_cross_core_set_flag(4, "PIPE_MTE3", 4)
        T.ascend_set_flag("MTE3_V", 3)

    @T.macro
    def advance_init_state(state_fp32, mid_buf, mid_row, end_buf, end_row, prev_end, nz_state, L1_h):
        with T.SimdVF():
            m32 = S.pset(32)
            m16 = S.pset(16)
            m16_64 = S.pset(16, "PAT_VL64")
            z_bf16 = S.vcvt(S.vdup(T.float32(0), "float32", m32), "bfloat16", m32, part=0)
            S.vsts(prev_end[0, 0], S.vld(end_buf[end_row, 0]), m32, "NORM_B32")
            for pair in T.serial(32):
                r0 = pair * 2
                r1 = r0 + 1
                md0 = S.vld(mid_buf[mid_row, r0], "BRC_B32")
                md1 = S.vld(mid_buf[mid_row, r1], "BRC_B32")
                if panel == 128:
                    s0_lo = S.vmul(S.vld(state_fp32[r0, 0]), md0, m32)
                    s0_hi = S.vmul(S.vld(state_fp32[r0, 64]), md0, m32)
                    s1_lo = S.vmul(S.vld(state_fp32[r1, 0]), md1, m32)
                    s1_hi = S.vmul(S.vld(state_fp32[r1, 64]), md1, m32)
                    S.vsts(state_fp32[r0, 0], s0_lo, m32, "NORM_B32")
                    S.vsts(state_fp32[r0, 64], s0_hi, m32, "NORM_B32")
                    S.vsts(state_fp32[r1, 0], s1_lo, m32, "NORM_B32")
                    S.vsts(state_fp32[r1, 64], s1_hi, m32, "NORM_B32")
                    pack_bf16_128_pair(s0_lo, s0_hi, s1_lo, s1_hi, nz_state, r0, 65, m32, m16)
                else:
                    s0_lo = S.vmul(S.vld(state_fp32[r0, 0]), md0, m32)
                    s1_lo = S.vmul(S.vld(state_fp32[r1, 0]), md1, m32)
                    S.vsts(state_fp32[r0, 0], s0_lo, m32, "NORM_B32")
                    S.vsts(state_fp32[r1, 0], s1_lo, m32, "NORM_B32")
                    pack_bf16_64_pair(s0_lo, s1_lo, nz_state, r0, 65, m32, m16, m16_64, z_bf16)
        sync("V_MTE3", 2)
        T.dual_copy(nz_state[:64, :], L1_h)
        T.ascend_cross_core_set_flag(4, "PIPE_MTE3", 6)
        T.ascend_set_flag("MTE3_V", 2)

    @T.macro
    def advance_mid_state(state_fp32, direct_ub, prev_end, mid_buf, mid_row, end_buf, end_row, nz_state, L1_h):
        # H_mid_new = ((state_fp32 + direct_ub) * prev_end) * cur_mid_vec (separate muls avoid underflow!)
        with T.SimdVF():
            m32 = S.pset(32)
            m16 = S.pset(16)
            m16_64 = S.pset(16, "PAT_VL64")
            z_bf16 = S.vcvt(S.vdup(T.float32(0), "float32", m32), "bfloat16", m32, part=0)
            for pair in T.serial(32):
                r0 = pair * 2
                r1 = r0 + 1
                fe0 = S.vld(prev_end[0, r0], "BRC_B32")
                fe1 = S.vld(prev_end[0, r1], "BRC_B32")
                md0 = S.vld(mid_buf[mid_row, r0], "BRC_B32")
                md1 = S.vld(mid_buf[mid_row, r1], "BRC_B32")
                if panel == 128:
                    s0_lo = S.vmul(S.vmul(S.vadd(S.vld(state_fp32[r0, 0]), S.vld(direct_ub[r0, 0]), m32), fe0, m32), md0, m32)
                    s0_hi = S.vmul(S.vmul(S.vadd(S.vld(state_fp32[r0, 64]), S.vld(direct_ub[r0, 64]), m32), fe0, m32), md0, m32)
                    s1_lo = S.vmul(S.vmul(S.vadd(S.vld(state_fp32[r1, 0]), S.vld(direct_ub[r1, 0]), m32), fe1, m32), md1, m32)
                    s1_hi = S.vmul(S.vmul(S.vadd(S.vld(state_fp32[r1, 64]), S.vld(direct_ub[r1, 64]), m32), fe1, m32), md1, m32)
                    S.vsts(state_fp32[r0, 0], s0_lo, m32, "NORM_B32")
                    S.vsts(state_fp32[r0, 64], s0_hi, m32, "NORM_B32")
                    S.vsts(state_fp32[r1, 0], s1_lo, m32, "NORM_B32")
                    S.vsts(state_fp32[r1, 64], s1_hi, m32, "NORM_B32")
                    pack_bf16_128_pair(s0_lo, s0_hi, s1_lo, s1_hi, nz_state, r0, 65, m32, m16)
                else:
                    s0_lo = S.vmul(S.vmul(S.vadd(S.vld(state_fp32[r0, 0]), S.vld(direct_ub[r0, 0]), m32), fe0, m32), md0, m32)
                    s1_lo = S.vmul(S.vmul(S.vadd(S.vld(state_fp32[r1, 0]), S.vld(direct_ub[r1, 0]), m32), fe1, m32), md1, m32)
                    S.vsts(state_fp32[r0, 0], s0_lo, m32, "NORM_B32")
                    S.vsts(state_fp32[r1, 0], s1_lo, m32, "NORM_B32")
                    pack_bf16_64_pair(s0_lo, s1_lo, nz_state, r0, 65, m32, m16, m16_64, z_bf16)
            S.vsts(prev_end[0, 0], S.vld(end_buf[end_row, 0]), m32, "NORM_B32")
            S.mem_bar("VST_VLD")
        sync("V_MTE3", 2)
        T.dual_copy(nz_state[:64, :], L1_h)
        T.ascend_cross_core_set_flag(4, "PIPE_MTE3", 6)
        T.ascend_set_flag("MTE3_V", 2)

    @T.macro
    def drain_final_state(state_fp32, direct_ub, prev_end):
        with T.SimdVF():
            m32 = S.pset(32)
            for pair in T.serial(32):
                r0 = pair * 2
                r1 = r0 + 1
                fe0 = S.vld(prev_end[0, r0], "BRC_B32")
                fe1 = S.vld(prev_end[0, r1], "BRC_B32")
                if panel == 128:
                    S.vsts(state_fp32[r0, 0], S.vmul(S.vadd(S.vld(state_fp32[r0, 0]), S.vld(direct_ub[r0, 0]), m32), fe0, m32), m32, "NORM_B32")
                    S.vsts(state_fp32[r0, 64], S.vmul(S.vadd(S.vld(state_fp32[r0, 64]), S.vld(direct_ub[r0, 64]), m32), fe0, m32), m32, "NORM_B32")
                    S.vsts(state_fp32[r1, 0], S.vmul(S.vadd(S.vld(state_fp32[r1, 0]), S.vld(direct_ub[r1, 0]), m32), fe1, m32), m32, "NORM_B32")
                    S.vsts(state_fp32[r1, 64], S.vmul(S.vadd(S.vld(state_fp32[r1, 64]), S.vld(direct_ub[r1, 64]), m32), fe1, m32), m32, "NORM_B32")
                else:
                    S.vsts(state_fp32[r0, 0], S.vmul(S.vadd(S.vld(state_fp32[r0, 0]), S.vld(direct_ub[r0, 0]), m32), fe0, m32), m32, "NORM_B32")
                    S.vsts(state_fp32[r1, 0], S.vmul(S.vadd(S.vld(state_fp32[r1, 0]), S.vld(direct_ub[r1, 0]), m32), fe1, m32), m32, "NORM_B32")

    @T.macro
    def tail_zero_vnew_and_send(u_tail_ub, cur_n_own, nz_32a, L1_vnew):
        T.ascend_wait_flag("MTE3_V", 0)
        T.ascend_cross_core_wait_flag(4, "PIPE_V", 14)
        with T.SimdVF():
            m32 = S.pset(32)
            m16 = S.pset(16)
            m16_64 = S.pset(16, "PAT_VL64")
            z = S.vdup(T.float32(0), "float32", m32)
            z_bf16 = S.vcvt(z, "bfloat16", m32, part=0)
            for pair in T.serial(8):
                r0 = pair * 2
                r1 = r0 + 1
                v0_ok = S.vcmps(S.vdup(r0, "int32", m32), cur_n_own, m32, "lt")
                v1_ok = S.vcmps(S.vdup(r1, "int32", m32), cur_n_own, m32, "lt")
                if panel == 128:
                    pack_bf16_128_pair(
                        S.vsel(S.vld(u_tail_ub[r0, 0]), z, v0_ok),
                        S.vsel(S.vld(u_tail_ub[r0, 64]), z, v0_ok),
                        S.vsel(S.vld(u_tail_ub[r1, 0]), z, v1_ok),
                        S.vsel(S.vld(u_tail_ub[r1, 64]), z, v1_ok),
                        nz_32a,
                        r0,
                        33,
                        m32,
                        m16,
                    )
                else:
                    pack_bf16_64_pair(
                        S.vsel(S.vld(u_tail_ub[r0, 0]), z, v0_ok),
                        S.vsel(S.vld(u_tail_ub[r1, 0]), z, v1_ok),
                        nz_32a,
                        r0,
                        33,
                        m32,
                        m16,
                        m16_64,
                        z_bf16,
                    )
        sync("V_MTE3", 0)
        T.dual_copy(nz_32a[:16, :panel], L1_vnew)
        T.ascend_cross_core_set_flag(4, "PIPE_MTE3", 7)
        T.ascend_set_flag("MTE3_V", 0)

    @T.macro
    def tail_write_y(u_tail_ub, y_tail_ub, cur_n_own, Y, b, cur_row_start, h, start_v):
        T.ascend_cross_core_wait_flag(4, "PIPE_V", 13)
        with T.SimdVF():
            m32 = S.pset(32)
            m16 = S.pset(16)
            for pair in T.serial(8):
                r0 = pair * 2
                r1 = r0 + 1
                if panel == 128:
                    mo0 = S.vadd(
                        S.vcvt(S.vld(u_tail_ub[r0, 0]), "bfloat16", m32, part=0),
                        S.vcvt(S.vld(u_tail_ub[r1, 0]), "bfloat16", m32, part=1),
                        m16,
                    )
                    mo1 = S.vadd(
                        S.vcvt(S.vld(u_tail_ub[r0, 64]), "bfloat16", m32, part=0),
                        S.vcvt(S.vld(u_tail_ub[r1, 64]), "bfloat16", m32, part=1),
                        m16,
                    )
                    vo0, vo1 = S.vdintlv(mo0, mo1)
                    S.vsts(y_tail_ub[r0, 0], vo0, m16, "NORM_B16")
                    S.vsts(y_tail_ub[r1, 0], vo1, m16, "NORM_B16")
                else:
                    S.vsts(y_tail_ub[r0, 0], S.vcvt(S.vld(u_tail_ub[r0, 0]), "bfloat16", m32), m32, "PK_B32")
                    S.vsts(y_tail_ub[r1, 0], S.vcvt(S.vld(u_tail_ub[r1, 0]), "bfloat16", m32), m32, "PK_B32")
        sync("V_MTE3", 6)
        if cur_n_own > 0:
            T.copy(
                y_tail_ub[:cur_n_own, :],
                Y[b, cur_row_start : cur_row_start + cur_n_own, h, start_v : start_v + panel],
            )
        sync("MTE3_V", 6)

    @T.macro
    def cube_run_c32_part1(
        s3,
        s2,
        sub,
        L1_v,
        L1_m_neg,
        L1_m_pos,
        L1_score_a,
        L1_w,
        l0a_32x32,
        l0b_wu,
        l0c_w,
        l0c_32p_a,
    ):
        # Part 1 (independent of L1_h / flag 6! V is ALREADY in L1_v[s3, sub] via 1-step MTE2 prefetch!):
        # Compute -W -> L1_w (FIX_MTE1(0)) and U -> l0c_32p_a.
        T.copy(L1_m_neg[s2, sub, :, :], l0a_32x32)
        T.copy(L1_score_a[s3, sub, C : 2 * C, :], l0b_wu, transpose=True)
        sync("MTE1_M", 0)
        T.gemm(l0a_32x32, l0b_wu, l0c_w, transpose_B=True, clear_accum=True, unit_flag_ctrl=3)
        l0c_to_l1_bf16(L1_w, l0c_w, C, D, unit_flag=3)
        T.ascend_set_flag("FIX_MTE1", 0)
        sync("M_MTE1", 0)

        T.copy(L1_m_pos[s2, sub, :, :], l0a_32x32)
        T.copy(L1_v[s3, sub, :, :], l0b_wu[:panel, :], transpose=True)
        sync("MTE1_M", 0)
        T.gemm(l0a_32x32, l0b_wu[:panel, :], l0c_32p_a, transpose_B=True, clear_accum=True)
        sync("M_MTE1", 0)

    @T.macro
    def cube_run_c32_part2(
        s3,
        s2,
        sub,
        c_base,
        b,
        h,
        start_v,
        Y,
        L1_score_a,
        L1_score_b,
        L1_w,
        L1_h,
        L1_vnew,
        L1_aqk,
        l0a_32x32,
        l0a_64x128,
        l0a_128x32,
        l0b_wu,
        l0b_h,
        l0c_32p_a,
        l0c_32p_b,
        l0c_upd,
        direct_ub,
        u_tail_ub,
    ):
        # Part 2: V_new = U + (-W) @ H_mid -> FIX_L0C_TO_L1, O_inter, Upd (flag 12), O -> GM!
        T.ascend_wait_flag("FIX_MTE1", 0)
        pair_wait("PIPE_MTE1", 6)
        T.copy(L1_w, l0a_64x128[:C, :])
        T.copy(L1_h, l0b_h, transpose=True)
        sync("MTE1_M", 0)
        T.gemm(l0a_64x128[:C, :], l0b_h, l0c_32p_a, transpose_B=True, clear_accum=False, unit_flag_ctrl=3)
        if c_base + C <= L:
            l0c_to_l1_bf16(L1_vnew, l0c_32p_a, C, panel, unit_flag=3)
            T.ascend_set_flag("FIX_MTE1", 1)
        else:
            T.dual_copy(l0c_32p_a, u_tail_ub, unit_flag_ctrl=3)
            pair_set("PIPE_FIX", 14)
        sync("M_MTE1", 0)

        T.copy(L1_score_a[s3, sub, :C, :], l0a_64x128[:C, :])
        sync("MTE1_M", 0)
        T.gemm(l0a_64x128[:C, :], l0b_h, l0c_32p_b, transpose_B=True, clear_accum=True)
        sync("M_MTE1", 0)
        sync("FIX_M", 0)

        if c_base + C <= L:
            T.ascend_wait_flag("FIX_MTE1", 1)
        else:
            pair_wait("PIPE_MTE1", 7)
        T.copy(L1_score_b[s3, sub, :, :], l0a_128x32, transpose=True)
        T.copy(L1_vnew, l0b_wu[:panel, :], transpose=True)
        sync("MTE1_M", 0)
        T.gemm(l0a_128x32, l0b_wu[:panel, :], l0c_upd, transpose_B=True, clear_accum=True, unit_flag_ctrl=3)
        T.dual_copy(l0c_upd, direct_ub, unit_flag_ctrl=3)
        pair_set("PIPE_FIX", 12)
        sync("M_MTE1", 0)

        T.copy(L1_aqk[s2, sub, :, :], l0a_32x32)
        sync("MTE1_M", 0)
        T.gemm(l0a_32x32, l0b_wu[:panel, :], l0c_32p_b, transpose_B=True, clear_accum=False)
        sync("M_FIX", 0)
        sync("M_MTE1", 0)
        if c_base + C <= L:
            T.copy(l0c_32p_b, Y[b, c_base : c_base + C, h, start_v : start_v + panel])
        else:
            T.dual_copy(l0c_32p_b, u_tail_ub)
            pair_set("PIPE_FIX", 13)
        sync("FIX_M", 0)

    @T.prim_func
    def kda_wy_c32_kernel(
        Q: T.Tensor(shape, dtype),
        K: T.Tensor(shape, dtype),
        V: T.Tensor(output_shape, dtype),
        G: T.Tensor(shape, "float32"),
        Beta: T.Tensor((B, L, H), "float32"),
        Init: T.Tensor(state_shape, "float32"),
        ALog: T.Tensor((H,), "float32"),
        DTBias: T.Tensor((H, D), "float32"),
        Y: T.Tensor(output_shape, dtype),
        Final: T.Tensor(state_shape, "float32"),
    ):
        with T.Kernel(T.cast(B * H * panels, "int32")) as bid:
            bid64 = T.cast(bid, "int64")
            b = bid64 // (panels * H)
            h = (bid64 // panels) % H
            start_v = (bid % panels) * panel

            # UB allocations (~176 KiB / 248 KiB for P=1, zero aliasing conflicts!)
            state_fp32 = T.alloc_shared((64, panel), "float32")
            direct_ub = T.alloc_shared((64, panel), "float32")
            g_ub = T.alloc_shared((C, D), "float32")
            q_ub = T.alloc_shared((C, D), dtype)
            k_ub = T.alloc_shared((C, D), dtype)
            v_tail_ub = T.alloc_shared((C, panel), dtype)
            y_tail_ub = T.alloc_shared((16, panel), dtype)
            u_tail_ub = T.alloc_shared((16, panel), "float32")
            nz_64x128 = T.alloc_shared((65, D), dtype)
            nz_state = T.alloc_shared((65, panel), dtype)
            nz_32a = T.alloc_shared((33, D), dtype)
            score_ub = T.alloc_shared((65, C), "float32")
            ai_diag = T.alloc_shared((16, 64), "float32")
            ai_21 = T.alloc_shared((16, C), "float32")
            merge_nz_a = T.alloc_shared((17, C), "float32")
            merge_nz_b = T.alloc_shared((17, C), "float32")
            merge_nz_c = T.alloc_shared((17, C), "float32")
            nz_aqk = T.alloc_shared((33, C), dtype)
            nz_m_pos = T.alloc_shared((33, C), dtype)
            nz_m_neg = T.alloc_shared((33, C), dtype)
            beta_ub = T.alloc_shared((3, C, 8), "float32")
            g_ref = T.alloc_shared((1, D), "float32")
            e_mid_self = T.alloc_shared((3, 64), "float32")
            e_end_self = T.alloc_shared((3, 64), "float32")
            e_pack_out = T.alloc_shared((12, 16), "float32")
            e_ex_nz = T.alloc_shared((17, 16), "float32")
            e_pack_in = T.alloc_shared((3, 16, 16), "float32")
            e_pack_in_rows = T.view(e_pack_in, shape=(12, 64), dtype="float32")
            prev_end = T.alloc_shared((1, 64), "float32")
            if has_dt_bias:
                dt_b = T.alloc_shared((1, D), "float32")
            else:
                dt_b = g_ref
            if has_a_log:
                a_log_ub = T.alloc_shared((8,), "float32")
            else:
                a_log_ub = g_ref

            T.annotate_layout(
                {
                    nz_64x128: make_ascend_compact_nz_layout(nz_64x128),
                    nz_state: make_ascend_compact_nz_layout(nz_state),
                    nz_32a: make_ascend_compact_nz_layout(nz_32a),
                    merge_nz_a: make_ascend_compact_nz_layout(merge_nz_a),
                    merge_nz_b: make_ascend_compact_nz_layout(merge_nz_b),
                    merge_nz_c: make_ascend_compact_nz_layout(merge_nz_c),
                    e_ex_nz: make_ascend_compact_nz_layout(e_ex_nz),
                    nz_aqk: make_ascend_compact_nz_layout(nz_aqk),
                    nz_m_pos: make_ascend_compact_nz_layout(nz_m_pos),
                    nz_m_neg: make_ascend_compact_nz_layout(nz_m_neg),
                }
            )

            # L1 allocations (~279 KiB / 512 KiB): 3-stage fully decoupled pair ring!
            L1_score_a = T.alloc_l1((3, 2, 64, D), dtype)
            L1_score_b = T.alloc_l1((3, 2, C, D), dtype)
            L1_v = T.alloc_l1((3, 2, C, panel), dtype)
            L1_m_pos = T.alloc_l1((2, 2, C, C), dtype)
            L1_m_neg = T.alloc_l1((2, 2, C, C), dtype)
            L1_aqk = T.alloc_l1((2, 2, C, C), dtype)
            L1_merge_a = T.alloc_l1((C, C), "float32")
            L1_merge_b = T.alloc_l1((C, C), "float32")
            L1_merge_c = T.alloc_l1((C, C), "float32")
            L1_eye = T.alloc_l1((16, 16), "float32")
            L1_e_ex = T.alloc_l1((2, 16, 16), "float32")
            L1_w = T.alloc_l1((C, D), dtype)
            L1_vnew = T.alloc_l1((C, panel), dtype)
            L1_h = T.alloc_l1((D, panel), dtype)

            # L0A (31 KiB / 64 KiB), L0B (53 KiB / 64 KiB), L0C (134 KiB / 256 KiB)
            l0a_64x128 = T.alloc_l0a((64, D), dtype)
            l0a_32x32 = T.alloc_l0a((C, C), dtype)
            l0a_128x32 = T.alloc_l0a((D, C), dtype)
            l0a_merge = T.alloc_l0a((C, C), "float32")
            l0a_e = T.alloc_l0a((16, 16), "float32")
            l0b_h = T.alloc_l0b((panel, D), dtype)
            l0b_score = T.alloc_l0b((C, D), dtype)
            l0b_wu = T.alloc_l0b((128, C), dtype)
            l0b_merge = T.alloc_l0b((C, C), "float32")
            l0b_e = T.alloc_l0b((16, 16), "float32")
            l0c_score0 = T.alloc_l0c((64, C), "float32")
            l0c_score1 = T.alloc_l0c((64, C), "float32")
            l0c_merge = T.alloc_l0c((C, C), "float32")
            l0c_e0 = T.alloc_l0c((16, 16), "float32")
            l0c_e1 = T.alloc_l0c((16, 16), "float32")
            l0c_w = T.alloc_l0c((C, D), "float32")
            l0c_32p_a = T.alloc_l0c((C, panel), "float32")
            l0c_32p_b = T.alloc_l0c((C, panel), "float32")
            l0c_upd = T.alloc_l0c((D, panel), "float32")

            n32 = T.cast(n32_64, "int32")
            npairs = T.cast(npairs_64, "int32")

            with T.Cube():
                T.set_hf32_mode(None)
                # Load 16x16 IEEE FP32 identity once into dedicated l0b_e for zero-cost AIV0<->AIV1 crossbar!
                T.ascend_cross_core_wait_flag(4, "PIPE_MTE1", 1)
                T.copy(L1_eye, l0b_e, transpose=True)

                # 3-Stage Fully Decoupled Ring (p_rec = step - 2, p_sol = step - 1, p_prep = step):
                #   Rec c0(p_rec) -> Merge(p_sol) -> Rec c1(p_rec) -> Score(p_prep) + Crossbar(p_prep)
                # Eliminates ALL Vector stalls on flag 8 (Score) and flag 11 (Merge)!
                for step in T.serial(npairs + 2):
                    p_prep = step
                    p_sol = step - 1
                    p_rec = step - 2
                    s3_prep = p_prep % 3
                    s3_sol = (step + 2) % 3
                    s3_rec = (step + 1) % 3
                    s2_sol = p_sol % 2
                    s2_rec = p_rec % 2
                    c0_idx = p_rec * 2
                    c1_idx = c0_idx + 1
                    c0_base = T.cast(c0_idx, "int64") * C
                    c1_base = T.cast(c1_idx, "int64") * C

                    # 1. Async 1-step AIC MTE2 prefetch of V(p_sol) into L1_v[s3_sol] (100% hidden!)
                    if p_sol >= 0 and p_sol < npairs:
                        if p_sol >= 3:
                            if s3_sol == 0:
                                T.ascend_wait_flag("MTE1_MTE2", 0)
                            elif s3_sol == 1:
                                T.ascend_wait_flag("MTE1_MTE2", 1)
                            else:
                                T.ascend_wait_flag("MTE1_MTE2", 2)
                        nv0 = T.cast(p_sol * 2, "int64") * C
                        nv1 = nv0 + C
                        if nv0 + C <= L:
                            T.copy(V[b, nv0 : nv0 + C, h, start_v : start_v + panel], L1_v[s3_sol, 0, :, :])
                        if nv1 + C <= L:
                            T.copy(V[b, nv1 : nv1 + C, h, start_v : start_v + panel], L1_v[s3_sol, 1, :, :])
                        if s2_sol == 0:
                            T.ascend_set_flag("MTE2_MTE1", 0)
                        else:
                            T.ascend_set_flag("MTE2_MTE1", 1)

                    # 2. Rec c0(p_rec): runs while Vector runs Solve(p_sol) + PackAqk(p_sol)!
                    if p_rec >= 0:
                        if s2_rec == 0:
                            T.ascend_wait_flag("MTE2_MTE1", 0)
                        else:
                            T.ascend_wait_flag("MTE2_MTE1", 1)
                        pair_wait("PIPE_MTE1", 4)
                        cube_run_c32_part1(
                            s3_rec, s2_rec, 0, L1_v, L1_m_neg, L1_m_pos, L1_score_a, L1_w,
                            l0a_32x32, l0b_wu, l0c_w, l0c_32p_a,
                        )
                        cube_run_c32_part2(
                            s3_rec, s2_rec, 0, c0_base, b, h, start_v, Y,
                            L1_score_a, L1_score_b, L1_w, L1_h, L1_vnew, L1_aqk,
                            l0a_32x32, l0a_64x128, l0a_128x32, l0b_wu, l0b_h,
                            l0c_32p_a, l0c_32p_b, l0c_upd, direct_ub, u_tail_ub,
                        )

                    # 3. Merge(p_sol): flag 2 ALREADY ready! Produces flag 11 early while Vector runs Prep(p_prep)!
                    if p_sol >= 0 and p_sol < npairs:
                        pair_wait("PIPE_MTE1", 2)
                        T.copy(L1_merge_a, l0a_merge)
                        T.copy(L1_merge_c, l0b_merge, transpose=True)
                        sync("MTE1_M", 0)
                        T.gemm(l0a_merge, l0b_merge, l0c_merge, transpose_B=True, clear_accum=True, unit_flag_ctrl=3)
                        l0c_to_l1_fp32(L1_merge_a, l0c_merge, C, C, unit_flag=3)
                        T.ascend_set_flag("FIX_MTE1", 2)
                        sync("M_MTE1", 0)
                        T.copy(L1_merge_b, l0b_merge, transpose=True)
                        T.ascend_wait_flag("FIX_MTE1", 2)
                        T.copy(L1_merge_a, l0a_merge)
                        sync("MTE1_M", 0)
                        T.gemm(l0a_merge, l0b_merge, l0c_merge, transpose_B=True, clear_accum=True)
                        sync("M_FIX", 0)
                        sync("M_MTE1", 0)
                        T.dual_copy(l0c_merge, ai_21)
                        pair_set("PIPE_FIX", 11)
                        sync("FIX_M", 0)

                    # 4. Rec c1(p_rec): flag 6(c1) ALREADY ready! Produces flag 12(c1) early while Vector runs Prep(p_prep)!
                    if p_rec >= 0:
                        if c1_idx < n32:
                            cube_run_c32_part1(
                                s3_rec, s2_rec, 1, L1_v, L1_m_neg, L1_m_pos, L1_score_a, L1_w,
                                l0a_32x32, l0b_wu, l0c_w, l0c_32p_a,
                            )
                            cube_run_c32_part2(
                                s3_rec, s2_rec, 1, c1_base, b, h, start_v, Y,
                                L1_score_a, L1_score_b, L1_w, L1_h, L1_vnew, L1_aqk,
                                l0a_32x32, l0a_64x128, l0a_128x32, l0b_wu, l0b_h,
                                l0c_32p_a, l0c_32p_b, l0c_upd, direct_ub, u_tail_ub,
                            )
                        if p_rec + 3 < npairs:
                            if s3_rec == 0:
                                T.ascend_set_flag("MTE1_MTE2", 0)
                            elif s3_rec == 1:
                                T.ascend_set_flag("MTE1_MTE2", 1)
                            else:
                                T.ascend_set_flag("MTE1_MTE2", 2)

                    # 5. Score(p_prep) + Crossbar(p_prep): runs while Vector runs State(c0 of p_sol) + PackM(p_sol)!
                    if p_prep < npairs:
                        T.ascend_cross_core_wait_flag(4, "PIPE_MTE1", 0)
                        T.copy(L1_score_a[s3_prep, 0, :, :], l0a_64x128)
                        T.copy(L1_score_b[s3_prep, 0, :, :], l0b_score)
                        sync("MTE1_M", 0)
                        T.gemm(l0a_64x128, l0b_score, l0c_score0, transpose_B=True, clear_accum=True)
                        T.ascend_set_flag("M_FIX", 0)
                        sync("M_MTE1", 0)

                        # Crossbar 0: AIV0's [em1, ee1] -> AIV1 e_pack_in[s3_prep]
                        T.copy(L1_e_ex[0, :, :], l0a_e)
                        T.ascend_wait_flag("M_FIX", 0)
                        T.copy(l0c_score0, score_ub[:64, :], sub_blockid=0)
                        T.ascend_cross_core_set_flag(4, "PIPE_FIX", 8)
                        sync("MTE1_M", 0)
                        T.gemm(l0a_e, l0b_e, l0c_e0, transpose_B=True, clear_accum=True)
                        T.ascend_set_flag("M_FIX", 0)
                        sync("M_MTE1", 0)

                        T.ascend_cross_core_wait_flag(4, "PIPE_MTE1", 0 + 16)
                        T.copy(L1_score_a[s3_prep, 1, :, :], l0a_64x128)
                        T.copy(L1_score_b[s3_prep, 1, :, :], l0b_score)
                        T.ascend_wait_flag("M_FIX", 0)
                        T.copy(l0c_e0, e_pack_in[s3_prep, :, :], sub_blockid=1)
                        sync("MTE1_M", 0)
                        T.gemm(l0a_64x128, l0b_score, l0c_score1, transpose_B=True, clear_accum=True)
                        T.ascend_set_flag("M_FIX", 0)
                        sync("M_MTE1", 0)

                        # Crossbar 1: AIV1's [em0, ee0] -> AIV0 e_pack_in[s3_prep]
                        T.copy(L1_e_ex[1, :, :], l0a_e)
                        T.ascend_wait_flag("M_FIX", 0)
                        T.copy(l0c_score1, score_ub[:64, :], sub_blockid=1)
                        T.ascend_cross_core_set_flag(4, "PIPE_FIX", 8 + 16)
                        sync("MTE1_M", 0)
                        T.gemm(l0a_e, l0b_e, l0c_e1, transpose_B=True, clear_accum=True)
                        sync("M_FIX", 0)
                        sync("M_MTE1", 0)
                        T.copy(l0c_e1, e_pack_in[s3_prep, :, :], sub_blockid=0)
                        sync("FIX_M", 0)

            with T.Vector() as sid:
                start_k = sid * 64
                if sid == 0:
                    with T.SimdVF():
                        m32 = S.pset(32)
                        m32_16 = S.pset(32, "PAT_VL16")
                        lane = S.vci(0, "int32")
                        z = S.vdup(T.float32(0), "float32", m32)
                        one = S.vdup(T.float32(1), "float32", m32)
                        for r_eye in T.serial(16):
                            row_eye = S.vsel(one, z, S.vcmps(lane, r_eye, m32, "eq"))
                            S.vsstb(row_eye, e_ex_nz[r_eye, 0], 17 << 16, m32_16)
                    sync("V_MTE3", 5)
                    T.copy(e_ex_nz[:16, :], L1_eye)
                    T.ascend_cross_core_set_flag(4, "PIPE_MTE3", 1)
                    sync("MTE3_V", 5)
                T.copy(Init[b, h, start_k : start_k + 64, start_v : start_v + panel], state_fp32)
                if has_dt_bias:
                    T.copy(DTBias[h, :], dt_b[0, :])
                if has_a_log:
                    T.copy(ALog[h : h + 1], a_log_ub[:1])
                # Prefetch pair 0 chunk (chunk = sid) into slot 0
                r0_start = T.cast(sid, "int64") * C
                n0 = T.cast(T.max(T.min(T.cast(C, "int64"), L - r0_start), T.cast(0, "int64")), "int32")
                if n0 > 0:
                    T.copy(Q[b, r0_start : r0_start + n0, h, :], q_ub[:n0, :])
                    T.copy(K[b, r0_start : r0_start + n0, h, :], k_ub[:n0, :])
                    T.copy(G[b, r0_start : r0_start + n0, h, :], g_ub[:n0, :])
                    T.copy(Beta[b, r0_start : r0_start + n0, h : h + 1], beta_ub[0, :n0, :1])
                    if n0 < C:
                        T.copy(V[b, r0_start : r0_start + n0, h, start_v : start_v + panel], v_tail_ub[:n0, :])
                T.ascend_set_flag("MTE2_V", 1)

                for step in T.serial(npairs + 2):
                    p_prep = step
                    p_sol = step - 1
                    p_rec = step - 2
                    s3_prep = p_prep % 3
                    s3_sol = (step + 2) % 3
                    s3_rec = (step + 1) % 3
                    s3_next_prep = (step + 1) % 3
                    s2_sol = p_sol % 2
                    c0_idx = p_rec * 2
                    c1_idx = c0_idx + 1
                    c0_base = T.cast(c0_idx, "int64") * C
                    c1_base = T.cast(c1_idx, "int64") * C
                    my_base = T.cast(p_prep * 2 + sid, "int64") * C
                    my_ntok = T.cast(T.max(T.min(T.cast(C, "int64"), L - my_base), T.cast(0, "int64")), "int32")

                    # Phase 1 (p_sol): Score(p_sol) ALREADY arrived in prev step!
                    # Immediately run Solve(p_sol) -> flag 2 + PackAqk(p_sol) while Cube runs Rec c0(p_rec)!
                    if p_sol >= 0 and p_sol < npairs:
                        T.ascend_cross_core_wait_flag(4, "PIPE_V", 8)
                        if p_sol > 0:
                            T.ascend_wait_flag("MTE3_V", 4)
                        solve_16x16_and_emit_merge(
                            score_ub,
                            beta_ub,
                            sid,
                            s3_sol,
                            ai_diag,
                            merge_nz_a,
                            merge_nz_b,
                            merge_nz_c,
                            L1_merge_a,
                            L1_merge_b,
                            L1_merge_c,
                        )
                        if p_sol > 0:
                            T.ascend_wait_flag("MTE3_V", 1)
                        pack_aqk_32(score_ub, sid, s2_sol, nz_aqk, L1_aqk)

                    # Phase 1.5 (p_prep Part 1): Activate G + cumsum + pack e_ex_nz (~0.45 us)
                    # Fills the 0.45 us wait for Cube Rec c0 (flag 12) so Prep Part 2 finishes 0.45 us earlier!
                    if p_prep < npairs:
                        T.ascend_wait_flag("MTE2_V", 1)
                        if p_prep > 0:
                            T.ascend_wait_flag("MTE3_V", 0)
                        prepare_c32_part1(
                            q_ub,
                            k_ub,
                            v_tail_ub,
                            g_ub,
                            beta_ub,
                            dt_b,
                            a_log_ub,
                            my_ntok,
                            sid,
                            s3_prep,
                            g_ref,
                            e_mid_self,
                            e_end_self,
                            e_pack_out,
                            e_ex_nz,
                        )

                    # Phase 2 (p_rec c0 -> c1): Consume Upd(c0) (flag 12 ALREADY ready!), emit H_mid(c1) -> L1_h (flag 6)
                    # while Cube runs Merge(p_sol)!
                    if p_rec >= 0:
                        if c0_base + C > L:
                            c0_n_own = T.cast(
                                T.max(T.min(T.cast(16, "int64"), L - (c0_base + T.cast(sid, "int64") * 16)), T.cast(0, "int64")),
                                "int32",
                            )
                            tail_zero_vnew_and_send(u_tail_ub, c0_n_own, nz_32a, L1_vnew)
                        T.ascend_cross_core_wait_flag(4, "PIPE_V", 12)
                        if c0_base + C > L:
                            c0_r_own = c0_base + T.cast(sid, "int64") * 16
                            c0_n_own = T.cast(
                                T.max(T.min(T.cast(16, "int64"), L - c0_r_own), T.cast(0, "int64")), "int32"
                            )
                            tail_write_y(u_tail_ub, y_tail_ub, c0_n_own, Y, b, c0_r_own, h, start_v)
                        if c1_idx < n32:
                            T.ascend_wait_flag("MTE3_V", 2)
                            if sid == 0:
                                advance_mid_state(
                                    state_fp32,
                                    direct_ub,
                                    prev_end,
                                    e_pack_in_rows,
                                    s3_rec * 4,
                                    e_pack_in_rows,
                                    s3_rec * 4 + 1,
                                    nz_state,
                                    L1_h,
                                )
                            else:
                                advance_mid_state(
                                    state_fp32,
                                    direct_ub,
                                    prev_end,
                                    e_mid_self,
                                    s3_rec,
                                    e_end_self,
                                    s3_rec,
                                    nz_state,
                                    L1_h,
                                )
                            if c1_base + C > L:
                                c1_r_own = c1_base + T.cast(sid, "int64") * 16
                                c1_n_own = T.cast(
                                    T.max(T.min(T.cast(16, "int64"), L - c1_r_own), T.cast(0, "int64")), "int32"
                                )
                                tail_zero_vnew_and_send(u_tail_ub, c1_n_own, nz_32a, L1_vnew)
                                tail_write_y(u_tail_ub, y_tail_ub, c1_n_own, Y, b, c1_r_own, h, start_v)
                        else:
                            # Odd n32: c0 was the final chunk -> drain Final state now!
                            drain_final_state(state_fp32, direct_ub, prev_end)

                    # Phase 3 (p_prep Part 2): Build Q_pos/K_pos/K_neg -> L1_score_a/b[s3_prep], L1_e_ex -> flag 0!
                    # OVERLAPS 100% with Cube running Rec c1(p_rec)!
                    if p_prep < npairs:
                        prepare_c32_part2(
                            q_ub,
                            k_ub,
                            v_tail_ub,
                            g_ub,
                            my_ntok,
                            sid,
                            s3_prep,
                            g_ref,
                            e_ex_nz,
                            nz_64x128,
                            nz_32a,
                            L1_score_a,
                            L1_score_b,
                            L1_e_ex,
                            L1_v,
                        )
                        if p_prep + 1 < npairs:
                            sync("V_MTE2", 1)
                            nxt_r = T.cast((p_prep + 1) * 2 + sid, "int64") * C
                            nxt_n = T.cast(T.max(T.min(T.cast(C, "int64"), L - nxt_r), T.cast(0, "int64")), "int32")
                            if nxt_n > 0:
                                T.copy(Q[b, nxt_r : nxt_r + nxt_n, h, :], q_ub[:nxt_n, :])
                                T.copy(K[b, nxt_r : nxt_r + nxt_n, h, :], k_ub[:nxt_n, :])
                                T.copy(G[b, nxt_r : nxt_r + nxt_n, h, :], g_ub[:nxt_n, :])
                                T.copy(Beta[b, nxt_r : nxt_r + nxt_n, h : h + 1], beta_ub[s3_next_prep, :nxt_n, :1])
                                if nxt_n < C:
                                    T.copy(
                                        V[b, nxt_r : nxt_r + nxt_n, h, start_v : start_v + panel],
                                        v_tail_ub[:nxt_n, :],
                                    )
                            T.ascend_set_flag("MTE2_V", 1)

                    # Phase 4 (p_sol): BOTH flag 12(c1 of p_rec) AND flag 11(Merge of p_sol) are ALREADY ready!
                    # Emit State(c0 of p_sol) -> flag 6 AND PackM(p_sol) -> flag 4 while Cube runs Score(p_prep)!
                    if p_sol >= 0 and p_sol < npairs:
                        if p_sol > 0:
                            T.ascend_wait_flag("MTE3_V", 2)
                            T.ascend_cross_core_wait_flag(4, "PIPE_V", 12)
                            if sid == 0:
                                advance_mid_state(
                                    state_fp32,
                                    direct_ub,
                                    prev_end,
                                    e_mid_self,
                                    s3_sol,
                                    e_end_self,
                                    s3_sol,
                                    nz_state,
                                    L1_h,
                                )
                            else:
                                advance_mid_state(
                                    state_fp32,
                                    direct_ub,
                                    prev_end,
                                    e_pack_in_rows,
                                    s3_sol * 4,
                                    e_pack_in_rows,
                                    s3_sol * 4 + 1,
                                    nz_state,
                                    L1_h,
                                )
                        else:
                            if sid == 0:
                                advance_init_state(
                                    state_fp32, e_mid_self, s3_sol, e_end_self, s3_sol, prev_end, nz_state, L1_h
                                )
                            else:
                                advance_init_state(
                                    state_fp32,
                                    e_pack_in_rows,
                                    s3_sol * 4,
                                    e_pack_in_rows,
                                    s3_sol * 4 + 1,
                                    prev_end,
                                    nz_state,
                                    L1_h,
                                )

                        T.ascend_cross_core_wait_flag(4, "PIPE_V", 11)
                        if p_sol > 0:
                            T.ascend_wait_flag("MTE3_V", 3)
                        pack_m_pos_neg(ai_diag, ai_21, beta_ub, sid, s3_sol, s2_sol, nz_m_pos, nz_m_neg, L1_m_pos, L1_m_neg)

                # Epilogue: if even n32, consume final c1 Upd (flag 12) and drain state!
                if n32 % 2 == 0:
                    T.ascend_cross_core_wait_flag(4, "PIPE_V", 12)
                    drain_final_state(state_fp32, direct_ub, prev_end)

                # Drain all deferred MTE3_V events cleanly before final store
                T.ascend_wait_flag("MTE3_V", 0)
                T.ascend_wait_flag("MTE3_V", 1)
                T.ascend_wait_flag("MTE3_V", 2)
                T.ascend_wait_flag("MTE3_V", 3)
                T.ascend_wait_flag("MTE3_V", 4)
                sync("V_MTE3", 2)
                T.copy(state_fp32, Final[b, h, start_k : start_k + 64, start_v : start_v + panel])
                sync("MTE3_V", 2)

    return tilelang.compile(
        kda_wy_c32_kernel,
        target="ascend",
        pass_configs={
            tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True,
            "tl.enable_auto_schedule": False,
            "tl.disable_shared_memory_reuse": True,
        },
        out_idx=[8, 9],
    )
