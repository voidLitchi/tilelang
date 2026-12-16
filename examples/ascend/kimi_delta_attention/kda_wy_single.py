"""Single-Kernel On-Chip WY KDA Prefill for Ascend 950DT (Zero Workspace).

Route 1 (Single-Kernel WY, selected via KDA_WY_MODE=single):
  - Single fused kernel (kda_wy_ring) per head / panel with zero GM workspace.
  - Preserved side-by-side with Route 2 (kda_wy_twostage.py) on the same branch.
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
def wy_ring(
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
    """Single-kernel on-chip WY KDA prefill (C=64, BF16 Cube + IEEE FP32 solve/state).

    Matches sgl-kernel-npu's mixed-precision contract:
      - Gate activation, cumsum, triangular solve (I + A_kk)^-1, recurrent state H,
        and all Cube L0C accumulations stay in IEEE FP32.
      - All 8 main Cube GEMMs (3x 32x32 overflow-free Score blocks, W, U, W@H, QG@H,
        KG^T@V_new, Aqk@V_new) execute in BF16xBF16 -> FP32 (432 TFLOPS peak on 32 AIC).
      - Zero GM workspace; supports int64 tensor indexing for >2^31-element shapes;
        panels=1 (V=128) and panels=2 (V=64) execute identical K-reductions for
        bit-exact TP invariance.
    """
    if D != 128 or Vdim != 128 or dtype != "bfloat16":
        raise ValueError(f"wy_ring requires D=V=128 and bfloat16, got D={D}, V={Vdim}, dtype={dtype}")
    C = 64
    H_C = 32
    panel = 128 if full_head_mode else 64
    panels = Vdim // panel
    panel_halves = panel // 64
    B = T.dynamic("batch", "int64")
    L = T.dynamic("length", "int64")
    H = T.dynamic("heads", "int64")
    shape = (B, L, H, D)
    output_shape = (B, L, H, Vdim)
    state_shape = (B, H, D, Vdim)
    blocks = (L + C - 1) // C
    safe_vexpdif = bool(use_gate and lower_bound >= -5.0 and lower_bound <= 0.0)

    @T.macro
    def load_bf16_64(buf, row, col):
        return S.vcvt(S.vld(buf[row, col], "UNPK_B16"), "float32", part=0)

    @T.macro
    def clamp_exp(x, m32):
        return S.vexp(S.vmins(S.vmaxs(x, T.float32(-80.0), m32), T.float32(80.0), m32), m32)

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
    def activate_other_only(g_ub, dt_b, a_log_ub, g_other, beta_ub, slot):
        with T.SimdVF():
            m32 = S.pset(32)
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
            for pair in T.serial(H_C // 2):
                r0 = pair * 2
                r1 = r0 + 1
                g0_lo = S.vld(g_ub[0, r0, 0])
                g0_hi = S.vld(g_ub[0, r0, 64])
                g1_lo = S.vld(g_ub[0, r1, 0])
                g1_hi = S.vld(g_ub[0, r1, 64])
                if use_gate:
                    if has_dt_bias:
                        g0_lo = S.vadd(g0_lo, db0, m32)
                        g0_hi = S.vadd(g0_hi, db1, m32)
                        g1_lo = S.vadd(g1_lo, db0, m32)
                        g1_hi = S.vadd(g1_hi, db1, m32)
                    if has_a_log:
                        g0_lo = S.vmul(g0_lo, a_scale, m32)
                        g0_hi = S.vmul(g0_hi, a_scale, m32)
                        g1_lo = S.vmul(g1_lo, a_scale, m32)
                        g1_hi = S.vmul(g1_hi, a_scale, m32)
                    g0_lo = S.vmuls(_sigmoid_f32_fast(g0_lo, m32), T.float32(lower_bound), m32)
                    g0_hi = S.vmuls(_sigmoid_f32_fast(g0_hi, m32), T.float32(lower_bound), m32)
                    g1_lo = S.vmuls(_sigmoid_f32_fast(g1_lo, m32), T.float32(lower_bound), m32)
                    g1_hi = S.vmuls(_sigmoid_f32_fast(g1_hi, m32), T.float32(lower_bound), m32)
                acc[0] = S.vadd(S.vadd(acc[0], g0_lo, m32), g1_lo, m32)
                acc[1] = S.vadd(S.vadd(acc[1], g0_hi, m32), g1_hi, m32)
            S.vsts(g_other[0, 0], acc[0], m32, "NORM_B32")
            S.vsts(g_other[0, 64], acc[1], m32, "NORM_B32")
            S.mem_bar("VST_VLD")

    @T.macro
    def activate_own_only(g_ub, dt_b, a_log_ub, g_other, gk_last, slot, g_ref):
        with T.SimdVF():
            m32 = S.pset(32)
            z = S.vdup(T.float32(0), "float32", m32)
            go0 = S.vld(g_other[0, 0])
            go1 = S.vld(g_other[0, 64])
            acc = S.alloc_local((2,), "float32")
            acc[0] = z
            acc[1] = z
            if use_gate and has_a_log:
                a_scale = S.vexp(S.vld(a_log_ub[0], "BRC_B32"), m32)
            if use_gate and has_dt_bias:
                db0 = S.vld(dt_b[0, 0])
                db1 = S.vld(dt_b[0, 64])
            for i in T.serial(16):
                g0 = S.vld(g_ub[1, i, 0])
                g1 = S.vld(g_ub[1, i, 64])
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
                S.vsts(g_ub[1, i, 0], acc[0], m32, "NORM_B32")
                S.vsts(g_ub[1, i, 64], acc[1], m32, "NORM_B32")
            S.vsts(g_ref[0, 0], acc[0], m32, "NORM_B32")
            S.vsts(g_ref[0, 64], acc[1], m32, "NORM_B32")
            for i in T.serial(16, H_C):
                g0 = S.vld(g_ub[1, i, 0])
                g1 = S.vld(g_ub[1, i, 64])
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
                S.vsts(g_ub[1, i, 0], acc[0], m32, "NORM_B32")
                S.vsts(g_ub[1, i, 64], acc[1], m32, "NORM_B32")
            S.vsts(gk_last[slot, 0, 0], S.vadd(acc[0], go0, m32), m32, "NORM_B32")
            S.vsts(gk_last[slot, 0, 64], S.vadd(acc[1], go1, m32), m32, "NORM_B32")
            S.mem_bar("VST_VLD")

    @T.macro
    def activate_other_and_own(
        g_ub, q_ub, k_ub, v_ub, n_other, n_own, sid, dt_b, a_log_ub, g_other, gk_last, slot, g_ref, beta_ub
    ):
        if n_other == H_C and n_own == H_C:
            with T.SimdVF():
                m32 = S.pset(32)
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
                # 1. Sum other half's 32 rows into g_other (keeps a_scale/db0/db1 live in registers!)
                for pair in T.serial(H_C // 2):
                    r0 = pair * 2
                    r1 = r0 + 1
                    g0_lo = S.vld(g_ub[0, r0, 0])
                    g0_hi = S.vld(g_ub[0, r0, 64])
                    g1_lo = S.vld(g_ub[0, r1, 0])
                    g1_hi = S.vld(g_ub[0, r1, 64])
                    if use_gate:
                        if has_dt_bias:
                            g0_lo = S.vadd(g0_lo, db0, m32)
                            g0_hi = S.vadd(g0_hi, db1, m32)
                            g1_lo = S.vadd(g1_lo, db0, m32)
                            g1_hi = S.vadd(g1_hi, db1, m32)
                        if has_a_log:
                            g0_lo = S.vmul(g0_lo, a_scale, m32)
                            g0_hi = S.vmul(g0_hi, a_scale, m32)
                            g1_lo = S.vmul(g1_lo, a_scale, m32)
                            g1_hi = S.vmul(g1_hi, a_scale, m32)
                        g0_lo = S.vmuls(_sigmoid_f32_fast(g0_lo, m32), T.float32(lower_bound), m32)
                        g0_hi = S.vmuls(_sigmoid_f32_fast(g0_hi, m32), T.float32(lower_bound), m32)
                        g1_lo = S.vmuls(_sigmoid_f32_fast(g1_lo, m32), T.float32(lower_bound), m32)
                        g1_hi = S.vmuls(_sigmoid_f32_fast(g1_hi, m32), T.float32(lower_bound), m32)
                    acc[0] = S.vadd(S.vadd(acc[0], g0_lo, m32), g1_lo, m32)
                    acc[1] = S.vadd(S.vadd(acc[1], g0_hi, m32), g1_hi, m32)
                S.vsts(g_other[0, 0], acc[0], m32, "NORM_B32")
                S.vsts(g_other[0, 64], acc[1], m32, "NORM_B32")
                go0 = acc[0]
                go1 = acc[1]
                # 2. Cumsum own 32 rows + write g_ref (row 15) + gk_last[slot] = acc + go
                acc[0] = z
                acc[1] = z
                for i in T.serial(16):
                    g0 = S.vld(g_ub[1, i, 0])
                    g1 = S.vld(g_ub[1, i, 64])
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
                    S.vsts(g_ub[1, i, 0], acc[0], m32, "NORM_B32")
                    S.vsts(g_ub[1, i, 64], acc[1], m32, "NORM_B32")
                S.vsts(g_ref[0, 0], acc[0], m32, "NORM_B32")
                S.vsts(g_ref[0, 64], acc[1], m32, "NORM_B32")
                for i in T.serial(16, H_C):
                    g0 = S.vld(g_ub[1, i, 0])
                    g1 = S.vld(g_ub[1, i, 64])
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
                    S.vsts(g_ub[1, i, 0], acc[0], m32, "NORM_B32")
                    S.vsts(g_ub[1, i, 64], acc[1], m32, "NORM_B32")
                S.vsts(gk_last[slot, 0, 0], S.vadd(acc[0], go0, m32), m32, "NORM_B32")
                S.vsts(gk_last[slot, 0, 64], S.vadd(acc[1], go1, m32), m32, "NORM_B32")
                S.mem_bar("VST_VLD")
        else:
            with T.SimdVF():
                m32 = S.pset(32)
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
                for i in T.serial(n_other):
                    for j in T.unroll(2):
                        gv = S.vld(g_ub[0, i, j * 64])
                        if use_gate:
                            if has_dt_bias:
                                gv = S.vadd(gv, S.vld(dt_b[0, j * 64]), m32)
                            if has_a_log:
                                gv = S.vmul(gv, a_scale, m32)
                            gv = S.vmuls(_sigmoid_f32_fast(gv, m32), T.float32(lower_bound), m32)
                        acc[j] = S.vadd(acc[j], gv, m32)
                for j in T.unroll(2):
                    S.vsts(g_other[0, j * 64], acc[j], m32, "NORM_B32")
                S.mem_bar("VST_VLD")
                acc[0] = z
                acc[1] = z
                for i in T.serial(H_C):
                    if i < n_own:
                        for j in T.unroll(2):
                            gv = S.vld(g_ub[1, i, j * 64])
                            if use_gate:
                                if has_dt_bias:
                                    gv = S.vadd(gv, S.vld(dt_b[0, j * 64]), m32)
                                if has_a_log:
                                    gv = S.vmul(gv, a_scale, m32)
                                gv = S.vmuls(_sigmoid_f32_fast(gv, m32), T.float32(lower_bound), m32)
                            acc[j] = S.vadd(acc[j], gv, m32)
                            S.vsts(g_ub[1, i, j * 64], acc[j], m32, "NORM_B32")
                        if beta_is_logit:
                            bv = _sigmoid_f32_fast(S.vld(beta_ub[slot, i, 0], "BRC_B32"), m32)
                            S.vsts(beta_ub[slot, i, 0], bv, m32_1, "NORM_B32", extent=8)
                    else:
                        for j in T.unroll(2):
                            S.vsts(g_ub[1, i, j * 64], acc[j], m32, "NORM_B32")
                        S.vsts(beta_ub[slot, i, 0], z, m32_1, "NORM_B32", extent=8)
                        S.vsts(q_ub[i, 0], z_b16, m16, "NORM_B16")
                        S.vsts(k_ub[i, 0], z_b16, m16, "NORM_B16")
                        if panel == 128:
                            S.vsts(v_ub[i, 0], z_b16, m16, "NORM_B16")
                        else:
                            S.vsts(v_ub[i, 0], z_b16, m16_64, "NORM_B16", extent=64)
                    if i == 15:
                        for j in T.unroll(2):
                            S.vsts(g_ref[0, j * 64], acc[j], m32, "NORM_B32")
                for j in T.unroll(2):
                    S.vsts(gk_last[slot, 0, j * 64], S.vadd(acc[j], S.vld(g_other[0, j * 64]), m32), m32, "NORM_B32")
                S.mem_bar("VST_VLD")

    @T.macro
    def build_score_and_seeds(
        q_ub,
        k_ub,
        g_ub,
        beta_ub,
        sid,
        slot,
        g_other,
        g_ref,
        gk_last,
        nz_64x128,
        nz_32a,
        nz_s10a,
        nz_w,
        nz_qg,
        nz_kg,
        L1_score_a0,
        L1_score_b0,
        L1_score_a1,
        L1_score_b1,
        L1_score_a2,
        L1_score_b2,
        L1_w_seed,
        L1_qg,
        L1_kg,
    ):
        # Single-pass zero-spill 1-row (even, odd) NORM_B16 + vld2("DINTLV_B32") + native S.vexpdif:
        # loads Q, K, G ONCE, emits Score + W/QG/KG seeds (nz_u split out to fill Cube Score window!).
        if sid == 0:
            with T.SimdVF():
                m32 = S.pset(32)
                m16 = S.pset(16)
                one = S.vdup(T.float32(1), "float32", m32)
                lane = S.vci(0, "int32")
                is_l0 = S.vcmps(lane, 0, m32, "eq")
                idx0 = S.vdup(0, "int32", m32)
                idx1 = S.vdup(1, "int32", m32)
                gr_ev, gr_od = S.vld2(g_ref[0, 0], "DINTLV_B32")
                gh_ev, gh_od = S.vld2(g_ub[1, 31, 0], "DINTLV_B32")
                gl_ev, gl_od = S.vld2(gk_last[slot, 0, 0], "DINTLV_B32")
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
                    bv = S.vld(beta_ub[slot, r, 0], "BRC_B32")
                    g_ev, g_od = S.vld2(g_ub[1, r, 0], "DINTLV_B32")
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
                    qe_ev = S.vmul(S.vmul(q_ev, qi, m32), ep_ev, m32)
                    qe_od = S.vmul(S.vmul(q_od, qi, m32), ep_od, m32)
                    pack_bf16_128_row_nz(qe_ev, qe_od, nz_64x128, r, 65, m32, m16)
                    pack_bf16_128_row_nz(S.vmul(qe_ev, ers_ev, m32), S.vmul(qe_od, ers_od, m32), nz_qg, r, 33, m32, m16)
                    k_ev = S.vmul(k_ev, ki, m32)
                    k_od = S.vmul(k_od, ki, m32)
                    nbv = S.vneg(bv, m32)
                    ke_ev = S.vmul(k_ev, ep_ev, m32)
                    ke_od = S.vmul(k_od, ep_od, m32)
                    pack_bf16_128_row_nz(ke_ev, ke_od, nz_64x128, H_C + r, 65, m32, m16)
                    pack_bf16_128_row_nz(
                        S.vmul(ke_ev, S.vmul(er_ev, nbv, m32), m32),
                        S.vmul(ke_od, S.vmul(er_od, nbv, m32), m32),
                        nz_w,
                        r,
                        33,
                        m32,
                        m16,
                    )
                    kn_ev = S.vmul(k_ev, en_ev, m32)
                    kn_od = S.vmul(k_od, en_od, m32)
                    pack_bf16_128_row_nz(kn_ev, kn_od, nz_32a, r, 33, m32, m16)
                    pack_bf16_128_row_nz(S.vmul(kn_ev, eb_ev, m32), S.vmul(kn_od, eb_od, m32), nz_s10a, r, 65, m32, m16)
                    pack_bf16_128_row_nz(S.vmul(kn_ev, ek_ev, m32), S.vmul(kn_od, ek_od, m32), nz_kg, r, 33, m32, m16)
        else:
            with T.SimdVF():
                m32 = S.pset(32)
                m16 = S.pset(16)
                one = S.vdup(T.float32(1), "float32", m32)
                lane = S.vci(0, "int32")
                is_l0 = S.vcmps(lane, 0, m32, "eq")
                idx0 = S.vdup(0, "int32", m32)
                idx1 = S.vdup(1, "int32", m32)
                gr_ev, gr_od = S.vld2(g_ref[0, 0], "DINTLV_B32")
                gh_ev, gh_od = S.vld2(g_ub[1, 31, 0], "DINTLV_B32")
                go_ev, go_od = S.vld2(g_other[0, 0], "DINTLV_B32")
                er_ev = clamp_exp_neg(gr_ev, m32)
                er_od = clamp_exp_neg(gr_od, m32)
                ew_ev = S.vmul(er_ev, clamp_exp_neg(go_ev, m32), m32)
                ew_od = S.vmul(er_od, clamp_exp_neg(go_od, m32), m32)
                ews_ev = S.vmuls(ew_ev, T.float32(scale), m32)
                ews_od = S.vmuls(ew_od, T.float32(scale), m32)
                ek_ev = clamp_exp_neg(S.vsub(gh_ev, gr_ev, m32), m32)
                ek_od = clamp_exp_neg(S.vsub(gh_od, gr_od, m32), m32)
                nrm = S.alloc_local((2,), "float32")
                for r in T.serial(H_C):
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
                    bv = S.vld(beta_ub[slot, r, 0], "BRC_B32")
                    g_ev, g_od = S.vld2(g_ub[1, r, 0], "DINTLV_B32")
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
                    qe_ev = S.vmul(S.vmul(q_ev, qi, m32), ep_ev, m32)
                    qe_od = S.vmul(S.vmul(q_od, qi, m32), ep_od, m32)
                    pack_bf16_128_row_nz(qe_ev, qe_od, nz_64x128, r, 65, m32, m16)
                    pack_bf16_128_row_nz(S.vmul(qe_ev, er_ev, m32), S.vmul(qe_od, er_od, m32), nz_s10a, r, 65, m32, m16)
                    pack_bf16_128_row_nz(S.vmul(qe_ev, ews_ev, m32), S.vmul(qe_od, ews_od, m32), nz_qg, r, 33, m32, m16)
                    k_ev = S.vmul(k_ev, ki, m32)
                    k_od = S.vmul(k_od, ki, m32)
                    nbv = S.vneg(bv, m32)
                    ke_ev = S.vmul(k_ev, ep_ev, m32)
                    ke_od = S.vmul(k_od, ep_od, m32)
                    pack_bf16_128_row_nz(ke_ev, ke_od, nz_64x128, H_C + r, 65, m32, m16)
                    pack_bf16_128_row_nz(S.vmul(ke_ev, er_ev, m32), S.vmul(ke_od, er_od, m32), nz_s10a, H_C + r, 65, m32, m16)
                    pack_bf16_128_row_nz(
                        S.vmul(ke_ev, S.vmul(ew_ev, nbv, m32), m32),
                        S.vmul(ke_od, S.vmul(ew_od, nbv, m32), m32),
                        nz_w,
                        r,
                        33,
                        m32,
                        m16,
                    )
                    kn_ev = S.vmul(k_ev, en_ev, m32)
                    kn_od = S.vmul(k_od, en_od, m32)
                    pack_bf16_128_row_nz(kn_ev, kn_od, nz_32a, r, 33, m32, m16)
                    pack_bf16_128_row_nz(S.vmul(kn_ev, ek_ev, m32), S.vmul(kn_od, ek_od, m32), nz_kg, r, 33, m32, m16)

        # Emit Score00/11 FIRST (unblocks Cube immediately!), release nz_64x128 early via MTE3_V(2), then Score10 & seeds!
        sync("V_MTE3", 0)
        if sid == 0:
            T.copy(nz_64x128[:64, :], L1_score_a0)
            T.ascend_set_flag("MTE3_V", 2)
            T.copy(nz_32a[:32, :], L1_score_b0)
            T.ascend_cross_core_set_flag(4, "PIPE_MTE3", 0)
            T.copy(nz_s10a[:32, :], L1_score_b2)
            T.ascend_cross_core_set_flag(4, "PIPE_MTE3", 1)
        else:
            T.copy(nz_64x128[:64, :], L1_score_a1)
            T.ascend_set_flag("MTE3_V", 2)
            T.copy(nz_32a[:32, :], L1_score_b1)
            T.ascend_cross_core_set_flag(4, "PIPE_MTE3", 0)
            T.copy(nz_s10a[:64, :], L1_score_a2)
            T.ascend_cross_core_set_flag(4, "PIPE_MTE3", 1)
        T.dual_copy(nz_w[:32, :], L1_w_seed[slot, :, :])
        T.dual_copy(nz_qg[:32, :], L1_qg[slot, :, :])
        T.dual_copy(nz_kg[:32, :], L1_kg[slot, :, :])
        T.ascend_set_flag("MTE3_V", 0)

    @T.macro
    def build_u_seed(v_ub, beta_ub, slot, nz_u, L1_u_seed):
        with T.SimdVF():
            m32 = S.pset(32)
            m16 = S.pset(16)
            if panel == 128:
                for r in T.serial(H_C):
                    bv = S.vld(beta_ub[slot, r, 0], "BRC_B32")
                    v_raw = S.vld(v_ub[r, 0], "NORM_B16")
                    pack_bf16_128_row_nz(
                        S.vmul(S.vcvt(v_raw, "float32", part=0), bv, m32),
                        S.vmul(S.vcvt(v_raw, "float32", part=1), bv, m32),
                        nz_u,
                        r,
                        33,
                        m32,
                        m16,
                    )
            else:
                m16_64 = S.pset(16, "PAT_VL64")
                z_bf16 = S.vcvt(S.vdup(T.float32(0), "float32", m32), "bfloat16", m32, part=0)
                for pair in T.serial(H_C // 2):
                    r0 = pair * 2
                    r1 = r0 + 1
                    b0 = S.vld(beta_ub[slot, r0, 0], "BRC_B32")
                    b1 = S.vld(beta_ub[slot, r1, 0], "BRC_B32")
                    pack_bf16_64_pair(
                        S.vmul(load_bf16_64(v_ub, r0, 0), b0, m32),
                        S.vmul(load_bf16_64(v_ub, r1, 0), b1, m32),
                        nz_u,
                        r0,
                        33,
                        m32,
                        m16,
                        m16_64,
                        z_bf16,
                    )
        sync("V_MTE3", 3)
        T.dual_copy(nz_u[:32, :], L1_u_seed[slot, :, :])
        T.ascend_set_flag("MTE3_V", 3)

    @T.macro
    def pack_aqk_only(score_ub, sid, slot, nz_32x64, L1_aqk):
        with T.SimdVF():
            m32 = S.pset(32)
            m16 = S.pset(16)
            m16_64 = S.pset(16, "PAT_VL64")
            lane = S.vci(0, "int32")
            z = S.vdup(T.float32(0), "float32", m32)
            z_bf16 = S.vcvt(z, "bfloat16", m32, part=0)
            is_lo32 = S.vcmps(lane, 32, m32, "lt")
            sh_lo32 = S.vsub(lane, S.vdup(32, "int32", m32), m32)
            if sid == 0:
                for pair in T.serial(H_C // 2):
                    r0 = pair * 2
                    r1 = r0 + 1
                    d0 = S.vld(score_ub[0, r0, 0])
                    d1 = S.vld(score_ub[0, r1, 0])
                    c0 = S.vsel(S.vmuls(d0, T.float32(scale), m32), z, S.vcmps(lane, r0, m32, "le"))
                    c1 = S.vsel(S.vmuls(d1, T.float32(scale), m32), z, S.vcmps(lane, r1, m32, "le"))
                    pack_bf16_64_pair(c0, c1, nz_32x64, r0, 33, m32, m16, m16_64, z_bf16)
            else:
                for pair in T.serial(H_C // 2):
                    r0 = pair * 2
                    r1 = r0 + 1
                    d0 = S.vld(score_ub[0, r0, 0])
                    d1 = S.vld(score_ub[0, r1, 0])
                    o0 = S.vld(score_ub[1, r0, 0])
                    o1 = S.vld(score_ub[1, r1, 0])
                    d0_hi = S.vsel(S.vselr(d0, sh_lo32), z, S.vcmps(sh_lo32, r0, m32, "le"))
                    d1_hi = S.vsel(S.vselr(d1, sh_lo32), z, S.vcmps(sh_lo32, r1, m32, "le"))
                    c0 = S.vmuls(S.vsel(o0, d0_hi, is_lo32), T.float32(scale), m32)
                    c1 = S.vmuls(S.vsel(o1, d1_hi, is_lo32), T.float32(scale), m32)
                    pack_bf16_64_pair(c0, c1, nz_32x64, r0, 33, m32, m16, m16_64, z_bf16)
        sync("V_MTE3", 1)
        T.dual_copy(nz_32x64[:32, :], L1_aqk[slot, :, :])
        T.ascend_set_flag("MTE3_V", 1)

    @T.macro
    def solve_local_and_emit(
        score_ub,
        beta_ub,
        sid,
        slot,
        ai_diag,
        ai_32,
        ai_10,
        nz_32x64,
        solve_nz_a,
        solve_nz_b,
        L1_solve_a,
        L1_solve_b,
        L1_solve_c,
        L1_akk_inv,
    ):
        # 1. Mask Akk (score_ub[0] ONLY — does NOT need Score10/flag 9!) and solve BOTH 16x16 diagonal blocks
        with T.SimdVF():
            m32 = S.pset(32)
            m32_32 = S.pset(32, "PAT_VL32")
            lane = S.vci(0, "int32")
            z = S.vdup(T.float32(0), "float32", m32)
            one = S.vdup(T.float32(1), "float32", m32)
            is_lo16 = S.vcmps(lane, 16, m32, "lt")
            is_lo32 = S.vcmps(lane, 32, m32, "lt")
            for r in T.serial(H_C):
                bv = S.vld(beta_ub[slot, r, 0], "BRC_B32")
                row_a = S.vsel(S.vmul(S.vld(score_ub[0, H_C + r, 0]), bv, m32), z, S.vcmps(lane, r, m32, "lt"))
                S.vsts(score_ub[0, H_C + r, 0], row_a, m32_32, "NORM_B32")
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
                        a_lo = S.vld(score_ub[0, H_C + r0 + u, k], "BRC_B32")
                        a_hi = S.vld(score_ub[0, H_C + 16 + r0 + u, 16 + k], "BRC_B32")
                        S.vmula(acc[u], S.vsel(a_lo, a_hi, is_lo16), aik, m32)
                d0 = S.vor(S.vcmps(lane, r0, m32, "eq"), S.vcmps(lane, 16 + r0, m32, "eq"), m32)
                v0 = S.vsel(S.vsel(one, S.vneg(acc[0], m32), d0), z, is_lo32)
                S.vsts(ai_diag[r0, 0], v0, m32_32, "NORM_B32")
                for u in T.unroll(1, 4):
                    a_lo = S.vld(score_ub[0, H_C + r0 + u, r0], "BRC_B32")
                    a_hi = S.vld(score_ub[0, H_C + 16 + r0 + u, 16 + r0], "BRC_B32")
                    S.vmula(acc[u], S.vsel(a_lo, a_hi, is_lo16), v0, m32)
                d1 = S.vor(S.vcmps(lane, r0 + 1, m32, "eq"), S.vcmps(lane, 16 + r0 + 1, m32, "eq"), m32)
                v1 = S.vsel(S.vsel(one, S.vneg(acc[1], m32), d1), z, is_lo32)
                S.vsts(ai_diag[r0 + 1, 0], v1, m32_32, "NORM_B32")
                for u in T.unroll(2, 4):
                    a_lo = S.vld(score_ub[0, H_C + r0 + u, r0 + 1], "BRC_B32")
                    a_hi = S.vld(score_ub[0, H_C + 16 + r0 + u, 16 + r0 + 1], "BRC_B32")
                    S.vmula(acc[u], S.vsel(a_lo, a_hi, is_lo16), v1, m32)
                d2 = S.vor(S.vcmps(lane, r0 + 2, m32, "eq"), S.vcmps(lane, 16 + r0 + 2, m32, "eq"), m32)
                v2 = S.vsel(S.vsel(one, S.vneg(acc[2], m32), d2), z, is_lo32)
                S.vsts(ai_diag[r0 + 2, 0], v2, m32_32, "NORM_B32")
                a_lo = S.vld(score_ub[0, H_C + r0 + 3, r0 + 2], "BRC_B32")
                a_hi = S.vld(score_ub[0, H_C + 16 + r0 + 3, 16 + r0 + 2], "BRC_B32")
                S.vmula(acc[3], S.vsel(a_lo, a_hi, is_lo16), v2, m32)
                d3 = S.vor(S.vcmps(lane, r0 + 3, m32, "eq"), S.vcmps(lane, 16 + r0 + 3, m32, "eq"), m32)
                v3 = S.vsel(S.vsel(one, S.vneg(acc[3], m32), d3), z, is_lo32)
                S.vsts(ai_diag[r0 + 3, 0], v3, m32_32, "NORM_B32")
                S.mem_bar("VST_VLD")

        # 2. 4-row-unrolled 16x16 -> 32x32 merge + solve_nz_a (still ZERO dependency on Score10!)
        with T.SimdVF():
            m32 = S.pset(32)
            m32_32 = S.pset(32, "PAT_VL32")
            m32_16 = S.pset(32, "PAT_VL16")
            lane = S.vci(0, "int32")
            z = S.vdup(T.float32(0), "float32", m32)
            is_lo16 = S.vcmps(lane, 16, m32, "lt")
            is_lo32 = S.vcmps(lane, 32, m32, "lt")
            acc = S.alloc_local((4,), "float32")

            for quad in T.serial(4):
                r0 = quad * 4
                acc[0] = z
                acc[1] = z
                acc[2] = z
                acc[3] = z
                for k in T.serial(r0 + 1):
                    ak = S.vld(score_ub[0, H_C + 16 + k, 0])
                    S.vmula(acc[0], S.vld(ai_diag[r0, 16 + k], "BRC_B32"), ak, m32_16)
                    S.vmula(acc[1], S.vld(ai_diag[r0 + 1, 16 + k], "BRC_B32"), ak, m32_16)
                    S.vmula(acc[2], S.vld(ai_diag[r0 + 2, 16 + k], "BRC_B32"), ak, m32_16)
                    S.vmula(acc[3], S.vld(ai_diag[r0 + 3, 16 + k], "BRC_B32"), ak, m32_16)
                ak1 = S.vld(score_ub[0, H_C + 16 + r0 + 1, 0])
                S.vmula(acc[1], S.vld(ai_diag[r0 + 1, 16 + r0 + 1], "BRC_B32"), ak1, m32_16)
                S.vmula(acc[2], S.vld(ai_diag[r0 + 2, 16 + r0 + 1], "BRC_B32"), ak1, m32_16)
                S.vmula(acc[3], S.vld(ai_diag[r0 + 3, 16 + r0 + 1], "BRC_B32"), ak1, m32_16)
                ak2 = S.vld(score_ub[0, H_C + 16 + r0 + 2, 0])
                S.vmula(acc[2], S.vld(ai_diag[r0 + 2, 16 + r0 + 2], "BRC_B32"), ak2, m32_16)
                S.vmula(acc[3], S.vld(ai_diag[r0 + 3, 16 + r0 + 2], "BRC_B32"), ak2, m32_16)
                ak3 = S.vld(score_ub[0, H_C + 16 + r0 + 3, 0])
                S.vmula(acc[3], S.vld(ai_diag[r0 + 3, 16 + r0 + 3], "BRC_B32"), ak3, m32_16)
                S.vsts(ai_10[r0, 0], acc[0], m32_16, "NORM_B32")
                S.vsts(ai_10[r0 + 1, 0], acc[1], m32_16, "NORM_B32")
                S.vsts(ai_10[r0 + 2, 0], acc[2], m32_16, "NORM_B32")
                S.vsts(ai_10[r0 + 3, 0], acc[3], m32_16, "NORM_B32")
            S.mem_bar("VST_VLD")

            for r in T.serial(16):
                S.vsts(ai_32[r, 0], S.vsel(S.vld(ai_diag[r, 0]), z, is_lo16), m32_32, "NORM_B32")

            for quad in T.serial(4):
                r0 = quad * 4
                acc[0] = z
                acc[1] = z
                acc[2] = z
                acc[3] = z
                for k in T.serial(16):
                    aik = S.vld(ai_diag[k, 0])
                    S.vmula(acc[0], S.vld(ai_10[r0, k], "BRC_B32"), aik, m32_16)
                    S.vmula(acc[1], S.vld(ai_10[r0 + 1, k], "BRC_B32"), aik, m32_16)
                    S.vmula(acc[2], S.vld(ai_10[r0 + 2, k], "BRC_B32"), aik, m32_16)
                    S.vmula(acc[3], S.vld(ai_10[r0 + 3, k], "BRC_B32"), aik, m32_16)
                S.vsts(ai_32[16 + r0, 0], S.vsel(S.vneg(acc[0], m32_16), S.vld(ai_diag[r0, 0]), is_lo16), m32_32, "NORM_B32")
                S.vsts(ai_32[16 + r0 + 1, 0], S.vsel(S.vneg(acc[1], m32_16), S.vld(ai_diag[r0 + 1, 0]), is_lo16), m32_32, "NORM_B32")
                S.vsts(ai_32[16 + r0 + 2, 0], S.vsel(S.vneg(acc[2], m32_16), S.vld(ai_diag[r0 + 2, 0]), is_lo16), m32_32, "NORM_B32")
                S.vsts(ai_32[16 + r0 + 3, 0], S.vsel(S.vneg(acc[3], m32_16), S.vld(ai_diag[r0 + 3, 0]), is_lo16), m32_32, "NORM_B32")
            S.mem_bar("VST_VLD")

            if sid == 0:
                m16 = S.pset(16)
                m16_64 = S.pset(16, "PAT_VL64")
                z_bf16 = S.vcvt(z, "bfloat16", m32, part=0)
                for pair in T.serial(H_C // 2):
                    r0 = pair * 2
                    r1 = r0 + 1
                    v0 = S.vsel(S.vld(ai_32[r0, 0]), z, is_lo32)
                    v1 = S.vsel(S.vld(ai_32[r1, 0]), z, is_lo32)
                    S.vsstb(v0, solve_nz_a[r0, 0], 33 << 16, m32_32)
                    S.vsstb(v1, solve_nz_a[r1, 0], 33 << 16, m32_32)
                    pack_bf16_64_pair(v0, v1, nz_32x64, r0, 33, m32, m16, m16_64, z_bf16)
            else:
                for r in T.serial(H_C):
                    S.vsstb(S.vneg(S.vld(ai_32[r, 0]), m32_32), solve_nz_a[r, 0], 33 << 16, m32_32)

        # 3. AIV1 waits ONLY here for Score10 (flag 9, already arrived ~0.65 us earlier!) to pack solve_nz_b
        if sid == 1:
            T.ascend_cross_core_wait_flag(4, "PIPE_V", 9)
            with T.SimdVF():
                m32_32 = S.pset(32, "PAT_VL32")
                for r in T.serial(H_C):
                    bv = S.vld(beta_ub[slot, r, 0], "BRC_B32")
                    S.vsstb(S.vmul(S.vld(score_ub[1, H_C + r, 0]), bv, m32_32), solve_nz_b[r, 0], 33 << 16, m32_32)

        sync("V_MTE3", 4)
        if sid == 0:
            T.copy(solve_nz_a[:32, :], L1_solve_b)
            T.ascend_cross_core_set_flag(4, "PIPE_MTE3", 2)
            T.ascend_set_flag("MTE3_V", 4)
            T.copy(nz_32x64[:32, :], L1_akk_inv[slot, :32, :])
            T.ascend_set_flag("MTE3_V", 1)
        else:
            T.copy(solve_nz_a[:32, :], L1_solve_a)
            T.copy(solve_nz_b[:32, :], L1_solve_c)
            T.ascend_cross_core_set_flag(4, "PIPE_MTE3", 2)
            T.ascend_set_flag("MTE3_V", 4)

    @T.macro
    def pack_tmp_for_solve2(ai_10, solve_nz_a, L1_solve_a):
        with T.SimdVF():
            m32_32 = S.pset(32, "PAT_VL32")
            for r in T.serial(H_C):
                S.vsstb(S.vld(ai_10[r, 0]), solve_nz_a[r, 0], 33 << 16, m32_32)
        sync("V_MTE3", 1)
        T.copy(solve_nz_a[:32, :], L1_solve_a)
        T.ascend_cross_core_set_flag(4, "PIPE_MTE3", 3)
        sync("MTE3_V", 1)

    @T.macro
    def pack_akk_hi(ai_10, ai_32, nz_32x64, L1_akk_inv, slot):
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
                c0 = S.vsel(S.vld(ai_10[r0, 0]), S.vselr(S.vld(ai_32[r0, 0]), sh_lo32), is_lo32)
                c1 = S.vsel(S.vld(ai_10[r1, 0]), S.vselr(S.vld(ai_32[r1, 0]), sh_lo32), is_lo32)
                pack_bf16_64_pair(c0, c1, nz_32x64, r0, 33, m32, m16, m16_64, z_bf16)
        sync("V_MTE3", 1)
        T.copy(nz_32x64[:32, :], L1_akk_inv[slot, 32:64, :])
        T.ascend_set_flag("MTE3_V", 1)

    @T.macro
    def pack_state_to_l1(state_fp32, nz_state, L1_h):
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
                        S.vld(state_fp32[r0, 0]),
                        S.vld(state_fp32[r0, 64]),
                        S.vld(state_fp32[r1, 0]),
                        S.vld(state_fp32[r1, 64]),
                        nz_state,
                        r0,
                        65,
                        m32,
                        m16,
                    )
                else:
                    pack_bf16_64_pair(
                        S.vld(state_fp32[r0, 0]),
                        S.vld(state_fp32[r1, 0]),
                        nz_state,
                        r0,
                        65,
                        m32,
                        m16,
                        m16_64,
                        z_bf16,
                    )
        sync("V_MTE3", 2)
        T.dual_copy(nz_state[:64, :], L1_h)
        T.ascend_cross_core_set_flag(4, "PIPE_MTE3", 6)
        sync("MTE3_V", 2)

    @T.macro
    def update_and_pack_state(state_fp32, direct_ub, gk_last, cur, start_k, dec_ub, nz_state, L1_h, emit_l1):
        with T.SimdVF():
            m32 = S.pset(32)
            m16 = S.pset(16)
            m16_64 = S.pset(16, "PAT_VL64")
            z = S.vdup(T.float32(0), "float32", m32)
            z_bf16 = S.vcvt(z, "bfloat16", m32, part=0)
            S.vsts(dec_ub[0], clamp_exp_neg(S.vld(gk_last[cur, 0, start_k]), m32), m32, "NORM_B32")
            S.mem_bar("VST_VLD")
            acc_s = S.alloc_local((4,), "float32")
            for pair in T.serial(32):
                r0 = pair * 2
                r1 = r0 + 1
                d0 = S.vld(dec_ub[r0], "BRC_B32")
                d1 = S.vld(dec_ub[r1], "BRC_B32")
                if panel == 128:
                    acc_s[0] = S.vld(direct_ub[r0, 0])
                    acc_s[1] = S.vld(direct_ub[r0, 64])
                    acc_s[2] = S.vld(direct_ub[r1, 0])
                    acc_s[3] = S.vld(direct_ub[r1, 64])
                    S.vmula(acc_s[0], S.vld(state_fp32[r0, 0]), d0, m32)
                    S.vmula(acc_s[1], S.vld(state_fp32[r0, 64]), d0, m32)
                    S.vmula(acc_s[2], S.vld(state_fp32[r1, 0]), d1, m32)
                    S.vmula(acc_s[3], S.vld(state_fp32[r1, 64]), d1, m32)
                    S.vsts(state_fp32[r0, 0], acc_s[0], m32, "NORM_B32")
                    S.vsts(state_fp32[r0, 64], acc_s[1], m32, "NORM_B32")
                    S.vsts(state_fp32[r1, 0], acc_s[2], m32, "NORM_B32")
                    S.vsts(state_fp32[r1, 64], acc_s[3], m32, "NORM_B32")
                    if emit_l1:
                        pack_bf16_128_pair(acc_s[0], acc_s[1], acc_s[2], acc_s[3], nz_state, r0, 65, m32, m16)
                else:
                    acc_s[0] = S.vld(direct_ub[r0, 0])
                    acc_s[1] = S.vld(direct_ub[r1, 0])
                    S.vmula(acc_s[0], S.vld(state_fp32[r0, 0]), d0, m32)
                    S.vmula(acc_s[1], S.vld(state_fp32[r1, 0]), d1, m32)
                    S.vsts(state_fp32[r0, 0], acc_s[0], m32, "NORM_B32")
                    S.vsts(state_fp32[r1, 0], acc_s[1], m32, "NORM_B32")
                    if emit_l1:
                        pack_bf16_64_pair(acc_s[0], acc_s[1], nz_state, r0, 65, m32, m16, m16_64, z_bf16)
        if emit_l1:
            sync("V_MTE3", 2)
            T.dual_copy(nz_state[:64, :], L1_h)
            T.ascend_cross_core_set_flag(4, "PIPE_MTE3", 6)
            T.ascend_set_flag("MTE3_V", 2)

    @T.prim_func
    def kda_wy_ring(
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

            # UB allocations (per AIV, ~238 KiB / 248 KiB for P=1, ~226 KiB for P=2)
            state_fp32 = T.alloc_shared((64, panel), "float32")
            direct_ub = T.alloc_shared((64, 128), "float32")
            g_ub = T.alloc_shared((2, H_C, D), "float32")
            q_ub = T.alloc_shared((H_C, D), dtype)
            k_ub = T.alloc_shared((H_C, D), dtype)
            v_ub = T.alloc_shared((H_C, panel), dtype)
            # Tail-only buffers (step == nblocks when L % 64 != 0): reuse dead g_ub[0] / q_ub when panel == 128!
            if panel == 128:
                y_ub = q_ub
            else:
                u_ub = T.alloc_shared((H_C, panel), "float32")
                y_ub = T.alloc_shared((H_C, panel), dtype)
            nz_64x128 = T.alloc_shared((65, D), dtype)
            nz_s10a = T.alloc_shared((65, D), dtype)
            nz_32a = T.alloc_shared((33, D), dtype)
            nz_w = T.alloc_shared((33, D), dtype)
            nz_qg = T.alloc_shared((33, D), dtype)
            nz_kg = T.alloc_shared((33, D), dtype)
            nz_u = T.alloc_shared((33, panel), dtype)
            nz_32x64 = T.alloc_shared((33, 64), dtype)
            if panel == 128:
                nz_state = nz_64x128
                nz_32xp = nz_32a
            else:
                nz_state = T.alloc_shared((65, panel), dtype)
                nz_32xp = nz_32x64
            score_ub = T.alloc_shared((2, 65, 32), "float32")
            ai_diag = T.alloc_shared((16, 64), "float32")
            ai_32 = T.alloc_shared((33, 32), "float32")
            ai_10 = T.alloc_shared((33, 32), "float32")
            solve_nz_a = T.alloc_shared((33, 32), "float32")
            solve_nz_b = T.alloc_shared((33, 32), "float32")
            beta_ub = T.alloc_shared((2, H_C, 8), "float32")
            g_other = T.alloc_shared((1, D), "float32")
            gk_last = T.alloc_shared((2, 1, D), "float32")
            g_ref = T.alloc_shared((1, D), "float32")
            dec_ub = T.alloc_shared((64,), "float32")
            if has_dt_bias:
                dt_b = T.alloc_shared((1, D), "float32")
            else:
                dt_b = g_ref
            if has_a_log:
                a_log_ub = T.alloc_shared((8,), "float32")
            else:
                a_log_ub = g_ref

            nz_layouts = {
                nz_64x128: make_ascend_compact_nz_layout(nz_64x128),
                nz_s10a: make_ascend_compact_nz_layout(nz_s10a),
                nz_32a: make_ascend_compact_nz_layout(nz_32a),
                nz_w: make_ascend_compact_nz_layout(nz_w),
                nz_qg: make_ascend_compact_nz_layout(nz_qg),
                nz_kg: make_ascend_compact_nz_layout(nz_kg),
                nz_u: make_ascend_compact_nz_layout(nz_u),
                nz_32x64: make_ascend_compact_nz_layout(nz_32x64),
                solve_nz_a: make_ascend_compact_nz_layout(solve_nz_a),
                solve_nz_b: make_ascend_compact_nz_layout(solve_nz_b),
            }
            if panel != 128:
                nz_layouts[nz_state] = make_ascend_compact_nz_layout(nz_state)
            T.annotate_layout(nz_layouts)

            # L1 allocations (~308 KiB / 512 KiB): 2-slot cross-chunk ring buffers + single-slot stage buffers
            L1_score_a0 = T.alloc_l1((64, D), dtype)
            L1_score_b0 = T.alloc_l1((32, D), dtype)
            L1_score_a1 = T.alloc_l1((64, D), dtype)
            L1_score_b1 = T.alloc_l1((32, D), dtype)
            L1_score_a2 = T.alloc_l1((64, D), dtype)
            L1_score_b2 = T.alloc_l1((32, D), dtype)
            L1_w_seed = T.alloc_l1((2, C, D), dtype)
            L1_u_seed = T.alloc_l1((2, C, panel), dtype)
            L1_qg = T.alloc_l1((2, C, D), dtype)
            L1_kg = T.alloc_l1((2, C, D), dtype)
            L1_akk_inv = T.alloc_l1((2, C, C), dtype)
            L1_aqk = T.alloc_l1((2, C, C), dtype)
            L1_solve_a = T.alloc_l1((32, 32), "float32")
            L1_solve_b = T.alloc_l1((32, 32), "float32")
            L1_solve_c = T.alloc_l1((32, 32), "float32")
            L1_w = T.alloc_l1((C, D), dtype)
            L1_h = T.alloc_l1((D, panel), dtype)
            L1_vnew = T.alloc_l1((C, panel), dtype)

            # L0A (44 KiB / 64 KiB), L0B (60 KiB / 64 KiB), L0C (180 KiB / 256 KiB)
            l0a_64x128 = T.alloc_l0a((64, D), dtype)
            l0a_64x64 = T.alloc_l0a((C, C), dtype)
            l0a_128x64 = T.alloc_l0a((D, C), dtype)
            l0a_solve = T.alloc_l0a((32, 32), "float32")
            l0b_h = T.alloc_l0b((panel, D), dtype)
            l0b_score = T.alloc_l0b((32, D), dtype)
            l0b_wu = T.alloc_l0b((128, C), dtype)
            l0b_solve = T.alloc_l0b((32, 32), "float32")
            l0c_score0 = T.alloc_l0c((64, 32), "float32")
            l0c_score1 = T.alloc_l0c((64, 32), "float32")
            l0c_solve = T.alloc_l0c((32, 32), "float32")
            l0c_w = T.alloc_l0c((C, D), "float32")
            l0c_64p_a = T.alloc_l0c((C, panel), "float32")
            l0c_64p_b = T.alloc_l0c((C, panel), "float32")
            l0c_upd = T.alloc_l0c((D, panel), "float32")

            nblocks = T.cast(blocks, "int32")

            # 2-slot cross-chunk lookahead ring with L0C-fused V_new = U + (-W)@H and
            # L0C-fused O = QG@H + Aqk@V_new written directly L0C(FP32)->GM(BF16) on full chunks!
            with T.Cube():
                T.set_hf32_mode(None)
                for step in T.serial(nblocks + 1):
                    cur = (step + 1) % 2
                    nxt = step % 2
                    cur_base_c = T.cast(step - 1, "int64") * C

                    # Phase 1 (cur): -W = Akk_inv @ (-W_seed) -> direct FIX_L0C_TO_L1 (BF16 NZ) -> L1_w!
                    #                U = Akk_inv @ U_seed stays in l0c_64p_a (overlaps with L0C->L1 of -W)!
                    if step > 0:
                        pair_wait("PIPE_MTE1", 4)
                        T.copy(L1_akk_inv[cur, :, :], l0a_64x64)
                        T.copy(L1_w_seed[cur, :, :], l0b_wu, transpose=True)
                        sync("MTE1_M", 0)
                        T.gemm(l0a_64x64, l0b_wu, l0c_w, transpose_B=True, clear_accum=True, unit_flag_ctrl=3)
                        l0c_to_l1_bf16(L1_w, l0c_w, C, D, unit_flag=3)
                        T.ascend_set_flag("FIX_MTE1", 0)
                        sync("M_MTE1", 0)
                        T.copy(L1_u_seed[cur, :, :], l0b_wu[:panel, :], transpose=True)
                        sync("MTE1_M", 0)
                        T.gemm(
                            l0a_64x64,
                            l0b_wu[:panel, :],
                            l0c_64p_a,
                            transpose_B=True,
                            clear_accum=True,
                        )
                        sync("M_MTE1", 0)

                        # Phase 2 (cur): V_new = U + (-W)@H fused in l0c_64p_a -> direct FIX_L0C_TO_L1 (full chunks)!
                        #                O_inter = QG[cur] @ H stays in l0c_64p_b!
                        T.ascend_wait_flag("FIX_MTE1", 0)
                        pair_wait("PIPE_MTE1", 6)
                        T.copy(L1_w, l0a_64x128)
                        T.copy(L1_h, l0b_h, transpose=True)
                        sync("MTE1_M", 0)
                        T.gemm(l0a_64x128, l0b_h, l0c_64p_a, transpose_B=True, clear_accum=False, unit_flag_ctrl=3)
                        if cur_base_c + C <= L:
                            l0c_to_l1_bf16(L1_vnew, l0c_64p_a, C, panel, unit_flag=3)
                            T.ascend_set_flag("FIX_MTE1", 1)
                        else:
                            if panel == 128:
                                T.dual_copy(l0c_64p_a, g_ub[0, :H_C, :], unit_flag_ctrl=3)
                            else:
                                T.dual_copy(l0c_64p_a, u_ub, unit_flag_ctrl=3)
                            pair_set("PIPE_FIX", 14)
                        sync("M_MTE1", 0)
                        T.copy(L1_qg[cur, :, :], l0a_64x128)
                        sync("MTE1_M", 0)
                        T.gemm(l0a_64x128, l0b_h, l0c_64p_b, transpose_B=True, clear_accum=True)
                        sync("M_MTE1", 0)
                        sync("FIX_M", 0)

                        # Step 1 reorder: for full chunks, run Phase 3b (Upd + O->GM) IMMEDIATELY
                        # inside Cube's former 0.98 us idle gap, BEFORE Phase 3a (Score)!
                        # Unblocks AIV update_and_pack_state (flag 12) ~2.4 us earlier and avoids O->GM / MTE2 clash!
                        if cur_base_c + C <= L:
                            T.ascend_wait_flag("FIX_MTE1", 1)
                            T.copy(L1_kg[cur, :, :], l0a_128x64, transpose=True)
                            T.copy(L1_vnew, l0b_wu[:panel, :], transpose=True)
                            sync("MTE1_M", 0)
                            T.gemm(
                                l0a_128x64,
                                l0b_wu[:panel, :],
                                l0c_upd,
                                transpose_B=True,
                                clear_accum=True,
                                unit_flag_ctrl=3,
                            )
                            T.dual_copy(l0c_upd, direct_ub[:, :panel], unit_flag_ctrl=3)
                            pair_set("PIPE_FIX", 12)
                            sync("M_MTE1", 0)
                            T.copy(L1_aqk[cur, :, :], l0a_64x64)
                            sync("MTE1_M", 0)
                            T.gemm(
                                l0a_64x64,
                                l0b_wu[:panel, :],
                                l0c_64p_b,
                                transpose_B=True,
                                clear_accum=False,
                            )
                            sync("M_FIX", 0)
                            sync("M_MTE1", 0)
                            T.copy(l0c_64p_b, Y[b, cur_base_c : cur_base_c + C, h, start_v : start_v + panel])
                            sync("FIX_M", 0)

                    # Phase 3a (nxt): Score00, Score11, Score10 (overlaps with AIV build_u_seed + update_and_pack_state!)
                    if step < nblocks:
                        T.ascend_cross_core_wait_flag(4, "PIPE_MTE1", 0)
                        T.copy(L1_score_a0, l0a_64x128)
                        T.copy(L1_score_b0, l0b_score)
                        sync("MTE1_M", 0)
                        T.gemm(l0a_64x128, l0b_score, l0c_score0, transpose_B=True, clear_accum=True)
                        T.ascend_set_flag("M_FIX", 0)
                        sync("M_MTE1", 0)

                        T.ascend_cross_core_wait_flag(4, "PIPE_MTE1", 0 + 16)
                        T.copy(L1_score_a1, l0a_64x128)
                        T.copy(L1_score_b1, l0b_score)
                        T.ascend_wait_flag("M_FIX", 0)
                        T.copy(l0c_score0, score_ub[0, :64, :], sub_blockid=0)
                        T.ascend_cross_core_set_flag(4, "PIPE_FIX", 8)
                        T.ascend_set_flag("FIX_M", 0)
                        sync("MTE1_M", 0)
                        T.gemm(l0a_64x128, l0b_score, l0c_score1, transpose_B=True, clear_accum=True)
                        T.ascend_set_flag("M_FIX", 1)
                        sync("M_MTE1", 0)

                        pair_wait("PIPE_MTE1", 1)
                        T.copy(L1_score_a2, l0a_64x128)
                        T.copy(L1_score_b2, l0b_score)
                        T.ascend_wait_flag("M_FIX", 1)
                        T.copy(l0c_score1, score_ub[0, :64, :], sub_blockid=1)
                        T.ascend_cross_core_set_flag(4, "PIPE_FIX", 8 + 16)
                        sync("MTE1_M", 0)
                        T.ascend_wait_flag("FIX_M", 0)
                        T.gemm(l0a_64x128, l0b_score, l0c_score0, transpose_B=True, clear_accum=True)
                        sync("M_FIX", 0)
                        sync("M_MTE1", 0)
                        T.copy(l0c_score0, score_ub[1, :64, :], sub_blockid=1)
                        T.ascend_cross_core_set_flag(4, "PIPE_FIX", 9 + 16)
                        sync("FIX_M", 0)

                    # Phase 3b-TAIL (cur, partial tail chunk only when L % 64 != 0)
                    if step > 0 and cur_base_c + C > L:
                        pair_wait("PIPE_MTE1", 7)
                        T.copy(L1_kg[cur, :, :], l0a_128x64, transpose=True)
                        T.copy(L1_vnew, l0b_wu[:panel, :], transpose=True)
                        sync("MTE1_M", 0)
                        T.gemm(
                            l0a_128x64,
                            l0b_wu[:panel, :],
                            l0c_upd,
                            transpose_B=True,
                            clear_accum=True,
                            unit_flag_ctrl=3,
                        )
                        T.dual_copy(l0c_upd, direct_ub[:, :panel], unit_flag_ctrl=3)
                        pair_set("PIPE_FIX", 12)
                        sync("M_MTE1", 0)
                        T.copy(L1_aqk[cur, :, :], l0a_64x64)
                        sync("MTE1_M", 0)
                        T.gemm(
                            l0a_64x64,
                            l0b_wu[:panel, :],
                            l0c_64p_b,
                            transpose_B=True,
                            clear_accum=False,
                        )
                        sync("M_FIX", 0)
                        sync("M_MTE1", 0)
                        if panel == 128:
                            T.dual_copy(l0c_64p_b, g_ub[0, :H_C, :])
                        else:
                            T.dual_copy(l0c_64p_b, u_ub)
                        pair_set("PIPE_FIX", 13)
                        sync("FIX_M", 0)

                    # Phase 4 (nxt): IEEE FP32 Solve1 -> direct FIX_L0C_TO_L1 (FP32 NZ) -> Solve2 (0 AIV1 round-trip!)
                    if step < nblocks:
                        pair_wait("PIPE_MTE1", 2)
                        T.copy(L1_solve_a, l0a_solve)
                        T.copy(L1_solve_c, l0b_solve, transpose=True)
                        sync("MTE1_M", 0)
                        T.gemm(l0a_solve, l0b_solve, l0c_solve, transpose_B=True, clear_accum=True, unit_flag_ctrl=3)
                        l0c_to_l1_fp32(L1_solve_a, l0c_solve, 32, 32, unit_flag=3)
                        T.ascend_set_flag("FIX_MTE1", 2)
                        sync("M_MTE1", 0)
                        T.copy(L1_solve_b, l0b_solve, transpose=True)
                        T.ascend_wait_flag("FIX_MTE1", 2)
                        T.copy(L1_solve_a, l0a_solve)
                        sync("MTE1_M", 0)
                        T.gemm(l0a_solve, l0b_solve, l0c_solve, transpose_B=True, clear_accum=True)
                        sync("M_FIX", 0)
                        sync("M_MTE1", 0)
                        T.copy(l0c_solve, ai_10[:32, :], sub_blockid=1)
                        T.ascend_cross_core_set_flag(4, "PIPE_FIX", 11 + 16)
                        sync("FIX_M", 0)

            with T.Vector() as sid:
                start_k = sid * 64
                T.copy(Init[b, h, start_k : start_k + 64, start_v : start_v + panel], state_fp32)
                if has_dt_bias:
                    T.copy(DTBias[h, :], dt_b[0, :])
                if has_a_log:
                    T.copy(ALog[h : h + 1], a_log_ub[:1])
                r0_start = T.cast(sid, "int64") * H_C
                o0_start = T.cast(1 - sid, "int64") * H_C
                n0_own = T.cast(T.max(T.min(T.cast(H_C, "int64"), L - r0_start), T.cast(0, "int64")), "int32")
                n0_other = T.cast(T.max(T.min(T.cast(H_C, "int64"), L - o0_start), T.cast(0, "int64")), "int32")
                if n0_own > 0:
                    T.copy(Q[b, r0_start : r0_start + n0_own, h, :], q_ub[:n0_own, :])
                    T.copy(K[b, r0_start : r0_start + n0_own, h, :], k_ub[:n0_own, :])
                    T.copy(V[b, r0_start : r0_start + n0_own, h, start_v : start_v + panel], v_ub[:n0_own, :])
                    T.copy(G[b, r0_start : r0_start + n0_own, h, :], g_ub[1, :n0_own, :])
                    T.copy(Beta[b, r0_start : r0_start + n0_own, h : h + 1], beta_ub[0, :n0_own, :1])
                if n0_other > 0:
                    T.copy(G[b, o0_start : o0_start + n0_other, h, :], g_ub[0, :n0_other, :])
                T.ascend_set_flag("MTE2_V", 1)

                T.ascend_wait_flag("MTE2_V", 1)
                pack_state_to_l1(state_fp32, nz_state, L1_h)

                for step in T.serial(nblocks + 1):
                    cur = (step + 1) % 2
                    nxt = step % 2
                    base = T.cast(step, "int64") * C
                    row_start = base + T.cast(sid, "int64") * H_C
                    other_start = base + T.cast(1 - sid, "int64") * H_C
                    n_own = T.cast(T.max(T.min(T.cast(H_C, "int64"), L - row_start), T.cast(0, "int64")), "int32")
                    n_other = T.cast(
                        T.max(T.min(T.cast(H_C, "int64"), L - other_start), T.cast(0, "int64")), "int32"
                    )
                    cur_base = T.cast(step - 1, "int64") * C
                    cur_row_start = cur_base + T.cast(sid, "int64") * H_C
                    cur_n_own = T.cast(
                        T.max(T.min(T.cast(H_C, "int64"), L - cur_row_start), T.cast(0, "int64")), "int32"
                    )

                    # Phase 1 (nxt): Gate activation + cumsum (on sid==1 steady full chunks,
                    # activate_other already ran in previous step's Window B!)
                    if step < nblocks:
                        if sid == 1 and step > 0 and base + C <= L:
                            if use_gate:
                                activate_own_only(g_ub, dt_b, a_log_ub, g_other, gk_last, nxt, g_ref)
                        else:
                            if step > 0:
                                T.ascend_wait_flag("MTE2_V", 1)
                            activate_other_and_own(
                                g_ub, q_ub, k_ub, v_ub, n_other, n_own, sid, dt_b, a_log_ub, g_other, gk_last, nxt, g_ref, beta_ub
                            )

                    # Phase 2 (nxt): Emit Score + W/QG/KG seeds -> IMMEDIATELY fill Cube Score window (Window A)
                    # with build_u_seed (~0.15 us) + async MTE2 prefetch + update_and_pack_state(cur) (0.262 us)!
                    if step < nblocks:
                        if step > 0:
                            T.ascend_wait_flag("MTE3_V", 0)
                            T.ascend_wait_flag("MTE3_V", 2)
                        build_score_and_seeds(
                            q_ub,
                            k_ub,
                            g_ub,
                            beta_ub,
                            sid,
                            nxt,
                            g_other,
                            g_ref,
                            gk_last,
                            nz_64x128,
                            nz_32a,
                            nz_s10a,
                            nz_w,
                            nz_qg,
                            nz_kg,
                            L1_score_a0,
                            L1_score_b0,
                            L1_score_a1,
                            L1_score_b1,
                            L1_score_a2,
                            L1_score_b2,
                            L1_w_seed,
                            L1_qg,
                            L1_kg,
                        )
                        if step > 0:
                            T.ascend_wait_flag("MTE3_V", 3)
                        build_u_seed(v_ub, beta_ub, nxt, nz_u, L1_u_seed)
                        if step + 1 < nblocks:
                            sync("V_MTE2", 1)
                            nxt_base = T.cast(step + 1, "int64") * C
                            nxt_r = nxt_base + T.cast(sid, "int64") * H_C
                            nxt_o = nxt_base + T.cast(1 - sid, "int64") * H_C
                            nxt_no = T.cast(T.max(T.min(T.cast(H_C, "int64"), L - nxt_r), T.cast(0, "int64")), "int32")
                            nxt_not = T.cast(T.max(T.min(T.cast(H_C, "int64"), L - nxt_o), T.cast(0, "int64")), "int32")
                            if nxt_no > 0:
                                T.copy(Q[b, nxt_r : nxt_r + nxt_no, h, :], q_ub[:nxt_no, :])
                                T.copy(K[b, nxt_r : nxt_r + nxt_no, h, :], k_ub[:nxt_no, :])
                                T.copy(V[b, nxt_r : nxt_r + nxt_no, h, start_v : start_v + panel], v_ub[:nxt_no, :])
                                T.copy(G[b, nxt_r : nxt_r + nxt_no, h, :], g_ub[1, :nxt_no, :])
                                T.copy(Beta[b, nxt_r : nxt_r + nxt_no, h : h + 1], beta_ub[cur, :nxt_no, :1])
                            if nxt_not > 0:
                                T.copy(G[b, nxt_o : nxt_o + nxt_not, h, :], g_ub[0, :nxt_not, :])
                            T.ascend_set_flag("MTE2_V", 1)

                    # Phase 2b (cur, TAIL CHUNK ONLY): full chunks wrote V_new directly L0C->L1_vnew via FIX_L0C_TO_L1!
                    if step > 0 and cur_base + C > L:
                        T.ascend_wait_flag("MTE3_V", 0)
                        T.ascend_cross_core_wait_flag(4, "PIPE_V", 14)
                        with T.SimdVF():
                            m32 = S.pset(32)
                            m16 = S.pset(16)
                            m16_64 = S.pset(16, "PAT_VL64")
                            z = S.vdup(T.float32(0), "float32", m32)
                            z_bf16 = S.vcvt(z, "bfloat16", m32, part=0)
                            for pair in T.serial(H_C // 2):
                                r0 = pair * 2
                                r1 = r0 + 1
                                v0_ok = S.vcmps(S.vdup(r0, "int32", m32), cur_n_own, m32, "lt")
                                v1_ok = S.vcmps(S.vdup(r1, "int32", m32), cur_n_own, m32, "lt")
                                if panel == 128:
                                    vn0_lo = S.vsel(S.vld(g_ub[0, r0, 0]), z, v0_ok)
                                    vn0_hi = S.vsel(S.vld(g_ub[0, r0, 64]), z, v0_ok)
                                    vn1_lo = S.vsel(S.vld(g_ub[0, r1, 0]), z, v1_ok)
                                    vn1_hi = S.vsel(S.vld(g_ub[0, r1, 64]), z, v1_ok)
                                    pack_bf16_128_pair(vn0_lo, vn0_hi, vn1_lo, vn1_hi, nz_32xp, r0, 33, m32, m16)
                                else:
                                    vn0_lo = S.vsel(S.vld(u_ub[r0, 0]), z, v0_ok)
                                    vn1_lo = S.vsel(S.vld(u_ub[r1, 0]), z, v1_ok)
                                    pack_bf16_64_pair(vn0_lo, vn1_lo, nz_32xp, r0, 33, m32, m16, m16_64, z_bf16)
                        sync("V_MTE3", 0)
                        T.dual_copy(nz_32xp[:32, :], L1_vnew)
                        T.ascend_cross_core_set_flag(4, "PIPE_MTE3", 7)
                        T.ascend_set_flag("MTE3_V", 0)

                    # Phase 2c (cur): Fused state_update + pack_state_to_l1 runs RIGHT INSIDE Window A
                    # (flag 12 is already ready from Step 1 Cube reorder; MTE3_V(2) already drained during build_u_seed!)
                    if step > 0:
                        T.ascend_wait_flag("MTE3_V", 2)
                        T.ascend_cross_core_wait_flag(4, "PIPE_V", 12)
                        if step < nblocks:
                            update_and_pack_state(
                                state_fp32, direct_ub, gk_last, cur, start_k, dec_ub, nz_state, L1_h, True
                            )
                        else:
                            update_and_pack_state(
                                state_fp32, direct_ub, gk_last, cur, start_k, dec_ub, nz_state, L1_h, False
                            )

                    # Phase 3 (nxt): Wait ONLY flag 8 (Score00/11, -0.206 us on AIV1!) -> Solve 16x16/32x32
                    # -> emit L1_solve_* (flag 2) -> fill Cube Solve1+2 window (Window B) with pack_aqk + pre-activate!
                    if step < nblocks:
                        T.ascend_cross_core_wait_flag(4, "PIPE_V", 8)
                        if step > 0:
                            T.ascend_wait_flag("MTE3_V", 4)
                            if sid == 0:
                                T.ascend_wait_flag("MTE3_V", 1)
                        solve_local_and_emit(
                            score_ub,
                            beta_ub,
                            sid,
                            nxt,
                            ai_diag,
                            ai_32,
                            ai_10,
                            nz_32x64,
                            solve_nz_a,
                            solve_nz_b,
                            L1_solve_a,
                            L1_solve_b,
                            L1_solve_c,
                            L1_akk_inv,
                        )
                        if sid == 0 or step > 0:
                            T.ascend_wait_flag("MTE3_V", 1)
                        pack_aqk_only(score_ub, sid, nxt, nz_32x64, L1_aqk)

                        # Step 4 reorder: on AIV1, fill remaining Cube Solve1+2 window (Window B) with next chunk's
                        # activate_other (or full activate_other_and_own when unfused)!
                        if sid == 1 and step + 1 < nblocks and base + 2 * C <= L:
                            T.ascend_wait_flag("MTE2_V", 1)
                            if use_gate:
                                activate_other_only(g_ub, dt_b, a_log_ub, g_other, beta_ub, cur)
                            else:
                                activate_other_and_own(
                                    g_ub,
                                    q_ub,
                                    k_ub,
                                    v_ub,
                                    H_C,
                                    H_C,
                                    sid,
                                    dt_b,
                                    a_log_ub,
                                    g_other,
                                    gk_last,
                                    cur,
                                    g_ref,
                                    beta_ub,
                                )

                    # Phase 4c (cur, TAIL CHUNK ONLY): full chunks were written directly L0C->GM by Cube!
                    if step > 0 and cur_base + C > L:
                        T.ascend_cross_core_wait_flag(4, "PIPE_V", 13)
                        with T.SimdVF():
                            m32 = S.pset(32)
                            m16 = S.pset(16)
                            for pair in T.serial(H_C // 2):
                                r0 = pair * 2
                                r1 = r0 + 1
                                if panel == 128:
                                    mo0 = S.vadd(
                                        S.vcvt(S.vld(g_ub[0, r0, 0]), "bfloat16", m32, part=0),
                                        S.vcvt(S.vld(g_ub[0, r1, 0]), "bfloat16", m32, part=1),
                                        m16,
                                    )
                                    mo1 = S.vadd(
                                        S.vcvt(S.vld(g_ub[0, r0, 64]), "bfloat16", m32, part=0),
                                        S.vcvt(S.vld(g_ub[0, r1, 64]), "bfloat16", m32, part=1),
                                        m16,
                                    )
                                    vo0, vo1 = S.vdintlv(mo0, mo1)
                                    S.vsts(y_ub[r0, 0], vo0, m16, "NORM_B16")
                                    S.vsts(y_ub[r1, 0], vo1, m16, "NORM_B16")
                                else:
                                    S.vsts(y_ub[r0, 0], S.vcvt(S.vld(u_ub[r0, 0]), "bfloat16", m32), m32, "PK_B32")
                                    S.vsts(y_ub[r1, 0], S.vcvt(S.vld(u_ub[r1, 0]), "bfloat16", m32), m32, "PK_B32")
                        sync("V_MTE3", 5)
                        if cur_n_own > 0:
                            T.copy(
                                y_ub[:cur_n_own, :],
                                Y[b, cur_row_start : cur_row_start + cur_n_own, h, start_v : start_v + panel],
                            )
                        sync("MTE3_V", 5)

                    # Phase 4d (nxt): AIV1 finishes L1_akk_inv[nxt, 32:64]; BOTH signal Prepare(nxt) ready!
                    if step < nblocks:
                        if sid == 1:
                            T.ascend_cross_core_wait_flag(4, "PIPE_V", 11)
                            T.ascend_wait_flag("MTE3_V", 1)
                            pack_akk_hi(ai_10, ai_32, nz_32x64, L1_akk_inv, nxt)
                        T.ascend_cross_core_set_flag(4, "PIPE_MTE3", 4)

                # Drain deferred MTE3_V events (0, 1, 3, 4) cleanly before epilogue
                T.ascend_wait_flag("MTE3_V", 0)
                T.ascend_wait_flag("MTE3_V", 1)
                T.ascend_wait_flag("MTE3_V", 3)
                T.ascend_wait_flag("MTE3_V", 4)
                sync("V_MTE3", 2)
                T.copy(state_fp32, Final[b, h, start_k : start_k + 64, start_v : start_v + panel])
                sync("MTE3_V", 2)

    return tilelang.compile(
        kda_wy_ring,
        target="ascend",
        pass_configs={
            tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True,
            "tl.enable_auto_schedule": False,
            "tl.disable_shared_memory_reuse": True,
        },
        out_idx=[8, 9],
    )


