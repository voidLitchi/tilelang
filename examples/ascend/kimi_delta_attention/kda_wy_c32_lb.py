# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Experimental Route 4 (v5): L2 Ring-Buffer Cross-AIC Load-Balanced C=32 WY (c32_fast v3 Engine).

Enabled via ``KDA_WY_MODE=c32_lb`` (preserves ``single`` v9, ``twostage`` v5,
0-workspace ``c32`` v5, and 0-workspace ``c32_fast`` v3 untouched).

v5 Pipeline Highlights (backporting c32_fast v3 into P=1 + P=2/P=4 coop):
  - P=1 full-wave / high-util-tail kernel upgraded to exact c32_fast v3 engine (0-WS):
      * 64-lane Batched L2Norm, algebraic gate folding, sign-flip recurrence (single +M),
        HF32 Merge+Crossbar, interleaved Merge1->Rec_c1(W+U)->Merge2->Rec_c1(rest),
        zero-gap L0A/L0B MTE1 overlap, double-buffered Q/K/G, 2-step-ahead V prefetch.
  - P=2 / P=4 cooperative L2 shared-prep kernels upgraded to c32_fast v3 engine:
      * 64-lane Batched L2Norm + algebraic gate folding + 2-row unrolled Prep_Part1.
      * Sign-flip recurrence (H_neg = -H_mid, Q_neg = -scale*Q_pos, K_neg_neg = -K_neg):
        single positive +M packed once into both NZ (L1_m_pos) and ND (WS_MA[:C]),
        eliminating 50% of pack_m Vector work and L1_m_neg.
      * Underflow-safe separate decay muls ((H + Upd) * prev_end) * cur_mid.
      * HF32 Merge1/Merge2 (configurable via KDA_C32_LB_HF32=1|0, default 1) with
        dual l0c_merge0/l0c_merge1 AND interleaved Merge1(end of k-1) -> Rec(k) U ->
        Merge2 -> Rec(k) V_new..O_intra, eliminating Merge1 FIX_MTE1 FIFO stall!
      * Zero-gap L0A/L0B MTE1 overlap in Rec(k) using dedicated l0a_q: overlaps
        Q_neg/K_neg_neg^T/+W with U, L1_h with U/Merge2, and A_qk/L1_vnew with V_new+O_inter.
      * Configurable Super-Macro-Step via KDA_C32_LB_MP2 (default 2 -> 256 tok; 4 -> 512 tok)
        and KDA_C32_LB_MP4 (default 1 -> 256 tok; 2 -> 512 tok).
  - Wave-optimal dispatch: rem <= 8 -> P=4; 9..16 -> P=2; >= 17 or rem == 0 -> P=1 (0-WS).
"""

from functools import lru_cache
import os

import tilelang
import tilelang.ascend.language as T
from tilelang.ascend.language import simd as S
from tilelang.layout import make_ascend_compact_nz_layout
import torch


_NUM_AICS = 32
_RING_SLOTS = 3
# Per-device reusable flat uint8 workspace (~5.44 - 21.75 MiB, fixed independent of T)
_WS_CACHE: dict[tuple[int, int], torch.Tensor] = {}


def _use_hf32() -> bool:
    return os.environ.get("KDA_C32_LB_HF32", "1").strip() not in ("0", "false", "False")


def _macro_pairs_for_p(P: int) -> int:
    if P == 2:
        val = int(os.environ.get("KDA_C32_LB_MP2", "4").strip() or "4")
        return val if val in (1, 2, 4) else 4
    val = int(os.environ.get("KDA_C32_LB_MP4", "2").strip() or "2")
    return val if val in (1, 2) else 2


def _get_l2_ring_workspace(device: torch.device, max_heads: int, P: int, macro_pairs: int):
    """Return typed L2-resident 3-slot ring buffer views (WS_QKW, WS_MA, WS_E)."""
    dev_idx = device.index if device.index is not None else torch.npu.current_device()
    chunks_per_macro = 2 * P * macro_pairs
    qkw_bytes = max_heads * _RING_SLOTS * chunks_per_macro * 96 * 128 * 2
    ma_bytes = max_heads * _RING_SLOTS * chunks_per_macro * 64 * 32 * 2
    e_bytes = max_heads * _RING_SLOTS * chunks_per_macro * 2 * 128 * 4

    def _align512(n: int) -> int:
        return (n + 511) & ~511

    off_ma = _align512(qkw_bytes)
    off_e = _align512(off_ma + ma_bytes)
    total_bytes = _align512(off_e + e_bytes)

    key = (dev_idx, total_bytes)
    buf = _WS_CACHE.get(key)
    if buf is None or buf.numel() < total_bytes:
        buf = torch.empty((total_bytes,), dtype=torch.uint8, device=device)
        _WS_CACHE[key] = buf

    ws_qkw = buf[:qkw_bytes].view(torch.bfloat16).view(max_heads, _RING_SLOTS, chunks_per_macro, 96, 128)
    ws_ma = buf[off_ma : off_ma + ma_bytes].view(torch.bfloat16).view(max_heads, _RING_SLOTS, chunks_per_macro, 64, 32)
    ws_e = buf[off_e : off_e + e_bytes].view(torch.float32).view(max_heads, _RING_SLOTS, 2, chunks_per_macro, 2, 64)
    return ws_qkw, ws_ma, ws_e


@T.macro
def _sigmoid_f32_fast(x, mask):
    one = S.vdup(T.float32(1), "float32", mask)
    nx = S.vmins(S.vneg(x, mask), T.float32(80.0), mask)
    return S.vdiv(one, S.vadds(S.vexp(nx, mask), T.float32(1), mask), mask, precision="ftz_true")


def _compile_wy_c32_full_offset_kernel(
    D,
    Vdim,
    dtype,
    scale,
    use_gate,
    lower_bound,
    has_a_log,
    has_dt_bias,
    beta_is_logit,
    use_hf32,
):
    """Exact c32_fast v3 P=1 0-workspace kernel with dynamic (head_offset, n_heads) for full waves."""
    assert D == 128 and Vdim == 128 and dtype == "bfloat16"
    C = 32
    panel = 128
    B = T.dynamic("B", "int64")
    L = T.dynamic("L", "int64")
    H = T.dynamic("H", "int64")
    head_offset = T.dynamic("head_offset", "int64")
    n_heads = T.dynamic("n_heads", "int32")

    shape = (B, L, H, D)
    output_shape = (B, L, H, Vdim)
    state_shape = (B, H, D, Vdim)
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
            16,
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
            0,
            0,
            True,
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
        ub_slot,
        b_slot,
        s3_slot,
        g_ref,
        e_mid_self,
        e_end_self,
        e_pack_out,
        e_ex_nz,
    ):
        if n_tok == C:
            with T.SimdVF():
                m32 = S.pset(32)
                m32_16 = S.pset(32, "PAT_VL16")
                z = S.vdup(T.float32(0), "float32", m32)
                if beta_is_logit:
                    lane = S.vci(0, "int32")
                    is_col0 = S.vcmps(S.vand(lane, S.vdup(7, "int32", m32), m32), 0, m32, "eq")
                    for b_blk in T.unroll(4):
                        bx = S.vsel(S.vld(beta_ub[b_slot, b_blk * 8, 0]), z, is_col0)
                        S.vsts(beta_ub[b_slot, b_blk * 8, 0], _sigmoid_f32_fast(bx, m32), m32, "NORM_B32")
                acc = S.alloc_local((2,), "float32")
                acc[0] = z
                acc[1] = z
                nx = S.alloc_local((4,), "float32")
                if use_gate:
                    lb_vec = S.vdup(T.float32(lower_bound), "float32", m32)
                    if has_a_log:
                        neg_a = S.vneg(S.vexp(S.vld(a_log_ub[0], "BRC_B32"), m32), m32)
                    if has_dt_bias:
                        db0 = S.vld(dt_b[0, 0])
                        db1 = S.vld(dt_b[0, 64])
                        if has_a_log:
                            ndb0 = S.vmul(db0, neg_a, m32)
                            ndb1 = S.vmul(db1, neg_a, m32)
                for pair in T.serial(8):
                    r0 = pair * 2
                    r1 = r0 + 1
                    g0a = S.vld(g_ub[ub_slot, r0, 0])
                    g0b = S.vld(g_ub[ub_slot, r0, 64])
                    g1a = S.vld(g_ub[ub_slot, r1, 0])
                    g1b = S.vld(g_ub[ub_slot, r1, 64])
                    if use_gate:
                        if has_dt_bias and has_a_log:
                            nx[0] = ndb0
                            nx[1] = ndb1
                            nx[2] = ndb0
                            nx[3] = ndb1
                            S.vmula(nx[0], g0a, neg_a, m32)
                            S.vmula(nx[1], g0b, neg_a, m32)
                            S.vmula(nx[2], g1a, neg_a, m32)
                            S.vmula(nx[3], g1b, neg_a, m32)
                            nx0a = S.vmins(nx[0], T.float32(80.0), m32)
                            nx0b = S.vmins(nx[1], T.float32(80.0), m32)
                            nx1a = S.vmins(nx[2], T.float32(80.0), m32)
                            nx1b = S.vmins(nx[3], T.float32(80.0), m32)
                        else:
                            if has_dt_bias:
                                g0a = S.vadd(g0a, db0, m32)
                                g0b = S.vadd(g0b, db1, m32)
                                g1a = S.vadd(g1a, db0, m32)
                                g1b = S.vadd(g1b, db1, m32)
                            if has_a_log:
                                nx0a = S.vmins(S.vmul(g0a, neg_a, m32), T.float32(80.0), m32)
                                nx0b = S.vmins(S.vmul(g0b, neg_a, m32), T.float32(80.0), m32)
                                nx1a = S.vmins(S.vmul(g1a, neg_a, m32), T.float32(80.0), m32)
                                nx1b = S.vmins(S.vmul(g1b, neg_a, m32), T.float32(80.0), m32)
                            else:
                                nx0a = S.vmins(S.vneg(g0a, m32), T.float32(80.0), m32)
                                nx0b = S.vmins(S.vneg(g0b, m32), T.float32(80.0), m32)
                                nx1a = S.vmins(S.vneg(g1a, m32), T.float32(80.0), m32)
                                nx1b = S.vmins(S.vneg(g1b, m32), T.float32(80.0), m32)
                        e0a = S.vadds(S.vexp(nx0a, m32), T.float32(1), m32)
                        e0b = S.vadds(S.vexp(nx0b, m32), T.float32(1), m32)
                        e1a = S.vadds(S.vexp(nx1a, m32), T.float32(1), m32)
                        e1b = S.vadds(S.vexp(nx1b, m32), T.float32(1), m32)
                        g0a = S.vdiv(lb_vec, e0a, m32, precision="ftz_true")
                        g0b = S.vdiv(lb_vec, e0b, m32, precision="ftz_true")
                        g1a = S.vdiv(lb_vec, e1a, m32, precision="ftz_true")
                        g1b = S.vdiv(lb_vec, e1b, m32, precision="ftz_true")
                    acc[0] = S.vadd(acc[0], g0a, m32)
                    acc[1] = S.vadd(acc[1], g0b, m32)
                    S.vsts(g_ub[ub_slot, r0, 0], acc[0], m32, "NORM_B32")
                    S.vsts(g_ub[ub_slot, r0, 64], acc[1], m32, "NORM_B32")
                    acc[0] = S.vadd(acc[0], g1a, m32)
                    acc[1] = S.vadd(acc[1], g1b, m32)
                    S.vsts(g_ub[ub_slot, r1, 0], acc[0], m32, "NORM_B32")
                    S.vsts(g_ub[ub_slot, r1, 64], acc[1], m32, "NORM_B32")
                gm0 = acc[0]
                gm1 = acc[1]
                S.vsts(g_ref[0, 0], gm0, m32, "NORM_B32")
                S.vsts(g_ref[0, 64], gm1, m32, "NORM_B32")
                em0 = clamp_exp_neg(gm0, m32)
                em1 = clamp_exp_neg(gm1, m32)
                for pair in T.serial(8, 16):
                    r0 = pair * 2
                    r1 = r0 + 1
                    g0a = S.vld(g_ub[ub_slot, r0, 0])
                    g0b = S.vld(g_ub[ub_slot, r0, 64])
                    g1a = S.vld(g_ub[ub_slot, r1, 0])
                    g1b = S.vld(g_ub[ub_slot, r1, 64])
                    if use_gate:
                        if has_dt_bias and has_a_log:
                            nx[0] = ndb0
                            nx[1] = ndb1
                            nx[2] = ndb0
                            nx[3] = ndb1
                            S.vmula(nx[0], g0a, neg_a, m32)
                            S.vmula(nx[1], g0b, neg_a, m32)
                            S.vmula(nx[2], g1a, neg_a, m32)
                            S.vmula(nx[3], g1b, neg_a, m32)
                            nx0a = S.vmins(nx[0], T.float32(80.0), m32)
                            nx0b = S.vmins(nx[1], T.float32(80.0), m32)
                            nx1a = S.vmins(nx[2], T.float32(80.0), m32)
                            nx1b = S.vmins(nx[3], T.float32(80.0), m32)
                        else:
                            if has_dt_bias:
                                g0a = S.vadd(g0a, db0, m32)
                                g0b = S.vadd(g0b, db1, m32)
                                g1a = S.vadd(g1a, db0, m32)
                                g1b = S.vadd(g1b, db1, m32)
                            if has_a_log:
                                nx0a = S.vmins(S.vmul(g0a, neg_a, m32), T.float32(80.0), m32)
                                nx0b = S.vmins(S.vmul(g0b, neg_a, m32), T.float32(80.0), m32)
                                nx1a = S.vmins(S.vmul(g1a, neg_a, m32), T.float32(80.0), m32)
                                nx1b = S.vmins(S.vmul(g1b, neg_a, m32), T.float32(80.0), m32)
                            else:
                                nx0a = S.vmins(S.vneg(g0a, m32), T.float32(80.0), m32)
                                nx0b = S.vmins(S.vneg(g0b, m32), T.float32(80.0), m32)
                                nx1a = S.vmins(S.vneg(g1a, m32), T.float32(80.0), m32)
                                nx1b = S.vmins(S.vneg(g1b, m32), T.float32(80.0), m32)
                        e0a = S.vadds(S.vexp(nx0a, m32), T.float32(1), m32)
                        e0b = S.vadds(S.vexp(nx0b, m32), T.float32(1), m32)
                        e1a = S.vadds(S.vexp(nx1a, m32), T.float32(1), m32)
                        e1b = S.vadds(S.vexp(nx1b, m32), T.float32(1), m32)
                        g0a = S.vdiv(lb_vec, e0a, m32, precision="ftz_true")
                        g0b = S.vdiv(lb_vec, e0b, m32, precision="ftz_true")
                        g1a = S.vdiv(lb_vec, e1a, m32, precision="ftz_true")
                        g1b = S.vdiv(lb_vec, e1b, m32, precision="ftz_true")
                    acc[0] = S.vadd(acc[0], g0a, m32)
                    acc[1] = S.vadd(acc[1], g0b, m32)
                    S.vsts(g_ub[ub_slot, r0, 0], acc[0], m32, "NORM_B32")
                    S.vsts(g_ub[ub_slot, r0, 64], acc[1], m32, "NORM_B32")
                    acc[0] = S.vadd(acc[0], g1a, m32)
                    acc[1] = S.vadd(acc[1], g1b, m32)
                    S.vsts(g_ub[ub_slot, r1, 0], acc[0], m32, "NORM_B32")
                    S.vsts(g_ub[ub_slot, r1, 64], acc[1], m32, "NORM_B32")
                ee0 = clamp_exp_neg(S.vsub(acc[0], gm0, m32), m32)
                ee1 = clamp_exp_neg(S.vsub(acc[1], gm1, m32), m32)
                if sid == 0:
                    S.vsts(e_mid_self[s3_slot, 0], em0, m32, "NORM_B32")
                    S.vsts(e_end_self[s3_slot, 0], ee0, m32, "NORM_B32")
                    S.vsts(e_pack_out[0, 0], em1, m32, "NORM_B32")
                    S.vsts(e_pack_out[4, 0], ee1, m32, "NORM_B32")
                else:
                    S.vsts(e_mid_self[s3_slot, 0], em1, m32, "NORM_B32")
                    S.vsts(e_end_self[s3_slot, 0], ee1, m32, "NORM_B32")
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
                            gv = S.vld(g_ub[ub_slot, i, j * 64])
                            if use_gate:
                                if has_dt_bias:
                                    gv = S.vadd(gv, S.vld(dt_b[0, j * 64]), m32)
                                if has_a_log:
                                    gv = S.vmul(gv, a_scale, m32)
                                gv = S.vmuls(_sigmoid_f32_fast(gv, m32), T.float32(lower_bound), m32)
                            acc[j] = S.vadd(acc[j], gv, m32)
                            S.vsts(g_ub[ub_slot, i, j * 64], acc[j], m32, "NORM_B32")
                        if beta_is_logit:
                            bv = _sigmoid_f32_fast(S.vld(beta_ub[b_slot, i, 0], "BRC_B32"), m32)
                            S.vsts(beta_ub[b_slot, i, 0], bv, m32_1, "NORM_B32", extent=8)
                    else:
                        for j in T.unroll(2):
                            S.vsts(g_ub[ub_slot, i, j * 64], acc[j], m32, "NORM_B32")
                        S.vsts(beta_ub[b_slot, i, 0], z, m32_1, "NORM_B32", extent=8)
                        S.vsts(q_ub[ub_slot, i, 0], z_b16, m16, "NORM_B16")
                        S.vsts(k_ub[ub_slot, i, 0], z_b16, m16, "NORM_B16")
                        S.vsts(v_tail_ub[i, 0], z_b16, m16, "NORM_B16")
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
                    S.vsts(e_mid_self[s3_slot, 0], em0, m32, "NORM_B32")
                    S.vsts(e_end_self[s3_slot, 0], ee0, m32, "NORM_B32")
                    S.vsts(e_pack_out[0, 0], em1, m32, "NORM_B32")
                    S.vsts(e_pack_out[4, 0], ee1, m32, "NORM_B32")
                else:
                    S.vsts(e_mid_self[s3_slot, 0], em1, m32, "NORM_B32")
                    S.vsts(e_end_self[s3_slot, 0], ee1, m32, "NORM_B32")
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
        ub_slot,
        s3_slot,
        g_ref,
        qk_inv_ub,
        e_ex_nz,
        nz_64x128,
        nz_32a,
        L1_score_a,
        L1_score_b,
        L1_e_ex,
        L1_v,
    ):
        with T.SimdVF():
            m32 = S.pset(32)
            m16 = S.pset(16)
            one = S.vdup(T.float32(1), "float32", m32)
            z = S.vdup(T.float32(0), "float32", m32)
            lane = S.vci(0, "int32")
            is_lo32 = S.vcmps(lane, 32, m32, "lt")
            gr_ev, gr_od = S.vld2(g_ref[0, 0], "DINTLV_B32")
            nrms = S.alloc_local((3,), "float32")
            nrms[0] = z
            for r in T.serial(C):
                q_raw = S.vld(q_ub[ub_slot, r, 0], "NORM_B16")
                q_ev = S.vcvt(q_raw, "float32", part=0)
                q_od = S.vcvt(q_raw, "float32", part=1)
                nrms[1] = S.vmul(q_ev, q_ev, m32)
                S.vmula(nrms[1], q_od, q_od, m32)
                k_raw = S.vld(k_ub[ub_slot, r, 0], "NORM_B16")
                k_ev = S.vcvt(k_raw, "float32", part=0)
                k_od = S.vcvt(k_raw, "float32", part=1)
                nrms[2] = S.vmul(k_ev, k_ev, m32)
                S.vmula(nrms[2], k_od, k_od, m32)
                nrms[0] = S.vsel(S.vdupv(S.vcadd(nrms[1], m32), m32), nrms[0], S.vcmps(lane, r, m32, "eq"))
                nrms[0] = S.vsel(S.vdupv(S.vcadd(nrms[2], m32), m32), nrms[0], S.vcmps(lane, C + r, m32, "eq"))
            num_vec = S.vsel(S.vdup(T.float32(-scale), "float32", m32), one, is_lo32)
            qk_inv_all = S.vdiv(
                num_vec, S.vsqrt(S.vadds(nrms[0], T.float32(1e-6), m32), m32), m32, precision="ftz_true"
            )
            S.vsts(qk_inv_ub[0], qk_inv_all, m32, "NORM_B32")
            S.mem_bar("VST_VLD")
            for r in T.serial(C):
                q_raw = S.vld(q_ub[ub_slot, r, 0], "NORM_B16")
                q_ev = S.vcvt(q_raw, "float32", part=0)
                q_od = S.vcvt(q_raw, "float32", part=1)
                k_raw = S.vld(k_ub[ub_slot, r, 0], "NORM_B16")
                k_ev = S.vcvt(k_raw, "float32", part=0)
                k_od = S.vcvt(k_raw, "float32", part=1)
                qi = S.vld(qk_inv_ub[r], "BRC_B32")
                ki = S.vld(qk_inv_ub[C + r], "BRC_B32")
                g_ev, g_od = S.vld2(g_ub[ub_slot, r, 0], "DINTLV_B32")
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
                pack_bf16_128_row_nz(
                    S.vmul(S.vmul(q_ev, qi, m32), ep_ev, m32),
                    S.vmul(S.vmul(q_od, qi, m32), ep_od, m32),
                    nz_64x128, r, 65, m32, m16,
                )
                k_ev = S.vmul(k_ev, ki, m32)
                k_od = S.vmul(k_od, ki, m32)
                pack_bf16_128_row_nz(S.vmul(k_ev, ep_ev, m32), S.vmul(k_od, ep_od, m32), nz_64x128, C + r, 65, m32, m16)
                pack_bf16_128_row_nz(
                    S.vneg(S.vmul(k_ev, en_ev, m32), m32),
                    S.vneg(S.vmul(k_od, en_od, m32), m32),
                    nz_32a, r, 33, m32, m16,
                )
        sync("V_MTE3", 0)
        T.copy(nz_64x128[:64, :], L1_score_a[s3_slot, sid, :, :])
        T.copy(nz_32a[:32, :], L1_score_b[s3_slot, sid, :, :])
        if sid == 0:
            T.copy(e_ex_nz[:16, :], L1_e_ex[ub_slot, 16:32, :])
        else:
            T.copy(e_ex_nz[:16, :], L1_e_ex[ub_slot, 0:16, :])
        T.ascend_cross_core_set_flag(4, "PIPE_MTE3", 0)
        T.ascend_set_flag("MTE3_V", 0)

        if n_tok > 0 and n_tok < C:
            T.ascend_wait_flag("MTE3_V", 0)
            with T.SimdVF():
                m16 = S.pset(16)
                for r in T.serial(C):
                    v_raw = S.vld(v_tail_ub[r, 0], "NORM_B16")
                    S.vsstb(v_raw, nz_32a[r, 0], 33 << 16, m16)
            sync("V_MTE3", 0)
            T.copy(nz_32a[:32, :], L1_v[s3_slot, sid, :, :])
            T.ascend_set_flag("MTE3_V", 0)

    @T.macro
    def solve_16x16_and_emit_merge(
        score_ub, beta_ub, sid, slot, ai_diag, merge_nz_a, merge_nz_b, merge_nz_c, L1_merge_a, L1_merge_b, L1_merge_c
    ):
        with T.SimdVF():
            m32 = S.pset(32)
            m32_32 = S.pset(32, "PAT_VL32")
            lane = S.vci(0, "int32")
            z = S.vdup(T.float32(0), "float32", m32)
            one = S.vdup(T.float32(1), "float32", m32)
            is_lo16 = S.vcmps(lane, 16, m32, "lt")
            is_lo32 = S.vcmps(lane, 32, m32, "lt")
            for r in T.serial(C):
                nbv = S.vneg(S.vld(beta_ub[slot, r, 0], "BRC_B32"), m32)
                row_a = S.vsel(S.vmul(S.vld(score_ub[C + r, 0]), nbv, m32), z, S.vcmps(lane, r, m32, "lt"))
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
                    S.vsstb(S.vsel(z, S.vselr(S.vld(score_ub[C + 16 + r, 0]), sh_m16), is_lo16), merge_nz_c[r, 0], 17 << 16, m32_32)
        sync("V_MTE3", 4)
        T.dual_copy(merge_nz_a[:16, :], L1_merge_a)
        T.dual_copy(merge_nz_b[:16, :], L1_merge_b)
        T.dual_copy(merge_nz_c[:16, :], L1_merge_c)
        T.ascend_cross_core_set_flag(4, "PIPE_MTE3", 2)
        T.ascend_set_flag("MTE3_V", 4)

    @T.macro
    def pack_aqk_32(score_ub, sid, slot, nz_aqk, L1_aqk):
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
    def pack_m_pos_only(ai_diag, ai_21, beta_ub, sid, b_slot, l1_slot, nz_m_pos, L1_m_pos):
        with T.SimdVF():
            m32 = S.pset(32)
            m16 = S.pset(16)
            m16_32 = S.pset(16, "PAT_VL32")
            lane = S.vci(0, "int32")
            z = S.vdup(T.float32(0), "float32", m32)
            z_bf16 = S.vcvt(z, "bfloat16", m32, part=0)
            is_lo16 = S.vcmps(lane, 16, m32, "lt")
            sh_p16 = S.vadd(lane, S.vdup(16, "int32", m32), m32)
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
            for pair in T.serial(8):
                r0 = pair * 2
                r1 = r0 + 1
                v0 = S.vmul(S.vsel(S.vld(ai_diag[r0, 0]), z, is_lo16), b_vec, m32)
                v1 = S.vmul(S.vsel(S.vld(ai_diag[r1, 0]), z, is_lo16), b_vec, m32)
                pack_bf16_32_pair(v0, v1, nz_m_pos, r0, 33, m32, m16, m16_32, z_bf16)
            if sid == 0:
                for pair in T.serial(8):
                    r0 = pair * 2
                    r1 = r0 + 1
                    v0 = S.vmul(S.vsel(S.vld(ai_21[r0, 0]), S.vld(ai_diag[r0, 0]), is_lo16), b_vec, m32)
                    v1 = S.vmul(S.vsel(S.vld(ai_21[r1, 0]), S.vld(ai_diag[r1, 0]), is_lo16), b_vec, m32)
                    pack_bf16_32_pair(v0, v1, nz_m_pos, 16 + r0, 33, m32, m16, m16_32, z_bf16)
            else:
                for pair in T.serial(8):
                    r0 = pair * 2
                    r1 = r0 + 1
                    a0 = S.vselr(S.vld(ai_21[r0, 0]), sh_p16)
                    a1 = S.vselr(S.vld(ai_21[r1, 0]), sh_p16)
                    v0 = S.vmul(S.vsel(a0, S.vld(ai_diag[r0, 0]), is_lo16), b_vec, m32)
                    v1 = S.vmul(S.vsel(a1, S.vld(ai_diag[r1, 0]), is_lo16), b_vec, m32)
                    pack_bf16_32_pair(v0, v1, nz_m_pos, 16 + r0, 33, m32, m16, m16_32, z_bf16)
        sync("V_MTE3", 3)
        T.copy(nz_m_pos[:32, :], L1_m_pos[l1_slot, sid, :, :])
        T.ascend_cross_core_set_flag(4, "PIPE_MTE3", 4)
        T.ascend_set_flag("MTE3_V", 3)

    @T.macro
    def advance_init_state(state_fp32, mid_buf, mid_row, end_buf, end_row, prev_end, comb_dec, nz_state, L1_h):
        with T.SimdVF():
            m32 = S.pset(32)
            m16 = S.pset(16)
            S.vsts(comb_dec[0], S.vneg(S.vld(mid_buf[mid_row, 0]), m32), m32, "NORM_B32")
            S.vsts(prev_end[0, 0], S.vld(end_buf[end_row, 0]), m32, "NORM_B32")
            S.mem_bar("VST_VLD")
            for pair in T.serial(32):
                r0 = pair * 2
                r1 = r0 + 1
                md0 = S.vld(comb_dec[r0], "BRC_B32")
                md1 = S.vld(comb_dec[r1], "BRC_B32")
                s0_lo = S.vmul(S.vld(state_fp32[r0, 0]), md0, m32)
                s0_hi = S.vmul(S.vld(state_fp32[r0, 64]), md0, m32)
                s1_lo = S.vmul(S.vld(state_fp32[r1, 0]), md1, m32)
                s1_hi = S.vmul(S.vld(state_fp32[r1, 64]), md1, m32)
                S.vsts(state_fp32[r0, 0], s0_lo, m32, "NORM_B32")
                S.vsts(state_fp32[r0, 64], s0_hi, m32, "NORM_B32")
                S.vsts(state_fp32[r1, 0], s1_lo, m32, "NORM_B32")
                S.vsts(state_fp32[r1, 64], s1_hi, m32, "NORM_B32")
                pack_bf16_128_pair(s0_lo, s0_hi, s1_lo, s1_hi, nz_state, r0, 65, m32, m16)
        sync("V_MTE3", 2)
        T.dual_copy(nz_state[:64, :], L1_h)
        T.ascend_cross_core_set_flag(4, "PIPE_MTE3", 6)
        T.ascend_set_flag("MTE3_V", 2)

    @T.macro
    def advance_mid_state(state_fp32, direct_ub, prev_end, mid_buf, mid_row, end_buf, end_row, nz_state, L1_h):
        with T.SimdVF():
            m32 = S.pset(32)
            m16 = S.pset(16)
            for pair in T.serial(32):
                r0 = pair * 2
                r1 = r0 + 1
                fe0 = S.vld(prev_end[0, r0], "BRC_B32")
                fe1 = S.vld(prev_end[0, r1], "BRC_B32")
                md0 = S.vld(mid_buf[mid_row, r0], "BRC_B32")
                md1 = S.vld(mid_buf[mid_row, r1], "BRC_B32")
                s0_lo = S.vmul(S.vmul(S.vadd(S.vld(state_fp32[r0, 0]), S.vld(direct_ub[r0, 0]), m32), fe0, m32), md0, m32)
                s0_hi = S.vmul(S.vmul(S.vadd(S.vld(state_fp32[r0, 64]), S.vld(direct_ub[r0, 64]), m32), fe0, m32), md0, m32)
                s1_lo = S.vmul(S.vmul(S.vadd(S.vld(state_fp32[r1, 0]), S.vld(direct_ub[r1, 0]), m32), fe1, m32), md1, m32)
                s1_hi = S.vmul(S.vmul(S.vadd(S.vld(state_fp32[r1, 64]), S.vld(direct_ub[r1, 64]), m32), fe1, m32), md1, m32)
                S.vsts(state_fp32[r0, 0], s0_lo, m32, "NORM_B32")
                S.vsts(state_fp32[r0, 64], s0_hi, m32, "NORM_B32")
                S.vsts(state_fp32[r1, 0], s1_lo, m32, "NORM_B32")
                S.vsts(state_fp32[r1, 64], s1_hi, m32, "NORM_B32")
                pack_bf16_128_pair(s0_lo, s0_hi, s1_lo, s1_hi, nz_state, r0, 65, m32, m16)
            S.vsts(prev_end[0, 0], S.vld(end_buf[end_row, 0]), m32, "NORM_B32")
            S.mem_bar("VST_VLD")
        sync("V_MTE3", 2)
        T.dual_copy(nz_state[:64, :], L1_h)
        T.ascend_cross_core_set_flag(4, "PIPE_MTE3", 6)
        T.ascend_set_flag("MTE3_V", 2)

    @T.macro
    def drain_final_state(state_fp32, direct_ub, prev_end, comb_dec):
        with T.SimdVF():
            m32 = S.pset(32)
            S.vsts(comb_dec[0], S.vneg(S.vld(prev_end[0, 0]), m32), m32, "NORM_B32")
            S.mem_bar("VST_VLD")
            for pair in T.serial(32):
                r0 = pair * 2
                r1 = r0 + 1
                fe0 = S.vld(comb_dec[r0], "BRC_B32")
                fe1 = S.vld(comb_dec[r1], "BRC_B32")
                S.vsts(state_fp32[r0, 0], S.vmul(S.vadd(S.vld(state_fp32[r0, 0]), S.vld(direct_ub[r0, 0]), m32), fe0, m32), m32, "NORM_B32")
                S.vsts(state_fp32[r0, 64], S.vmul(S.vadd(S.vld(state_fp32[r0, 64]), S.vld(direct_ub[r0, 64]), m32), fe0, m32), m32, "NORM_B32")
                S.vsts(state_fp32[r1, 0], S.vmul(S.vadd(S.vld(state_fp32[r1, 0]), S.vld(direct_ub[r1, 0]), m32), fe1, m32), m32, "NORM_B32")
                S.vsts(state_fp32[r1, 64], S.vmul(S.vadd(S.vld(state_fp32[r1, 64]), S.vld(direct_ub[r1, 64]), m32), fe1, m32), m32, "NORM_B32")

    @T.macro
    def tail_zero_vnew_and_send(u_tail_ub, cur_n_own, nz_32a, L1_vnew):
        T.ascend_wait_flag("MTE3_V", 0)
        T.ascend_cross_core_wait_flag(4, "PIPE_V", 14)
        with T.SimdVF():
            m32 = S.pset(32)
            m16 = S.pset(16)
            z = S.vdup(T.float32(0), "float32", m32)
            for pair in T.serial(8):
                r0 = pair * 2
                r1 = r0 + 1
                v0_ok = S.vcmps(S.vdup(r0, "int32", m32), cur_n_own, m32, "lt")
                v1_ok = S.vcmps(S.vdup(r1, "int32", m32), cur_n_own, m32, "lt")
                pack_bf16_128_pair(
                    S.vsel(S.vld(u_tail_ub[r0, 0]), z, v0_ok),
                    S.vsel(S.vld(u_tail_ub[r0, 64]), z, v0_ok),
                    S.vsel(S.vld(u_tail_ub[r1, 0]), z, v1_ok),
                    S.vsel(S.vld(u_tail_ub[r1, 64]), z, v1_ok),
                    nz_32a, r0, 33, m32, m16,
                )
        sync("V_MTE3", 0)
        T.dual_copy(nz_32a[:16, :], L1_vnew)
        T.ascend_cross_core_set_flag(4, "PIPE_MTE3", 7)
        T.ascend_set_flag("MTE3_V", 0)

    @T.macro
    def tail_write_y(u_tail_ub, y_tail_ub, cur_n_own, Y, b, cur_row_start, h):
        T.ascend_cross_core_wait_flag(4, "PIPE_V", 13)
        with T.SimdVF():
            m32 = S.pset(32)
            m16 = S.pset(16)
            for pair in T.serial(8):
                r0 = pair * 2
                r1 = r0 + 1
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
        sync("V_MTE3", 6)
        if cur_n_own > 0:
            T.copy(y_tail_ub[:cur_n_own, :], Y[b, cur_row_start : cur_row_start + cur_n_own, h, :])
        sync("MTE3_V", 6)

    @T.macro
    def cube_run_c32_part1_wu(
        s3, s2, sub, L1_v, L1_m_pos, L1_score_a, L1_score_b, L1_w,
        l0a_32x32, l0a_q, l0a_128x32, l0b_wu, l0c_w, l0c_32p_a,
    ):
        T.copy(L1_m_pos[s2, sub, :, :], l0a_32x32)
        T.copy(L1_score_a[s3, sub, C : 2 * C, :], l0b_wu, transpose=True)
        T.ascend_wait_flag("FIX_M", 1)
        sync("MTE1_M", 0)
        T.gemm(l0a_32x32, l0b_wu, l0c_w, transpose_B=True, clear_accum=True, unit_flag_ctrl=3)
        l0c_to_l1_bf16(L1_w, l0c_w, C, D, unit_flag=3)
        T.ascend_set_flag("FIX_MTE1", 0)
        T.ascend_set_flag("FIX_M", 1)
        T.copy(L1_score_a[s3, sub, :C, :], l0a_q)
        T.copy(L1_score_b[s3, sub, :, :], l0a_128x32, transpose=True)
        sync("M_MTE1", 0)

        T.copy(L1_v[s3, sub, :, :], l0b_wu, transpose=True)
        if sub == 1:
            if s3 == 0:
                T.ascend_set_flag("MTE1_MTE2", 0)
            elif s3 == 1:
                T.ascend_set_flag("MTE1_MTE2", 1)
            else:
                T.ascend_set_flag("MTE1_MTE2", 2)
        T.ascend_wait_flag("FIX_M", 2)
        sync("MTE1_M", 0)
        T.gemm(l0a_32x32, l0b_wu, l0c_32p_a, transpose_B=True, clear_accum=True)
        T.ascend_set_flag("M_MTE1", 1)

    @T.macro
    def cube_run_c32_part2_rec(
        s3, s2, sub, c_base, b, h, Y,
        L1_w, L1_h, L1_vnew, L1_aqk,
        l0a_32x32, l0a_64x128, l0a_q, l0a_128x32, l0b_wu, l0b_h,
        l0c_32p_a, l0c_32p_b, l0c_upd, direct_ub, u_tail_ub,
    ):
        pair_wait("PIPE_MTE1", 6)
        T.copy(L1_h, l0b_h, transpose=True)
        T.ascend_wait_flag("FIX_MTE1", 0)
        T.copy(L1_w, l0a_64x128[:C, :])
        sync("MTE1_M", 0)
        T.gemm(l0a_64x128[:C, :], l0b_h, l0c_32p_a, transpose_B=True, clear_accum=False, unit_flag_ctrl=3)
        if c_base + C <= L:
            l0c_to_l1_bf16(L1_vnew, l0c_32p_a, C, panel, unit_flag=3)
            T.ascend_set_flag("FIX_MTE1", 1)
        else:
            T.dual_copy(l0c_32p_a, u_tail_ub, unit_flag_ctrl=3)
            pair_set("PIPE_FIX", 14)
        T.ascend_set_flag("FIX_M", 2)

        T.ascend_wait_flag("FIX_M", 3)
        T.gemm(l0a_q, l0b_h, l0c_32p_b, transpose_B=True, clear_accum=True)

        T.ascend_wait_flag("M_MTE1", 1)
        T.copy(L1_aqk[s2, sub, :, :], l0a_32x32)
        if c_base + C <= L:
            T.ascend_wait_flag("FIX_MTE1", 1)
        else:
            pair_wait("PIPE_MTE1", 7)
        T.copy(L1_vnew, l0b_wu, transpose=True)
        T.ascend_wait_flag("FIX_M", 4)
        sync("MTE1_M", 0)

        T.gemm(l0a_128x32, l0b_wu, l0c_upd, transpose_B=True, clear_accum=True, unit_flag_ctrl=3)
        T.dual_copy(l0c_upd, direct_ub, unit_flag_ctrl=3)
        pair_set("PIPE_FIX", 12)
        T.ascend_set_flag("FIX_M", 4)

        T.gemm(l0a_32x32, l0b_wu, l0c_32p_b, transpose_B=True, clear_accum=False, unit_flag_ctrl=3)
        sync("M_MTE1", 0)
        if c_base + C <= L:
            T.copy(l0c_32p_b, Y[b, c_base : c_base + C, h, :], unit_flag_ctrl=3)
        else:
            T.dual_copy(l0c_32p_b, u_tail_ub, unit_flag_ctrl=3)
            pair_set("PIPE_FIX", 13)
        T.ascend_set_flag("FIX_M", 3)

    @T.prim_func
    def kda_wy_c32_full_kernel(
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
        head_offset: T.int64,
        n_heads: T.int32,
    ):
        with T.Kernel(n_heads) as bid:
            gh = head_offset + T.cast(bid, "int64")
            b = gh // H
            h = gh % H

            state_fp32 = T.alloc_shared((64, panel), "float32")
            direct_ub = T.alloc_shared((64, panel), "float32")
            g_ub = T.alloc_shared((2, C, D), "float32")
            q_ub = T.alloc_shared((2, C, D), dtype)
            k_ub = T.alloc_shared((2, C, D), dtype)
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
            beta_ub = T.alloc_shared((4, C, 8), "float32")
            g_ref = T.alloc_shared((1, D), "float32")
            qk_inv_ub = T.alloc_shared((64,), "float32")
            comb_dec = T.alloc_shared((64,), "float32")
            e_mid_self = T.alloc_shared((3, 64), "float32")
            e_end_self = T.alloc_shared((3, 64), "float32")
            e_pack_out = T.alloc_shared((12, 16), "float32")
            e_ex_nz = T.alloc_shared((17, 16), "float32")
            e_pack_in = T.alloc_shared((3, 16, 16), "float32")
            e_pack_in_rows = T.view(e_pack_in, shape=(12, 64), dtype="float32")
            prev_end = T.alloc_shared((1, 64), "float32")
            dt_b = T.alloc_shared((1, D), "float32") if has_dt_bias else g_ref
            a_log_ub = T.alloc_shared((8,), "float32") if has_a_log else g_ref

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
                }
            )

            L1_score_a = T.alloc_l1((3, 2, 64, D), dtype)
            L1_score_b = T.alloc_l1((3, 2, C, D), dtype)
            L1_v = T.alloc_l1((3, 2, C, panel), dtype)
            L1_m_pos = T.alloc_l1((2, 2, C, C), dtype)
            L1_aqk = T.alloc_l1((2, 2, C, C), dtype)
            L1_merge_a = T.alloc_l1((C, C), "float32")
            L1_merge_b = T.alloc_l1((C, C), "float32")
            L1_merge_c = T.alloc_l1((C, C), "float32")
            L1_eye = T.alloc_l1((16, 16), "float32")
            L1_e_ex = T.alloc_l1((2, 32, 16), "float32")
            L1_w = T.alloc_l1((C, D), dtype)
            L1_vnew = T.alloc_l1((C, panel), dtype)
            L1_h = T.alloc_l1((D, panel), dtype)

            l0a_64x128 = T.alloc_l0a((64, D), dtype)
            l0a_q = T.alloc_l0a((C, D), dtype)
            l0a_32x32 = T.alloc_l0a((C, C), dtype)
            l0a_128x32 = T.alloc_l0a((D, C), dtype)
            l0a_merge = T.alloc_l0a((C, C), "float32")
            l0a_e = T.alloc_l0a((32, 16), "float32")
            l0b_h = T.alloc_l0b((panel, D), dtype)
            l0b_score = T.alloc_l0b((C, D), dtype)
            l0b_wu = T.alloc_l0b((128, C), dtype)
            l0b_merge = T.alloc_l0b((C, C), "float32")
            l0b_e = T.alloc_l0b((16, 16), "float32")
            l0c_score0 = T.alloc_l0c((64, C), "float32")
            l0c_score1 = T.alloc_l0c((64, C), "float32")
            l0c_merge0 = T.alloc_l0c((C, C), "float32")
            l0c_merge1 = T.alloc_l0c((C, C), "float32")
            l0c_e = T.alloc_l0c((32, 16), "float32")
            l0c_w = T.alloc_l0c((C, D), "float32")
            l0c_32p_a = T.alloc_l0c((C, panel), "float32")
            l0c_32p_b = T.alloc_l0c((C, panel), "float32")
            l0c_upd = T.alloc_l0c((D, panel), "float32")

            n32 = T.cast((L + C - 1) // C, "int32")
            npairs = (n32 + 1) // 2

            with T.Cube():
                if use_hf32:
                    T.set_hf32_mode("nearest_even")
                else:
                    T.set_hf32_mode(None)
                T.ascend_cross_core_wait_flag(4, "PIPE_MTE1", 1)
                T.copy(L1_eye, l0b_e, transpose=True)

                T.ascend_set_flag("FIX_M", 1)
                T.ascend_set_flag("FIX_M", 2)
                T.ascend_set_flag("FIX_M", 3)
                T.ascend_set_flag("FIX_M", 4)
                T.ascend_set_flag("FIX_M", 5)
                T.ascend_set_flag("FIX_M", 6)
                T.ascend_set_flag("FIX_M", 7)
                T.ascend_set_flag("MTE1_MTE2", 0)
                T.ascend_set_flag("MTE1_MTE2", 1)
                T.ascend_set_flag("MTE1_MTE2", 2)

                for step in T.serial(npairs + 2):
                    p_prep = step
                    p_sol = step - 1
                    p_rec = step - 2
                    s3_prep = p_prep % 3
                    s3_rec = (step + 1) % 3
                    s2_rec = p_rec % 2
                    c0_idx = p_rec * 2
                    c1_idx = c0_idx + 1
                    c0_base = T.cast(c0_idx, "int64") * C
                    c1_base = T.cast(c1_idx, "int64") * C

                    if p_prep < npairs:
                        if s3_prep == 0:
                            T.ascend_wait_flag("MTE1_MTE2", 0)
                        elif s3_prep == 1:
                            T.ascend_wait_flag("MTE1_MTE2", 1)
                        else:
                            T.ascend_wait_flag("MTE1_MTE2", 2)
                        nv0 = T.cast(p_prep * 2, "int64") * C
                        nv1 = nv0 + C
                        if nv0 + C <= L:
                            T.copy(V[b, nv0 : nv0 + C, h, :], L1_v[s3_prep, 0, :, :])
                        if nv1 + C <= L:
                            T.copy(V[b, nv1 : nv1 + C, h, :], L1_v[s3_prep, 1, :, :])
                        if s3_prep == 0:
                            T.ascend_set_flag("MTE2_MTE1", 0)
                        elif s3_prep == 1:
                            T.ascend_set_flag("MTE2_MTE1", 1)
                        else:
                            T.ascend_set_flag("MTE2_MTE1", 2)

                    if p_rec >= 0:
                        if s3_rec == 0:
                            T.ascend_wait_flag("MTE2_MTE1", 0)
                        elif s3_rec == 1:
                            T.ascend_wait_flag("MTE2_MTE1", 1)
                        else:
                            T.ascend_wait_flag("MTE2_MTE1", 2)
                        pair_wait("PIPE_MTE1", 4)
                        cube_run_c32_part1_wu(
                            s3_rec, s2_rec, 0, L1_v, L1_m_pos, L1_score_a, L1_score_b, L1_w,
                            l0a_32x32, l0a_q, l0a_128x32, l0b_wu, l0c_w, l0c_32p_a,
                        )
                        cube_run_c32_part2_rec(
                            s3_rec, s2_rec, 0, c0_base, b, h, Y,
                            L1_w, L1_h, L1_vnew, L1_aqk,
                            l0a_32x32, l0a_64x128, l0a_q, l0a_128x32, l0b_wu, l0b_h,
                            l0c_32p_a, l0c_32p_b, l0c_upd, direct_ub, u_tail_ub,
                        )

                    if p_sol >= 0 and p_sol < npairs:
                        T.ascend_wait_flag("FIX_M", 5)
                        pair_wait("PIPE_MTE1", 2)
                        T.copy(L1_merge_a, l0a_merge)
                        T.copy(L1_merge_c, l0b_merge, transpose=True)
                        sync("MTE1_M", 0)
                        T.gemm(l0a_merge, l0b_merge, l0c_merge0, transpose_B=True, clear_accum=True, unit_flag_ctrl=3)
                        l0c_to_l1_fp32(L1_merge_a, l0c_merge0, C, C, unit_flag=3)
                        T.ascend_set_flag("FIX_MTE1", 2)
                        T.ascend_set_flag("M_MTE1", 2)

                    if p_rec >= 0:
                        if c1_idx < n32:
                            cube_run_c32_part1_wu(
                                s3_rec, s2_rec, 1, L1_v, L1_m_pos, L1_score_a, L1_score_b, L1_w,
                                l0a_32x32, l0a_q, l0a_128x32, l0b_wu, l0c_w, l0c_32p_a,
                            )
                        else:
                            if s3_rec == 0:
                                T.ascend_set_flag("MTE1_MTE2", 0)
                            elif s3_rec == 1:
                                T.ascend_set_flag("MTE1_MTE2", 1)
                            else:
                                T.ascend_set_flag("MTE1_MTE2", 2)

                    if p_sol >= 0 and p_sol < npairs:
                        T.ascend_wait_flag("M_MTE1", 2)
                        T.copy(L1_merge_b, l0b_merge, transpose=True)
                        T.ascend_wait_flag("FIX_MTE1", 2)
                        T.copy(L1_merge_a, l0a_merge)
                        sync("MTE1_M", 0)
                        T.gemm(l0a_merge, l0b_merge, l0c_merge1, transpose_B=True, clear_accum=True, unit_flag_ctrl=3)
                        T.dual_copy(l0c_merge1, ai_21, unit_flag_ctrl=3)
                        pair_set("PIPE_FIX", 11)
                        T.ascend_set_flag("FIX_M", 5)
                        if not (p_rec >= 0 and c1_idx < n32):
                            sync("M_MTE1", 0)

                    if p_rec >= 0 and c1_idx < n32:
                        cube_run_c32_part2_rec(
                            s3_rec, s2_rec, 1, c1_base, b, h, Y,
                            L1_w, L1_h, L1_vnew, L1_aqk,
                            l0a_32x32, l0a_64x128, l0a_q, l0a_128x32, l0b_wu, l0b_h,
                            l0c_32p_a, l0c_32p_b, l0c_upd, direct_ub, u_tail_ub,
                        )

                    if p_prep < npairs:
                        T.ascend_wait_flag("FIX_M", 6)
                        T.ascend_cross_core_wait_flag(4, "PIPE_MTE1", 0)
                        T.copy(L1_score_a[s3_prep, 0, :, :], l0a_64x128)
                        T.copy(L1_score_b[s3_prep, 0, :, :], l0b_score)
                        sync("MTE1_M", 0)
                        T.gemm(l0a_64x128, l0b_score, l0c_score0, transpose_B=True, clear_accum=True, unit_flag_ctrl=3)
                        T.copy(l0c_score0, score_ub[:64, :], sub_blockid=0, unit_flag_ctrl=3)
                        T.ascend_cross_core_set_flag(4, "PIPE_FIX", 8)
                        sync("M_MTE1", 0)

                        T.ascend_cross_core_wait_flag(4, "PIPE_MTE1", 0 + 16)
                        T.copy(L1_score_a[s3_prep, 1, :, :], l0a_64x128)
                        T.copy(L1_score_b[s3_prep, 1, :, :], l0b_score)
                        sync("MTE1_M", 0)
                        T.gemm(l0a_64x128, l0b_score, l0c_score1, transpose_B=True, clear_accum=True, unit_flag_ctrl=3)
                        T.copy(l0c_score1, score_ub[:64, :], sub_blockid=1, unit_flag_ctrl=3)
                        T.ascend_cross_core_set_flag(4, "PIPE_FIX", 8 + 16)
                        T.ascend_set_flag("FIX_M", 6)
                        sync("M_MTE1", 0)

                        T.ascend_wait_flag("FIX_M", 7)
                        T.copy(L1_e_ex[p_prep % 2, :, :], l0a_e)
                        sync("MTE1_M", 0)
                        T.gemm(l0a_e, l0b_e, l0c_e, transpose_B=True, clear_accum=True, unit_flag_ctrl=3)
                        T.dual_copy(l0c_e, e_pack_in[s3_prep, :, :], unit_flag_ctrl=3)
                        T.ascend_set_flag("FIX_M", 7)
                        sync("M_MTE1", 0)

                T.ascend_wait_flag("FIX_M", 1)
                T.ascend_wait_flag("FIX_M", 2)
                T.ascend_wait_flag("FIX_M", 3)
                T.ascend_wait_flag("FIX_M", 4)
                T.ascend_wait_flag("FIX_M", 5)
                T.ascend_wait_flag("FIX_M", 6)
                T.ascend_wait_flag("FIX_M", 7)
                T.ascend_wait_flag("MTE1_MTE2", 0)
                T.ascend_wait_flag("MTE1_MTE2", 1)
                T.ascend_wait_flag("MTE1_MTE2", 2)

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
                T.copy(Init[b, h, start_k : start_k + 64, :], state_fp32)
                if has_dt_bias:
                    T.copy(DTBias[h, :], dt_b[0, :])
                if has_a_log:
                    T.copy(ALog[h : h + 1], a_log_ub[:1])
                r0_start = T.cast(sid, "int64") * C
                n0 = T.cast(T.max(T.min(T.cast(C, "int64"), L - r0_start), T.cast(0, "int64")), "int32")
                if n0 > 0:
                    T.copy(Q[b, r0_start : r0_start + n0, h, :], q_ub[0, :n0, :])
                    T.copy(K[b, r0_start : r0_start + n0, h, :], k_ub[0, :n0, :])
                    T.copy(G[b, r0_start : r0_start + n0, h, :], g_ub[0, :n0, :])
                    T.copy(Beta[b, r0_start : r0_start + n0, h : h + 1], beta_ub[0, :n0, :1])
                    if n0 < C:
                        T.copy(V[b, r0_start : r0_start + n0, h, :], v_tail_ub[:n0, :])
                T.ascend_set_flag("MTE2_V", 0)
                if npairs > 1:
                    r1_start = T.cast(2 + sid, "int64") * C
                    n1 = T.cast(T.max(T.min(T.cast(C, "int64"), L - r1_start), T.cast(0, "int64")), "int32")
                    if n1 > 0:
                        T.copy(Q[b, r1_start : r1_start + n1, h, :], q_ub[1, :n1, :])
                        T.copy(K[b, r1_start : r1_start + n1, h, :], k_ub[1, :n1, :])
                        T.copy(G[b, r1_start : r1_start + n1, h, :], g_ub[1, :n1, :])
                        T.copy(Beta[b, r1_start : r1_start + n1, h : h + 1], beta_ub[1, :n1, :1])
                        if n1 < C:
                            T.copy(V[b, r1_start : r1_start + n1, h, :], v_tail_ub[:n1, :])
                    T.ascend_set_flag("MTE2_V", 1)

                for step in T.serial(npairs + 2):
                    p_prep = step
                    p_sol = step - 1
                    p_rec = step - 2
                    s3_prep = p_prep % 3
                    s3_sol = (step + 2) % 3
                    s3_rec = (step + 1) % 3
                    s2_sol = p_sol % 2
                    ub_prep = p_prep % 2
                    b_prep = p_prep % 4
                    b_sol = p_sol % 4
                    b_nxt2 = (p_prep + 2) % 4
                    c0_idx = p_rec * 2
                    c1_idx = c0_idx + 1
                    c0_base = T.cast(c0_idx, "int64") * C
                    c1_base = T.cast(c1_idx, "int64") * C
                    my_base = T.cast(p_prep * 2 + sid, "int64") * C
                    my_ntok = T.cast(T.max(T.min(T.cast(C, "int64"), L - my_base), T.cast(0, "int64")), "int32")

                    if p_sol >= 0 and p_sol < npairs:
                        T.ascend_cross_core_wait_flag(4, "PIPE_V", 8)
                        if p_sol > 0:
                            T.ascend_wait_flag("MTE3_V", 4)
                        solve_16x16_and_emit_merge(
                            score_ub, beta_ub, sid, b_sol, ai_diag,
                            merge_nz_a, merge_nz_b, merge_nz_c, L1_merge_a, L1_merge_b, L1_merge_c,
                        )
                        if p_sol > 0:
                            T.ascend_wait_flag("MTE3_V", 1)
                        pack_aqk_32(score_ub, sid, s2_sol, nz_aqk, L1_aqk)

                    if p_prep < npairs:
                        if ub_prep == 0:
                            T.ascend_wait_flag("MTE2_V", 0)
                        else:
                            T.ascend_wait_flag("MTE2_V", 1)
                        if p_prep > 0:
                            T.ascend_wait_flag("MTE3_V", 0)
                        prepare_c32_part1(
                            q_ub, k_ub, v_tail_ub, g_ub, beta_ub, dt_b, a_log_ub,
                            my_ntok, sid, ub_prep, b_prep, s3_prep,
                            g_ref, e_mid_self, e_end_self, e_pack_out, e_ex_nz,
                        )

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
                            tail_write_y(u_tail_ub, y_tail_ub, c0_n_own, Y, b, c0_r_own, h)
                        if c1_idx < n32:
                            T.ascend_wait_flag("MTE3_V", 2)
                            if sid == 0:
                                advance_mid_state(
                                    state_fp32, direct_ub, prev_end,
                                    e_pack_in_rows, s3_rec * 4, e_pack_in_rows, s3_rec * 4 + 1, nz_state, L1_h,
                                )
                            else:
                                advance_mid_state(
                                    state_fp32, direct_ub, prev_end,
                                    e_mid_self, s3_rec, e_end_self, s3_rec, nz_state, L1_h,
                                )
                            if c1_base + C > L:
                                c1_r_own = c1_base + T.cast(sid, "int64") * 16
                                c1_n_own = T.cast(
                                    T.max(T.min(T.cast(16, "int64"), L - c1_r_own), T.cast(0, "int64")), "int32"
                                )
                                tail_zero_vnew_and_send(u_tail_ub, c1_n_own, nz_32a, L1_vnew)
                                tail_write_y(u_tail_ub, y_tail_ub, c1_n_own, Y, b, c1_r_own, h)
                        else:
                            drain_final_state(state_fp32, direct_ub, prev_end, comb_dec)

                    if p_prep < npairs:
                        prepare_c32_part2(
                            q_ub, k_ub, v_tail_ub, g_ub, my_ntok, sid, ub_prep, s3_prep,
                            g_ref, qk_inv_ub, e_ex_nz, nz_64x128, nz_32a,
                            L1_score_a, L1_score_b, L1_e_ex, L1_v,
                        )
                        if p_prep + 2 < npairs:
                            if ub_prep == 0:
                                sync("V_MTE2", 0)
                            else:
                                sync("V_MTE2", 1)
                            nxt_r = T.cast((p_prep + 2) * 2 + sid, "int64") * C
                            nxt_n = T.cast(T.max(T.min(T.cast(C, "int64"), L - nxt_r), T.cast(0, "int64")), "int32")
                            if nxt_n > 0:
                                T.copy(Q[b, nxt_r : nxt_r + nxt_n, h, :], q_ub[ub_prep, :nxt_n, :])
                                T.copy(K[b, nxt_r : nxt_r + nxt_n, h, :], k_ub[ub_prep, :nxt_n, :])
                                T.copy(G[b, nxt_r : nxt_r + nxt_n, h, :], g_ub[ub_prep, :nxt_n, :])
                                T.copy(Beta[b, nxt_r : nxt_r + nxt_n, h : h + 1], beta_ub[b_nxt2, :nxt_n, :1])
                                if nxt_n < C:
                                    T.copy(V[b, nxt_r : nxt_r + nxt_n, h, :], v_tail_ub[:nxt_n, :])
                            if ub_prep == 0:
                                T.ascend_set_flag("MTE2_V", 0)
                            else:
                                T.ascend_set_flag("MTE2_V", 1)

                    if p_sol >= 0 and p_sol < npairs:
                        if p_sol > 0:
                            T.ascend_wait_flag("MTE3_V", 2)
                            T.ascend_cross_core_wait_flag(4, "PIPE_V", 12)
                            if sid == 0:
                                advance_mid_state(
                                    state_fp32, direct_ub, prev_end,
                                    e_mid_self, s3_sol, e_end_self, s3_sol, nz_state, L1_h,
                                )
                            else:
                                advance_mid_state(
                                    state_fp32, direct_ub, prev_end,
                                    e_pack_in_rows, s3_sol * 4, e_pack_in_rows, s3_sol * 4 + 1, nz_state, L1_h,
                                )
                        else:
                            if sid == 0:
                                advance_init_state(
                                    state_fp32, e_mid_self, s3_sol, e_end_self, s3_sol, prev_end, comb_dec, nz_state, L1_h
                                )
                            else:
                                advance_init_state(
                                    state_fp32, e_pack_in_rows, s3_sol * 4, e_pack_in_rows, s3_sol * 4 + 1,
                                    prev_end, comb_dec, nz_state, L1_h,
                                )
                        T.ascend_cross_core_wait_flag(4, "PIPE_V", 11)
                        if p_sol > 0:
                            T.ascend_wait_flag("MTE3_V", 3)
                        pack_m_pos_only(ai_diag, ai_21, beta_ub, sid, b_sol, s2_sol, nz_m_pos, L1_m_pos)

                if n32 % 2 == 0:
                    T.ascend_cross_core_wait_flag(4, "PIPE_V", 12)
                    drain_final_state(state_fp32, direct_ub, prev_end, comb_dec)

                T.ascend_wait_flag("MTE3_V", 0)
                T.ascend_wait_flag("MTE3_V", 1)
                T.ascend_wait_flag("MTE3_V", 2)
                T.ascend_wait_flag("MTE3_V", 3)
                T.ascend_wait_flag("MTE3_V", 4)
                sync("V_MTE3", 2)
                T.copy(state_fp32, Final[b, h, start_k : start_k + 64, :])
                sync("MTE3_V", 2)

    return tilelang.compile(
        kda_wy_c32_full_kernel,
        out_idx=[],
        target="ascend",
        pass_configs={
            tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True,
            "tl.enable_auto_schedule": False,
            "tl.disable_shared_memory_reuse": True,
        },
    )


def _compile_wy_c32_coop_kernel(
    D,
    Vdim,
    dtype,
    scale,
    P,
    macro_pairs,
    use_gate,
    lower_bound,
    has_a_log,
    has_dt_bias,
    beta_is_logit,
    use_hf32,
):
    """v5 Symmetric Shared-Prep Split-V C=32 kernel (P=2 -> V=64, P=4 -> V=32) with c32_fast v3 engine."""
    assert D == 128 and Vdim == 128 and dtype == "bfloat16"
    assert P in (2, 4)
    C = 32
    panel = Vdim // P
    max_heads = _NUM_AICS // P
    pairs_per_macro = P * macro_pairs
    chunks_per_macro = 2 * pairs_per_macro
    chunks_per_mp = 2 * P  # 4 for P=2, 8 for P=4

    B = T.dynamic("B", "int64")
    L = T.dynamic("L", "int64")
    H = T.dynamic("H", "int64")
    head_offset = T.dynamic("head_offset", "int64")
    n_heads = T.dynamic("n_heads", "int32")

    shape = (B, L, H, D)
    output_shape = (B, L, H, Vdim)
    state_shape = (B, H, D, Vdim)
    safe_vexpdif = bool(use_gate and lower_bound >= -5.0 and lower_bound <= 0.0)

    @T.macro
    def clamp_exp_neg(x, m32):
        return S.vexp(S.vmaxs(x, T.float32(-88.0), m32), m32)

    @T.macro
    def pack_bf16_128_row_nz(ev, od, dst, row, pitch, m32, m16):
        v_row = S.vadd(S.vcvt(ev, "bfloat16", m32, part=0), S.vcvt(od, "bfloat16", m32, part=1), m16)
        S.vsstb(v_row, dst[row, 0], pitch << 16, m16)

    @T.macro
    def pack_bf16_128_row_nz_and_nd(ev, od, nz_dst, nz_row, pitch, nd_dst, nd_row, m32, m16):
        v_row = S.vadd(S.vcvt(ev, "bfloat16", m32, part=0), S.vcvt(od, "bfloat16", m32, part=1), m16)
        S.vsstb(v_row, nz_dst[nz_row, 0], pitch << 16, m16)
        S.vsts(nd_dst[nd_row, 0], v_row, m16, "NORM_B16")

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
    def pack_bf16_32_pair_nd(r0, r1, nd_dst, row0, m32, m16, m16_32, zero_bf16):
        m0 = S.vadd(S.vcvt(r0, "bfloat16", m32, part=0), S.vcvt(r1, "bfloat16", m32, part=1), m16)
        v0, v1 = S.vdintlv(m0, zero_bf16)
        S.vsts(nd_dst[row0, 0], v0, m16_32, "NORM_B16", extent=32)
        S.vsts(nd_dst[row0 + 1, 0], v1, m16_32, "NORM_B16", extent=32)

    @T.macro
    def pack_bf16_32_pair_nz_and_nd(r0, r1, nz_dst, nd_dst, row0, pitch, m32, m16, m16_32, zero_bf16):
        m0 = S.vadd(S.vcvt(r0, "bfloat16", m32, part=0), S.vcvt(r1, "bfloat16", m32, part=1), m16)
        v0, v1 = S.vdintlv(m0, zero_bf16)
        S.vsstb(v0, nz_dst[row0, 0], pitch << 16, m16_32)
        S.vsstb(v1, nz_dst[row0 + 1, 0], pitch << 16, m16_32)
        S.vsts(nd_dst[row0, 0], v0, m16_32, "NORM_B16", extent=32)
        S.vsts(nd_dst[row0 + 1, 0], v1, m16_32, "NORM_B16", extent=32)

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
            16,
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
            0,
            0,
            True,
            False,
            0,
            0,
            False,
            0,
            0,
            False,
        )

    @T.macro
    def prep_part1_and_store_e(
        q_ub, k_ub, g_ub, beta_ub, ub_slot, dt_b, a_log_ub, n_tok,
        g_ref, e_out_ub, WS_E, local_h, s_wr, my_chunk,
    ):
        # Fused algebraic gate activation + 2-row unroll (exact c32_fast v3)
        if n_tok == C:
            with T.SimdVF():
                m32 = S.pset(32)
                z = S.vdup(T.float32(0), "float32", m32)
                if beta_is_logit:
                    lane = S.vci(0, "int32")
                    is_col0 = S.vcmps(S.vand(lane, S.vdup(7, "int32", m32), m32), 0, m32, "eq")
                    for b_blk in T.unroll(4):
                        bx = S.vsel(S.vld(beta_ub[ub_slot, b_blk * 8, 0]), z, is_col0)
                        S.vsts(beta_ub[ub_slot, b_blk * 8, 0], _sigmoid_f32_fast(bx, m32), m32, "NORM_B32")
                acc = S.alloc_local((2,), "float32")
                acc[0] = z
                acc[1] = z
                nx = S.alloc_local((4,), "float32")
                if use_gate:
                    lb_vec = S.vdup(T.float32(lower_bound), "float32", m32)
                    if has_a_log:
                        neg_a = S.vneg(S.vexp(S.vld(a_log_ub[0], "BRC_B32"), m32), m32)
                    if has_dt_bias:
                        db0 = S.vld(dt_b[0, 0])
                        db1 = S.vld(dt_b[0, 64])
                        if has_a_log:
                            ndb0 = S.vmul(db0, neg_a, m32)
                            ndb1 = S.vmul(db1, neg_a, m32)
                for pair in T.serial(8):
                    r0 = pair * 2
                    r1 = r0 + 1
                    g0a = S.vld(g_ub[ub_slot, r0, 0])
                    g0b = S.vld(g_ub[ub_slot, r0, 64])
                    g1a = S.vld(g_ub[ub_slot, r1, 0])
                    g1b = S.vld(g_ub[ub_slot, r1, 64])
                    if use_gate:
                        if has_dt_bias and has_a_log:
                            nx[0] = ndb0
                            nx[1] = ndb1
                            nx[2] = ndb0
                            nx[3] = ndb1
                            S.vmula(nx[0], g0a, neg_a, m32)
                            S.vmula(nx[1], g0b, neg_a, m32)
                            S.vmula(nx[2], g1a, neg_a, m32)
                            S.vmula(nx[3], g1b, neg_a, m32)
                            nx0a = S.vmins(nx[0], T.float32(80.0), m32)
                            nx0b = S.vmins(nx[1], T.float32(80.0), m32)
                            nx1a = S.vmins(nx[2], T.float32(80.0), m32)
                            nx1b = S.vmins(nx[3], T.float32(80.0), m32)
                        else:
                            if has_dt_bias:
                                g0a = S.vadd(g0a, db0, m32)
                                g0b = S.vadd(g0b, db1, m32)
                                g1a = S.vadd(g1a, db0, m32)
                                g1b = S.vadd(g1b, db1, m32)
                            if has_a_log:
                                nx0a = S.vmins(S.vmul(g0a, neg_a, m32), T.float32(80.0), m32)
                                nx0b = S.vmins(S.vmul(g0b, neg_a, m32), T.float32(80.0), m32)
                                nx1a = S.vmins(S.vmul(g1a, neg_a, m32), T.float32(80.0), m32)
                                nx1b = S.vmins(S.vmul(g1b, neg_a, m32), T.float32(80.0), m32)
                            else:
                                nx0a = S.vmins(S.vneg(g0a, m32), T.float32(80.0), m32)
                                nx0b = S.vmins(S.vneg(g0b, m32), T.float32(80.0), m32)
                                nx1a = S.vmins(S.vneg(g1a, m32), T.float32(80.0), m32)
                                nx1b = S.vmins(S.vneg(g1b, m32), T.float32(80.0), m32)
                        e0a = S.vadds(S.vexp(nx0a, m32), T.float32(1), m32)
                        e0b = S.vadds(S.vexp(nx0b, m32), T.float32(1), m32)
                        e1a = S.vadds(S.vexp(nx1a, m32), T.float32(1), m32)
                        e1b = S.vadds(S.vexp(nx1b, m32), T.float32(1), m32)
                        g0a = S.vdiv(lb_vec, e0a, m32, precision="ftz_true")
                        g0b = S.vdiv(lb_vec, e0b, m32, precision="ftz_true")
                        g1a = S.vdiv(lb_vec, e1a, m32, precision="ftz_true")
                        g1b = S.vdiv(lb_vec, e1b, m32, precision="ftz_true")
                    acc[0] = S.vadd(acc[0], g0a, m32)
                    acc[1] = S.vadd(acc[1], g0b, m32)
                    S.vsts(g_ub[ub_slot, r0, 0], acc[0], m32, "NORM_B32")
                    S.vsts(g_ub[ub_slot, r0, 64], acc[1], m32, "NORM_B32")
                    acc[0] = S.vadd(acc[0], g1a, m32)
                    acc[1] = S.vadd(acc[1], g1b, m32)
                    S.vsts(g_ub[ub_slot, r1, 0], acc[0], m32, "NORM_B32")
                    S.vsts(g_ub[ub_slot, r1, 64], acc[1], m32, "NORM_B32")
                gm0 = acc[0]
                gm1 = acc[1]
                S.vsts(g_ref[0, 0], gm0, m32, "NORM_B32")
                S.vsts(g_ref[0, 64], gm1, m32, "NORM_B32")
                S.vsts(e_out_ub[0, 0, 0], clamp_exp_neg(gm0, m32), m32, "NORM_B32")
                S.vsts(e_out_ub[1, 0, 0], clamp_exp_neg(gm1, m32), m32, "NORM_B32")
                for pair in T.serial(8, 16):
                    r0 = pair * 2
                    r1 = r0 + 1
                    g0a = S.vld(g_ub[ub_slot, r0, 0])
                    g0b = S.vld(g_ub[ub_slot, r0, 64])
                    g1a = S.vld(g_ub[ub_slot, r1, 0])
                    g1b = S.vld(g_ub[ub_slot, r1, 64])
                    if use_gate:
                        if has_dt_bias and has_a_log:
                            nx[0] = ndb0
                            nx[1] = ndb1
                            nx[2] = ndb0
                            nx[3] = ndb1
                            S.vmula(nx[0], g0a, neg_a, m32)
                            S.vmula(nx[1], g0b, neg_a, m32)
                            S.vmula(nx[2], g1a, neg_a, m32)
                            S.vmula(nx[3], g1b, neg_a, m32)
                            nx0a = S.vmins(nx[0], T.float32(80.0), m32)
                            nx0b = S.vmins(nx[1], T.float32(80.0), m32)
                            nx1a = S.vmins(nx[2], T.float32(80.0), m32)
                            nx1b = S.vmins(nx[3], T.float32(80.0), m32)
                        else:
                            if has_dt_bias:
                                g0a = S.vadd(g0a, db0, m32)
                                g0b = S.vadd(g0b, db1, m32)
                                g1a = S.vadd(g1a, db0, m32)
                                g1b = S.vadd(g1b, db1, m32)
                            if has_a_log:
                                nx0a = S.vmins(S.vmul(g0a, neg_a, m32), T.float32(80.0), m32)
                                nx0b = S.vmins(S.vmul(g0b, neg_a, m32), T.float32(80.0), m32)
                                nx1a = S.vmins(S.vmul(g1a, neg_a, m32), T.float32(80.0), m32)
                                nx1b = S.vmins(S.vmul(g1b, neg_a, m32), T.float32(80.0), m32)
                            else:
                                nx0a = S.vmins(S.vneg(g0a, m32), T.float32(80.0), m32)
                                nx0b = S.vmins(S.vneg(g0b, m32), T.float32(80.0), m32)
                                nx1a = S.vmins(S.vneg(g1a, m32), T.float32(80.0), m32)
                                nx1b = S.vmins(S.vneg(g1b, m32), T.float32(80.0), m32)
                        e0a = S.vadds(S.vexp(nx0a, m32), T.float32(1), m32)
                        e0b = S.vadds(S.vexp(nx0b, m32), T.float32(1), m32)
                        e1a = S.vadds(S.vexp(nx1a, m32), T.float32(1), m32)
                        e1b = S.vadds(S.vexp(nx1b, m32), T.float32(1), m32)
                        g0a = S.vdiv(lb_vec, e0a, m32, precision="ftz_true")
                        g0b = S.vdiv(lb_vec, e0b, m32, precision="ftz_true")
                        g1a = S.vdiv(lb_vec, e1a, m32, precision="ftz_true")
                        g1b = S.vdiv(lb_vec, e1b, m32, precision="ftz_true")
                    acc[0] = S.vadd(acc[0], g0a, m32)
                    acc[1] = S.vadd(acc[1], g0b, m32)
                    S.vsts(g_ub[ub_slot, r0, 0], acc[0], m32, "NORM_B32")
                    S.vsts(g_ub[ub_slot, r0, 64], acc[1], m32, "NORM_B32")
                    acc[0] = S.vadd(acc[0], g1a, m32)
                    acc[1] = S.vadd(acc[1], g1b, m32)
                    S.vsts(g_ub[ub_slot, r1, 0], acc[0], m32, "NORM_B32")
                    S.vsts(g_ub[ub_slot, r1, 64], acc[1], m32, "NORM_B32")
                S.vsts(e_out_ub[0, 1, 0], clamp_exp_neg(S.vsub(acc[0], gm0, m32), m32), m32, "NORM_B32")
                S.vsts(e_out_ub[1, 1, 0], clamp_exp_neg(S.vsub(acc[1], gm1, m32), m32), m32, "NORM_B32")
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
                    a_scale = S.vexp(S.vld(a_log_ub[0], "BRC_B32"), m32)
                for i in T.serial(C):
                    if i < n_tok:
                        for j in T.unroll(2):
                            gv = S.vld(g_ub[ub_slot, i, j * 64])
                            if use_gate:
                                if has_dt_bias:
                                    gv = S.vadd(gv, S.vld(dt_b[0, j * 64]), m32)
                                if has_a_log:
                                    gv = S.vmul(gv, a_scale, m32)
                                gv = S.vmuls(_sigmoid_f32_fast(gv, m32), T.float32(lower_bound), m32)
                            acc[j] = S.vadd(acc[j], gv, m32)
                            S.vsts(g_ub[ub_slot, i, j * 64], acc[j], m32, "NORM_B32")
                        if beta_is_logit:
                            bv = _sigmoid_f32_fast(S.vld(beta_ub[ub_slot, i, 0], "BRC_B32"), m32)
                            S.vsts(beta_ub[ub_slot, i, 0], bv, m32_1, "NORM_B32", extent=8)
                    else:
                        for j in T.unroll(2):
                            S.vsts(g_ub[ub_slot, i, j * 64], acc[j], m32, "NORM_B32")
                        S.vsts(beta_ub[ub_slot, i, 0], z, m32_1, "NORM_B32", extent=8)
                        S.vsts(q_ub[ub_slot, i, 0], z_b16, m16, "NORM_B16")
                        S.vsts(k_ub[ub_slot, i, 0], z_b16, m16, "NORM_B16")
                    if i == 15:
                        S.vsts(g_ref[0, 0], acc[0], m32, "NORM_B32")
                        S.vsts(g_ref[0, 64], acc[1], m32, "NORM_B32")
                S.mem_bar("VST_VLD")
                gm0 = S.vld(g_ref[0, 0])
                gm1 = S.vld(g_ref[0, 64])
                S.vsts(e_out_ub[0, 0, 0], clamp_exp_neg(gm0, m32), m32, "NORM_B32")
                S.vsts(e_out_ub[1, 0, 0], clamp_exp_neg(gm1, m32), m32, "NORM_B32")
                S.vsts(e_out_ub[0, 1, 0], clamp_exp_neg(S.vsub(acc[0], gm0, m32), m32), m32, "NORM_B32")
                S.vsts(e_out_ub[1, 1, 0], clamp_exp_neg(S.vsub(acc[1], gm1, m32), m32), m32, "NORM_B32")
        sync("V_MTE3", 1)
        T.copy(e_out_ub[0, :, :], WS_E[local_h, s_wr, 0, my_chunk, :, :], l2_cache_ctrl="NORMAL_FV")
        T.copy(e_out_ub[1, :, :], WS_E[local_h, s_wr, 1, my_chunk, :, :], l2_cache_ctrl="NORMAL_FV")
        T.ascend_set_flag("MTE3_V", 1)

    @T.macro
    def prep_part2_l2norm(q_ub, k_ub, ub_slot, qk_inv_ub):
        # 64-lane batched L2Norm: 1x vsqrt + 1x vdiv (with -scale folded into Q lanes 0..31!)
        with T.SimdVF():
            m32 = S.pset(32)
            one = S.vdup(T.float32(1), "float32", m32)
            z = S.vdup(T.float32(0), "float32", m32)
            lane = S.vci(0, "int32")
            is_lo32 = S.vcmps(lane, 32, m32, "lt")
            nrms = S.alloc_local((3,), "float32")
            nrms[0] = z
            for r in T.serial(C):
                q_raw = S.vld(q_ub[ub_slot, r, 0], "NORM_B16")
                q_ev = S.vcvt(q_raw, "float32", part=0)
                q_od = S.vcvt(q_raw, "float32", part=1)
                nrms[1] = S.vmul(q_ev, q_ev, m32)
                S.vmula(nrms[1], q_od, q_od, m32)
                k_raw = S.vld(k_ub[ub_slot, r, 0], "NORM_B16")
                k_ev = S.vcvt(k_raw, "float32", part=0)
                k_od = S.vcvt(k_raw, "float32", part=1)
                nrms[2] = S.vmul(k_ev, k_ev, m32)
                S.vmula(nrms[2], k_od, k_od, m32)
                nrms[0] = S.vsel(S.vdupv(S.vcadd(nrms[1], m32), m32), nrms[0], S.vcmps(lane, r, m32, "eq"))
                nrms[0] = S.vsel(S.vdupv(S.vcadd(nrms[2], m32), m32), nrms[0], S.vcmps(lane, C + r, m32, "eq"))
            num_vec = S.vsel(S.vdup(T.float32(-scale), "float32", m32), one, is_lo32)
            qk_inv_all = S.vdiv(
                num_vec, S.vsqrt(S.vadds(nrms[0], T.float32(1e-6), m32), m32), m32, precision="ftz_true"
            )
            S.vsts(qk_inv_ub[0], qk_inv_all, m32, "NORM_B32")
            S.mem_bar("VST_VLD")

    @T.macro
    def prep_part2_rows(
        q_ub, k_ub, g_ub, ub_slot, g_ref, qk_inv_ub,
        nz_64x128, nz_32a, nd_qkn, row_lo, row_hi,
    ):
        # Sign-flip convention: Q_neg = (-scale)*q*ep, K_pos = (+1)*k*ep, K_neg_neg = (-1)*k*en
        with T.SimdVF():
            m32 = S.pset(32)
            m16 = S.pset(16)
            gr_ev, gr_od = S.vld2(g_ref[0, 0], "DINTLV_B32")
            for r in T.serial(row_lo, row_hi):
                q_raw = S.vld(q_ub[ub_slot, r, 0], "NORM_B16")
                q_ev = S.vcvt(q_raw, "float32", part=0)
                q_od = S.vcvt(q_raw, "float32", part=1)
                k_raw = S.vld(k_ub[ub_slot, r, 0], "NORM_B16")
                k_ev = S.vcvt(k_raw, "float32", part=0)
                k_od = S.vcvt(k_raw, "float32", part=1)
                qi = S.vld(qk_inv_ub[r], "BRC_B32")
                ki = S.vld(qk_inv_ub[C + r], "BRC_B32")
                g_ev, g_od = S.vld2(g_ub[ub_slot, r, 0], "DINTLV_B32")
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
                pack_bf16_128_row_nz_and_nd(
                    S.vmul(S.vmul(q_ev, qi, m32), ep_ev, m32),
                    S.vmul(S.vmul(q_od, qi, m32), ep_od, m32),
                    nz_64x128, r, 65, nd_qkn, r, m32, m16,
                )
                k_ev = S.vmul(k_ev, ki, m32)
                k_od = S.vmul(k_od, ki, m32)
                pack_bf16_128_row_nz(S.vmul(k_ev, ep_ev, m32), S.vmul(k_od, ep_od, m32), nz_64x128, C + r, 65, m32, m16)
                pack_bf16_128_row_nz_and_nd(
                    S.vneg(S.vmul(k_ev, en_ev, m32), m32),
                    S.vneg(S.vmul(k_od, en_od, m32), m32),
                    nz_32a, r, 33, nd_qkn, C + r, m32, m16,
                )

    @T.macro
    def prep_part2_emit(sid, nz_64x128, nz_32a, nd_qkn, L1_score_a, L1_score_b, WS_QKW, local_h, s_wr, my_chunk):
        sync("V_MTE3", 0)
        T.copy(nz_64x128[:64, :], L1_score_a[sid, :, :])
        T.copy(nz_32a[:32, :], L1_score_b[sid, :, :])
        T.ascend_cross_core_set_flag(4, "PIPE_MTE3", 0)
        T.copy(nd_qkn, WS_QKW[local_h, s_wr, my_chunk, :64, :], l2_cache_ctrl="NORMAL_FV")
        T.ascend_set_flag("MTE3_V", 0)

    @T.macro
    def solve_16x16_emit_merge_and_aqk(
        score_ub, beta_ub, ub_slot, sid, ai_diag, merge_nz_a, merge_nz_b, merge_nz_c,
        nd_ma, L1_merge_a, L1_merge_b, L1_merge_c,
        WS_MA, local_h, s_wr, my_chunk,
    ):
        # score_ub[32:64] = -K_pos @ K_neg^T => multiply by -beta to recover +A_kk!
        with T.SimdVF():
            m32 = S.pset(32)
            m32_32 = S.pset(32, "PAT_VL32")
            m16 = S.pset(16)
            m16_32 = S.pset(16, "PAT_VL32")
            lane = S.vci(0, "int32")
            z = S.vdup(T.float32(0), "float32", m32)
            one = S.vdup(T.float32(1), "float32", m32)
            z_bf16 = S.vcvt(z, "bfloat16", m32, part=0)
            is_lo16 = S.vcmps(lane, 16, m32, "lt")
            is_lo32 = S.vcmps(lane, 32, m32, "lt")
            for r in T.serial(C):
                nbv = S.vneg(S.vld(beta_ub[ub_slot, r, 0], "BRC_B32"), m32)
                row_a = S.vsel(S.vmul(S.vld(score_ub[C + r, 0]), nbv, m32), z, S.vcmps(lane, r, m32, "lt"))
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
                    S.vsstb(S.vsel(z, S.vselr(S.vld(score_ub[C + 16 + r, 0]), sh_m16), is_lo16), merge_nz_c[r, 0], 17 << 16, m32_32)
            for pair in T.serial(C // 2):
                r0 = pair * 2
                r1 = r0 + 1
                c0 = S.vsel(S.vld(score_ub[r0, 0]), z, S.vcmps(lane, r0, m32, "le"))
                c1 = S.vsel(S.vld(score_ub[r1, 0]), z, S.vcmps(lane, r1, m32, "le"))
                pack_bf16_32_pair_nd(c0, c1, nd_ma, C + r0, m32, m16, m16_32, z_bf16)
        sync("V_MTE3", 4)
        T.dual_copy(merge_nz_a[:16, :], L1_merge_a)
        T.dual_copy(merge_nz_b[:16, :], L1_merge_b)
        T.dual_copy(merge_nz_c[:16, :], L1_merge_c)
        T.ascend_cross_core_set_flag(4, "PIPE_MTE3", 2)
        T.copy(nd_ma[C:, :], WS_MA[local_h, s_wr, my_chunk, C:, :], l2_cache_ctrl="NORMAL_FV")
        T.ascend_set_flag("MTE3_V", 4)

    @T.macro
    def pack_m_pos_l1_and_ws(
        ai_diag, ai_21, beta_ub, ub_slot, sid, nz_m_pos, nd_ma, L1_m_pos,
        WS_MA, local_h, s_wr, my_chunk,
    ):
        # Single positive +M converted ONCE and written to BOTH NZ (L1_m_pos) and ND (WS_MA[:C])!
        with T.SimdVF():
            m32 = S.pset(32)
            m16 = S.pset(16)
            m16_32 = S.pset(16, "PAT_VL32")
            lane = S.vci(0, "int32")
            z = S.vdup(T.float32(0), "float32", m32)
            z_bf16 = S.vcvt(z, "bfloat16", m32, part=0)
            is_lo16 = S.vcmps(lane, 16, m32, "lt")
            sh_p16 = S.vadd(lane, S.vdup(16, "int32", m32), m32)
            b_m8 = S.vand(lane, S.vdup(7, "int32", m32), m32)
            b_m8_2 = S.vadd(b_m8, b_m8, m32)
            b_m8_4 = S.vadd(b_m8_2, b_m8_2, m32)
            b_idx = S.vadd(b_m8_4, b_m8_4, m32)
            b0 = S.vselr(S.vld(beta_ub[ub_slot, 0, 0]), b_idx)
            b1 = S.vselr(S.vld(beta_ub[ub_slot, 8, 0]), b_idx)
            b2 = S.vselr(S.vld(beta_ub[ub_slot, 16, 0]), b_idx)
            b3 = S.vselr(S.vld(beta_ub[ub_slot, 24, 0]), b_idx)
            b_vec = S.vsel(S.vsel(b0, b1, S.vcmps(lane, 8, m32, "lt")), S.vsel(b2, b3, S.vcmps(lane, 24, m32, "lt")), is_lo16)
            for pair in T.serial(8):
                r0 = pair * 2
                r1 = r0 + 1
                v0 = S.vmul(S.vsel(S.vld(ai_diag[r0, 0]), z, is_lo16), b_vec, m32)
                v1 = S.vmul(S.vsel(S.vld(ai_diag[r1, 0]), z, is_lo16), b_vec, m32)
                pack_bf16_32_pair_nz_and_nd(v0, v1, nz_m_pos, nd_ma, r0, 33, m32, m16, m16_32, z_bf16)
            if sid == 0:
                for pair in T.serial(8):
                    r0 = pair * 2
                    r1 = r0 + 1
                    v0 = S.vmul(S.vsel(S.vld(ai_21[r0, 0]), S.vld(ai_diag[r0, 0]), is_lo16), b_vec, m32)
                    v1 = S.vmul(S.vsel(S.vld(ai_21[r1, 0]), S.vld(ai_diag[r1, 0]), is_lo16), b_vec, m32)
                    pack_bf16_32_pair_nz_and_nd(v0, v1, nz_m_pos, nd_ma, 16 + r0, 33, m32, m16, m16_32, z_bf16)
            else:
                for pair in T.serial(8):
                    r0 = pair * 2
                    r1 = r0 + 1
                    v0 = S.vmul(S.vsel(S.vselr(S.vld(ai_21[r0, 0]), sh_p16), S.vld(ai_diag[r0, 0]), is_lo16), b_vec, m32)
                    v1 = S.vmul(S.vsel(S.vselr(S.vld(ai_21[r1, 0]), sh_p16), S.vld(ai_diag[r1, 0]), is_lo16), b_vec, m32)
                    pack_bf16_32_pair_nz_and_nd(v0, v1, nz_m_pos, nd_ma, 16 + r0, 33, m32, m16, m16_32, z_bf16)
        sync("V_MTE3", 5)
        T.copy(nz_m_pos[:32, :], L1_m_pos[sid, :, :])
        T.copy(nd_ma[:C, :], WS_MA[local_h, s_wr, my_chunk, :C, :], l2_cache_ctrl="NORMAL_FV")
        T.ascend_cross_core_set_flag(4, "PIPE_MTE3", 4)
        T.ascend_set_flag("MTE3_V", 5)

    @T.macro
    def pack_state_mid_only(state_fp32, e_mid_buf, e_mid_row, comb_dec, nz_state, L1_h):
        # Negates Init into H_neg = -Init * e_mid_0!
        with T.SimdVF():
            m32 = S.pset(32)
            m16 = S.pset(16)
            z_bf16 = S.vcvt(S.vdup(T.float32(0), "float32", m32), "bfloat16", m32, part=0)
            S.vsts(comb_dec[0], S.vneg(S.vld(e_mid_buf[e_mid_row, 0]), m32), m32, "NORM_B32")
            S.mem_bar("VST_VLD")
            if panel == 64:
                m16_64 = S.pset(16, "PAT_VL64")
                for pair in T.serial(32):
                    r0 = pair * 2
                    r1 = r0 + 1
                    c0 = S.vld(comb_dec[r0], "BRC_B32")
                    c1 = S.vld(comb_dec[r1], "BRC_B32")
                    s0 = S.vmul(S.vld(state_fp32[r0, 0]), c0, m32)
                    s1 = S.vmul(S.vld(state_fp32[r1, 0]), c1, m32)
                    S.vsts(state_fp32[r0, 0], s0, m32, "NORM_B32")
                    S.vsts(state_fp32[r1, 0], s1, m32, "NORM_B32")
                    pack_bf16_64_pair(s0, s1, nz_state, r0, 65, m32, m16, m16_64, z_bf16)
            else:
                m16_32 = S.pset(16, "PAT_VL32")
                lane = S.vci(0, "int32")
                is_lo32 = S.vcmps(lane, 32, m32, "lt")
                sh_p32 = S.vadd(lane, S.vdup(32, "int32", m32), m32)
                for pair in T.serial(32):
                    r0 = pair * 2
                    r1 = r0 + 1
                    c_pair = S.vsel(S.vld(comb_dec[r0], "BRC_B32"), S.vld(comb_dec[r1], "BRC_B32"), is_lo32)
                    hs = S.vmul(S.vld(state_fp32[r0, 0]), c_pair, m32)
                    S.vsts(state_fp32[r0, 0], hs, m32, "NORM_B32")
                    pack_bf16_32_pair(hs, S.vselr(hs, sh_p32), nz_state, r0, 65, m32, m16, m16_32, z_bf16)
        sync("V_MTE3", 3)
        T.dual_copy(nz_state[:64, :], L1_h)
        T.ascend_cross_core_set_flag(4, "PIPE_MTE3", 6)
        T.ascend_set_flag("MTE3_V", 3)

    @T.macro
    def update_and_pack_state(
        state_fp32, direct_ub, prev_buf, prev_row, cur_buf, cur_row, comb_dec, nz_state, L1_h, do_pack
    ):
        # do_pack=True:  H_neg_new = ((H_neg + Upd_neg) * prev_end) * cur_mid (separate muls: underflow-safe!)
        # do_pack=False: Final = -(H_neg + Upd_neg) * prev_end (restores positive Final!)
        with T.SimdVF():
            m32 = S.pset(32)
            m16 = S.pset(16)
            z_bf16 = S.vcvt(S.vdup(T.float32(0), "float32", m32), "bfloat16", m32, part=0)
            if not do_pack:
                S.vsts(comb_dec[0], S.vneg(S.vld(prev_buf[prev_row, 0]), m32), m32, "NORM_B32")
                S.mem_bar("VST_VLD")
            if panel == 64:
                m16_64 = S.pset(16, "PAT_VL64")
                if do_pack:
                    for pair in T.serial(32):
                        r0 = pair * 2
                        r1 = r0 + 1
                        p0 = S.vld(prev_buf[prev_row, r0], "BRC_B32")
                        p1 = S.vld(prev_buf[prev_row, r1], "BRC_B32")
                        c0 = S.vld(cur_buf[cur_row, r0], "BRC_B32")
                        c1 = S.vld(cur_buf[cur_row, r1], "BRC_B32")
                        s0 = S.vmul(S.vmul(S.vadd(S.vld(state_fp32[r0, 0]), S.vld(direct_ub[r0, 0]), m32), p0, m32), c0, m32)
                        s1 = S.vmul(S.vmul(S.vadd(S.vld(state_fp32[r1, 0]), S.vld(direct_ub[r1, 0]), m32), p1, m32), c1, m32)
                        S.vsts(state_fp32[r0, 0], s0, m32, "NORM_B32")
                        S.vsts(state_fp32[r1, 0], s1, m32, "NORM_B32")
                        pack_bf16_64_pair(s0, s1, nz_state, r0, 65, m32, m16, m16_64, z_bf16)
                else:
                    for r in T.serial(64):
                        p = S.vld(comb_dec[r], "BRC_B32")
                        S.vsts(state_fp32[r, 0], S.vmul(S.vadd(S.vld(state_fp32[r, 0]), S.vld(direct_ub[r, 0]), m32), p, m32), m32, "NORM_B32")
            else:
                m16_32 = S.pset(16, "PAT_VL32")
                lane = S.vci(0, "int32")
                is_lo32 = S.vcmps(lane, 32, m32, "lt")
                sh_p32 = S.vadd(lane, S.vdup(32, "int32", m32), m32)
                if do_pack:
                    for pair in T.serial(32):
                        r0 = pair * 2
                        r1 = r0 + 1
                        p_pair = S.vsel(S.vld(prev_buf[prev_row, r0], "BRC_B32"), S.vld(prev_buf[prev_row, r1], "BRC_B32"), is_lo32)
                        c_pair = S.vsel(S.vld(cur_buf[cur_row, r0], "BRC_B32"), S.vld(cur_buf[cur_row, r1], "BRC_B32"), is_lo32)
                        hs = S.vmul(S.vmul(S.vadd(S.vld(state_fp32[r0, 0]), S.vld(direct_ub[r0, 0]), m32), p_pair, m32), c_pair, m32)
                        S.vsts(state_fp32[r0, 0], hs, m32, "NORM_B32")
                        pack_bf16_32_pair(hs, S.vselr(hs, sh_p32), nz_state, r0, 65, m32, m16, m16_32, z_bf16)
                else:
                    for pair in T.serial(32):
                        r0 = pair * 2
                        r1 = r0 + 1
                        p_pair = S.vsel(S.vld(comb_dec[r0], "BRC_B32"), S.vld(comb_dec[r1], "BRC_B32"), is_lo32)
                        hs = S.vmul(S.vadd(S.vld(state_fp32[r0, 0]), S.vld(direct_ub[r0, 0]), m32), p_pair, m32)
                        S.vsts(state_fp32[r0, 0], hs, m32, "NORM_B32")
        if do_pack:
            sync("V_MTE3", 3)
            T.dual_copy(nz_state[:64, :], L1_h)
            T.ascend_cross_core_set_flag(4, "PIPE_MTE3", 6)
            T.ascend_set_flag("MTE3_V", 3)

    @T.macro
    def cube_prefetch_rec_l2_only(k_slot, local_h, s_rd, k_idx, WS_QKW, WS_MA, L1_rec_qkw, L1_rec_ma):
        T.copy(WS_QKW[local_h, s_rd, k_idx, :, :], L1_rec_qkw[k_slot, :, :], l2_cache_ctrl="NORMAL_FV")
        T.copy(WS_MA[local_h, s_rd, k_idx, :, :], L1_rec_ma[k_slot, :, :], l2_cache_ctrl="NORMAL_FV")
        T.ascend_set_flag("MTE2_MTE1", k_slot)

    @T.macro
    def cube_prefetch_rec_full(
        k_slot, local_h, s_rd, k_idx, c_base, b, h, start_v,
        WS_QKW, WS_MA, V, L1_rec_qkw, L1_rec_ma, L1_rec_v,
    ):
        T.ascend_wait_flag("MTE1_MTE2", k_slot)
        T.copy(WS_QKW[local_h, s_rd, k_idx, :, :], L1_rec_qkw[k_slot, :, :], l2_cache_ctrl="NORMAL_FV")
        T.copy(WS_MA[local_h, s_rd, k_idx, :, :], L1_rec_ma[k_slot, :, :], l2_cache_ctrl="NORMAL_FV")
        if c_base + C <= L:
            T.copy(V[b, c_base : c_base + C, h, start_v : start_v + panel], L1_rec_v[k_slot, :, :])
        T.ascend_set_flag("MTE2_MTE1", k_slot)

    @T.macro
    def cube_exec_rec_part1_u(
        k_slot, c_base,
        L1_rec_qkw, L1_rec_ma, L1_rec_v,
        l0a_32x32, l0a_64x128, l0a_q, l0a_128x32, l0b_wu, l0c_32p_a,
    ):
        # 1. U = (+M) @ V -> l0c_32p_a; while U runs on Cube, MTE1 preloads Q_neg, K_neg_neg^T, and +W!
        if c_base + C > L:
            pair_wait("PIPE_MTE1", 8)
        T.copy(L1_rec_ma[k_slot, :C, :], l0a_32x32)
        T.copy(L1_rec_v[k_slot, :, :], l0b_wu[:panel, :], transpose=True)
        T.ascend_wait_flag("FIX_M", 1)
        sync("MTE1_M", 0)
        T.gemm(l0a_32x32, l0b_wu[:panel, :], l0c_32p_a, transpose_B=True, clear_accum=True)
        T.ascend_set_flag("M_MTE1", 1)
        # Overlap MTE1 with U Cube: preload Q_neg -> l0a_q, K_neg_neg^T -> l0a_128x32, +W -> l0a_64x128[:C]!
        T.copy(L1_rec_qkw[k_slot, :C, :], l0a_q)
        T.copy(L1_rec_qkw[k_slot, C : 2 * C, :], l0a_128x32, transpose=True)
        T.copy(L1_rec_qkw[k_slot, 2 * C : 3 * C, :], l0a_64x128[:C, :])

    @T.macro
    def cube_exec_rec_part2_rest(
        k_slot, c_base, b, h, start_v, Y,
        L1_rec_ma, L1_h, L1_vnew,
        l0a_32x32, l0a_64x128, l0a_q, l0a_128x32, l0b_wu, l0b_h,
        l0c_32p_a, l0c_32p_b, l0c_upd, direct_ub, u_tail_ub,
    ):
        # 2. Load L1_h -> l0b_h (overlapped with U or interleaved Merge2!)
        pair_wait("PIPE_MTE1", 6)
        T.copy(L1_h, l0b_h, transpose=True)
        sync("MTE1_M", 0)

        # V_new = U + (+W) @ H_neg -> L1_vnew
        T.gemm(l0a_64x128[:C, :], l0b_h, l0c_32p_a, transpose_B=True, clear_accum=False, unit_flag_ctrl=3)
        if c_base + C <= L:
            l0c_to_l1_bf16(L1_vnew, l0c_32p_a, C, panel, unit_flag=3)
            T.ascend_set_flag("FIX_MTE1", 1)
        else:
            T.dual_copy(l0c_32p_a, u_tail_ub, unit_flag_ctrl=3)
            pair_set("PIPE_FIX", 14)
        T.ascend_set_flag("FIX_M", 1)

        # 3. O_inter = Q_neg @ H_neg -> l0c_32p_b (ZERO MTE1!)
        T.ascend_wait_flag("FIX_M", 3)
        T.gemm(l0a_q, l0b_h, l0c_32p_b, transpose_B=True, clear_accum=True)

        # While V_new + O_inter run on Cube, load +A_qk -> l0a_32x32, release k_slot EARLY, load L1_vnew -> l0b_wu!
        T.ascend_wait_flag("M_MTE1", 1)
        T.copy(L1_rec_ma[k_slot, C : 2 * C, :], l0a_32x32)
        T.ascend_set_flag("MTE1_MTE2", k_slot)
        if c_base + C <= L:
            T.ascend_wait_flag("FIX_MTE1", 1)
        else:
            pair_wait("PIPE_MTE1", 7)
        T.copy(L1_vnew, l0b_wu[:panel, :], transpose=True)
        T.ascend_wait_flag("FIX_M", 2)
        sync("MTE1_M", 0)

        # 4. Upd_neg = K_neg_neg^T @ V_new -> direct_ub (ZERO MTE1! l0a_128x32 already loaded!)
        T.gemm(l0a_128x32, l0b_wu[:panel, :], l0c_upd, transpose_B=True, clear_accum=True, unit_flag_ctrl=3)
        T.dual_copy(l0c_upd, direct_ub, unit_flag_ctrl=3)
        pair_set("PIPE_FIX", 12)
        T.ascend_set_flag("FIX_M", 2)

        # 5. O_intra = (+A_qk) @ V_new -> Y (ZERO MTE1! l0a_32x32 & l0b_wu already loaded!)
        T.gemm(l0a_32x32, l0b_wu[:panel, :], l0c_32p_b, transpose_B=True, clear_accum=False, unit_flag_ctrl=3)
        sync("M_MTE1", 0)
        if c_base + C <= L:
            T.copy(l0c_32p_b, Y[b, c_base : c_base + C, h, start_v : start_v + panel], unit_flag_ctrl=3)
        else:
            T.dual_copy(l0c_32p_b, u_tail_ub, unit_flag_ctrl=3)
            pair_set("PIPE_FIX", 13)
        T.ascend_set_flag("FIX_M", 3)

    @T.macro
    def cube_run_prep_score(my_pair, L1_score_a, L1_score_b, l0a_64x128, l0b_score, l0c_score0, l0c_score1, score_ub):
        T.ascend_wait_flag("FIX_M", 4)
        T.ascend_cross_core_wait_flag(4, "PIPE_MTE1", 0)
        T.copy(L1_score_a[0, :, :], l0a_64x128)
        T.copy(L1_score_b[0, :, :], l0b_score)
        sync("MTE1_M", 0)
        T.gemm(l0a_64x128, l0b_score, l0c_score0, transpose_B=True, clear_accum=True, unit_flag_ctrl=3)
        T.copy(l0c_score0, score_ub[:64, :], sub_blockid=0, unit_flag_ctrl=3)
        T.ascend_cross_core_set_flag(4, "PIPE_FIX", 1)
        sync("M_MTE1", 0)

        T.ascend_cross_core_wait_flag(4, "PIPE_MTE1", 16)
        if my_pair * 64 + C < L:
            T.copy(L1_score_a[1, :, :], l0a_64x128)
            T.copy(L1_score_b[1, :, :], l0b_score)
            sync("MTE1_M", 0)
            T.gemm(l0a_64x128, l0b_score, l0c_score1, transpose_B=True, clear_accum=True, unit_flag_ctrl=3)
            T.copy(l0c_score1, score_ub[:64, :], sub_blockid=1, unit_flag_ctrl=3)
            T.ascend_cross_core_set_flag(4, "PIPE_FIX", 17)
            sync("M_MTE1", 0)
        else:
            T.ascend_cross_core_set_flag(4, "PIPE_FIX", 17)
        T.ascend_set_flag("FIX_M", 4)

    @T.macro
    def cube_run_prep_merge1(L1_merge_a, L1_merge_c, l0a_m32, l0b_m32, l0c_merge0):
        T.ascend_wait_flag("FIX_M", 5)
        pair_wait("PIPE_MTE1", 2)
        T.copy(L1_merge_a, l0a_m32)
        T.copy(L1_merge_c, l0b_m32, transpose=True)
        sync("MTE1_M", 0)
        T.gemm(l0a_m32, l0b_m32, l0c_merge0, transpose_B=True, clear_accum=True, unit_flag_ctrl=3)
        l0c_to_l1_fp32(L1_merge_a, l0c_merge0, C, C, unit_flag=3)
        T.ascend_set_flag("FIX_MTE1", 2)
        T.ascend_set_flag("M_MTE1", 2)

    @T.macro
    def cube_run_prep_merge2(L1_merge_a, L1_merge_b, l0a_m32, l0b_m32, l0c_merge1, ai_21, do_sync_m):
        T.ascend_wait_flag("M_MTE1", 2)
        T.copy(L1_merge_b, l0b_m32, transpose=True)
        T.ascend_wait_flag("FIX_MTE1", 2)
        T.copy(L1_merge_a, l0a_m32)
        sync("MTE1_M", 0)
        T.gemm(l0a_m32, l0b_m32, l0c_merge1, transpose_B=True, clear_accum=True, unit_flag_ctrl=3)
        T.dual_copy(l0c_merge1, ai_21, unit_flag_ctrl=3)
        pair_set("PIPE_FIX", 3)
        T.ascend_set_flag("FIX_M", 5)
        if do_sync_m:
            sync("M_MTE1", 0)

    @T.macro
    def cube_run_prep_w_to_ws(
        my_pair, local_h, s_wr, slot_pair,
        L1_m_pos, L1_score_a, l0a_32x32, l0b_wu, l0c_w0, l0c_w1, WS_QKW, signal_l1_done,
    ):
        T.ascend_wait_flag("FIX_M", 6)
        pair_wait("PIPE_MTE1", 4)
        T.copy(L1_m_pos[0, :, :], l0a_32x32)
        T.copy(L1_score_a[0, C:, :], l0b_wu, transpose=True)
        sync("MTE1_M", 0)
        T.gemm(l0a_32x32, l0b_wu, l0c_w0, transpose_B=True, clear_accum=True, unit_flag_ctrl=3)
        T.copy(l0c_w0, WS_QKW[local_h, s_wr, slot_pair * 2, 2 * C : 3 * C, :], unit_flag_ctrl=3, l2_cache_ctrl="NORMAL_FV")
        sync("M_MTE1", 0)
        if my_pair * 64 + C < L:
            T.copy(L1_m_pos[1, :, :], l0a_32x32)
            T.copy(L1_score_a[1, C:, :], l0b_wu, transpose=True)
            sync("MTE1_M", 0)
            T.gemm(l0a_32x32, l0b_wu, l0c_w1, transpose_B=True, clear_accum=True, unit_flag_ctrl=3)
            T.copy(l0c_w1, WS_QKW[local_h, s_wr, slot_pair * 2 + 1, 2 * C : 3 * C, :], unit_flag_ctrl=3, l2_cache_ctrl="NORMAL_FV")
            sync("M_MTE1", 0)
        if signal_l1_done:
            pair_set("PIPE_MTE1", 10)
        T.ascend_set_flag("FIX_M", 6)

    @T.macro
    def aiv_handle_tail_v(c_base, sid, b, h, start_v, V, v_tail_ub, nz_v_tail, L1_rec_v, k_slot):
        if sid == 0:
            n_t = T.cast(L - c_base, "int32")
            T.copy(V[b, c_base : c_base + n_t, h, start_v : start_v + panel], v_tail_ub[:n_t, :])
            sync("MTE2_V", 2)
            with T.SimdVF():
                m32 = S.pset(32)
                m16 = S.pset(16)
                z_b16 = S.vcvt(S.vdup(T.float32(0), "float32", m32), "bfloat16", m32, part=0)
                if panel == 64:
                    m16_64 = S.pset(16, "PAT_VL64")
                    for i in T.serial(C):
                        if i >= n_t:
                            S.vsts(v_tail_ub[i, 0], z_b16, m16_64, "NORM_B16", extent=64)
                    S.mem_bar("VST_VLD")
                    for pair in T.serial(C // 2):
                        r0 = pair * 2
                        r1 = r0 + 1
                        v0 = S.vcvt(S.vld(v_tail_ub[r0, 0], "UNPK_B16"), "float32", part=0)
                        v1 = S.vcvt(S.vld(v_tail_ub[r1, 0], "UNPK_B16"), "float32", part=0)
                        pack_bf16_64_pair(v0, v1, nz_v_tail, r0, 33, m32, m16, m16_64, z_b16)
                else:
                    m16_32 = S.pset(16, "PAT_VL32")
                    for i in T.serial(C):
                        if i >= n_t:
                            S.vsts(v_tail_ub[i, 0], z_b16, m16_32, "NORM_B16", extent=32)
                    S.mem_bar("VST_VLD")
                    for pair in T.serial(C // 2):
                        r0 = pair * 2
                        r1 = r0 + 1
                        v0 = S.vcvt(S.vld(v_tail_ub[r0, 0], "UNPK_B16"), "float32", part=0)
                        v1 = S.vcvt(S.vld(v_tail_ub[r1, 0], "UNPK_B16"), "float32", part=0)
                        pack_bf16_32_pair(v0, v1, nz_v_tail, r0, 33, m32, m16, m16_32, z_b16)
            sync("V_MTE3", 2)
            T.copy(nz_v_tail[:32, :], L1_rec_v[k_slot, :, :])
            T.ascend_cross_core_set_flag(4, "PIPE_MTE3", 8)
            sync("MTE3_V", 2)
        else:
            T.ascend_cross_core_set_flag(4, "PIPE_MTE3", 8)

    @T.macro
    def aiv_handle_tail_vnew(c_base, sid, u_tail_ub, nz_state, L1_vnew):
        T.ascend_cross_core_wait_flag(4, "PIPE_V", 14)
        n_t = T.cast(L - c_base, "int32")
        T.ascend_wait_flag("MTE3_V", 3)
        with T.SimdVF():
            m32 = S.pset(32)
            m16 = S.pset(16)
            z = S.vdup(T.float32(0), "float32", m32)
            z_b16 = S.vcvt(z, "bfloat16", m32, part=0)
            if panel == 64:
                m16_64 = S.pset(16, "PAT_VL64")
                for r in T.serial(16):
                    if sid * 16 + r >= n_t:
                        S.vsts(u_tail_ub[r, 0], z, m32, "NORM_B32")
                S.mem_bar("VST_VLD")
                for pair in T.serial(8):
                    r0 = pair * 2
                    r1 = r0 + 1
                    pack_bf16_64_pair(S.vld(u_tail_ub[r0, 0]), S.vld(u_tail_ub[r1, 0]), nz_state, r0, 65, m32, m16, m16_64, z_b16)
            else:
                m32_32 = S.pset(32, "PAT_VL32")
                m16_32 = S.pset(16, "PAT_VL32")
                lane = S.vci(0, "int32")
                sh_p32 = S.vadd(lane, S.vdup(32, "int32", m32), m32)
                for r in T.serial(16):
                    if sid * 16 + r >= n_t:
                        S.vsts(u_tail_ub[r, 0], z, m32_32, "NORM_B32", extent=32)
                S.mem_bar("VST_VLD")
                for pair in T.serial(8):
                    r0 = pair * 2
                    r1 = r0 + 1
                    u_pair = S.vld(u_tail_ub[r0, 0])
                    pack_bf16_32_pair(u_pair, S.vselr(u_pair, sh_p32), nz_state, r0, 65, m32, m16, m16_32, z_b16)
        sync("V_MTE3", 3)
        T.dual_copy(nz_state[:16, :], L1_vnew)
        T.ascend_cross_core_set_flag(4, "PIPE_MTE3", 7)
        T.ascend_set_flag("MTE3_V", 3)

    @T.macro
    def aiv_handle_tail_y(c_base, sid, b, h, start_v, u_tail_ub, y_tail_ub, Y):
        T.ascend_cross_core_wait_flag(4, "PIPE_V", 13)
        n_t = T.cast(L - c_base, "int32")
        with T.SimdVF():
            m32 = S.pset(32)
            m16 = S.pset(16)
            z_b16 = S.vcvt(S.vdup(T.float32(0), "float32", m32), "bfloat16", m32, part=0)
            if panel == 64:
                m16_64 = S.pset(16, "PAT_VL64")
                for pair in T.serial(8):
                    r0 = pair * 2
                    r1 = r0 + 1
                    m0 = S.vadd(S.vcvt(S.vld(u_tail_ub[r0, 0]), "bfloat16", m32, part=0), S.vcvt(S.vld(u_tail_ub[r1, 0]), "bfloat16", m32, part=1), m16)
                    v0, v1 = S.vdintlv(m0, z_b16)
                    S.vsts(y_tail_ub[r0, 0], v0, m16_64, "NORM_B16", extent=64)
                    S.vsts(y_tail_ub[r1, 0], v1, m16_64, "NORM_B16", extent=64)
            else:
                m16_32 = S.pset(16, "PAT_VL32")
                lane = S.vci(0, "int32")
                sh_p32 = S.vadd(lane, S.vdup(32, "int32", m32), m32)
                for pair in T.serial(8):
                    r0 = pair * 2
                    r1 = r0 + 1
                    u_pair = S.vld(u_tail_ub[r0, 0])
                    m0 = S.vadd(S.vcvt(u_pair, "bfloat16", m32, part=0), S.vcvt(S.vselr(u_pair, sh_p32), "bfloat16", m32, part=1), m16)
                    v0, v1 = S.vdintlv(m0, z_b16)
                    S.vsts(y_tail_ub[r0, 0], v0, m16_32, "NORM_B16", extent=32)
                    S.vsts(y_tail_ub[r1, 0], v1, m16_32, "NORM_B16", extent=32)
        sync("V_MTE3", 2)
        if sid == 0:
            n_y = T.min(16, n_t)
            if n_y > 0:
                T.copy(y_tail_ub[:n_y, :], Y[b, c_base : c_base + n_y, h, start_v : start_v + panel])
        else:
            if n_t > 16:
                n_y = n_t - 16
                T.copy(y_tail_ub[:n_y, :], Y[b, c_base + 16 : c_base + 16 + n_y, h, start_v : start_v + panel])
        sync("MTE3_V", 2)

    @T.prim_func
    def kda_wy_c32_coop_kernel(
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
        WS_QKW: T.Tensor((max_heads, _RING_SLOTS, chunks_per_macro, 96, D), dtype),
        WS_MA: T.Tensor((max_heads, _RING_SLOTS, chunks_per_macro, 64, C), dtype),
        WS_E: T.Tensor((max_heads, _RING_SLOTS, 2, chunks_per_macro, 2, 64), "float32"),
        head_offset: T.int64,
        n_heads: T.int32,
    ):
        with T.Kernel(n_heads * P) as bid:
            local_h = bid // P
            part = bid % P
            gh = head_offset + T.cast(local_h, "int64")
            b = gh // H
            h = gh % H
            start_v = part * panel

            # UB allocations (~195-199 KiB / 248 KiB for P=2, ~175 KiB for P=4)
            state_fp32 = T.alloc_shared((64, panel), "float32")
            direct_ub = T.alloc_shared((64, panel), "float32")
            g_ub = T.alloc_shared((2, C, D), "float32")
            q_ub = T.alloc_shared((2, C, D), dtype)
            k_ub = T.alloc_shared((2, C, D), dtype)
            beta_ub = T.alloc_shared((2, C, 8), "float32")
            v_tail_ub = T.alloc_shared((C, panel), dtype)
            nz_v_tail = T.alloc_shared((33, panel), dtype)
            y_tail_ub = T.alloc_shared((16, panel), dtype)
            u_tail_ub = T.alloc_shared((16, panel), "float32")
            nz_64x128 = T.alloc_shared((65, D), dtype)
            nz_state = T.alloc_shared((65, panel), dtype)
            nz_32a = T.alloc_shared((33, D), dtype)
            nd_qkn = T.alloc_shared((64, D), dtype)
            nd_ma = T.alloc_shared((64, C), dtype)
            score_ub = T.alloc_shared((65, C), "float32")
            ai_diag = T.alloc_shared((16, 64), "float32")
            ai_21 = T.alloc_shared((16, C), "float32")
            merge_nz_a = T.alloc_shared((17, C), "float32")
            merge_nz_b = T.alloc_shared((17, C), "float32")
            merge_nz_c = T.alloc_shared((17, C), "float32")
            nz_m_pos = T.alloc_shared((33, C), dtype)
            g_ref = T.alloc_shared((1, D), "float32")
            qk_inv_ub = T.alloc_shared((64,), "float32")
            comb_dec = T.alloc_shared((64,), "float32")
            e_out_ub = T.alloc_shared((2, 2, 64), "float32")
            e_rec_ub = T.alloc_shared((chunks_per_macro, 2, 64), "float32")
            e_rec_2d = T.view(e_rec_ub, shape=(chunks_per_macro * 2, 64), dtype="float32")
            prev_end = T.alloc_shared((1, 64), "float32")
            dt_b = T.alloc_shared((1, D), "float32") if has_dt_bias else g_ref
            a_log_ub = T.alloc_shared((8,), "float32") if has_a_log else g_ref

            T.annotate_layout(
                {
                    nz_64x128: make_ascend_compact_nz_layout(nz_64x128),
                    nz_state: make_ascend_compact_nz_layout(nz_state),
                    nz_32a: make_ascend_compact_nz_layout(nz_32a),
                    nz_v_tail: make_ascend_compact_nz_layout(nz_v_tail),
                    merge_nz_a: make_ascend_compact_nz_layout(merge_nz_a),
                    merge_nz_b: make_ascend_compact_nz_layout(merge_nz_b),
                    merge_nz_c: make_ascend_compact_nz_layout(merge_nz_c),
                    nz_m_pos: make_ascend_compact_nz_layout(nz_m_pos),
                }
            )

            L1_score_a = T.alloc_l1((2, 64, D), dtype)
            L1_score_b = T.alloc_l1((2, C, D), dtype)
            L1_merge_a = T.alloc_l1((C, C), "float32")
            L1_merge_b = T.alloc_l1((C, C), "float32")
            L1_merge_c = T.alloc_l1((C, C), "float32")
            L1_m_pos = T.alloc_l1((2, C, C), dtype)

            L1_rec_qkw = T.alloc_l1((2, 96, D), dtype)
            L1_rec_ma = T.alloc_l1((2, 64, C), dtype)
            L1_rec_v = T.alloc_l1((2, C, panel), dtype)
            L1_h = T.alloc_l1((D, panel), dtype)
            L1_vnew = T.alloc_l1((C, panel), dtype)

            # L0A (38 KiB / 64 KiB), L0B (36 KiB / 64 KiB), L0C (104 KiB / 256 KiB)
            l0a_64x128 = T.alloc_l0a((64, D), dtype)
            l0a_q = T.alloc_l0a((C, D), dtype)
            l0a_32x32 = T.alloc_l0a((C, C), dtype)
            l0a_128x32 = T.alloc_l0a((D, C), dtype)
            l0a_m32 = T.alloc_l0a((C, C), "float32")
            l0b_score = T.alloc_l0b((C, D), dtype)
            l0b_wu = T.alloc_l0b((D, C), dtype)
            l0b_h = T.alloc_l0b((panel, D), dtype)
            l0b_m32 = T.alloc_l0b((C, C), "float32")
            l0c_score0 = T.alloc_l0c((64, C), "float32")
            l0c_score1 = T.alloc_l0c((64, C), "float32")
            l0c_merge0 = T.alloc_l0c((C, C), "float32")
            l0c_merge1 = T.alloc_l0c((C, C), "float32")
            l0c_w0 = T.alloc_l0c((C, D), "float32")
            l0c_w1 = T.alloc_l0c((C, D), "float32")
            l0c_32p_a = T.alloc_l0c((C, panel), "float32")
            l0c_32p_b = T.alloc_l0c((C, panel), "float32")
            l0c_upd = T.alloc_l0c((D, panel), "float32")

            npairs = T.cast((L + 63) // 64, "int32")
            n_macro = (npairs + pairs_per_macro - 1) // pairs_per_macro

            with T.Cube():
                if use_hf32:
                    T.set_hf32_mode("nearest_even")
                else:
                    T.set_hf32_mode(None)
                T.ascend_set_flag("MTE1_MTE2", 0)
                T.ascend_set_flag("MTE1_MTE2", 1)
                T.ascend_set_flag("FIX_M", 1)
                T.ascend_set_flag("FIX_M", 2)
                T.ascend_set_flag("FIX_M", 3)
                T.ascend_set_flag("FIX_M", 4)
                T.ascend_set_flag("FIX_M", 5)
                T.ascend_set_flag("FIX_M", 6)
                for m in T.serial(n_macro + 1):
                    s_wr = m % _RING_SLOTS
                    s_rd = (m - 1) % _RING_SLOTS
                    do_rec = m > 0

                    if not do_rec:
                        # m == 0: Prep(0) all macro_pairs + prefetch V(m=1, k=0) BEFORE barrier!
                        T.ascend_wait_flag("MTE1_MTE2", 0)
                        if C <= L:
                            T.copy(V[b, 0:C, h, start_v : start_v + panel], L1_rec_v[0, :, :])
                        for mp in range(macro_pairs):
                            pair_idx_i = (m * macro_pairs + mp) * P + part
                            my_pair_mp = T.cast(pair_idx_i, "int64")
                            if (m < n_macro) and (pair_idx_i < npairs):
                                cube_run_prep_score(my_pair_mp, L1_score_a, L1_score_b, l0a_64x128, l0b_score, l0c_score0, l0c_score1, score_ub)
                                cube_run_prep_merge1(L1_merge_a, L1_merge_c, l0a_m32, l0b_m32, l0c_merge0)
                                cube_run_prep_merge2(L1_merge_a, L1_merge_b, l0a_m32, l0b_m32, l0c_merge1, ai_21, True)
                                cube_run_prep_w_to_ws(
                                    my_pair_mp, local_h, s_wr, mp * P + part,
                                    L1_m_pos, L1_score_a, l0a_32x32, l0b_wu, l0c_w0, l0c_w1, WS_QKW,
                                    (mp + 1 < macro_pairs) and (((mp + 1) * P + part) < npairs),
                                )
                    elif m < n_macro:
                        # Steady-state overlapped macro-step: Rec(m-1) + Prep(m)
                        rec_base = T.cast((m - 1) * chunks_per_macro, "int64") * C
                        nxt_rec_base = T.cast(m * chunks_per_macro, "int64") * C
                        cube_prefetch_rec_l2_only(0, local_h, s_rd, 0, WS_QKW, WS_MA, L1_rec_qkw, L1_rec_ma)
                        for k in T.serial(chunks_per_macro):
                            k_slot = k % 2
                            c_k = rec_base + T.cast(k, "int64") * C
                            T.ascend_wait_flag("MTE2_MTE1", k_slot)
                            if k == 0:
                                sync("MTE1_MTE2", 7)
                            if k + 1 < chunks_per_macro:
                                cube_prefetch_rec_full(
                                    (k + 1) % 2, local_h, s_rd, k + 1, rec_base + T.cast(k + 1, "int64") * C, b, h, start_v,
                                    WS_QKW, WS_MA, V, L1_rec_qkw, L1_rec_ma, L1_rec_v,
                                )
                            else:
                                T.ascend_wait_flag("MTE1_MTE2", 0)
                                if nxt_rec_base + C <= L:
                                    T.copy(V[b, nxt_rec_base : nxt_rec_base + C, h, start_v : start_v + panel], L1_rec_v[0, :, :])

                            mp = k // chunks_per_mp
                            kk = k % chunks_per_mp
                            pair_idx_i = (m * macro_pairs + mp) * P + part
                            my_pair_mp = T.cast(pair_idx_i, "int64")

                            # 1. Rec(k) Part 1: U = M @ V + overlapped preload of Q_neg / K_neg_neg^T / +W
                            cube_exec_rec_part1_u(
                                k_slot, c_k, L1_rec_qkw, L1_rec_ma, L1_rec_v,
                                l0a_32x32, l0a_64x128, l0a_q, l0a_128x32, l0b_wu, l0c_32p_a,
                            )

                            # 2. Interleaved Merge2 (kk==3 for P=2, kk==4 for P=4):
                            #    Merge1's FIX_MTE1(2) already drained behind Rec(k-1) tail + U!
                            #    Merge2 Cube overlaps with L1_h load in Rec(k) Part 2!
                            if pair_idx_i < npairs:
                                if (P == 2 and kk == 3) or (P == 4 and kk == 4):
                                    cube_run_prep_merge2(L1_merge_a, L1_merge_b, l0a_m32, l0b_m32, l0c_merge1, ai_21, False)

                            # 3. Rec(k) Part 2: V_new + O_inter + Upd_neg + O_intra (zero-gap MTE1!)
                            cube_exec_rec_part2_rest(
                                k_slot, c_k, b, h, start_v, Y,
                                L1_rec_ma, L1_h, L1_vnew,
                                l0a_32x32, l0a_64x128, l0a_q, l0a_128x32, l0b_wu, l0b_h,
                                l0c_32p_a, l0c_32p_b, l0c_upd, direct_ub, u_tail_ub,
                            )

                            # 4. Prep Cube phases staggered across chunks: Score -> Merge1 (non-blocking!) -> W
                            if pair_idx_i < npairs:
                                if P == 2:
                                    if kk == 1:
                                        cube_run_prep_score(my_pair_mp, L1_score_a, L1_score_b, l0a_64x128, l0b_score, l0c_score0, l0c_score1, score_ub)
                                    if kk == 2:
                                        cube_run_prep_merge1(L1_merge_a, L1_merge_c, l0a_m32, l0b_m32, l0c_merge0)
                                    if kk == 3:
                                        cube_run_prep_w_to_ws(
                                            my_pair_mp, local_h, s_wr, mp * P + part,
                                            L1_m_pos, L1_score_a, l0a_32x32, l0b_wu, l0c_w0, l0c_w1, WS_QKW, False,
                                        )
                                else:
                                    if kk == 2:
                                        cube_run_prep_score(my_pair_mp, L1_score_a, L1_score_b, l0a_64x128, l0b_score, l0c_score0, l0c_score1, score_ub)
                                    if kk == 3:
                                        cube_run_prep_merge1(L1_merge_a, L1_merge_c, l0a_m32, l0b_m32, l0c_merge0)
                                    if kk == 4:
                                        cube_run_prep_w_to_ws(
                                            my_pair_mp, local_h, s_wr, mp * P + part,
                                            L1_m_pos, L1_score_a, l0a_32x32, l0b_wu, l0c_w0, l0c_w1, WS_QKW, False,
                                        )
                    else:
                        # m == n_macro: Final Rec(n_macro - 1) only
                        rec_base = T.cast((m - 1) * chunks_per_macro, "int64") * C
                        if rec_base < L:
                            cube_prefetch_rec_l2_only(0, local_h, s_rd, 0, WS_QKW, WS_MA, L1_rec_qkw, L1_rec_ma)
                        for k in T.serial(chunks_per_macro):
                            c_k = rec_base + T.cast(k, "int64") * C
                            if c_k < L:
                                T.ascend_wait_flag("MTE2_MTE1", k % 2)
                                if k == 0:
                                    sync("MTE1_MTE2", 7)
                                if k + 1 < chunks_per_macro and c_k + C < L:
                                    cube_prefetch_rec_full(
                                        (k + 1) % 2, local_h, s_rd, k + 1, c_k + C, b, h, start_v,
                                        WS_QKW, WS_MA, V, L1_rec_qkw, L1_rec_ma, L1_rec_v,
                                    )
                                cube_exec_rec_part1_u(
                                    k % 2, c_k, L1_rec_qkw, L1_rec_ma, L1_rec_v,
                                    l0a_32x32, l0a_64x128, l0a_q, l0a_128x32, l0b_wu, l0c_32p_a,
                                )
                                cube_exec_rec_part2_rest(
                                    k % 2, c_k, b, h, start_v, Y,
                                    L1_rec_ma, L1_h, L1_vnew,
                                    l0a_32x32, l0a_64x128, l0a_q, l0a_128x32, l0b_wu, l0b_h,
                                    l0c_32p_a, l0c_32p_b, l0c_upd, direct_ub, u_tail_ub,
                                )

                    # SINGLE global L2 barrier per macro-step (only on AIC PIPE_FIX!)
                    if m < n_macro:
                        pair_wait("PIPE_FIX", 9)
                        T.ascend_sync_inter_arrive("PIPE_FIX", 14)
                        T.ascend_sync_inter_wait("PIPE_FIX", 14)
                        pair_set("PIPE_FIX", 15)
                        sync("FIX_MTE2", 7)

                T.ascend_wait_flag("MTE1_MTE2", 0)
                T.ascend_wait_flag("MTE1_MTE2", 1)
                T.ascend_wait_flag("FIX_M", 1)
                T.ascend_wait_flag("FIX_M", 2)
                T.ascend_wait_flag("FIX_M", 3)
                T.ascend_wait_flag("FIX_M", 4)
                T.ascend_wait_flag("FIX_M", 5)
                T.ascend_wait_flag("FIX_M", 6)

            with T.Vector() as sid:
                T.copy(Init[b, h, sid * 64 : (sid + 1) * 64, start_v : start_v + panel], state_fp32)
                if has_dt_bias:
                    T.copy(DTBias[h, :], dt_b[0, :])
                if has_a_log:
                    T.copy(ALog[h : h + 1], a_log_ub[:1])
                c0_p = T.cast(part * 64 + sid * C, "int64")
                if part < npairs and c0_p < L:
                    n0_p = T.cast(T.min(T.cast(C, "int64"), L - c0_p), "int32")
                    T.copy(Q[b, c0_p : c0_p + n0_p, h, :], q_ub[0, :n0_p, :])
                    T.copy(K[b, c0_p : c0_p + n0_p, h, :], k_ub[0, :n0_p, :])
                    T.copy(G[b, c0_p : c0_p + n0_p, h, :], g_ub[0, :n0_p, :])
                    T.copy(Beta[b, c0_p : c0_p + n0_p, h : h + 1], beta_ub[0, :n0_p, :1])
                sync("MTE2_V", 0)

                T.ascend_set_flag("MTE3_V", 0)
                T.ascend_set_flag("MTE3_V", 1)
                T.ascend_set_flag("MTE3_V", 3)
                T.ascend_set_flag("MTE3_V", 4)
                T.ascend_set_flag("MTE3_V", 5)

                for m in T.serial(n_macro + 1):
                    s_wr = m % _RING_SLOTS
                    s_rd = (m - 1) % _RING_SLOTS
                    s_nxt = (m + 1) % _RING_SLOTS
                    do_rec = m > 0

                    if do_rec:
                        # Single contiguous burst DMA for all chunks_per_macro of this sid's WS_E!
                        T.copy(
                            WS_E[local_h, s_rd, sid, :, :, :],
                            e_rec_ub,
                            l2_cache_ctrl="NORMAL_FV",
                        )
                        T.ascend_set_flag("MTE2_V", 1)

                    if not do_rec:
                        for mp in range(macro_pairs):
                            ub_cur_mp = mp % 2
                            ub_nxt_mp = (mp + 1) % 2
                            pair_i = mp * P + part
                            my_pair_mp = T.cast(pair_i, "int64")
                            my_chunk_mp = (mp * P + part) * 2 + sid
                            c_p_mp = my_pair_mp * 64 + T.cast(sid, "int64") * C
                            do_prep_pair_mp = (m < n_macro) and (pair_i < npairs)
                            do_prep_c_mp = do_prep_pair_mp and (c_p_mp < L)

                            nxt_pair_i = (mp + 1) * P + part
                            nxt_c_p = T.cast(nxt_pair_i, "int64") * 64 + T.cast(sid, "int64") * C
                            do_nxt_mp = (nxt_pair_i < npairs) and (nxt_c_p < L)

                            if mp > 0 and do_prep_c_mp:
                                T.ascend_wait_flag("MTE2_V", 0)
                            if do_nxt_mp:
                                if mp > 0:
                                    sync("V_MTE2", 0)
                                n_np = T.cast(T.min(T.cast(C, "int64"), L - nxt_c_p), "int32")
                                T.copy(Q[b, nxt_c_p : nxt_c_p + n_np, h, :], q_ub[ub_nxt_mp, :n_np, :])
                                T.copy(K[b, nxt_c_p : nxt_c_p + n_np, h, :], k_ub[ub_nxt_mp, :n_np, :])
                                T.copy(G[b, nxt_c_p : nxt_c_p + n_np, h, :], g_ub[ub_nxt_mp, :n_np, :])
                                T.copy(Beta[b, nxt_c_p : nxt_c_p + n_np, h : h + 1], beta_ub[ub_nxt_mp, :n_np, :1])
                                T.ascend_set_flag("MTE2_V", 0)

                            if do_prep_pair_mp:
                                if mp > 0:
                                    T.ascend_cross_core_wait_flag(4, "PIPE_MTE3", 10)
                                if do_prep_c_mp:
                                    T.ascend_wait_flag("MTE3_V", 1)
                                    prep_part1_and_store_e(
                                        q_ub, k_ub, g_ub, beta_ub, ub_cur_mp, dt_b, a_log_ub,
                                        T.cast(T.min(T.cast(C, "int64"), L - c_p_mp), "int32"),
                                        g_ref, e_out_ub, WS_E, local_h, s_wr, my_chunk_mp,
                                    )
                                    T.ascend_wait_flag("MTE3_V", 0)
                                    prep_part2_l2norm(q_ub, k_ub, ub_cur_mp, qk_inv_ub)
                                    prep_part2_rows(q_ub, k_ub, g_ub, ub_cur_mp, g_ref, qk_inv_ub, nz_64x128, nz_32a, nd_qkn, 0, C)
                                    prep_part2_emit(sid, nz_64x128, nz_32a, nd_qkn, L1_score_a, L1_score_b, WS_QKW, local_h, s_wr, my_chunk_mp)
                                else:
                                    T.ascend_cross_core_set_flag(4, "PIPE_MTE3", 0)
                                T.ascend_cross_core_wait_flag(4, "PIPE_V", 1)
                                if do_prep_c_mp:
                                    T.ascend_wait_flag("MTE3_V", 4)
                                    solve_16x16_emit_merge_and_aqk(
                                        score_ub, beta_ub, ub_cur_mp, sid, ai_diag, merge_nz_a, merge_nz_b, merge_nz_c,
                                        nd_ma, L1_merge_a, L1_merge_b, L1_merge_c,
                                        WS_MA, local_h, s_wr, my_chunk_mp,
                                    )
                                else:
                                    T.ascend_cross_core_set_flag(4, "PIPE_MTE3", 2)
                                T.ascend_cross_core_wait_flag(4, "PIPE_V", 3)
                                if do_prep_c_mp:
                                    T.ascend_wait_flag("MTE3_V", 5)
                                    pack_m_pos_l1_and_ws(
                                        ai_diag, ai_21, beta_ub, ub_cur_mp, sid, nz_m_pos, nd_ma, L1_m_pos,
                                        WS_MA, local_h, s_wr, my_chunk_mp,
                                    )
                                else:
                                    T.ascend_cross_core_set_flag(4, "PIPE_MTE3", 4)

                            if mp + 1 == macro_pairs and do_nxt_mp:
                                T.ascend_wait_flag("MTE2_V", 0)
                                T.ascend_wait_flag("MTE3_V", 1)
                                prep_part1_and_store_e(
                                    q_ub, k_ub, g_ub, beta_ub, ub_nxt_mp, dt_b, a_log_ub,
                                    T.cast(T.min(T.cast(C, "int64"), L - nxt_c_p), "int32"),
                                    g_ref, e_out_ub, WS_E, local_h, s_nxt, part * 2 + sid,
                                )
                    elif m < n_macro:
                        T.ascend_wait_flag("MTE2_V", 1)
                        for k in T.serial(chunks_per_macro):
                            T.ascend_wait_flag("MTE3_V", 3)
                            if m == 1 and k == 0:
                                pack_state_mid_only(state_fp32, e_rec_2d, 0, comb_dec, nz_state, L1_h)
                            elif k == 0:
                                update_and_pack_state(state_fp32, direct_ub, prev_end, 0, e_rec_2d, 0, comb_dec, nz_state, L1_h, True)
                            else:
                                update_and_pack_state(state_fp32, direct_ub, e_rec_2d, (k - 1) * 2 + 1, e_rec_2d, k * 2, comb_dec, nz_state, L1_h, True)

                            mp = k // chunks_per_mp
                            kk = k % chunks_per_mp
                            ub_cur_mp = (m * macro_pairs + mp) % 2
                            ub_nxt_mp = (m * macro_pairs + mp + 1) % 2
                            pair_i = (m * macro_pairs + mp) * P + part
                            my_chunk_mp = (mp * P + part) * 2 + sid
                            c_p_mp = T.cast(pair_i, "int64") * 64 + T.cast(sid, "int64") * C
                            do_prep_pair_mp = pair_i < npairs
                            do_prep_c_mp = do_prep_pair_mp and (c_p_mp < L)

                            nxt_pair_i = (m * macro_pairs + mp + 1) * P + part
                            nxt_c_p = T.cast(nxt_pair_i, "int64") * 64 + T.cast(sid, "int64") * C
                            nxt_s_wr = T.if_then_else(mp + 1 < macro_pairs, s_wr, s_nxt)
                            nxt_mp_slot = (mp + 1) % macro_pairs
                            nxt_chunk_mp = (nxt_mp_slot * P + part) * 2 + sid
                            do_nxt_mp = (nxt_pair_i < npairs) and (nxt_c_p < L)

                            if P == 2:
                                # Spread AIV HBM prefetch OUT of kk==1 (where nd_qkn L2 write runs):
                                #   kk==0: G+Beta (16 KB) -> MTE2_V(0); kk==2: Q+K (16 KB) -> MTE2_V(2)
                                if kk == 0 and do_nxt_mp:
                                    sync("V_MTE2", 0)
                                    n_np = T.cast(T.min(T.cast(C, "int64"), L - nxt_c_p), "int32")
                                    T.copy(G[b, nxt_c_p : nxt_c_p + n_np, h, :], g_ub[ub_nxt_mp, :n_np, :])
                                    T.copy(Beta[b, nxt_c_p : nxt_c_p + n_np, h : h + 1], beta_ub[ub_nxt_mp, :n_np, :1])
                                    T.ascend_set_flag("MTE2_V", 0)
                                if kk == 2 and do_nxt_mp:
                                    sync("V_MTE2", 2)
                                    n_np = T.cast(T.min(T.cast(C, "int64"), L - nxt_c_p), "int32")
                                    T.copy(Q[b, nxt_c_p : nxt_c_p + n_np, h, :], q_ub[ub_nxt_mp, :n_np, :])
                                    T.copy(K[b, nxt_c_p : nxt_c_p + n_np, h, :], k_ub[ub_nxt_mp, :n_np, :])
                                    T.ascend_set_flag("MTE2_V", 2)
                                if do_prep_pair_mp:
                                    if kk == 0:
                                        if do_prep_c_mp:
                                            T.ascend_wait_flag("MTE3_V", 0)
                                            prep_part2_l2norm(q_ub, k_ub, ub_cur_mp, qk_inv_ub)
                                            prep_part2_rows(q_ub, k_ub, g_ub, ub_cur_mp, g_ref, qk_inv_ub, nz_64x128, nz_32a, nd_qkn, 0, 12)
                                    if kk == 1:
                                        if do_prep_c_mp:
                                            prep_part2_rows(q_ub, k_ub, g_ub, ub_cur_mp, g_ref, qk_inv_ub, nz_64x128, nz_32a, nd_qkn, 12, C)
                                            prep_part2_emit(sid, nz_64x128, nz_32a, nd_qkn, L1_score_a, L1_score_b, WS_QKW, local_h, s_wr, my_chunk_mp)
                                        else:
                                            T.ascend_cross_core_set_flag(4, "PIPE_MTE3", 0)
                                    if kk == 2:
                                        T.ascend_cross_core_wait_flag(4, "PIPE_V", 1)
                                        if do_prep_c_mp:
                                            T.ascend_wait_flag("MTE3_V", 4)
                                            solve_16x16_emit_merge_and_aqk(
                                                score_ub, beta_ub, ub_cur_mp, sid, ai_diag, merge_nz_a, merge_nz_b, merge_nz_c,
                                                nd_ma, L1_merge_a, L1_merge_b, L1_merge_c,
                                                WS_MA, local_h, s_wr, my_chunk_mp,
                                            )
                                        else:
                                            T.ascend_cross_core_set_flag(4, "PIPE_MTE3", 2)
                                    if kk == 3:
                                        T.ascend_cross_core_wait_flag(4, "PIPE_V", 3)
                                        if do_prep_c_mp:
                                            T.ascend_wait_flag("MTE3_V", 5)
                                            pack_m_pos_l1_and_ws(
                                                ai_diag, ai_21, beta_ub, ub_cur_mp, sid, nz_m_pos, nd_ma, L1_m_pos,
                                                WS_MA, local_h, s_wr, my_chunk_mp,
                                            )
                                        else:
                                            T.ascend_cross_core_set_flag(4, "PIPE_MTE3", 4)
                                if kk == 3 and do_nxt_mp:
                                    T.ascend_wait_flag("MTE2_V", 0)
                                    T.ascend_wait_flag("MTE2_V", 2)
                                    T.ascend_wait_flag("MTE3_V", 1)
                                    prep_part1_and_store_e(
                                        q_ub, k_ub, g_ub, beta_ub, ub_nxt_mp, dt_b, a_log_ub,
                                        T.cast(T.min(T.cast(C, "int64"), L - nxt_c_p), "int32"),
                                        g_ref, e_out_ub, WS_E, local_h, nxt_s_wr, nxt_chunk_mp,
                                    )
                            else:
                                # P==4: spread AIV HBM prefetch OUT of kk==2 (nd_qkn) and kk==4 (W):
                                #   kk==0: G+Beta (16 KB) -> MTE2_V(0); kk==3: Q+K (16 KB) -> MTE2_V(2)
                                if kk == 0 and do_nxt_mp:
                                    sync("V_MTE2", 0)
                                    n_np = T.cast(T.min(T.cast(C, "int64"), L - nxt_c_p), "int32")
                                    T.copy(G[b, nxt_c_p : nxt_c_p + n_np, h, :], g_ub[ub_nxt_mp, :n_np, :])
                                    T.copy(Beta[b, nxt_c_p : nxt_c_p + n_np, h : h + 1], beta_ub[ub_nxt_mp, :n_np, :1])
                                    T.ascend_set_flag("MTE2_V", 0)
                                if kk == 3 and do_nxt_mp:
                                    sync("V_MTE2", 2)
                                    n_np = T.cast(T.min(T.cast(C, "int64"), L - nxt_c_p), "int32")
                                    T.copy(Q[b, nxt_c_p : nxt_c_p + n_np, h, :], q_ub[ub_nxt_mp, :n_np, :])
                                    T.copy(K[b, nxt_c_p : nxt_c_p + n_np, h, :], k_ub[ub_nxt_mp, :n_np, :])
                                    T.ascend_set_flag("MTE2_V", 2)
                                if do_prep_pair_mp:
                                    if kk == 0:
                                        if do_prep_c_mp:
                                            T.ascend_wait_flag("MTE3_V", 0)
                                            prep_part2_l2norm(q_ub, k_ub, ub_cur_mp, qk_inv_ub)
                                            prep_part2_rows(q_ub, k_ub, g_ub, ub_cur_mp, g_ref, qk_inv_ub, nz_64x128, nz_32a, nd_qkn, 0, 8)
                                    if kk == 1:
                                        if do_prep_c_mp:
                                            prep_part2_rows(q_ub, k_ub, g_ub, ub_cur_mp, g_ref, qk_inv_ub, nz_64x128, nz_32a, nd_qkn, 8, 20)
                                    if kk == 2:
                                        if do_prep_c_mp:
                                            prep_part2_rows(q_ub, k_ub, g_ub, ub_cur_mp, g_ref, qk_inv_ub, nz_64x128, nz_32a, nd_qkn, 20, C)
                                            prep_part2_emit(sid, nz_64x128, nz_32a, nd_qkn, L1_score_a, L1_score_b, WS_QKW, local_h, s_wr, my_chunk_mp)
                                        else:
                                            T.ascend_cross_core_set_flag(4, "PIPE_MTE3", 0)
                                    if kk == 3:
                                        T.ascend_cross_core_wait_flag(4, "PIPE_V", 1)
                                        if do_prep_c_mp:
                                            T.ascend_wait_flag("MTE3_V", 4)
                                            solve_16x16_emit_merge_and_aqk(
                                                score_ub, beta_ub, ub_cur_mp, sid, ai_diag, merge_nz_a, merge_nz_b, merge_nz_c,
                                                nd_ma, L1_merge_a, L1_merge_b, L1_merge_c,
                                                WS_MA, local_h, s_wr, my_chunk_mp,
                                            )
                                        else:
                                            T.ascend_cross_core_set_flag(4, "PIPE_MTE3", 2)
                                    if kk == 4:
                                        T.ascend_cross_core_wait_flag(4, "PIPE_V", 3)
                                        if do_prep_c_mp:
                                            T.ascend_wait_flag("MTE3_V", 5)
                                            pack_m_pos_l1_and_ws(
                                                ai_diag, ai_21, beta_ub, ub_cur_mp, sid, nz_m_pos, nd_ma, L1_m_pos,
                                                WS_MA, local_h, s_wr, my_chunk_mp,
                                            )
                                        else:
                                            T.ascend_cross_core_set_flag(4, "PIPE_MTE3", 4)
                                if kk == 5 and do_nxt_mp:
                                    T.ascend_wait_flag("MTE2_V", 0)
                                    T.ascend_wait_flag("MTE2_V", 2)
                                    T.ascend_wait_flag("MTE3_V", 1)
                                    prep_part1_and_store_e(
                                        q_ub, k_ub, g_ub, beta_ub, ub_nxt_mp, dt_b, a_log_ub,
                                        T.cast(T.min(T.cast(C, "int64"), L - nxt_c_p), "int32"),
                                        g_ref, e_out_ub, WS_E, local_h, nxt_s_wr, nxt_chunk_mp,
                                    )

                            T.ascend_cross_core_wait_flag(4, "PIPE_V", 12)

                        with T.SimdVF():
                            m32 = S.pset(32)
                            S.vsts(prev_end[0, 0], S.vld(e_rec_ub[chunks_per_macro - 1, 1, 0]), m32, "NORM_B32")
                    else:
                        # m == n_macro: Final Rec(n_macro - 1) only
                        T.ascend_wait_flag("MTE2_V", 1)
                        rec_base = T.cast((m - 1) * chunks_per_macro, "int64") * C
                        for k in T.serial(chunks_per_macro):
                            c_k = rec_base + T.cast(k, "int64") * C
                            if c_k < L:
                                if c_k + C > L:
                                    aiv_handle_tail_v(c_k, sid, b, h, start_v, V, v_tail_ub, nz_v_tail, L1_rec_v, k % 2)
                                T.ascend_wait_flag("MTE3_V", 3)
                                if m == 1 and k == 0:
                                    pack_state_mid_only(state_fp32, e_rec_2d, 0, comb_dec, nz_state, L1_h)
                                elif k == 0:
                                    update_and_pack_state(state_fp32, direct_ub, prev_end, 0, e_rec_2d, 0, comb_dec, nz_state, L1_h, True)
                                else:
                                    update_and_pack_state(state_fp32, direct_ub, e_rec_2d, (k - 1) * 2 + 1, e_rec_2d, k * 2, comb_dec, nz_state, L1_h, True)
                                if c_k + C > L:
                                    aiv_handle_tail_vnew(c_k, sid, u_tail_ub, nz_state, L1_vnew)
                                T.ascend_cross_core_wait_flag(4, "PIPE_V", 12)
                                if c_k + C > L:
                                    aiv_handle_tail_y(c_k, sid, b, h, start_v, u_tail_ub, y_tail_ub, Y)
                                if c_k + C >= L:
                                    update_and_pack_state(state_fp32, direct_ub, e_rec_2d, k * 2 + 1, e_rec_2d, k * 2 + 1, comb_dec, nz_state, L1_h, False)

                    if m < n_macro:
                        sync("V_MTE2", 7)
                        T.ascend_cross_core_set_flag(4, "PIPE_MTE3", 9)
                        T.ascend_cross_core_wait_flag(4, "PIPE_MTE2", 15)

                T.ascend_wait_flag("MTE3_V", 0)
                T.ascend_wait_flag("MTE3_V", 1)
                T.ascend_wait_flag("MTE3_V", 3)
                T.ascend_wait_flag("MTE3_V", 4)
                T.ascend_wait_flag("MTE3_V", 5)
                sync("V_MTE3", 3)
                T.copy(state_fp32, Final[b, h, sid * 64 : (sid + 1) * 64, start_v : start_v + panel])

    return tilelang.compile(
        kda_wy_c32_coop_kernel,
        out_idx=[],
        target="ascend",
        pass_configs={
            tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True,
            "tl.enable_auto_schedule": False,
            "tl.disable_shared_memory_reuse": True,
        },
    )


@lru_cache(maxsize=None)
def _wy_c32_lb_full_cached(D, Vdim, dtype, scale, use_gate, lower_bound, has_a_log, has_dt_bias, beta_is_logit, use_hf32):
    return _compile_wy_c32_full_offset_kernel(
        D, Vdim, dtype, scale, use_gate, lower_bound, has_a_log, has_dt_bias, beta_is_logit, use_hf32
    )


@lru_cache(maxsize=None)
def _wy_c32_lb_coop_cached(
    D, Vdim, dtype, scale, P, macro_pairs, use_gate, lower_bound, has_a_log, has_dt_bias, beta_is_logit, use_hf32
):
    return _compile_wy_c32_coop_kernel(
        D, Vdim, dtype, scale, P, macro_pairs, use_gate, lower_bound, has_a_log, has_dt_bias, beta_is_logit, use_hf32
    )


def precompile_wy_c32_lb(
    D,
    Vdim,
    dtype,
    scale,
    use_gate,
    lower_bound,
    has_a_log,
    has_dt_bias,
    beta_is_logit,
):
    """Precompile P=1 full-wave + P=2/P=4 L2 shared-prep kernels (zero runtime recompiles)."""
    hf32 = _use_hf32()
    _wy_c32_lb_full_cached(D, Vdim, dtype, scale, use_gate, lower_bound, has_a_log, has_dt_bias, beta_is_logit, hf32)
    _wy_c32_lb_coop_cached(
        D, Vdim, dtype, scale, 2, _macro_pairs_for_p(2), use_gate, lower_bound, has_a_log, has_dt_bias, beta_is_logit, hf32
    )
    _wy_c32_lb_coop_cached(
        D, Vdim, dtype, scale, 4, _macro_pairs_for_p(4), use_gate, lower_bound, has_a_log, has_dt_bias, beta_is_logit, hf32
    )


def run_wy_c32_lb(
    q,
    k,
    v,
    g,
    beta,
    initial_state,
    a_log_t,
    dt_bias_t,
    scale,
    use_gate,
    lower_bound,
    has_a_log,
    has_dt_bias,
    beta_is_logit,
):
    """Execute Load-Balanced C=32 WY v5 (0-WS c32_fast v3 full waves + L2 shared-prep P2/P4 tails)."""
    B, L, H, D = q.shape
    Vdim = v.shape[-1]
    BH = B * H
    dtype = "bfloat16"
    hf32 = _use_hf32()

    y = torch.empty_like(v)
    final_state = torch.empty_like(initial_state)

    force_p = os.environ.get("KDA_C32_LB_FORCE_P", "").strip()
    if not force_p:
        rem_mod = BH % _NUM_AICS
        if L <= 128 or rem_mod == 0 or rem_mod >= 17:
            full_k = _wy_c32_lb_full_cached(
                D, Vdim, dtype, scale, use_gate, lower_bound, has_a_log, has_dt_bias, beta_is_logit, hf32
            )
            full_k(q, k, v, g, beta, initial_state, a_log_t, dt_bias_t, y, final_state, 0, BH)
            return y, final_state

    if force_p in ("2", "4"):
        P = int(force_p)
        mp = _macro_pairs_for_p(P)
        max_h = _NUM_AICS // P
        coop_k = _wy_c32_lb_coop_cached(
            D, Vdim, dtype, scale, P, mp, use_gate, lower_bound, has_a_log, has_dt_bias, beta_is_logit, hf32
        )
        ws_qkw, ws_ma, ws_e = _get_l2_ring_workspace(q.device, max_h, P, mp)
        off = 0
        while off < BH:
            nh = min(max_h, BH - off)
            coop_k(q, k, v, g, beta, initial_state, a_log_t, dt_bias_t, y, final_state, ws_qkw, ws_ma, ws_e, off, nh)
            off += nh
        return y, final_state

    offset = 0
    rem = BH

    if rem >= _NUM_AICS:
        full_k = _wy_c32_lb_full_cached(
            D, Vdim, dtype, scale, use_gate, lower_bound, has_a_log, has_dt_bias, beta_is_logit, hf32
        )
        full_heads = (rem // _NUM_AICS) * _NUM_AICS
        full_k(q, k, v, g, beta, initial_state, a_log_t, dt_bias_t, y, final_state, 0, full_heads)
        offset = full_heads
        rem -= full_heads

    if rem > 0:
        if rem <= 8:
            mp4 = _macro_pairs_for_p(4)
            coop4 = _wy_c32_lb_coop_cached(
                D, Vdim, dtype, scale, 4, mp4, use_gate, lower_bound, has_a_log, has_dt_bias, beta_is_logit, hf32
            )
            ws_qkw, ws_ma, ws_e = _get_l2_ring_workspace(q.device, 8, 4, mp4)
            coop4(q, k, v, g, beta, initial_state, a_log_t, dt_bias_t, y, final_state, ws_qkw, ws_ma, ws_e, offset, rem)
        elif rem <= 16:
            mp2 = _macro_pairs_for_p(2)
            coop2 = _wy_c32_lb_coop_cached(
                D, Vdim, dtype, scale, 2, mp2, use_gate, lower_bound, has_a_log, has_dt_bias, beta_is_logit, hf32
            )
            ws_qkw, ws_ma, ws_e = _get_l2_ring_workspace(q.device, 16, 2, mp2)
            coop2(q, k, v, g, beta, initial_state, a_log_t, dt_bias_t, y, final_state, ws_qkw, ws_ma, ws_e, offset, rem)
        else:
            full_k = _wy_c32_lb_full_cached(
                D, Vdim, dtype, scale, use_gate, lower_bound, has_a_log, has_dt_bias, beta_is_logit, hf32
            )
            full_k(q, k, v, g, beta, initial_state, a_log_t, dt_bias_t, y, final_state, offset, rem)

    return y, final_state
