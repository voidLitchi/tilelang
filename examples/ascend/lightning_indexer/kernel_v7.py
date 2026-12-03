"""V7 pure-AIV 5-stage Lightning Indexer Sparse Backward kernel for Ascend 950 (dav-3510).

Locked optimal configuration:
- Static shapes: ``H=32, D=128, K=512, BK=128`` (4 K-tiles/query, 16 rows/AIV, 64 K-rows/AIV).
- Dynamic runtime shapes: ``B, S_q, S_k`` (flattened ``N_q = B * S_q``, ``N_k = B * S_k``) and ``scale``.
- Supported persistent grid sizes: ``num_cores`` in ``{28, 32, 36}`` (2 AIVs per AIC).
- 5-stage cross-query flattened pipeline (``num_stages=5, enable_offset=True``):
  - Stage 0: Streaming ``NOTALLOC_DROP`` prefetch of ``Q/Indices/dI`` + single fused 256B SIMD
    pair-sorter, contiguity/validity analyzer (``meta_ub[0..8]``), and packed ``uint64``
    ``pair_ub`` builder (``(k_base + lo, hi - lo)``).
  - Stage 1: Pure-AIV MTE2 sparse ``K`` gather (64-row burst / 4+60 sink+window 2-burst /
    16-row mixed slices / 8-pair SSA-Bind 2-row strided DMA / O(1) invalid skip).
  - Stage 2: ``Q_l1 -> a1_l0`` + ``W`` prefetch + ``K_ub -> K_l1`` + GEMM 1 (``A = Q @ K^T``).
  - Stage 3: ``Q_l1 -> b3_l0`` + 256B SIMD ReLU/``dW``/``dA`` & compact-NZ pack +
    GEMM 3 (``dK = dA^T @ Q``) + GEMM 2 (``dQ += dA @ K``) + direct AIC FixPipe FP32->BF16 ``dQ``.
  - Stage 4: MTE3 hardware FP32 atomic-add scatter ``dK_ub -> dK_fp32`` (L2-resident ``NORMAL_FV``,
    reusing ``meta_ub``/``pair_ub``) + streaming ``dW`` store.
"""

import tilelang.ascend.language as T
from tilelang.ascend.language import simd as S
from tilelang.layout import make_ascend_compact_nz_layout


def build_lightning_indexer_bwd_v7_kernel(
    H: int = 32,
    D: int = 128,
    K: int = 512,
    *,
    num_cores: int = 32,
):
    """Build the standalone V7 pure-AIV 5-stage TileLang Ascend PrimFunc."""
    BK = 128
    if H != 32:
        raise ValueError(f"v1 kernel locks H=32 (DeepSeek-V4.1-Flash), got H={H}")
    if D != 128:
        raise ValueError(f"v1 kernel locks D=128 (DeepSeek-V4.1-Flash), got D={D}")
    if K != 512:
        raise ValueError(f"v1 kernel locks K=512 (DeepSeek-V4.1-Flash), got K={K}")
    if num_cores <= 0:
        raise ValueError(f"num_cores must be positive, got {num_cores}")

    NUM_K_TILES = K // BK  # 4
    TK_SHIFT = 2
    TK_MASK = NUM_K_TILES - 1  # 3
    ROWS = H // 2  # 16 rows per AIV
    HALF_BK = BK // 2  # 64 K-rows per AIV
    SLICE_STEP = HALF_BK // 4  # 16 rows per contiguity slice
    dtype = "bfloat16"
    accum_dtype = "float32"

    N_q = T.dynamic("N_q")
    N_k = T.dynamic("N_k")

    @T.macro
    def zero_k_ub(K_ub):
        """One-time zero initialization of K_ub [64, 128] bf16 via 256B SIMD stores."""
        with T.SimdVF():
            full16 = S.pset(16, "PAT_ALL")
            zero_bf16 = T.reinterpret(S.vdup(T.uint16(0), "uint16", full16), "bfloat16x128")
            for r in T.unroll(HALF_BK):
                S.vsts(K_ub[r, 0], zero_bf16, full16, "NORM_B16")

    @T.macro
    def init_query_state(w_ub, w_scaled_ub, dw_ub, scale):
        """Pre-scale W[sid*16 : sid*16+16] by scale and zero per-query dW accumulator."""
        with T.SimdVF():
            m16 = S.pset(32, "PAT_VL16")
            full32 = S.pset(32, "PAT_ALL")
            w_vec = S.vld(w_ub[0], "NORM")
            S.vsts(w_scaled_ub[0], S.vmuls(w_vec, scale, m16), m16, "NORM_B32")
            S.vsts(dw_ub[0], S.vdup(T.float32(0.0), "float32", full32), full32, "NORM_B32")

    @T.macro
    def analyze_idx_contiguity(idx_ub, dI_ub, meta_ub, pair_ub, sid, S_k_val, k_base):
        """Fused 256B SimdVF: pair-sort all 128 (idx, dI) slots, compute meta_ub[0..8], and pack pair_ub.

        Summary flags written into ``meta_ub[0..8]`` (shared by Stage 1 Gather & Stage 4 Scatter):
          - ``meta_ub[0] == 0.0``: all 64 rows valid in ``[0, S_k_val)`` and strictly contiguous.
          - ``meta_ub[1..4] == 0.0``: 16-row slice ``s`` valid and strictly contiguous.
          - ``meta_ub[5]``: count of contiguous even-odd adjacent pairs (``< 4.0`` => pure scatter).
          - ``meta_ub[6]``: count of invalid rows (``64.0`` => O(1) skip).
          - ``meta_ub[7] == 0.0``: ``[0..4)`` and ``[4..64)`` each valid and contiguous (sink4 + window).
          - ``meta_ub[8] == 0.0``: all 64 rows valid with no duplicate pairs (safe for 2-row strided DMA).
        """
        with T.SimdVF():
            full32 = S.pset(32, "PAT_ALL")
            one32 = S.pset(32, "PAT_VL1")
            pair_m = S.pset(32, "PAT_VL32")
            zero_f = S.vdup(T.float32(0.0), "float32", full32)
            one_f = S.vdup(T.float32(1.0), "float32", full32)

            # Broadcast slice base values BEFORE in-place pair-sort vsts (zero UB RAW hazard).
            v_b4 = S.vadds(S.vld(idx_ub[sid * HALF_BK + 4], "BRC_B32"), T.int32(-4), full32)
            v_b1 = S.vadds(S.vld(idx_ub[sid * HALF_BK + 16], "BRC_B32"), T.int32(-16), full32)
            v_b2 = S.vadds(S.vld(idx_ub[sid * HALF_BK + 32], "BRC_B32"), T.int32(-32), full32)
            v_b3 = S.vadds(S.vld(idx_ub[sid * HALF_BK + 48], "BRC_B32"), T.int32(-48), full32)

            # Pair-sort slots [0..63] identically on both AIVs (no-op on ascending/window inputs).
            v_x0 = S.vld(idx_ub[0], "NORM")
            v_d0 = S.vld(dI_ub[0], "NORM")
            e_x0, o_x0 = S.vdintlv(v_x0, v_x0)
            e_d0, o_d0 = S.vdintlv(v_d0, v_d0)
            ve0 = S.pand(S.vcmps(e_x0, T.int32(0), full32, op="ge"), S.vcmps(e_x0, S_k_val, full32, op="lt"), full32)
            vo0 = S.pand(S.vcmps(o_x0, T.int32(0), full32, op="ge"), S.vcmps(o_x0, S_k_val, full32, op="lt"), full32)
            sw0 = S.pand(S.pand(ve0, vo0, full32), S.vcmp(e_x0, o_x0, full32, op="gt"), full32)
            lo_x0 = S.vsel(o_x0, e_x0, sw0)
            hi_x0 = S.vsel(e_x0, o_x0, sw0)
            sx0, _ = S.vintlv(lo_x0, hi_x0)
            sd0, _ = S.vintlv(S.vsel(o_d0, e_d0, sw0), S.vsel(e_d0, o_d0, sw0))
            S.vsts(idx_ub[0], sx0, full32, "NORM_B32")
            S.vsts(dI_ub[0], sd0, full32, "NORM_B32")

            # Pair-sort slots [64..127] identically on both AIVs.
            v_x1 = S.vld(idx_ub[64], "NORM")
            v_d1 = S.vld(dI_ub[64], "NORM")
            e_x1, o_x1 = S.vdintlv(v_x1, v_x1)
            e_d1, o_d1 = S.vdintlv(v_d1, v_d1)
            ve1 = S.pand(S.vcmps(e_x1, T.int32(0), full32, op="ge"), S.vcmps(e_x1, S_k_val, full32, op="lt"), full32)
            vo1 = S.pand(S.vcmps(o_x1, T.int32(0), full32, op="ge"), S.vcmps(o_x1, S_k_val, full32, op="lt"), full32)
            sw1 = S.pand(S.pand(ve1, vo1, full32), S.vcmp(e_x1, o_x1, full32, op="gt"), full32)
            lo_x1 = S.vsel(o_x1, e_x1, sw1)
            hi_x1 = S.vsel(e_x1, o_x1, sw1)
            sx1, _ = S.vintlv(lo_x1, hi_x1)
            sd1, _ = S.vintlv(S.vsel(o_d1, e_d1, sw1), S.vsel(e_d1, o_d1, sw1))
            S.vsts(idx_ub[64], sx1, full32, "NORM_B32")
            S.vsts(dI_ub[64], sd1, full32, "NORM_B32")

            # Select this AIV's 64-row half directly in registers (zero UB reload).
            is_sid0 = S.vcmps(S.vdup(sid, "int32", full32), T.int32(0), full32, op="eq")
            v_idx = S.vsel(sx0, sx1, is_sid0)
            lo_self = S.vsel(lo_x0, lo_x1, is_sid0)
            hi_self = S.vsel(hi_x0, hi_x1, is_sid0)

            v_iota = S.vci(T.int32(0), "int32", "INC_ORDER")
            v_diff = S.vsub(v_idx, v_iota, full32)
            m0 = S.vcmps(v_iota, T.int32(16), full32, op="lt")
            m_lt32 = S.vcmps(v_iota, T.int32(32), full32, op="lt")
            m1 = S.pxor(m_lt32, m0, full32)
            m_lt48 = S.vcmps(v_iota, T.int32(48), full32, op="lt")
            m2 = S.pxor(m_lt48, m_lt32, full32)
            m3 = S.pnot(m_lt48, full32)

            valid_m = S.pand(
                S.vcmps(v_idx, T.int32(0), full32, op="ge"),
                S.vcmps(v_idx, S_k_val, full32, op="lt"),
                full32,
            )
            bad_valid = S.vcadd(S.vsel(zero_f, one_f, valid_m), full32)
            S.vsts(meta_ub[6], bad_valid, one32, "ONEPT_B32")

            v_b0 = S.vdupv(v_diff, full32, "POS_LOWEST")
            eq_all = S.vcmp(v_diff, v_b0, full32, op="eq")
            bad_all = S.vcadd(S.vsel(zero_f, one_f, eq_all), full32)
            S.vsts(meta_ub[0], S.vadd(bad_all, bad_valid, one32), one32, "ONEPT_B32")

            m_head4 = S.vcmps(v_iota, T.int32(4), full32, op="lt")
            m_tail4 = S.pxor(full32, m_head4, full32)
            bad_h4 = S.vcadd(S.vsel(zero_f, one_f, S.pand(eq_all, valid_m, m_head4)), m_head4)
            ok_t4 = S.pand(S.vcmp(v_diff, v_b4, m_tail4, op="eq"), valid_m, m_tail4)
            bad_t4 = S.vcadd(S.vsel(zero_f, one_f, ok_t4), m_tail4)
            S.vsts(meta_ub[7], S.vadd(bad_h4, bad_t4, one32), one32, "ONEPT_B32")

            S.vsts(meta_ub[1], S.vcadd(S.vsel(zero_f, one_f, S.pand(eq_all, valid_m, m0)), m0), one32, "ONEPT_B32")
            S.vsts(meta_ub[2], S.vcadd(S.vsel(zero_f, one_f, S.pand(S.vcmp(v_diff, v_b1, m1, op="eq"), valid_m, m1)), m1), one32, "ONEPT_B32")
            S.vsts(meta_ub[3], S.vcadd(S.vsel(zero_f, one_f, S.pand(S.vcmp(v_diff, v_b2, m2, op="eq"), valid_m, m2)), m2), one32, "ONEPT_B32")
            S.vsts(meta_ub[4], S.vcadd(S.vsel(zero_f, one_f, S.pand(S.vcmp(v_diff, v_b3, m3, op="eq"), valid_m, m3)), m3), one32, "ONEPT_B32")

            e_diff, o_diff = S.vdintlv(v_diff, v_diff)
            n_pairs = S.vcadd(S.vsel(one_f, zero_f, S.vcmp(e_diff, o_diff, pair_m, op="eq")), pair_m)
            S.vsts(meta_ub[5], n_pairs, one32, "ONEPT_B32")

            bad_dup = S.vcadd(S.vsel(one_f, zero_f, S.vcmp(lo_self, hi_self, pair_m, op="eq")), pair_m)
            S.vsts(meta_ub[8], S.vadd(bad_valid, bad_dup, one32), one32, "ONEPT_B32")

            # Pack 32 (k_base + lo, hi - lo) pairs for single-load uint64 unpack in Stages 1 & 4.
            packed_pair, _ = S.vintlv(S.vadds(lo_self, k_base, full32), S.vsub(hi_self, lo_self, full32))
            S.vsts(pair_ub[0], packed_pair, full32, "NORM_B32")

    @T.macro
    def gather_k_tile(K_gm, k_base, idx_ub, meta_ub, pair_u64, K_ub, sid, S_k_val):
        """SIMD-guided pure-AIV MTE2 K gather into K_ub [64, 128]."""
        if meta_ub[0] == T.float32(0.0):
            i0 = idx_ub[sid * HALF_BK]
            T.copy(K_gm[k_base + i0 : k_base + i0 + HALF_BK, 0:D], K_ub[0:HALF_BK, 0:D], l2_cache_ctrl="NORMAL_FV")
        elif meta_ub[7] == T.float32(0.0):
            i0 = idx_ub[sid * HALF_BK]
            i4 = idx_ub[sid * HALF_BK + 4]
            T.copy(K_gm[k_base + i0 : k_base + i0 + 4, 0:D], K_ub[0:4, 0:D], l2_cache_ctrl="NORMAL_FV")
            T.copy(K_gm[k_base + i4 : k_base + i4 + (HALF_BK - 4), 0:D], K_ub[4:HALF_BK, 0:D], l2_cache_ctrl="NORMAL_FV")
        elif meta_ub[5] < T.float32(4.0):
            if meta_ub[8] == T.float32(0.0):
                # 8 pairs (16 rows) per iter via SSA-Bind u0..u7 with inline lo/stride
                # (keeps stride bound to u_i via the copy index so AutoSchedule cannot reorder).
                for r16 in T.serial(HALF_BK // 16):
                    rb = r16 * 16
                    pb = r16 * 8
                    u0 = pair_u64[pb + 0]
                    u1 = pair_u64[pb + 1]
                    u2 = pair_u64[pb + 2]
                    u3 = pair_u64[pb + 3]
                    u4 = pair_u64[pb + 4]
                    u5 = pair_u64[pb + 5]
                    u6 = pair_u64[pb + 6]
                    u7 = pair_u64[pb + 7]
                    kp0 = T.StridedTensor((N_k, 2, D), (D, T.Cast("int64", u0 >> T.uint64(32)) * D, 1), dtype, data=K_gm.data)
                    kp1 = T.StridedTensor((N_k, 2, D), (D, T.Cast("int64", u1 >> T.uint64(32)) * D, 1), dtype, data=K_gm.data)
                    kp2 = T.StridedTensor((N_k, 2, D), (D, T.Cast("int64", u2 >> T.uint64(32)) * D, 1), dtype, data=K_gm.data)
                    kp3 = T.StridedTensor((N_k, 2, D), (D, T.Cast("int64", u3 >> T.uint64(32)) * D, 1), dtype, data=K_gm.data)
                    kp4 = T.StridedTensor((N_k, 2, D), (D, T.Cast("int64", u4 >> T.uint64(32)) * D, 1), dtype, data=K_gm.data)
                    kp5 = T.StridedTensor((N_k, 2, D), (D, T.Cast("int64", u5 >> T.uint64(32)) * D, 1), dtype, data=K_gm.data)
                    kp6 = T.StridedTensor((N_k, 2, D), (D, T.Cast("int64", u6 >> T.uint64(32)) * D, 1), dtype, data=K_gm.data)
                    kp7 = T.StridedTensor((N_k, 2, D), (D, T.Cast("int64", u7 >> T.uint64(32)) * D, 1), dtype, data=K_gm.data)
                    T.assume(T.Cast("int64", u0 & T.uint64(0xFFFFFFFF)) < N_k)
                    T.copy(kp0[T.Cast("int64", u0 & T.uint64(0xFFFFFFFF)), 0:2, 0:D], K_ub[rb + 0 : rb + 2, 0:D], l2_cache_ctrl="NORMAL_FV")
                    T.assume(T.Cast("int64", u1 & T.uint64(0xFFFFFFFF)) < N_k)
                    T.copy(kp1[T.Cast("int64", u1 & T.uint64(0xFFFFFFFF)), 0:2, 0:D], K_ub[rb + 2 : rb + 4, 0:D], l2_cache_ctrl="NORMAL_FV")
                    T.assume(T.Cast("int64", u2 & T.uint64(0xFFFFFFFF)) < N_k)
                    T.copy(kp2[T.Cast("int64", u2 & T.uint64(0xFFFFFFFF)), 0:2, 0:D], K_ub[rb + 4 : rb + 6, 0:D], l2_cache_ctrl="NORMAL_FV")
                    T.assume(T.Cast("int64", u3 & T.uint64(0xFFFFFFFF)) < N_k)
                    T.copy(kp3[T.Cast("int64", u3 & T.uint64(0xFFFFFFFF)), 0:2, 0:D], K_ub[rb + 6 : rb + 8, 0:D], l2_cache_ctrl="NORMAL_FV")
                    T.assume(T.Cast("int64", u4 & T.uint64(0xFFFFFFFF)) < N_k)
                    T.copy(kp4[T.Cast("int64", u4 & T.uint64(0xFFFFFFFF)), 0:2, 0:D], K_ub[rb + 8 : rb + 10, 0:D], l2_cache_ctrl="NORMAL_FV")
                    T.assume(T.Cast("int64", u5 & T.uint64(0xFFFFFFFF)) < N_k)
                    T.copy(kp5[T.Cast("int64", u5 & T.uint64(0xFFFFFFFF)), 0:2, 0:D], K_ub[rb + 10 : rb + 12, 0:D], l2_cache_ctrl="NORMAL_FV")
                    T.assume(T.Cast("int64", u6 & T.uint64(0xFFFFFFFF)) < N_k)
                    T.copy(kp6[T.Cast("int64", u6 & T.uint64(0xFFFFFFFF)), 0:2, 0:D], K_ub[rb + 12 : rb + 14, 0:D], l2_cache_ctrl="NORMAL_FV")
                    T.assume(T.Cast("int64", u7 & T.uint64(0xFFFFFFFF)) < N_k)
                    T.copy(kp7[T.Cast("int64", u7 & T.uint64(0xFFFFFFFF)), 0:2, 0:D], K_ub[rb + 14 : rb + 16, 0:D], l2_cache_ctrl="NORMAL_FV")
            elif meta_ub[6] < T.float32(HALF_BK):
                for r in T.serial(HALF_BK):
                    idx_r = idx_ub[sid * HALF_BK + r]
                    if idx_r >= 0 and idx_r < S_k_val:
                        T.copy(K_gm[k_base + idx_r, 0:D], K_ub[r, 0:D], l2_cache_ctrl="NORMAL_FV")
        else:
            for s in T.serial(4):
                r_start = s * SLICE_STEP
                base_idx = sid * HALF_BK + r_start
                if meta_ub[1 + s] == T.float32(0.0):
                    is0 = idx_ub[base_idx]
                    T.copy(
                        K_gm[k_base + is0 : k_base + is0 + SLICE_STEP, 0:D],
                        K_ub[r_start : r_start + SLICE_STEP, 0:D],
                        l2_cache_ctrl="NORMAL_FV",
                    )
                elif meta_ub[8] == T.float32(0.0):
                    for sub8 in T.serial(SLICE_STEP // 8):
                        rb = r_start + sub8 * 8
                        pb = (r_start // 2) + sub8 * 4
                        u0 = pair_u64[pb + 0]
                        u1 = pair_u64[pb + 1]
                        u2 = pair_u64[pb + 2]
                        u3 = pair_u64[pb + 3]
                        kp_a = T.StridedTensor((N_k, 2, D), (D, T.Cast("int64", u0 >> T.uint64(32)) * D, 1), dtype, data=K_gm.data)
                        kp_b = T.StridedTensor((N_k, 2, D), (D, T.Cast("int64", u1 >> T.uint64(32)) * D, 1), dtype, data=K_gm.data)
                        kp_c = T.StridedTensor((N_k, 2, D), (D, T.Cast("int64", u2 >> T.uint64(32)) * D, 1), dtype, data=K_gm.data)
                        kp_d = T.StridedTensor((N_k, 2, D), (D, T.Cast("int64", u3 >> T.uint64(32)) * D, 1), dtype, data=K_gm.data)
                        T.assume(T.Cast("int64", u0 & T.uint64(0xFFFFFFFF)) < N_k)
                        T.copy(kp_a[T.Cast("int64", u0 & T.uint64(0xFFFFFFFF)), 0:2, 0:D], K_ub[rb + 0 : rb + 2, 0:D], l2_cache_ctrl="NORMAL_FV")
                        T.assume(T.Cast("int64", u1 & T.uint64(0xFFFFFFFF)) < N_k)
                        T.copy(kp_b[T.Cast("int64", u1 & T.uint64(0xFFFFFFFF)), 0:2, 0:D], K_ub[rb + 2 : rb + 4, 0:D], l2_cache_ctrl="NORMAL_FV")
                        T.assume(T.Cast("int64", u2 & T.uint64(0xFFFFFFFF)) < N_k)
                        T.copy(kp_c[T.Cast("int64", u2 & T.uint64(0xFFFFFFFF)), 0:2, 0:D], K_ub[rb + 4 : rb + 6, 0:D], l2_cache_ctrl="NORMAL_FV")
                        T.assume(T.Cast("int64", u3 & T.uint64(0xFFFFFFFF)) < N_k)
                        T.copy(kp_d[T.Cast("int64", u3 & T.uint64(0xFFFFFFFF)), 0:2, 0:D], K_ub[rb + 6 : rb + 8, 0:D], l2_cache_ctrl="NORMAL_FV")
                else:
                    for j in T.serial(SLICE_STEP):
                        idx_j = idx_ub[base_idx + j]
                        if idx_j >= 0 and idx_j < S_k_val:
                            T.copy(K_gm[k_base + idx_j, 0:D], K_ub[r_start + j, 0:D], l2_cache_ctrl="NORMAL_FV")

    @T.macro
    def scatter_dk_tile(dK_ub, dK_fp32, k_base, idx_ub, meta_ub, pair_u64, sid, S_k_val):
        """SIMD-guided MTE3 FP32 atomic-add scatter of dK_ub [64, 128] into L2-resident dK_fp32."""
        if meta_ub[0] == T.float32(0.0):
            j0 = idx_ub[sid * HALF_BK]
            T.assume_no_conflict(dK_fp32)
            T.copy(dK_ub[0:HALF_BK, 0:D], dK_fp32[k_base + j0 : k_base + j0 + HALF_BK, 0:D], l2_cache_ctrl="NORMAL_FV")
        elif meta_ub[7] == T.float32(0.0):
            j0 = idx_ub[sid * HALF_BK]
            j4 = idx_ub[sid * HALF_BK + 4]
            T.assume_no_conflict(dK_fp32)
            T.copy(dK_ub[0:4, 0:D], dK_fp32[k_base + j0 : k_base + j0 + 4, 0:D], l2_cache_ctrl="NORMAL_FV")
            T.assume_no_conflict(dK_fp32)
            T.copy(dK_ub[4:HALF_BK, 0:D], dK_fp32[k_base + j4 : k_base + j4 + (HALF_BK - 4), 0:D], l2_cache_ctrl="NORMAL_FV")
        elif meta_ub[5] < T.float32(4.0):
            if meta_ub[8] == T.float32(0.0):
                for r16 in T.serial(HALF_BK // 16):
                    rb = r16 * 16
                    pb = r16 * 8
                    u0 = pair_u64[pb + 0]
                    u1 = pair_u64[pb + 1]
                    u2 = pair_u64[pb + 2]
                    u3 = pair_u64[pb + 3]
                    u4 = pair_u64[pb + 4]
                    u5 = pair_u64[pb + 5]
                    u6 = pair_u64[pb + 6]
                    u7 = pair_u64[pb + 7]
                    dkp0 = T.StridedTensor((N_k, 2, D), (D, T.Cast("int64", u0 >> T.uint64(32)) * D, 1), accum_dtype, data=dK_fp32.data)
                    dkp1 = T.StridedTensor((N_k, 2, D), (D, T.Cast("int64", u1 >> T.uint64(32)) * D, 1), accum_dtype, data=dK_fp32.data)
                    dkp2 = T.StridedTensor((N_k, 2, D), (D, T.Cast("int64", u2 >> T.uint64(32)) * D, 1), accum_dtype, data=dK_fp32.data)
                    dkp3 = T.StridedTensor((N_k, 2, D), (D, T.Cast("int64", u3 >> T.uint64(32)) * D, 1), accum_dtype, data=dK_fp32.data)
                    dkp4 = T.StridedTensor((N_k, 2, D), (D, T.Cast("int64", u4 >> T.uint64(32)) * D, 1), accum_dtype, data=dK_fp32.data)
                    dkp5 = T.StridedTensor((N_k, 2, D), (D, T.Cast("int64", u5 >> T.uint64(32)) * D, 1), accum_dtype, data=dK_fp32.data)
                    dkp6 = T.StridedTensor((N_k, 2, D), (D, T.Cast("int64", u6 >> T.uint64(32)) * D, 1), accum_dtype, data=dK_fp32.data)
                    dkp7 = T.StridedTensor((N_k, 2, D), (D, T.Cast("int64", u7 >> T.uint64(32)) * D, 1), accum_dtype, data=dK_fp32.data)
                    T.assume(T.Cast("int64", u0 & T.uint64(0xFFFFFFFF)) < N_k)
                    T.assume_no_conflict(dkp0)
                    T.copy(dK_ub[rb + 0 : rb + 2, 0:D], dkp0[T.Cast("int64", u0 & T.uint64(0xFFFFFFFF)), 0:2, 0:D], l2_cache_ctrl="NORMAL_FV")
                    T.assume(T.Cast("int64", u1 & T.uint64(0xFFFFFFFF)) < N_k)
                    T.assume_no_conflict(dkp1)
                    T.copy(dK_ub[rb + 2 : rb + 4, 0:D], dkp1[T.Cast("int64", u1 & T.uint64(0xFFFFFFFF)), 0:2, 0:D], l2_cache_ctrl="NORMAL_FV")
                    T.assume(T.Cast("int64", u2 & T.uint64(0xFFFFFFFF)) < N_k)
                    T.assume_no_conflict(dkp2)
                    T.copy(dK_ub[rb + 4 : rb + 6, 0:D], dkp2[T.Cast("int64", u2 & T.uint64(0xFFFFFFFF)), 0:2, 0:D], l2_cache_ctrl="NORMAL_FV")
                    T.assume(T.Cast("int64", u3 & T.uint64(0xFFFFFFFF)) < N_k)
                    T.assume_no_conflict(dkp3)
                    T.copy(dK_ub[rb + 6 : rb + 8, 0:D], dkp3[T.Cast("int64", u3 & T.uint64(0xFFFFFFFF)), 0:2, 0:D], l2_cache_ctrl="NORMAL_FV")
                    T.assume(T.Cast("int64", u4 & T.uint64(0xFFFFFFFF)) < N_k)
                    T.assume_no_conflict(dkp4)
                    T.copy(dK_ub[rb + 8 : rb + 10, 0:D], dkp4[T.Cast("int64", u4 & T.uint64(0xFFFFFFFF)), 0:2, 0:D], l2_cache_ctrl="NORMAL_FV")
                    T.assume(T.Cast("int64", u5 & T.uint64(0xFFFFFFFF)) < N_k)
                    T.assume_no_conflict(dkp5)
                    T.copy(dK_ub[rb + 10 : rb + 12, 0:D], dkp5[T.Cast("int64", u5 & T.uint64(0xFFFFFFFF)), 0:2, 0:D], l2_cache_ctrl="NORMAL_FV")
                    T.assume(T.Cast("int64", u6 & T.uint64(0xFFFFFFFF)) < N_k)
                    T.assume_no_conflict(dkp6)
                    T.copy(dK_ub[rb + 12 : rb + 14, 0:D], dkp6[T.Cast("int64", u6 & T.uint64(0xFFFFFFFF)), 0:2, 0:D], l2_cache_ctrl="NORMAL_FV")
                    T.assume(T.Cast("int64", u7 & T.uint64(0xFFFFFFFF)) < N_k)
                    T.assume_no_conflict(dkp7)
                    T.copy(dK_ub[rb + 14 : rb + 16, 0:D], dkp7[T.Cast("int64", u7 & T.uint64(0xFFFFFFFF)), 0:2, 0:D], l2_cache_ctrl="NORMAL_FV")
            elif meta_ub[6] < T.float32(HALF_BK):
                for r in T.serial(HALF_BK):
                    idx_r = idx_ub[sid * HALF_BK + r]
                    if idx_r >= 0 and idx_r < S_k_val:
                        T.assume_no_conflict(dK_fp32)
                        T.copy(dK_ub[r, 0:D], dK_fp32[k_base + idx_r, 0:D], l2_cache_ctrl="NORMAL_FV")
        else:
            for s in T.serial(4):
                r_start = s * SLICE_STEP
                base_idx = sid * HALF_BK + r_start
                if meta_ub[1 + s] == T.float32(0.0):
                    js0 = idx_ub[base_idx]
                    T.assume_no_conflict(dK_fp32)
                    T.copy(
                        dK_ub[r_start : r_start + SLICE_STEP, 0:D],
                        dK_fp32[k_base + js0 : k_base + js0 + SLICE_STEP, 0:D],
                        l2_cache_ctrl="NORMAL_FV",
                    )
                elif meta_ub[8] == T.float32(0.0):
                    for sub8 in T.serial(SLICE_STEP // 8):
                        rb = r_start + sub8 * 8
                        pb = (r_start // 2) + sub8 * 4
                        u0 = pair_u64[pb + 0]
                        u1 = pair_u64[pb + 1]
                        u2 = pair_u64[pb + 2]
                        u3 = pair_u64[pb + 3]
                        dkp_a = T.StridedTensor((N_k, 2, D), (D, T.Cast("int64", u0 >> T.uint64(32)) * D, 1), accum_dtype, data=dK_fp32.data)
                        dkp_b = T.StridedTensor((N_k, 2, D), (D, T.Cast("int64", u1 >> T.uint64(32)) * D, 1), accum_dtype, data=dK_fp32.data)
                        dkp_c = T.StridedTensor((N_k, 2, D), (D, T.Cast("int64", u2 >> T.uint64(32)) * D, 1), accum_dtype, data=dK_fp32.data)
                        dkp_d = T.StridedTensor((N_k, 2, D), (D, T.Cast("int64", u3 >> T.uint64(32)) * D, 1), accum_dtype, data=dK_fp32.data)
                        T.assume(T.Cast("int64", u0 & T.uint64(0xFFFFFFFF)) < N_k)
                        T.assume_no_conflict(dkp_a)
                        T.copy(dK_ub[rb + 0 : rb + 2, 0:D], dkp_a[T.Cast("int64", u0 & T.uint64(0xFFFFFFFF)), 0:2, 0:D], l2_cache_ctrl="NORMAL_FV")
                        T.assume(T.Cast("int64", u1 & T.uint64(0xFFFFFFFF)) < N_k)
                        T.assume_no_conflict(dkp_b)
                        T.copy(dK_ub[rb + 2 : rb + 4, 0:D], dkp_b[T.Cast("int64", u1 & T.uint64(0xFFFFFFFF)), 0:2, 0:D], l2_cache_ctrl="NORMAL_FV")
                        T.assume(T.Cast("int64", u2 & T.uint64(0xFFFFFFFF)) < N_k)
                        T.assume_no_conflict(dkp_c)
                        T.copy(dK_ub[rb + 4 : rb + 6, 0:D], dkp_c[T.Cast("int64", u2 & T.uint64(0xFFFFFFFF)), 0:2, 0:D], l2_cache_ctrl="NORMAL_FV")
                        T.assume(T.Cast("int64", u3 & T.uint64(0xFFFFFFFF)) < N_k)
                        T.assume_no_conflict(dkp_d)
                        T.copy(dK_ub[rb + 6 : rb + 8, 0:D], dkp_d[T.Cast("int64", u3 & T.uint64(0xFFFFFFFF)), 0:2, 0:D], l2_cache_ctrl="NORMAL_FV")
                else:
                    for j in T.serial(SLICE_STEP):
                        idx_j = idx_ub[base_idx + j]
                        if idx_j >= 0 and idx_j < S_k_val:
                            T.assume_no_conflict(dK_fp32)
                            T.copy(dK_ub[r_start + j, 0:D], dK_fp32[k_base + idx_j, 0:D], l2_cache_ctrl="NORMAL_FV")

    @T.macro
    def vector_relu_dw_da(A_ub, idx_ub, dI_ub, w_scaled_ub, dw_ub, dA_nz_ub, S_k_val, scale):
        """Fused 256B SIMD stage: scale, ReLU mask, dW reduction, and compact-NZ BF16 dA packing."""
        with T.SimdVF():
            full32 = S.pset(32, "PAT_ALL")
            one32 = S.pset(32, "PAT_VL1")
            b16 = S.pset(16, "PAT_VL128")
            zero_f = S.vdup(T.float32(0.0), "float32", full32)

            idx_e, idx_o = S.vld2(idx_ub[0], "DINTLV_B32")
            valid_e = S.pand(S.vcmps(idx_e, T.int32(0), full32, op="ge"), S.vcmps(idx_e, S_k_val, full32, op="lt"), full32)
            valid_o = S.pand(S.vcmps(idx_o, T.int32(0), full32, op="ge"), S.vcmps(idx_o, S_k_val, full32, op="lt"), full32)

            di_e_raw, di_o_raw = S.vld2(dI_ub[0], "DINTLV_B32")
            di_e = S.vsel(di_e_raw, zero_f, valid_e)
            di_o = S.vsel(di_o_raw, zero_f, valid_o)

            da_ptr = S.make_ubuf_ptr(T.access_ptr(dA_nz_ub[0, 0], "w", ROWS + 1, BK), dtype)

            for r in T.unroll(ROWS):
                a_e_raw, a_o_raw = S.vld2(A_ub[r, 0], "DINTLV_B32")
                a_e = S.vmuls(a_e_raw, scale, full32)
                a_o = S.vmuls(a_o_raw, scale, full32)

                vp_e = S.pand(S.vcmps(a_e, T.float32(0.0), full32, op="gt"), valid_e, full32)
                vp_o = S.pand(S.vcmps(a_o, T.float32(0.0), full32, op="gt"), valid_o, full32)

                sum_e = S.vcadd(S.vmul(a_e, di_e, vp_e, mode="MODE_ZEROING"), full32)
                sum_o = S.vcadd(S.vmul(a_o, di_o, vp_o, mode="MODE_ZEROING"), full32)
                dw_inc = S.vadd(sum_e, sum_o, one32)
                dw_old = S.vld(dw_ub[r], "BRC_B32")
                S.vsts(dw_ub[r], S.vadd(dw_old, dw_inc, one32), one32, "ONEPT_B32")

                ws = S.vld(w_scaled_ub[r], "BRC_B32")
                da_e = S.vmul(ws, di_e, vp_e, mode="MODE_ZEROING")
                da_o = S.vmul(ws, di_o, vp_o, mode="MODE_ZEROING")

                da_e_bf16 = S.vcvt(da_e, dtype, full32, sat=False, part=0)
                da_o_bf16 = S.vcvt(da_o, dtype, full32, sat=False, part=1)
                da_merged = S.vor(T.reinterpret(da_e_bf16, "uint16x128"), T.reinterpret(da_o_bf16, "uint16x128"), b16)
                da_ptr = S.vsstb(
                    T.reinterpret(da_merged, "bfloat16x128"),
                    da_ptr,
                    T.int32(((ROWS + 1) << 16) | 1),
                    b16,
                    update=True,
                )

    @T.prim_func
    def main_v7_aiv_gather(
        Q: T.Tensor((N_q, H, D), dtype),
        K_gm: T.Tensor((N_k, D), dtype),
        W: T.Tensor((N_q, H), accum_dtype),
        Indices: T.Tensor((N_q, K), "int32"),
        dI: T.Tensor((N_q, K), accum_dtype),
        dQ: T.Tensor((N_q, H, D), dtype),
        dK_fp32: T.Tensor((N_k, D), accum_dtype),
        dW: T.Tensor((N_q, H), accum_dtype),
        S_q_val: T.int32,
        S_k_val: T.int32,
        scale: T.float32,
    ):
        with T.MixedKernel(num_cores, sids=2) as (bx, sid):
            # ----- L1 buffers -----
            Q_l1 = T.alloc_l1((H, D), dtype)
            K_l1 = T.alloc_l1((BK, D), dtype)
            dA_l1 = T.alloc_l1((H, BK), dtype)

            # ----- L0A / L0B / L0C buffers -----
            a1_l0 = T.alloc_l0a((H, D), dtype)
            a2_l0 = T.alloc_l0a((H, BK), dtype)
            a3_l0 = T.alloc_l0a((BK, H), dtype)

            b1_l0 = T.alloc_l0b((BK, D), dtype)
            b2_l0 = T.view(b1_l0, shape=(D, BK))
            b3_l0 = T.alloc_l0b((D, H), dtype)

            A_l0c = T.alloc_l0c((H, BK), accum_dtype)
            dQ_l0c = T.alloc_l0c((H, D), accum_dtype)
            dK_l0c = T.alloc_l0c((BK, D), accum_dtype)

            # ----- UB buffers per AIV -----
            K_ub = T.alloc_shared((HALF_BK, D), dtype)
            A_ub = T.alloc_shared((ROWS, BK), accum_dtype)
            dK_ub = T.alloc_shared((HALF_BK, D), accum_dtype)
            idx_ub = T.alloc_shared((128,), "int32")
            meta_ub = T.alloc_shared((64,), accum_dtype)
            pair_ub = T.alloc_shared((64,), "int32")
            pair_u64 = T.view(pair_ub, shape=(32,), dtype="uint64")
            dI_ub = T.alloc_shared((BK,), accum_dtype)
            w_ub = T.alloc_shared((64,), accum_dtype)
            w_scaled_ub = T.alloc_shared((64,), accum_dtype)
            dw_ub = T.alloc_shared((64,), accum_dtype)
            dw_out_ub = T.alloc_shared((64,), accum_dtype)

            dA_store_ub = T.alloc_shared((ROWS + 1, BK), dtype)
            T.annotate_layout({dA_store_ub: make_ascend_compact_nz_layout(dA_store_ub)})

            T.annotate_buffer_versions(
                {
                    Q_l1: 4,          # Stage 0 -> Stage 3 (& 3, 32 KiB L1)
                    a1_l0: 1,
                    b3_l0: 1,
                    dQ_l0c: 1,
                    w_ub: 2,          # Stage 2 -> Stage 3 (& 1; keeps V_MTE2 flags <= 8, zero asc_lock)
                    w_scaled_ub: 1,
                    dw_ub: 1,
                    dw_out_ub: 2,
                    b1_l0: (1, "auto"),
                    K_l1: 2,
                    dA_l1: 2,
                    a2_l0: 2,
                    a3_l0: 2,
                    A_l0c: 2,
                    dK_l0c: 2,
                    K_ub: 2,
                    A_ub: 2,
                    dK_ub: 2,
                    idx_ub: 8,        # Stage 0 -> Stage 4 (& 7)
                    meta_ub: 8,       # Stage 0 -> Stage 4 (& 7)
                    pair_ub: 8,       # Stage 0 -> Stage 4 (& 7, shares meta_ub sync)
                    dI_ub: 8,         # Stage 0 -> Stage 3 (& 7, removes Stage 3->Stage 0 backpressure)
                    dA_store_ub: 2,
                }
            )

            # Hoisted persistent contiguous query partition for L2 locality.
            q_per_core = T.alloc_var("int32", init=N_q // num_cores)
            q_rem = T.alloc_var("int32", init=N_q % num_cores)
            q_start = T.alloc_var("int32", init=bx * q_per_core + T.min(bx, q_rem))
            q_count = T.alloc_var("int32", init=q_per_core + T.if_then_else(bx < q_rem, 1, 0))
            total_tiles = T.alloc_var("int32", init=q_count * NUM_K_TILES)
            is_single_batch = T.alloc_var("int32", init=T.if_then_else(N_q == S_q_val, 1, 0))

            for step in T.Pipelined(total_tiles, num_stages=5, annotations={"enable_offset": True}):
                qi = step >> TK_SHIFT
                tk = step & TK_MASK
                q_idx = q_start + qi
                k_off = tk * BK
                k_base = T.if_then_else(is_single_batch == 1, 0, (q_idx // S_q_val) * S_k_val)

                # Stage 0: Streaming prefetch of Q/Indices/dI + fused 256B SIMD pair-sort & analyzer.
                with T.Stage(0):
                    if tk == 0:
                        T.copy(Q[q_idx, 0:H, 0:D], Q_l1, l2_cache_ctrl="NOTALLOC_DROP")
                    T.copy(Indices[q_idx, k_off : k_off + BK], idx_ub[0:BK], l2_cache_ctrl="NOTALLOC_DROP")
                    T.copy(dI[q_idx, k_off : k_off + BK], dI_ub[0:BK], l2_cache_ctrl="NOTALLOC_DROP")
                    analyze_idx_contiguity(idx_ub, dI_ub, meta_ub, pair_ub, sid, S_k_val, k_base)

                # Stage 1: Pure-AIV MTE2 K gather using meta_ub/pair_u64 ready from Stage 0.
                with T.Stage(1):
                    if step < 2:
                        zero_k_ub(K_ub)
                    for _once in T.serial(T.min(1, S_k_val)):
                        gather_k_tile(K_gm, k_base, idx_ub, meta_ub, pair_u64, K_ub, sid, S_k_val)

                # Stage 2: Load Q_l1->a1_l0, prefetch W->w_ub, ship K_ub->K_l1, and run GEMM 1.
                with T.Stage(2):
                    if tk == 0:
                        T.copy(Q_l1, a1_l0)
                        T.copy(W[q_idx, sid * ROWS : (sid + 1) * ROWS], w_ub[0:ROWS], l2_cache_ctrl="NOTALLOC_DROP")
                    T.dual_copy(K_ub, K_l1)
                    for _ in range(1):
                        T.copy(K_l1, b1_l0)
                        T.gemm(a1_l0, b1_l0, A_l0c, transpose_B=True, clear_accum=True, unit_flag_ctrl=3)
                        T.dual_copy(A_l0c, A_ub, unit_flag_ctrl=3)

                # Stage 3: Switch Q^T/w_scaled at tk==0, run SIMD ReLU/dW/dA, GEMM 3 & GEMM 2,
                # direct AIC FixPipe FP32->BF16 dQ drain, and stage dw_ub -> dw_out_ub.
                with T.Stage(3):
                    if tk == 0:
                        T.copy(Q_l1, b3_l0, transpose=True)
                        init_query_state(w_ub, w_scaled_ub, dw_ub, scale)

                    vector_relu_dw_da(A_ub, idx_ub, dI_ub, w_scaled_ub, dw_ub, dA_store_ub, S_k_val, scale)
                    T.dual_copy(dA_store_ub[0:ROWS, 0:BK], dA_l1)

                    for _ in range(1):
                        T.copy(dA_l1, a3_l0, transpose=True)
                        T.gemm(a3_l0, b3_l0, dK_l0c, transpose_B=True, clear_accum=True, unit_flag_ctrl=3)
                        T.dual_copy(dK_l0c, dK_ub, unit_flag_ctrl=3)

                    for _ in range(1):
                        T.copy(dA_l1, a2_l0)
                        T.copy(K_l1, b2_l0, transpose=True)
                        T.gemm(a2_l0, b2_l0, dQ_l0c, transpose_B=True, clear_accum=(tk == 0))

                    if tk == NUM_K_TILES - 1:
                        T.copy(dQ_l0c, dQ[q_idx, 0:H, 0:D], l2_cache_ctrl="NOTALLOC_CI")
                        with T.SimdVF():
                            m16 = S.pset(32, "PAT_VL16")
                            S.vsts(dw_out_ub[0], S.vld(dw_ub[0], "NORM"), m16, "NORM_B32")

                # Stage 4: MTE3 FP32 atomic-add scatter of dK_ub -> dK_fp32 + streaming dW store.
                with T.Stage(4):
                    T.set_atomic("add", accum_dtype)
                    for _once in T.serial(T.min(1, S_k_val)):
                        scatter_dk_tile(dK_ub, dK_fp32, k_base, idx_ub, meta_ub, pair_u64, sid, S_k_val)
                    T.set_atomic_none()
                    if tk == NUM_K_TILES - 1:
                        T.copy(dw_out_ub[0:ROWS], dW[q_idx, sid * ROWS : (sid + 1) * ROWS], l2_cache_ctrl="NOTALLOC_CI")

    return main_v7_aiv_gather
