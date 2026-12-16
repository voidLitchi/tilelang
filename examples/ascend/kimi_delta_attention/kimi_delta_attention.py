"""CANN Bench KimiDeltaAttention. FP32 state with vector and mixed Cube/Vector paths."""

from functools import lru_cache
import os

import torch

import tilelang
import tilelang.ascend.language as T
from tilelang.ascend.language import simd as S
from tilelang.layout import make_ascend_compact_nz_layout

try:
    from .kda_wy_twostage import run_wy_twostage, wy_stage1, wy_stage2
except ImportError:
    from kda_wy_twostage import run_wy_twostage, wy_stage1, wy_stage2

try:
    from .kda_wy_single import wy_ring
except ImportError:
    from kda_wy_single import wy_ring

try:
    from .kda_wy_c32 import wy_c32
except ImportError:
    from kda_wy_c32 import wy_c32

try:
    from .kda_wy_c32_lb import precompile_wy_c32_lb, run_wy_c32_lb
except ImportError:
    from kda_wy_c32_lb import precompile_wy_c32_lb, run_wy_c32_lb

try:
    from .kda_wy_c32_fast import wy_c32_fast
except ImportError:
    from kda_wy_c32_fast import wy_c32_fast


@T.macro
def _sigmoid_f32(x, mask):
    one = S.vdup(T.float32(1), "float32", mask)
    e = S.vexp(S.vneg(S.vabs(x, mask), mask), mask)
    num = S.vsel(one, e, S.vcmps(x, T.float32(0), mask, "ge"))
    return S.vdiv(num, S.vadds(e, T.float32(1), mask), mask, precision="exact")


def _decode_128(length, key_dim, value_dim, dtype, norm):
    return length == 1 and key_dim == value_dim == 128 and norm and dtype in ("float16", "bfloat16")


@lru_cache(maxsize=128)
def packed(
    B,
    L,
    H,
    D,
    V,
    dtype,
    norm,
    scale,
    use_gate=False,
    lower_bound=0.0,
    has_a_log=False,
    has_dt_bias=False,
    beta_is_logit=False,
):
    # D64 keeps eight columns in registers until 16-column strips cover
    # one AIV wave. D128 prefill can use wider strips at higher head counts.
    # A single vector holds every key coefficient for D32..64, including
    # masked tails. Start overlapping I/O only when a second tile exists.
    dynamic = B is None
    short_key = norm and 32 <= D <= 64 and (dynamic or L >= 16)
    medium = short_key and D == 64 and (dynamic or L >= 32) and dtype in ("float16", "bfloat16")
    W = 8
    if dynamic:
        W = 16 if V % 16 == 0 and D in (64, 128) else 8
    elif _decode_128(L, D, V, dtype, norm):
        W = 64
    elif medium and V % 16 == 0 and B * H * (V // 16) >= 64:
        W = 16
    elif D == 128 and L > 1:
        for width in (64, 32, 16):
            if V % width == 0 and B * H * (V // width) >= 64:
                W = width
                break
    streamed = W > 8 or (D == 128 and (dynamic or L > 1))
    # E2B broadcasts each FP32 coefficient to eight lanes, so 16/32
    # columns repeat each coefficient two/four times during normalization.
    full = W == 64
    copies = W // 8 if not full else 1
    shift = copies.bit_length() - 1
    step = 64 // W
    broadcast = "BRC_B32" if full else "E2B_B32"
    R = (D + 7) // 8
    # A pair consumes two groups of eight key rows. Odd group counts
    # and short sequences keep the single accumulator.
    paired = short_key and (dynamic or L >= 32) and R % 2 == 0
    P = (D + 63) // 64
    C = (V + W - 1) // W
    M = 16 if dynamic else min(16 if copies == 4 else 32, L)
    # Double-buffer token I/O only. Keep one recurrent state across tiles.
    # The short-key path also handles partial token tiles. Limit the size
    # of its double-buffered [M, H] beta input.
    wide = not dynamic and D == V == 128 and W in (16, 32) and dtype in ("float16", "bfloat16") and L % M == 0
    pipeline = not dynamic and L > M and (wide or (short_key and H <= 64))
    # Only the inverse norms use hardware division. The epsilon keeps both
    # divisors >= 1e-3. All recurrence arithmetic and state stay in FP32.
    div_precision = "ftz_true" if pipeline or short_key else None
    if dynamic:
        B, L, H = T.dynamic("batch"), T.dynamic("length"), T.dynamic("heads")
    Qshape = (B, L, H, D)
    Vshape = (B, L, H, V)
    State = (B, H, D, V)

    @T.macro
    def load(buf, row, col):
        if dtype == "float32":
            return S.vld(buf[row, col])
        else:
            return S.vcvt(S.vld(buf[row, col], "UNPK_B16"), "float32", part=0)

    @T.macro
    def fold(x, i32, i16, i8, mask):
        a = S.vadd(x, S.vselr(x, i32), mask)
        if W == 32:
            return a
        else:
            b = S.vadd(a, S.vselr(a, i16), mask)
            if W == 16:
                return b
            else:
                return S.vadd(b, S.vselr(b, i8), mask)

    @T.prim_func
    def kda_packed(
        Q: T.Tensor(Qshape, dtype),
        K: T.Tensor(Qshape, dtype),
        Values: T.Tensor(Vshape, dtype),
        G: T.Tensor(Qshape, "float32"),
        Beta: T.Tensor((B, L, H), "float32"),
        Initial: T.Tensor(State, "float32"),
        ALog: T.Tensor((H,), "float32"),
        DTBias: T.Tensor((H, D), "float32"),
        Y: T.Tensor(Vshape, dtype),
        Final: T.Tensor(State, "float32"),
    ):
        with T.Kernel(B * H * C) as unit:
            b = unit // (C * H)
            h = unit // C % H
            c = unit % C * W
            w = T.min(W, V - c) if V % W else W
            state = T.alloc_shared((R * 8, W), "float32")
            q = T.alloc_shared((M, P * 64), dtype)
            k = T.alloc_shared((M, P * 64), dtype)
            g = T.alloc_shared((M, P * 64), "float32")
            qn = T.alloc_shared((M, P * 64 * copies), "float32")
            kn = T.alloc_shared((M, P * 64 * copies), "float32")
            fade = T.alloc_shared((M, P * 64 * copies), "float32")
            v = T.alloc_shared((M, 64), dtype)
            y = T.alloc_shared((M, 64), dtype)
            beta = T.alloc_shared((M, 8 if dynamic else H), "float32")
            if has_dt_bias:
                dt_b = T.alloc_shared((P * 64,), "float32")
            else:
                dt_b = state
            if has_a_log:
                a_log_ub = T.alloc_shared((8,), "float32")
            else:
                a_log_ub = state
            T.copy(Initial[b, h, :, c : c + w], state[:D, :w])
            if has_dt_bias:
                T.copy(DTBias[h, :D], dt_b[:D])
            if has_a_log:
                T.copy(ALog[h : h + 1], a_log_ub[:1])
            if pipeline:
                T.annotate_buffer_versions({state: 1, qn: 1, kn: 1, fade: 1, dt_b: 1, a_log_ub: 1})
            for tile in (
                T.Pipelined((L + M - 1) // M, num_stages=2, annotations={"enable_offset": True})
                if pipeline
                else T.serial((L + M - 1) // M)
            ):
                start = tile * M
                n = T.min(M, L - start) if dynamic or L % M else M
                T.copy(Q[b, start : start + n, h, :], q[:n, :D])
                T.copy(K[b, start : start + n, h, :], k[:n, :D])
                T.copy(G[b, start : start + n, h, :], g[:n, :D])
                T.copy(Values[b, start : start + n, h, c : c + w], v[:n, :w])
                if dynamic:
                    T.copy(Beta[b, start : start + n, h : h + 1], beta[:n, :1])
                else:
                    T.copy(Beta[b, start : start + n, :], beta[:n, :])
                with T.SimdVF():
                    m = S.pset(32)
                    lane = S.vci(0, "int32")
                    col = S.vand(lane, S.vdup(W - 1, "int32", m), m)
                    i32 = S.vxor(lane, S.vdup(32, "int32", m), m)
                    i16 = S.vxor(lane, S.vdup(16, "int32", m), m)
                    i8 = S.vxor(lane, S.vdup(8, "int32", m), m)
                    zero = S.vdup(T.float32(0), "float32", m)
                    one = S.vdup(T.float32(1), "float32", m)
                    if has_a_log:
                        a_scale = S.vexp(S.vld(a_log_ub[0], "BRC_B32"), m)
                    for t in T.serial(n):
                        qr = S.alloc_local((P,), "float32")
                        kr = S.alloc_local((P,), "float32")
                        decay = S.alloc_local((P,), "float32")
                        qs = S.alloc_local((1,), "float32")
                        ks = S.alloc_local((1,), "float32")
                        qs[0] = zero
                        ks[0] = zero
                        for p in T.unroll(P):
                            valid = S.vcmps(lane, D - p * 64, m, "lt")
                            qr[p] = S.vsel(load(q, t, p * 64), zero, valid)
                            kr[p] = S.vsel(load(k, t, p * 64), zero, valid)
                            gv = S.vsel(S.vld(g[t, p * 64]), zero, valid)
                            if use_gate:
                                if has_dt_bias:
                                    gv = S.vadd(gv, S.vsel(S.vld(dt_b[p * 64]), zero, valid), m)
                                if has_a_log:
                                    gv = S.vmul(gv, a_scale, m)
                                gv = S.vsel(
                                    S.vmuls(_sigmoid_f32(gv, m), T.float32(lower_bound), m), zero, valid
                                )
                            decay[p] = S.vexp(gv, m)
                            if norm:
                                S.vmula(qs[0], qr[p], qr[p], m)
                                S.vmula(ks[0], kr[p], kr[p], m)
                        if norm:
                            qi = S.vdiv(
                                one,
                                S.vsqrt(S.vadds(S.vdupv(S.vcadd(qs[0], m), m), T.float32(1e-6), m), m),
                                m,
                                precision=div_precision,
                            )
                            ki = S.vdiv(
                                one,
                                S.vsqrt(S.vadds(S.vdupv(S.vcadd(ks[0], m), m), T.float32(1e-6), m), m),
                                m,
                                precision=div_precision,
                            )
                            for p in T.unroll(P):
                                qr[p] = S.vmul(qr[p], qi, m)
                                kr[p] = S.vmul(kr[p], ki, m)
                        for p in T.unroll(P):
                            if copies == 1:
                                S.vsts(qn[t, p * 64], qr[p], m, "NORM_B32")
                                S.vsts(kn[t, p * 64], kr[p], m, "NORM_B32")
                                S.vsts(fade[t, p * 64], decay[p], m, "NORM_B32")
                            else:
                                for u in T.unroll(copies):
                                    index = S.vadds(S.vshrs(lane, shift, m), u * (64 // copies), m)
                                    off = (p * copies + u) * 64
                                    S.vsts(qn[t, off], S.vselr(qr[p], index), m, "NORM_B32")
                                    S.vsts(kn[t, off], S.vselr(kr[p], index), m, "NORM_B32")
                                    S.vsts(fade[t, off], S.vselr(decay[p], index), m, "NORM_B32")
                    S.mem_bar("VST_VLD")
                    if streamed:
                        for t in T.serial(n):
                            partial = S.alloc_local((4,), "float32")
                            for i in T.unroll(4):
                                partial[i] = zero
                            # A serial loop carries the four independent row sums.
                            for chunk in T.serial(D // (4 * step)):
                                for i in T.unroll(4):
                                    j = (chunk * 4 + i) * step
                                    faded = S.vmul(
                                        S.vld(state[j, 0]), S.vld(fade[t, j * copies], broadcast), m
                                    )
                                    S.vsts(state[j, 0], faded, m, "NORM_B32")
                                    S.vmula(partial[i], faded, S.vld(kn[t, j * copies], broadcast), m)
                            total = S.vadd(
                                S.vadd(partial[0], partial[1], m), S.vadd(partial[2], partial[3], m), m
                            )
                            pred = total if full else fold(total, i32, i16, i8, m)
                            val = load(v, t, 0) if full else S.vselr(load(v, t, 0), col)
                            bval = S.vld(beta[t, 0 if dynamic else h], "BRC_B32")
                            if beta_is_logit:
                                bval = _sigmoid_f32(bval, m)
                            delta = S.vmul(S.vsub(val, pred, m), bval, m)
                            S.mem_bar("VST_VLD")
                            for i in T.unroll(4):
                                partial[i] = zero
                            for chunk in T.serial(D // (4 * step)):
                                for i in T.unroll(4):
                                    j = (chunk * 4 + i) * step
                                    updated = S.vadd(
                                        S.vld(state[j, 0]),
                                        S.vmul(S.vld(kn[t, j * copies], broadcast), delta, m),
                                        m,
                                    )
                                    S.vsts(state[j, 0], updated, m, "NORM_B32")
                                    S.vmula(partial[i], updated, S.vld(qn[t, j * copies], broadcast), m)
                            summed = S.vadd(
                                S.vadd(partial[0], partial[1], m), S.vadd(partial[2], partial[3], m), m
                            )
                            out = summed if full else fold(summed, i32, i16, i8, m)
                            result = S.vmuls(out, T.float32(scale), m)
                            if dtype == "float32":
                                S.vsts(y[t, 0], result, m, "NORM_B32")
                            else:
                                S.vsts(y[t, 0], S.vcvt(result, dtype, m), m, "PK_B32")
                            S.mem_bar("VST_VLD")
                    else:
                        # Register tile. Mask padded key rows before the first reduction.
                        s = S.alloc_local((R,), "float32")
                        for j in T.unroll(R):
                            s[j] = S.vsel(
                                S.vld(state[j * 8, 0]), zero, S.vcmps(lane, D * 8 - j * 64, m, "lt")
                            )
                        # Two independent chains for paired register rows.
                        # Explicit accumulator indices keep both dependencies visible
                        # through VF unrolling. The generic path also supports odd R.
                        for t in T.serial(n):
                            acc = S.alloc_local((2 if paired else 1,), "float32")
                            acc[0] = zero
                            if paired:
                                acc[1] = zero
                                for pair in T.unroll(R // 2):
                                    j = pair * 2
                                    off = pair * 16
                                    s[j] = S.vmul(s[j], S.vld(fade[t, off], "E2B_B32"), m)
                                    S.vmula(acc[0], s[j], S.vld(kn[t, off], "E2B_B32"), m)
                                    s[j + 1] = S.vmul(s[j + 1], S.vld(fade[t, off + 8], "E2B_B32"), m)
                                    S.vmula(acc[1], s[j + 1], S.vld(kn[t, off + 8], "E2B_B32"), m)
                            else:
                                for j in T.unroll(R):
                                    s[j] = S.vmul(s[j], S.vld(fade[t, j * 8], "E2B_B32"), m)
                                    acc[0] = S.vadd(
                                        acc[0], S.vmul(s[j], S.vld(kn[t, j * 8], "E2B_B32"), m), m
                                    )
                            total = S.vadd(acc[0], acc[1], m) if paired else acc[0]
                            pred = fold(total, i32, i16, i8, m)
                            val = S.vselr(load(v, t, 0), col)
                            bval = S.vld(beta[t, 0 if dynamic else h], "BRC_B32")
                            if beta_is_logit:
                                bval = _sigmoid_f32(bval, m)
                            delta = S.vmul(S.vsub(val, pred, m), bval, m)
                            acc[0] = zero
                            if paired:
                                acc[1] = zero
                                for pair in T.unroll(R // 2):
                                    j = pair * 2
                                    off = pair * 16
                                    S.vmula(s[j], S.vld(kn[t, off], "E2B_B32"), delta, m)
                                    S.vmula(acc[0], s[j], S.vld(qn[t, off], "E2B_B32"), m)
                                    S.vmula(s[j + 1], S.vld(kn[t, off + 8], "E2B_B32"), delta, m)
                                    S.vmula(acc[1], s[j + 1], S.vld(qn[t, off + 8], "E2B_B32"), m)
                            else:
                                for j in T.unroll(R):
                                    S.vmula(s[j], S.vld(kn[t, j * 8], "E2B_B32"), delta, m)
                                    acc[0] = S.vadd(
                                        acc[0], S.vmul(s[j], S.vld(qn[t, j * 8], "E2B_B32"), m), m
                                    )
                            summed = S.vadd(acc[0], acc[1], m) if paired else acc[0]
                            result = S.vmuls(fold(summed, i32, i16, i8, m), T.float32(scale), m)
                            if dtype == "float32":
                                S.vsts(y[t, 0], result, m, "NORM_B32")
                            else:
                                S.vsts(y[t, 0], S.vcvt(result, dtype, m), m, "PK_B32")
                        for j in T.unroll(R):
                            S.vsts(state[j * 8, 0], s[j], m, "NORM_B32")
                T.copy(y[:n, :w], Y[b, start : start + n, h, c : c + w])
            T.copy(state[:D, :w], Final[b, h, :, c : c + w])

    return tilelang.compile(kda_packed, target="ascend", out_idx=[8, 9])


def _decode_aivs(device):
    """Respect per-device resource limits, including changes after the first call."""
    if device.type != "npu":
        return 64  # offline lowering defaults to the 32-Cube benchmark host
    import torch

    index = device.index if device.index is not None else torch.npu.current_device()
    limit = getattr(torch.npu, "get_device_limit", None)
    if limit is not None:
        count = int(limit(index).get("vector_core_num", 0))
        if count > 0:
            return count
    count = int(torch.npu.get_device_properties(index).vector_core_num)
    if count <= 0:
        raise RuntimeError("Expected a positive AIV count for decode")
    return count


def _decode_plan(heads, key_dim, value_dim, norm, aivs):
    """Return panels per head, grid size, state slots and whether each head owns a slot."""
    if key_dim == value_dim == 128 and norm and 2 * heads <= aivs:
        return 2, 2 * heads, 1, False
    # On a sufficiently populated first wave, pair neighboring D64 heads
    # to halve the number of Q, K, V, G, beta and Y transfers. Keep an
    # odd-sized wave on the single-head path to avoid a partial pair.
    if key_dim == value_dim == 64 and heads % 2 == 0 and 2 * heads >= aivs and heads <= aivs:
        return 1, heads // 2, 2, True
    if heads > aivs:
        # Two waves are unavoidable. Pair adjacent heads so all workers
        # except at most one own two heads and issue one set of metadata DMAs.
        if key_dim == value_dim == 64 and heads < 2 * aivs:
            return 1, (heads + 1) // 2, 2, True
        # Choose the minimum number of rounds, then shrink the grid if
        # every worker can own that many contiguous 16 KiB states. Each
        # state then has its own slot, without a return event or tail.
        if key_dim == value_dim == 64:
            rounds = (heads + aivs - 1) // aivs
            # On long compact runs, three slots can block MTE2 until
            # MTE3 returns a state. Eight D64 states cost 128 KiB.
            if 9 <= rounds <= 64:
                return 1, aivs, 8, False
            # Keep full-grid scheduling between the four- and eight-slot runs.
            if rounds in (3, 4, 8) and heads % rounds == 0:
                return 1, heads // rounds, rounds, True
            if 5 <= rounds <= 7 and heads % aivs == 0:
                return 1, aivs, rounds, True
        # For a 64 KiB state only use full pairs. With an odd head count
        # the guarded final run can cost more than keeping the full grid.
        if key_dim == value_dim == 128 and heads % 2 == 0 and 2 * heads < 3 * aivs:
            return 1, heads // 2, 2, True
        return 1, aivs, min(3, (heads + aivs - 1) // aivs), False
    return 1, heads, 1, False


def _compact_decode(count, grid):
    # Group consecutive heads once at least half of the second wave is full.
    # The fixed two-head schedule selects compact runs separately.
    return grid * 3 <= count * 2 and count <= grid * 16


@lru_cache(maxsize=128)
def decode(
    B,
    H,
    dtype,
    scale,
    D=128,
    Vdim=128,
    norm=True,
    grid=0,
    depth=1,
    independent=False,
    use_gate=False,
    lower_bound=0.0,
    has_a_log=False,
    has_dt_bias=False,
    beta_is_logit=False,
):
    # Each FP32 state is read once and then reused only in UB. Avoid L2
    # allocation on a miss while keeping the normal output store policy.
    L = 1
    dynamic = B is None
    if dynamic:
        B, H = T.dynamic("batch"), T.dynamic("heads")
        count = B * H
        capacity = 64 if D == Vdim == 64 else 16
        # Positive operands permit truncating division. Keep the run bounded
        # by UB capacity even when the logical grid spans several waves.
        workers = T.max(grid, T.truncdiv(count + capacity - 1, capacity))
        grid = T.min(count, workers)
        base = T.truncdiv(count, workers)
        tail = count - base * workers
        deep_ring = depth == 8
        fused, compact, scalar_beta = False, True, False
        slots = beta_cols = rounds = capacity
        beta_rows = 1
    else:
        count = B * H
        grid = grid or count
        rounds = (count + grid - 1) // grid
        deep_ring = not independent and depth == 8
        if deep_ring:
            assert D == Vdim == 64 and 9 <= rounds <= 64
        elif independent:
            assert depth == rounds and 2 <= depth <= 8 and depth * D * Vdim <= 32768
        else:
            assert 1 <= depth <= 3 and (depth > 1 or grid == count)
        # T=1 makes B and H contiguous. A single DMA can span batch boundaries.
        # Fuse preparation into update for D128 pairs and longer D64 runs.
        # This keeps an eight-slot schedule within events 0..7 in each direction.
        fused = independent and (D == 128 or depth > 3)
        # D64 keeps at most 64 heads of metadata and Y (48.25 KiB)
        # alongside the eight 16 KiB state slots. Longer runs use strided I/O.
        compact = independent or deep_ring or _compact_decode(count, grid)
        base, tail = divmod(count, grid)
        slots = rounds if compact else depth
        beta_rows = 1 if compact else depth
        # Bound the per-slot beta allocation even when H spans many waves.
        scalar_beta = not compact and H > 128
        # GM may be unaligned, but every DMA destination slot must start at 32 B.
        beta_cols = rounds if compact else (8 if scalar_beta else ((H + 7) // 8) * 8)
    N = Vdim // 64
    vshape = (B, L, H, Vdim)
    shape = (B, L, H, D)
    state_shape = (B, H, D, Vdim)

    # Two D64 heads need 768 extra bytes to normalize both while the
    # first state is in flight. Incomplete pairs keep guarded per-head I/O.
    prepare_pair = independent and depth == 2 and D == Vdim == 64 and not tail
    # Each slot has a single owner. Queue state reads before the first
    # Vector wait. Four heads amortize DMA setup in pairs, while eight
    # need per-head completion to start computing as soon as head 0 lands.
    queue_states = independent and D == Vdim == 64 and not tail and depth in (4, 8)
    # Queue eight reads before the first update for equal-length runs.
    # Keep uniform credits for tails and sustained slot reuse.
    prime_ring = not dynamic and deep_ring and not tail and 10 <= rounds <= 15
    credit_ring = not independent and not prime_ring
    read_heads = 2 if depth == 4 else 1
    coeff_size = 2 * D if prepare_pair else D

    @T.macro
    def prepare(iobuf, q, k, g, dt_b, a_log_ub, qn, kn, fade, mask):
        coeff = iobuf * D if prepare_pair else 0
        one = S.vdup(T.float32(1), "float32", mask)
        q0 = S.vcvt(S.vld(q[iobuf, 0], "UNPK_B16"), "float32", part=0)
        if D == 128:
            q1 = S.vcvt(S.vld(q[iobuf, 64], "UNPK_B16"), "float32", part=0)
        k0 = S.vcvt(S.vld(k[iobuf, 0], "UNPK_B16"), "float32", part=0)
        if D == 128:
            k1 = S.vcvt(S.vld(k[iobuf, 64], "UNPK_B16"), "float32", part=0)
        if norm:
            if D == 128:
                qs = S.vdupv(S.vcadd(S.vadd(S.vmul(q0, q0, mask), S.vmul(q1, q1, mask), mask), mask), mask)
                ks = S.vdupv(S.vcadd(S.vadd(S.vmul(k0, k0, mask), S.vmul(k1, k1, mask), mask), mask), mask)
            else:
                qs = S.vdupv(S.vcadd(S.vmul(q0, q0, mask), mask), mask)
                ks = S.vdupv(S.vcadd(S.vmul(k0, k0, mask), mask), mask)
            qi = S.vmuls(
                S.vdiv(one, S.vsqrt(S.vadds(qs, T.float32(1e-6), mask), mask), mask),
                T.float32(scale),
                mask,
            )
            ki = S.vdiv(one, S.vsqrt(S.vadds(ks, T.float32(1e-6), mask), mask), mask)
        else:
            qi = S.vdup(T.float32(scale), "float32", mask)
            ki = one
        S.vsts(qn[coeff], S.vmul(q0, qi, mask), mask, "NORM_B32")
        if D == 128:
            S.vsts(qn[coeff + 64], S.vmul(q1, qi, mask), mask, "NORM_B32")
        S.vsts(kn[coeff], S.vmul(k0, ki, mask), mask, "NORM_B32")
        if D == 128:
            S.vsts(kn[coeff + 64], S.vmul(k1, ki, mask), mask, "NORM_B32")
        if has_a_log:
            a_scale = S.vexp(S.vld(a_log_ub[iobuf, 0], "BRC_B32"), mask)
        for part in T.serial(D // 64):
            gv = S.vld(g[iobuf, part * 64])
            if use_gate:
                if has_dt_bias:
                    gv = S.vadd(gv, S.vld(dt_b[iobuf, part * 64]), mask)
                if has_a_log:
                    gv = S.vmul(gv, a_scale, mask)
                gv = S.vmuls(_sigmoid_f32(gv, mask), T.float32(lower_bound), mask)
            S.vsts(fade[coeff + part * 64], S.vexp(gv, mask), mask, "NORM_B32")

    @T.macro
    def update(slot, iobuf, beta_slot, beta_index, state, v, strength, qn, kn, fade, y, mask):
        coeff = iobuf * D if prepare_pair else 0
        # Two independent accumulation chains per 64-column vector.
        acc = S.alloc_local((2 * N,), "float32")
        delta = S.alloc_local((N,), "float32")
        for i in T.unroll(2 * N):
            acc[i] = S.vdup(T.float32(0), "float32", mask)
        for r in T.serial(D // 2):
            for i in T.unroll(2 * N):
                row = r * 2 + i // N
                off = (i % N) * 64
                faded = S.vmul(S.vld(state[slot, row, off]), S.vld(fade[coeff + row], "BRC_B32"), mask)
                S.vsts(state[slot, row, off], faded, mask, "NORM_B32")
                S.vmula(acc[i], faded, S.vld(kn[coeff + row], "BRC_B32"), mask)
        bval = S.vld(strength[beta_slot, beta_index], "BRC_B32")
        if beta_is_logit:
            bval = _sigmoid_f32(bval, mask)
        for i in T.unroll(N):
            val = S.vcvt(S.vld(v[iobuf, i * 64], "UNPK_B16"), "float32", part=0)
            pred = S.vadd(acc[i], acc[i + N], mask)
            delta[i] = S.vmul(S.vsub(val, pred, mask), bval, mask)
        S.mem_bar("VST_VLD")
        for i in T.unroll(2 * N):
            acc[i] = S.vdup(T.float32(0), "float32", mask)
        for r in T.serial(D // 2):
            for i in T.unroll(2 * N):
                row = r * 2 + i // N
                off = (i % N) * 64
                updated = S.vadd(
                    S.vld(state[slot, row, off]),
                    S.vmul(S.vld(kn[coeff + row], "BRC_B32"), delta[i % N], mask),
                    mask,
                )
                S.vsts(state[slot, row, off], updated, mask, "NORM_B32")
                S.vmula(acc[i], updated, S.vld(qn[coeff + row], "BRC_B32"), mask)
        for i in T.unroll(N):
            out = S.vadd(acc[i], acc[i + N], mask)
            S.vsts(y[iobuf, i * 64], S.vcvt(out, dtype, mask), mask, "PK_B32")

    @T.prim_func
    def kda_decode(
        Q: T.Tensor(shape, dtype),
        K: T.Tensor(shape, dtype),
        V: T.Tensor(vshape, dtype),
        G: T.Tensor(shape, "float32"),
        Beta: T.Tensor((B, L, H), "float32"),
        Initial: T.Tensor(state_shape, "float32"),
        ALog: T.Tensor((H,), "float32"),
        DTBias: T.Tensor((H, D), "float32"),
        Y: T.Tensor(vshape, dtype),
        Final: T.Tensor(state_shape, "float32"),
    ):
        with T.Kernel(grid) as bid:
            state = T.alloc_shared((depth, D, Vdim), "float32")
            q = T.alloc_shared((slots, D), dtype)
            k = T.alloc_shared((slots, D), dtype)
            g = T.alloc_shared((slots, D), "float32")
            v = T.alloc_shared((slots, Vdim), dtype)
            strength = T.alloc_shared((beta_rows, beta_cols), "float32")
            if has_dt_bias:
                dt_b = T.alloc_shared((slots, D), "float32")
            else:
                dt_b = g
            if has_a_log:
                a_log_ub = T.alloc_shared((slots, 8), "float32")
            else:
                a_log_ub = strength
            qn = T.alloc_shared((coeff_size,), "float32")
            kn = T.alloc_shared((coeff_size,), "float32")
            fade = T.alloc_shared((coeff_size,), "float32")
            y = T.alloc_shared((slots, Vdim), dtype)
            if depth == 1:
                batch = bid // H
                head = bid % H
                T.copy(Initial[batch, head, :, :], state[0, :, :], l2_cache_ctrl="NOTALLOC_KEEP")
                for t in T.serial(L):
                    T.copy(Q[batch, t, head, :], q[0, :])
                    T.copy(K[batch, t, head, :], k[0, :])
                    T.copy(G[batch, t, head, :], g[0, :])
                    T.copy(V[batch, t, head, :], v[0, :])
                    if has_dt_bias:
                        T.copy(DTBias[head, :], dt_b[0, :])
                    if has_a_log:
                        T.copy(ALog[head : head + 1], a_log_ub[0, :1])
                    if scalar_beta:
                        T.copy(Beta[batch, t, head : head + 1], strength[0, :1])
                    else:
                        T.copy(Beta[batch, t, :], strength[0, :H])
                    with T.SimdVF():
                        mask = S.pset(32)
                        prepare(0, q, k, g, dt_b, a_log_ub, qn, kn, fade, mask)
                        S.mem_bar("VST_VLD")
                        update(0, 0, 0, 0 if scalar_beta else head, state, v, strength, qn, kn, fade, y, mask)
                    T.copy(y[0, :], Y[batch, t, head, :])
                T.copy(state[0, :, :], Final[batch, head, :, :])
            else:
                if compact:
                    flat_initial = T.reshape(Initial, (count, D, Vdim))
                    flat_final = T.reshape(Final, (count, D, Vdim))
                    flat_q = T.reshape(Q, (count, D))
                    flat_k = T.reshape(K, (count, D))
                    flat_g = T.reshape(G, (count, D))
                    flat_v = T.reshape(V, (count, Vdim))
                    flat_y = T.reshape(Y, (count, Vdim))
                    flat_beta = T.reshape(Beta, (count,))
                    # The first tail workers own one extra head. Read and write
                    # exactly the assigned run, including the final partial run.
                    start = bid * base + T.min(bid, tail) if dynamic or tail else bid * base
                    size = base + T.min(1, T.max(0, tail - bid)) if dynamic or tail else base
                    T.copy(flat_q[start : start + size, :], q[:size, :])
                    T.copy(flat_k[start : start + size, :], k[:size, :])
                    T.copy(flat_g[start : start + size, :], g[:size, :])
                    T.copy(flat_v[start : start + size, :], v[:size, :])
                    T.copy(flat_beta[start : start + size], strength[0, :size])
                    if has_dt_bias or has_a_log:
                        for idx in T.serial(size):
                            hd = (start + idx) % H
                            if has_dt_bias:
                                T.copy(DTBias[hd, :], dt_b[idx, :])
                            if has_a_log:
                                T.copy(ALog[hd : hd + 1], a_log_ub[idx, :1])
                    if not fused:
                        T.ascend_set_flag("MTE2_V", 6)
                if prime_ring:
                    # Consume the metadata event before slot 6 reuses its ID.
                    T.ascend_wait_flag("MTE2_V", 6)
                if queue_states or prime_ring:
                    flat_in = T.reshape(Initial, (count, D, Vdim))
                    for pre in T.unroll(depth // read_heads):
                        i = pre * read_heads
                        T.copy(
                            flat_in[start + i : start + i + read_heads, :, :],
                            state[i : i + read_heads, :, :],
                            l2_cache_ctrl="NOTALLOC_KEEP",
                        )
                        T.ascend_set_flag("MTE2_V", pre)
                if prepare_pair:
                    # Queue both state reads before starting Vector. Each state
                    # signals separately, so head 0 need not wait for the second DMA.
                    flat_in = T.reshape(Initial, (count, D, Vdim))
                    for pre in T.unroll(depth):
                        T.copy(flat_in[start + pre, :, :], state[pre, :, :], l2_cache_ctrl="NOTALLOC_KEEP")
                        T.ascend_set_flag("MTE2_V", pre)
                    T.ascend_wait_flag("MTE2_V", 6)
                    with T.SimdVF():
                        mask = S.pset(32)
                        for reg in T.unroll(depth):
                            prepare(reg, q, k, g, dt_b, a_log_ub, qn, kn, fade, mask)
                # Credit e allows MTE2 to overwrite state[e] after its store.
                # Each AIV owns its slots and drains them without a grid barrier.
                if credit_ring:
                    for e in T.unroll(depth):
                        T.ascend_set_flag("MTE3_MTE2", e)
                if compact and credit_ring:
                    T.ascend_wait_flag("MTE2_V", 6)
                for step in T.unroll(rounds) if independent else T.serial(size if compact else rounds):
                    # Noncompact runs stride by the grid to distribute residual heads.
                    # Workers own either floor(count/grid) or ceil(count/grid) heads.
                    unit = start + step if compact else step * grid + bid
                    slot = step % depth
                    valid = step < size if independent else (compact or unit < count)
                    if valid:
                        batch = unit // H
                        head = unit % H
                        iobuf = step if compact else slot
                        if credit_ring:
                            T.ascend_wait_flag("MTE3_MTE2", slot)
                        if not compact:
                            T.copy(Q[batch, 0, head, :], q[slot, :])
                            T.copy(K[batch, 0, head, :], k[slot, :])
                            T.copy(G[batch, 0, head, :], g[slot, :])
                            T.copy(V[batch, 0, head, :], v[slot, :])
                            if has_dt_bias:
                                T.copy(DTBias[head, :], dt_b[slot, :])
                            if has_a_log:
                                T.copy(ALog[head : head + 1], a_log_ub[slot, :1])
                            if scalar_beta:
                                T.copy(Beta[batch, 0, head : head + 1], strength[slot, :1])
                            else:
                                T.copy(Beta[batch, 0, :], strength[slot, :H])
                            T.ascend_set_flag("MTE2_V", slot)
                        if prime_ring:
                            if step >= depth:
                                T.ascend_wait_flag("MTE3_MTE2", slot)
                                T.copy(flat_in[unit, :, :], state[slot, :, :], l2_cache_ctrl="NOTALLOC_KEEP")
                                T.ascend_set_flag("MTE2_V", slot)
                            with T.SimdVF():
                                mask = S.pset(32)
                                prepare(iobuf, q, k, g, dt_b, a_log_ub, qn, kn, fade, mask)
                            T.ascend_wait_flag("MTE2_V", slot)
                        elif queue_states:
                            # Only the first consumer of a DMA takes its event.
                            if step % read_heads == 0:
                                T.ascend_wait_flag("MTE2_V", step // read_heads)
                        elif prepare_pair:
                            T.ascend_wait_flag("MTE2_V", slot)
                        else:
                            if compact:
                                T.copy(flat_initial[unit, :, :], state[slot, :, :], l2_cache_ctrl="NOTALLOC_KEEP")
                            else:
                                T.copy(Initial[batch, head, :, :], state[slot, :, :], l2_cache_ctrl="NOTALLOC_KEEP")
                            if fused:
                                T.ascend_set_flag("MTE2_V", slot)
                                T.ascend_wait_flag("MTE2_V", slot)
                            else:
                                # Compact metadata event 6 is consumed before
                                # the loop. The deep ring can use IDs 0..7.
                                ready = slot if deep_ring else slot + depth
                                T.ascend_set_flag("MTE2_V", ready)
                                if independent and step == 0:
                                    T.ascend_wait_flag("MTE2_V", 6)
                                if not compact:
                                    T.ascend_wait_flag("MTE2_V", slot)
                                with T.SimdVF():
                                    mask = S.pset(32)
                                    prepare(iobuf, q, k, g, dt_b, a_log_ub, qn, kn, fade, mask)
                                T.ascend_wait_flag("MTE2_V", ready)
                        beta_slot = 0 if compact else slot
                        beta_index = step if compact else (0 if scalar_beta else head)
                        with T.SimdVF():
                            mask = S.pset(32)
                            if fused:
                                prepare(iobuf, q, k, g, dt_b, a_log_ub, qn, kn, fade, mask)
                                S.mem_bar("VST_VLD")
                            update(
                                slot, iobuf, beta_slot, beta_index, state, v, strength, qn, kn, fade, y, mask
                            )
                        T.ascend_set_flag("V_MTE3", slot)
                        T.ascend_wait_flag("V_MTE3", slot)
                        if compact:
                            T.copy(state[slot, :, :], flat_final[unit, :, :])
                        else:
                            T.copy(state[slot, :, :], Final[batch, head, :, :])
                        if not compact:
                            T.copy(y[slot, :], Y[batch, 0, head, :])
                        if prime_ring:
                            if step + depth < size:
                                T.ascend_set_flag("MTE3_MTE2", slot)
                        elif credit_ring:
                            T.ascend_set_flag("MTE3_MTE2", slot)
                if credit_ring:
                    for e in T.unroll(depth):
                        T.ascend_wait_flag("MTE3_MTE2", e)
                if compact:
                    T.copy(y[:size, :], flat_y[start : start + size, :])

    config = {tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True}
    if depth > 1:
        config.update({"tl.enable_auto_schedule": False, "tl.disable_shared_memory_reuse": True})
    return tilelang.compile(kda_decode, target="ascend", out_idx=[8, 9], pass_configs=config)


@lru_cache(maxsize=64)
def chunked(
    B,
    L,
    H,
    dtype,
    scale,
    D=128,
    Vdim=128,
    *,
    exchange=False,
    full_head_mode=None,
    use_gate=False,
    lower_bound=0.0,
    has_a_log=False,
    has_dt_bias=False,
    beta_is_logit=False,
):
    """Compile a prefill kernel. Exchange is an explicit one-wave experiment.

    With exchange=True the third result owns the per-launch GM scratch.
    Keep the benchmark dispatch independent of this profiling option.
    """
    if exchange and not (D == Vdim == 128 and 1 <= B * H <= 16 and L >= 64):
        raise ValueError("Gram exchange requires one wave of paired 128-wide heads and T >= 64")
    # The midpoint shift bounds both exponential factors for G in [-5, 0].
    C = 32
    dynamic = B is None
    if dynamic:
        B, L, H = T.dynamic("batch"), T.dynamic("length"), T.dynamic("heads")
    shape = (B, L, H, D)
    output_shape = (B, L, H, Vdim)
    state = (B, H, D, Vdim)
    # On 32-Cube devices a 64-column split needs two waves above 16
    # heads. Cover the entire head in one block there, sharing Gram,
    # normalized Q/K and both gate prefixes across all value columns.
    if full_head_mode is not None:
        full_head = bool(full_head_mode) and D == Vdim == 128
    else:
        full_head = not dynamic and D == Vdim == 128 and L >= 64 and 16 < B * H <= 32
    panel = 128 if full_head else 64
    lanes = panel // 2
    panels = Vdim // panel
    halves = D // 64
    blocks = (L + C - 1) // C
    pad = blocks * C - L
    # On D128 with at least two chunks, split keys for both the update
    # and the following projections. D64 needs only the first panel.
    manual = D == 128 and (dynamic or L >= 64)
    width = 64 if manual else D
    rows = width // 2

    @T.macro
    def read(x, i, j):
        return S.vcvt(S.vld(x[i, j], "UNPK_B16"), "float32", part=0)

    @T.macro
    def activate_g(in_slot, out_slot, g_in, g_out, dt_b, a_log_ub):
        with T.SimdVF():
            m = S.pset(32)
            if has_a_log:
                a_scale = S.vexp(S.vld(a_log_ub[0], "BRC_B32"), m)
            for i in T.serial(C):
                for j in T.unroll(halves):
                    gv = S.vld(g_in[in_slot, i, j * 64])
                    if has_dt_bias:
                        gv = S.vadd(gv, S.vld(dt_b[0, j * 64]), m)
                    if has_a_log:
                        gv = S.vmul(gv, a_scale, m)
                    S.vsts(
                        g_out[out_slot, i, j * 64],
                        S.vmuls(_sigmoid_f32(gv, m), T.float32(lower_bound), m),
                        m,
                        "NORM_B32",
                    )
            S.mem_bar("VST_VLD")

    @T.macro
    def center(slot, g, mid, anchor):
        with T.SimdVF():
            m = S.pset(32)
            z = S.vdup(T.float32(0), "float32", m)
            p = S.alloc_local((halves,), "float32")
            for j in T.unroll(halves):
                p[j] = z
            # Centre each feature on the decay at the midpoint. Over 32
            # tokens with gates in [-5, 0], both signed exponents fit FP32.
            for i in T.serial(C // 2):
                for j in T.unroll(halves):
                    p[j] = S.vsub(p[j], S.vld(g[slot, i, j * 64]), m)
            for j in T.unroll(halves):
                S.vsts(mid[slot, 0, j * 64], S.vexp(S.vsub(z, p[j], m), m), m, "NORM_B32")
                S.vsts(anchor[0, j * 64], p[j], m, "NORM_B32")

    # Buffer axis 0 is a physical ping-pong slot in the manual kernel.
    # The automatic pipeline versions a singleton axis instead.
    # With p_i the inclusive log prefix relative to the midpoint, build
    # A = [K * exp(p) ; Q * exp(p)] and R = K * exp(-p).
    # Each AIV normalizes its own stream. Cube uses the inverse-weighted
    # K panel from AIV0 only. The matching AIV1 region is never consumed.
    @T.macro
    def prepare(slot, q, k, g, a, end, sid, anchor):
        with T.SimdVF():
            m = S.pset(32)
            z = S.vdup(T.float32(0), "float32", m)
            one = S.vdup(T.float32(1), "float32", m)
            p = S.alloc_local((halves,), "float32")
            for j in T.unroll(halves):
                p[j] = S.vld(anchor[0, j * 64])
            if not manual:
                key_side = S.vcmps(S.vdup(sid, "int32", m), 1, m, "lt")
            for i in T.serial(C):
                xx = S.alloc_local((halves,), "float32")
                norm = S.alloc_local((1,), "float32")
                norm[0] = z
                for j in T.unroll(halves):
                    if manual:
                        xx[j] = S.vcvt(S.vld(q[slot, i, j * 64], "UNPK_B16"), "float32", part=0)
                    else:
                        xx[j] = S.vsel(
                            S.vcvt(S.vld(k[slot, i, j * 64], "UNPK_B16"), "float32", part=0),
                            S.vcvt(S.vld(q[slot, i, j * 64], "UNPK_B16"), "float32", part=0),
                            key_side,
                        )
                    S.vmula(norm[0], xx[j], xx[j], m)
                    p[j] = S.vadd(p[j], S.vld(g[slot, i, j * 64]), m)
                inv = S.vdiv(one, S.vsqrt(S.vadds(S.vdupv(S.vcadd(norm[0], m), m), T.float32(1e-6), m), m), m)
                for j in T.unroll(halves):
                    ai = S.vmul(xx[j], inv, m)
                    S.vsstb(S.vmul(ai, S.vexp(p[j], m), m), a[i, j * 64], (C + 1) << 16, m)
                    S.vsstb(S.vmul(ai, S.vexp(S.vsub(z, p[j], m), m), m), a[i, D + j * 64], (C + 1) << 16, m)
            for j in T.unroll(halves):
                S.vsts(end[slot, 0, j * 64], S.vexp(p[j], m), m, "NORM_B32")

    # Both predictions reuse the same prefix of solved rows. Apply d0 to
    # the second prediction in registers before solving d1. Only the next
    # pair needs a UB store-to-load fence.
    @T.macro
    def solve(slot, v, beta, h, gram, proj, delta, dt):
        with T.SimdVF():
            m = S.pset(32)
            if full_head:
                valid = m
            else:
                lane = S.vci(0, "int32")
                valid = S.vcmps(lane, lanes, m, "lt")
            for group in T.serial(C // 2):
                row = group * 2
                pred = S.alloc_local((2,), "float32")
                for u in T.unroll(2):
                    pred[u] = S.vld(proj[row + u, 0])
                for j in T.serial(row):
                    d = S.vld(delta[j, 0])
                    for u in T.unroll(2):
                        S.vmula(pred[u], d, S.vld(gram[slot, row + u, j], "BRC_B32"), m)
                b0 = S.vld(beta[row, h], "BRC_B32")
                if beta_is_logit:
                    b0 = _sigmoid_f32(b0, m)
                d0 = S.vmul(S.vsub(read(v, row, 0), pred[0], m), b0, m)
                S.vsts(delta[row, 0], d0, m, "NORM_B32")
                S.vsstb(d0, dt[row, 0], (C + 1) << 16, valid)
                S.vmula(pred[1], d0, S.vld(gram[slot, row + 1, row], "BRC_B32"), m)
                b1 = S.vld(beta[row + 1, h], "BRC_B32")
                if beta_is_logit:
                    b1 = _sigmoid_f32(b1, m)
                d1 = S.vmul(S.vsub(read(v, row + 1, 0), pred[1], m), b1, m)
                S.vsts(delta[row + 1, 0], d1, m, "NORM_B32")
                S.vsstb(d1, dt[row + 1, 0], (C + 1) << 16, valid)
                S.mem_bar("VST_VLD")

    @T.macro
    def initial(slot, st, mid, dest, start):
        with T.SimdVF():
            m = S.pset(32)
            for row in T.serial(rows):
                midval = S.vld(mid[slot, 0, start + row], "BRC_B32")
                for j in T.unroll(panel // 64):
                    x = S.vld(st[row, j * 64])
                    scaled = S.vmul(x, midval, m)
                    S.vsts(st[row, j * 64], scaled, m, "NORM_B32")
                    S.vsstb(scaled, dest[row, j * 64], (rows + 1) << 16, m)

    @T.macro
    def advance(slot, st, upd, last_end, mid, dest, start):
        with T.SimdVF():
            m = S.pset(32)
            for row in T.serial(rows):
                fade = S.vld(last_end[0, start + row], "BRC_B32")
                midval = S.vld(mid[slot, 0, start + row], "BRC_B32")
                for j in T.unroll(panel // 64):
                    x = S.vadd(S.vld(st[row, j * 64]), S.vld(upd[row, j * 64]), m)
                    # Keep both factors separate: their product can underflow.
                    scaled = S.vmul(S.vmul(x, fade, m), midval, m)
                    S.vsts(st[row, j * 64], scaled, m, "NORM_B32")
                    S.vsstb(scaled, dest[row, j * 64], (rows + 1) << 16, m)

    @T.macro
    def drain(st, upd, last_end, start):
        with T.SimdVF():
            m = S.pset(32)
            for row in T.serial(rows):
                fade = S.vld(last_end[0, start + row], "BRC_B32")
                for j in T.unroll(panel // 64):
                    x = S.vadd(S.vld(st[row, j * 64]), S.vld(upd[row, j * 64]), m)
                    S.vsts(st[row, j * 64], S.vmul(x, fade, m), m, "NORM_B32")

    # Hand delta to Cube before computing y. Only the inclusive lower
    # triangle is valid here, even when an unused upper entry overflows.
    @T.macro
    def emit(slot, gram, qproj, delta, y, end, last_end):
        with T.SimdVF():
            m = S.pset(32)
            # Reuse one load of each solved residual across two causal rows.
            # Keep the per-row accumulation order, including its diagonal.
            for group in T.serial(C // 2):
                row = group * 2
                out = S.alloc_local((2,), "float32")
                for u in T.unroll(2):
                    out[u] = S.vld(qproj[row + u, 0])
                for j in T.serial(row):
                    d = S.vld(delta[j, 0])
                    for u in T.unroll(2):
                        S.vmula(out[u], d, S.vld(gram[slot, C + row + u, j], "BRC_B32"), m)
                for j in T.unroll(2):
                    d = S.vld(delta[row + j, 0])
                    for u in T.unroll(j, 2):
                        S.vmula(out[u], d, S.vld(gram[slot, C + row + u, row + j], "BRC_B32"), m)
                for u in T.unroll(2):
                    value = S.vmuls(out[u], T.float32(scale), m)
                    S.vsts(y[row + u, 0], S.vcvt(value, dtype, m), m, "PK_B32")

            for j in T.unroll(halves):
                S.vsts(last_end[0, j * 64], S.vld(end[slot, 0, j * 64]), m, "NORM_B32")

    if manual:
        # Mode 4 addresses both AIVs independently. Each AIV uses the
        # lower ID, while Cube handles the matching low/high pair.
        # 0/1: packed K,Q,R ready. 2/3: Gram ready. 4/5: state halves.
        # 6: solved residual. 7/8: K/Q projection. 9/10: update halves.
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
        def ring_body(Q, K, V, G, Beta, Init, ALog, DTBias, Y, Final, Exchange):
            with T.Kernel(B * H * panels) as bid:
                head = bid // panels
                part = bid % panels
                b = bid // (panels * H)
                h = (bid // panels) % H
                q_or_k = T.alloc_shared((2, C, D), dtype)
                g = T.alloc_shared((2, C, D), "float32")
                v = T.alloc_shared((C, 64), dtype)
                beta = T.alloc_shared((C, 8 if dynamic else H), "float32")
                a = T.alloc_shared((C + 1, D * 2), "float32")
                anchor = T.alloc_shared((1, D), "float32")
                if has_dt_bias:
                    dt_b = T.alloc_shared((1, D), "float32")
                else:
                    dt_b = anchor
                if has_a_log:
                    a_log_ub = T.alloc_shared((8,), "float32")
                else:
                    a_log_ub = anchor
                mid = T.alloc_shared((2, 1, D), "float32")
                end = T.alloc_shared((2, 1, D), "float32")
                # A Cube owns a D x panel state strip in external [key, value]
                # order. Its two AIVs split keys for state but values for y.
                start_v = bid % panels * panel
                st = T.alloc_shared((rows, panel), "float32")
                st_hi = T.alloc_shared((rows, panel), "float32")
                gram = T.alloc_shared((2, 2 * C, C), "float32")
                # On narrow panels the last full vector load spans a guard row.
                proj = T.alloc_shared((C + 1, lanes), "float32")
                qproj = T.alloc_shared((C + 1, lanes), "float32")
                delta = T.alloc_shared((C, 64), "float32")
                y = T.alloc_shared((C, 64), dtype)
                upd = T.alloc_shared((rows, panel), "float32")
                upd_hi = T.alloc_shared((rows, panel), "float32")
                state_nz = T.alloc_shared((rows + 1, panel), "float32")
                state_nz_hi = T.alloc_shared((rows + 1, panel), "float32")
                dt = T.alloc_shared((C + 1, lanes), "float32")
                last_end = T.alloc_shared((1, D), "float32")
                # Compact NZ buffers include a one-row gap between C0 groups.
                T.annotate_layout(
                    {
                        a: make_ascend_compact_nz_layout(a),
                        state_nz: make_ascend_compact_nz_layout(state_nz),
                        state_nz_hi: make_ascend_compact_nz_layout(state_nz_hi),
                        dt: make_ascend_compact_nz_layout(dt),
                    }
                )
                al = T.alloc_l1((2, 2 * C, 2 * D), "float32")
                sl = T.alloc_l1((width, panel), "float32")
                sl_hi = T.alloc_l1((width, panel), "float32")
                # Each AIV packs half the contiguous value
                # columns of delta. Let MTE1 transpose during the L0B load.
                dl = T.alloc_l1((C, panel), "float32")
                # At D128, L0A holds Gram (32 KiB), projection operands
                # (16 KiB total) and update operands (16 KiB total).
                projection_a = T.alloc_l0a((32, width), "float32")
                projection_a_hi = T.alloc_l0a((32, width), "float32")
                update_a = T.alloc_l0a((width, 32), "float32")
                update_a_hi = T.alloc_l0a((width, 32), "float32")
                projection_b = T.alloc_l0b((panel, width), "float32")
                projection_b_hi = T.alloc_l0b((panel, width), "float32")
                if full_head:
                    # Two 128 x 64 state operands fill L0B. Reuse the low
                    # slot for the two halves of R, then the high slot for
                    # delta. M_MTE1 0 and 1 protect those aliases.
                    gram_a = T.alloc_l0a((64, 64), "float32")
                    gram_a_hi = T.alloc_l0a((64, 64), "float32")
                    update_b = projection_b_hi
                else:
                    gram_b = T.alloc_l0b((C, D), "float32")
                    gram_a = T.alloc_l0a((C if exchange else 2 * C, D), "float32")
                    update_b = T.alloc_l0b((panel, C), "float32")
                gc = T.alloc_l0c((C if exchange else 2 * C, C), "float32")
                pc = T.alloc_l0c((C, panel), "float32")
                qc = T.alloc_l0c((C, panel), "float32")
                uc = T.alloc_l0c((width, panel), "float32")
                uc_hi = T.alloc_l0c((width, panel), "float32")

                # At step s, project/update s-1 and form Gram(s). Step 0
                # primes Gram only and step blocks drains the recurrence.
                # The next state depends on both updates, protecting the
                # single projection and update buffers. Two slots protect
                # the lookahead data until both consumers have finished.
                with T.Cube():
                    T.set_hf32_mode(None)
                    # Local credits for the two projection tiles, Gram and R.
                    for e in T.serial(4):
                        T.ascend_set_flag("M_MTE1", e)
                    T.ascend_set_flag("FIX_M", 2)
                    for step in T.serial(blocks + 1):
                        cur = (step + 1) % 2
                        nxt = step % 2
                        if step > 0:
                            T.ascend_wait_flag("M_MTE1", 0)
                            T.copy(al[cur, :C, :64], projection_a)
                            pair_wait("PIPE_MTE1", 4)
                            T.copy(sl, projection_b, transpose=True)
                            sync("MTE1_M", 0)
                            T.gemm(projection_a, projection_b, pc, transpose_B=True, clear_accum=True)
                            T.ascend_set_flag("M_MTE1", 0)
                            T.ascend_wait_flag("M_MTE1", 1)
                            T.copy(al[cur, :C, 64:D], projection_a_hi)
                            pair_wait("PIPE_MTE1", 5)
                            T.copy(sl_hi, projection_b_hi, transpose=True)
                            sync("MTE1_M", 1)
                            T.gemm(
                                projection_a_hi,
                                projection_b_hi,
                                pc,
                                transpose_B=True,
                                clear_accum=False,
                                unit_flag_ctrl=3,
                            )
                            T.ascend_set_flag("M_MTE1", 1)
                            T.dual_copy(pc, proj[:C, :], unit_flag_ctrl=3)
                            pair_set("PIPE_FIX", 7)

                            T.ascend_wait_flag("M_MTE1", 0)
                            T.copy(al[cur, C:, :64], projection_a)
                            sync("MTE1_M", 0)
                            T.gemm(projection_a, projection_b, qc, transpose_B=True, clear_accum=True)
                            T.ascend_set_flag("M_MTE1", 0)
                            T.ascend_wait_flag("M_MTE1", 1)
                            T.copy(al[cur, C:, 64:D], projection_a_hi)
                            sync("MTE1_M", 1)
                            T.gemm(
                                projection_a_hi,
                                projection_b_hi,
                                qc,
                                transpose_B=True,
                                clear_accum=False,
                                unit_flag_ctrl=3,
                            )
                            T.ascend_set_flag("M_MTE1", 1)
                            T.dual_copy(qc, qproj[:C, :], unit_flag_ctrl=3)
                            pair_set("PIPE_FIX", 8)
                            # R is already available. Load both halves ahead of delta.
                            T.ascend_wait_flag("M_MTE1", 3)
                            T.copy(al[cur, :C, D : D + 64], update_a, transpose=True)
                            T.copy(al[cur, :C, D + 64 :], update_a_hi, transpose=True)
                        if step < blocks:
                            pair_wait("PIPE_MTE1", nxt)
                            T.ascend_wait_flag("M_MTE1", 2)
                            if full_head:
                                T.copy(al[nxt, :, :64], gram_a)
                                T.copy(al[nxt, :, 64:D], gram_a_hi)
                                T.ascend_wait_flag("M_MTE1", 0)
                                T.copy(al[nxt, :C, D : D + 64], projection_b[:C, :])
                                sync("MTE1_M", 2)
                                T.ascend_wait_flag("FIX_M", 2)
                                T.gemm(gram_a, projection_b[:C, :], gc, transpose_B=True, clear_accum=True)
                                sync("M_MTE1", 0)
                                T.copy(al[nxt, :C, D + 64 :], projection_b[:C, :])
                                sync("MTE1_M", 2)
                                T.gemm(
                                    gram_a_hi, projection_b[:C, :], gc, transpose_B=True, clear_accum=False
                                )
                                T.ascend_set_flag("M_MTE1", 0)
                            else:
                                if exchange:
                                    T.copy(al[nxt, part * C : part * C + C, :D], gram_a)
                                else:
                                    T.copy(al[nxt, :, :D], gram_a)
                                T.copy(al[nxt, :C, D:], gram_b)
                                sync("MTE1_M", 2)
                                T.ascend_wait_flag("FIX_M", 2)
                                T.gemm(gram_a, gram_b, gc, transpose_B=True, clear_accum=True)
                            T.ascend_set_flag("M_MTE1", 2)
                            sync("M_FIX", 2)
                            if exchange:
                                # One producer per half. All participating Cubes
                                # execute exactly one barrier per chunk. Four slots
                                # keep a producer from overtaking a remote reader.
                                T.copy(gc, Exchange[head, step % 4, part * C : part * C + C, :])
                                T.ascend_sync_inter_arrive("PIPE_FIX", 14)
                                T.ascend_sync_inter_wait("PIPE_FIX", 14)
                            else:
                                T.copy(gc, gram[nxt, :, :], sub_blockid=0)
                                T.copy(gc, gram[nxt, :, :], sub_blockid=1)
                            pair_set("PIPE_FIX", 2 + nxt)
                            T.ascend_set_flag("FIX_M", 2)
                        if step > 0:
                            pair_wait("PIPE_MTE1", 6)
                            if full_head:
                                T.ascend_wait_flag("M_MTE1", 1)
                            T.copy(dl, update_b[:, :C], transpose=True)
                            sync("MTE1_M", 3)
                            T.gemm(
                                update_a,
                                update_b[:, :C],
                                uc,
                                transpose_B=True,
                                clear_accum=True,
                                unit_flag_ctrl=3,
                            )
                            T.dual_copy(uc, upd, unit_flag_ctrl=3)
                            pair_set("PIPE_FIX", 9)
                            T.gemm(
                                update_a_hi,
                                update_b[:, :C],
                                uc_hi,
                                transpose_B=True,
                                clear_accum=True,
                                unit_flag_ctrl=3,
                            )
                            if full_head:
                                T.ascend_set_flag("M_MTE1", 1)
                            T.ascend_set_flag("M_MTE1", 3)
                            T.dual_copy(uc_hi, upd_hi, unit_flag_ctrl=3)
                            pair_set("PIPE_FIX", 10)
                    for e in T.serial(4):
                        T.ascend_wait_flag("M_MTE1", e)
                    T.ascend_wait_flag("FIX_M", 2)

                with T.Vector() as sid:
                    start_k = sid * rows
                    col = start_v + sid * lanes
                    for e in T.serial(3):
                        T.ascend_set_flag("V_MTE2", e)
                    T.ascend_set_flag("MTE3_V", 0)
                    if has_dt_bias:
                        T.copy(DTBias[h, :], dt_b[0, :])
                    if has_a_log:
                        T.copy(ALog[h : h + 1], a_log_ub[:1])
                    for step in T.serial(blocks + 1):
                        cur = (step + 1) % 2
                        nxt = step % 2
                        off = T.max((step - 1) * C - pad, 0) if dynamic or pad else (step - 1) * C
                        if step < blocks:
                            src = T.max(step * C - pad, 0) if dynamic or pad else step * C
                            T.ascend_wait_flag("V_MTE2", nxt)
                            if sid == 0:
                                T.copy(K[b, src : src + C, h, :], q_or_k[nxt, :, :])
                            else:
                                T.copy(Q[b, src : src + C, h, :], q_or_k[nxt, :, :])
                            T.copy(G[b, src : src + C, h, :], g[nxt, :, :])
                            T.ascend_set_flag("MTE2_V", nxt)
                            if step == 0:
                                T.copy(Init[b, h, start_k : start_k + 32, start_v : start_v + panel], st)
                                T.copy(
                                    Init[b, h, start_k + 64 : start_k + 96, start_v : start_v + panel], st_hi
                                )
                                T.ascend_set_flag("MTE2_V", 3)
                        if step > 0:
                            T.ascend_wait_flag("V_MTE2", 2)
                            if dynamic:
                                T.copy(Beta[b, off : off + C, h : h + 1], beta[:, :1])
                            else:
                                T.copy(Beta[b, off : off + C, :], beta[:, :H])
                            T.copy(V[b, off : off + C, h, col : col + lanes], v[:, :lanes])
                            if exchange:
                                T.ascend_cross_core_wait_flag(4, "PIPE_MTE2", 2 + cur)
                                T.copy(Exchange[head, (step - 1) % 4, :, :], gram[cur, :, :])
                            T.ascend_set_flag("MTE2_V", 2)
                            if step > 1:
                                T.ascend_cross_core_wait_flag(4, "PIPE_V", 9)
                                advance(cur, st, upd, last_end, mid, state_nz, start_k)
                            else:
                                T.ascend_wait_flag("MTE2_V", 3)
                                initial(cur, st, mid, state_nz, start_k)
                            sync("V_MTE3", 2)
                            T.dual_copy(state_nz[:rows, :], sl)
                            T.ascend_cross_core_set_flag(4, "PIPE_MTE3", 4)
                            if step > 1:
                                T.ascend_cross_core_wait_flag(4, "PIPE_V", 10)
                                advance(cur, st_hi, upd_hi, last_end, mid, state_nz_hi, start_k + 64)
                            else:
                                initial(cur, st_hi, mid, state_nz_hi, start_k + 64)
                            sync("V_MTE3", 3)
                            T.dual_copy(state_nz_hi[:rows, :], sl_hi)
                            T.ascend_cross_core_set_flag(4, "PIPE_MTE3", 5)
                            # Commit Y only after both state transfers. The
                            # preceding V -> MTE3 signal also covers the
                            # previous emit. Wait for this copy before reuse.
                            if step > 1:
                                if pad > 0:
                                    if step == 2:
                                        T.copy(y[: C - pad, :lanes], Y[b, : C - pad, h, col : col + lanes])
                                    else:
                                        T.copy(y[:, :lanes], Y[b, off - C : off, h, col : col + lanes])
                                else:
                                    T.copy(y[:, :lanes], Y[b, off - C : off, h, col : col + lanes])
                                T.ascend_set_flag("MTE3_V", 1)
                        if step < blocks:
                            T.ascend_wait_flag("MTE2_V", nxt)
                            if use_gate:
                                activate_g(nxt, nxt, g, g, dt_b, a_log_ub)
                            # Pad the first chunk in UB. Zero K and G give
                            # an identity state transition on unused rows.
                            if pad > 0:  # noqa: SIM102 - specialize pad before the device branch
                                if step == 0:
                                    with T.SimdVF():
                                        m = S.pset(32)
                                        z = S.vdup(T.float32(0), "float32", m)
                                        for i in T.serial(pad):
                                            for j in T.unroll(halves):
                                                S.vsts(g[nxt, C - pad + i, j * 64], z, m, "NORM_B32")
                                                S.vsts(
                                                    q_or_k[nxt, C - pad + i, j * 64],
                                                    S.vcvt(z, dtype, m),
                                                    m,
                                                    "PK_B32",
                                                )
                            if use_gate:
                                T.ascend_pipe_barrier("PIPE_V")
                            center(nxt, g, mid, anchor)
                            T.ascend_wait_flag("MTE3_V", 0)
                            prepare(nxt, q_or_k, q_or_k, g, a, end, sid, anchor)
                            T.ascend_set_flag("V_MTE2", nxt)
                            sync("V_MTE3", 0)
                            T.dual_copy(a[:C, :], al[nxt, :, :])
                            T.ascend_cross_core_set_flag(4, "PIPE_MTE3", nxt)
                            T.ascend_set_flag("MTE3_V", 0)
                        if step > 0:
                            T.ascend_wait_flag("MTE2_V", 2)
                            if not exchange:
                                T.ascend_cross_core_wait_flag(4, "PIPE_V", 2 + cur)
                            T.ascend_cross_core_wait_flag(4, "PIPE_V", 7)
                            solve(cur, v, beta, 0 if dynamic else h, gram, proj, delta, dt)
                            T.ascend_set_flag("V_MTE2", 2)
                            sync("V_MTE3", 4)
                            T.dual_copy(dt[:C, :], dl)
                            T.ascend_cross_core_set_flag(4, "PIPE_MTE3", 6)
                            T.ascend_cross_core_wait_flag(4, "PIPE_V", 8)
                            if step > 1:
                                T.ascend_wait_flag("MTE3_V", 1)
                            emit(cur, gram, qproj, delta, y, end, last_end)
                    sync("V_MTE3", 1)
                    T.copy(y[:, :lanes], Y[b, L - C : L, h, col : col + lanes])
                    T.ascend_cross_core_wait_flag(4, "PIPE_V", 9)
                    drain(st, upd, last_end, start_k)
                    sync("V_MTE3", 2)
                    T.copy(st, Final[b, h, start_k : start_k + 32, start_v : start_v + panel])
                    T.ascend_cross_core_wait_flag(4, "PIPE_V", 10)
                    drain(st_hi, upd_hi, last_end, start_k + 64)
                    sync("V_MTE3", 3)
                    T.copy(st_hi, Final[b, h, start_k + 64 : start_k + 96, start_v : start_v + panel])
                    for e in T.serial(3):
                        T.ascend_wait_flag("V_MTE2", e)
                    T.ascend_wait_flag("MTE3_V", 0)
                    sync("MTE3_V", 2)

        if exchange:

            @T.prim_func
            def kda_shared(
                Q: T.Tensor(shape, dtype),
                K: T.Tensor(shape, dtype),
                V: T.Tensor(output_shape, dtype),
                G: T.Tensor(shape, "float32"),
                Beta: T.Tensor((B, L, H), "float32"),
                Init: T.Tensor(state, "float32"),
                ALog: T.Tensor((H,), "float32"),
                DTBias: T.Tensor((H, D), "float32"),
                Y: T.Tensor(output_shape, dtype),
                Final: T.Tensor(state, "float32"),
                Exchange: T.Tensor((B * H, 4, 2 * C, C), "float32"),
            ):
                ring_body(Q, K, V, G, Beta, Init, ALog, DTBias, Y, Final, Exchange)
        else:

            @T.prim_func
            def kda_ring(
                Q: T.Tensor(shape, dtype),
                K: T.Tensor(shape, dtype),
                V: T.Tensor(output_shape, dtype),
                G: T.Tensor(shape, "float32"),
                Beta: T.Tensor((B, L, H), "float32"),
                Init: T.Tensor(state, "float32"),
                ALog: T.Tensor((H,), "float32"),
                DTBias: T.Tensor((H, D), "float32"),
                Y: T.Tensor(output_shape, dtype),
                Final: T.Tensor(state, "float32"),
            ):
                # The macro specializes away the last parameter here.
                ring_body(Q, K, V, G, Beta, Init, ALog, DTBias, Y, Final, Final)

        return tilelang.compile(
            kda_shared if exchange else kda_ring,
            target="ascend",
            pass_configs={
                tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True,
                "tl.enable_auto_schedule": False,
                "tl.disable_shared_memory_reuse": True,
            },
            out_idx=[8, 9, 10] if exchange else [8, 9],
        )

    @T.prim_func
    def kda_chunk(
        Q: T.Tensor(shape, dtype),
        K: T.Tensor(shape, dtype),
        V: T.Tensor(output_shape, dtype),
        G: T.Tensor(shape, "float32"),
        Beta: T.Tensor((B, L, H), "float32"),
        Init: T.Tensor(state, "float32"),
        ALog: T.Tensor((H,), "float32"),
        DTBias: T.Tensor((H, D), "float32"),
        Y: T.Tensor(output_shape, dtype),
        Final: T.Tensor(state, "float32"),
    ):
        with T.MixedKernel(B * H * panels) as (bid, sid):
            T.set_hf32_mode(None)
            b = bid // (panels * H)
            h = (bid // panels) % H
            col = bid % panels * 64 + sid * 32
            q = T.alloc_shared((1, C, D), dtype)
            k = T.alloc_shared((1, C, D), dtype)
            g = T.alloc_shared((1, C, D), "float32")
            v = T.alloc_shared((C, 64), dtype)
            beta = T.alloc_shared((C, 8 if dynamic else H), "float32")
            a = T.alloc_shared((C + 1, D * 2), "float32")
            anchor = T.alloc_shared((1, D), "float32")
            if use_gate:
                g_act = T.alloc_shared((1, C, D), "float32")
            if has_dt_bias:
                dt_b = T.alloc_shared((1, D), "float32")
            if has_a_log:
                a_log_ub = T.alloc_shared((8,), "float32")
            mid = T.alloc_shared((1, 1, D), "float32")
            end = T.alloc_shared((1, 1, D), "float32")
            # A Cube owns a D x 64 state strip in external [key, value]
            # order. Its two AIVs split keys for state but values for y.
            start_k = sid * rows
            start_v = bid % panels * 64
            st = T.alloc_shared((rows, 64), "float32")
            if not use_gate:
                g_act = st
            if not has_dt_bias:
                dt_b = st
            if not has_a_log:
                a_log_ub = st
            gram = T.alloc_shared((1, 2 * C, C), "float32")
            # A full vector load of the last 32-column row needs a guard row.
            # Only its low 32 lanes contribute to y and the next state.
            proj = T.alloc_shared((C + 1, 32), "float32")
            qproj = T.alloc_shared((C + 1, 32), "float32")
            delta = T.alloc_shared((C, 64), "float32")
            y = T.alloc_shared((C, 64), dtype)
            upd = T.alloc_shared((rows, 64), "float32")
            state_nz = T.alloc_shared((rows + 1, 64), "float32")
            dt = T.alloc_shared((32 + 1, C), "float32")
            last_end = T.alloc_shared((1, D), "float32")
            # Compact NZ buffers include a one-row gap between C0 groups.
            T.annotate_layout(
                {
                    a: make_ascend_compact_nz_layout(a),
                    state_nz: make_ascend_compact_nz_layout(state_nz),
                    dt: make_ascend_compact_nz_layout(dt),
                }
            )
            al = T.alloc_l1((2 * C, 2 * D), "float32")
            sl = T.alloc_l1((width, 64), "float32")
            # Each AIV packs 32 contiguous value
            # columns of delta. Let MTE1 transpose during the L0B load.
            dl = T.alloc_l1((C, 64), "float32")
            projection_a = T.alloc_l0a((32, width), "float32")
            update_a = T.alloc_l0a((width, 32), "float32")
            projection_b = T.alloc_l0b((64, width), "float32")
            gram_b = T.alloc_l0b((C, D), "float32")
            gram_a = T.alloc_l0a((64, D), "float32")
            update_b = T.alloc_l0b((64, 32), "float32")
            gc = T.alloc_l0c((2 * C, C), "float32")
            pc = T.alloc_l0c((C, 64), "float32")
            qc = T.alloc_l0c((C, 64), "float32")
            uc = T.alloc_l0c((width, 64), "float32")
            T.copy(Init[b, h, start_k : start_k + rows, start_v : start_v + 64], st)
            if has_dt_bias:
                T.copy(DTBias[h, :], dt_b[0, :])
            if has_a_log:
                T.copy(ALog[h : h + 1], a_log_ub[:1])
            with T.SimdVF():
                m = S.pset(32)
                for j in T.unroll(halves):
                    S.vsts(last_end[0, j * 64], S.vdup(T.float32(1), "float32", m), m, "NORM_B32")
                for i in T.serial(rows):
                    S.vsts(upd[i, 0], S.vdup(T.float32(0), "float32", m), m, "NORM_B32")
            # Keep one recurrent state. A in L1, R, Gram and the
            # two decay factors cross the lookahead boundary. The AIV
            # scratch used to pack L1 can be reused after each transfer.
            T.annotate_buffer_versions(
                {
                    st: 1,
                    state_nz: 1,
                    upd: 1,
                    last_end: 1,
                    delta: 1,
                    dt: 1,
                    proj: 1,
                    qproj: 1,
                    qc: 1,
                    a: 1,
                    al: 2,
                    gram_a: 1,
                    projection_a: 1,
                    update_a: 1,
                    gram: 2,
                    end: 2,
                    mid: 2,
                    g_act: 1,
                    dt_b: 1,
                    a_log_ub: 1,
                }
            )
            for t in T.Pipelined(blocks, num_stages=2, annotations={"enable_offset": True}):
                # In steady state Stage 2 consumes chunk i, Stage 1 builds
                # chunk i+1 and Stage 0 prefetches chunk i+2. Source order
                # on each pipe places Gram(i+1) between the projection and
                # update of i. The state update itself remains sequential.
                # For a short first block, read 32 in-bounds tokens. Set
                # its unused K and G rows to zero for an identity update
                # and store only the prefix. Later blocks are full.
                off = T.max(t * C - pad, 0) if dynamic or pad else t * C
                with T.Stage(2):
                    if dynamic:
                        T.copy(Beta[b, off : off + C, h : h + 1], beta[:, :1])
                    else:
                        T.copy(Beta[b, off : off + C, :], beta[:, :H])
                    T.copy(V[b, off : off + C, h, col : col + 32], v[:, :32])
                with T.Stage(0):
                    T.copy(Q[b, off : off + C, h, :], q[0, :, :])
                    T.copy(K[b, off : off + C, h, :], k[0, :, :])
                    T.copy(G[b, off : off + C, h, :], g[0, :, :])
                    if pad > 0:  # noqa: SIM102 - specialize before testing the device loop counter
                        if t == 0:
                            with T.SimdVF():
                                m = S.pset(32)
                                z = S.vdup(T.float32(0), "float32", m)
                                for i in T.serial(pad):
                                    for j in T.unroll(halves):
                                        if not use_gate:
                                            S.vsts(g[0, C - pad + i, j * 64], z, m, "NORM_B32")
                                        S.vsts(k[0, C - pad + i, j * 64], S.vcvt(z, dtype, m), m, "PK_B32")
                # A single state panel suffices on this path.
                with T.Stage(2):
                    advance(0, st, upd, last_end, mid, state_nz, start_k)
                    T.dual_copy(state_nz[:rows, :], sl)
                with T.Stage(1):
                    if use_gate:
                        activate_g(0, 0, g, g_act, dt_b, a_log_ub)
                        if pad > 0:  # noqa: SIM102 - specialize before testing the device loop counter
                            if t == 0:
                                with T.SimdVF():
                                    m = S.pset(32)
                                    z = S.vdup(T.float32(0), "float32", m)
                                    for i in T.serial(pad):
                                        for j in T.unroll(halves):
                                            S.vsts(g_act[0, C - pad + i, j * 64], z, m, "NORM_B32")
                        center(0, g_act, mid, anchor)
                        prepare(0, q, k, g_act, a, end, sid, anchor)
                    else:
                        center(0, g, mid, anchor)
                        prepare(0, q, k, g, a, end, sid, anchor)
                    T.dual_copy(a[0:C, :], al)
                with T.Stage(2):
                    T.copy(al[:C, :D], gram_a[:C, :])
                    T.copy(sl, projection_b, transpose=True)
                    T.gemm(
                        gram_a[:C, :],
                        projection_b,
                        pc,
                        transpose_B=True,
                        clear_accum=True,
                        unit_flag_ctrl=3,
                    )
                    T.dual_copy(pc, proj[:C, :], unit_flag_ctrl=3)
                    T.copy(al[C:, :D], projection_a)
                    T.gemm(
                        projection_a,
                        projection_b,
                        qc,
                        transpose_B=True,
                        clear_accum=True,
                        unit_flag_ctrl=3,
                    )
                    T.dual_copy(qc, qproj[:C, :], unit_flag_ctrl=3)
                with T.Stage(1):
                    # Compute the 64 x 32 Gram once. Both AIVs need all
                    # coefficients. Use two ordinary Fixpipe writes with
                    # explicit destinations and one shared MMAD result.
                    T.copy(al[:, :D], gram_a)
                    T.copy(al[:C, D:], gram_b)
                    T.gemm(gram_a, gram_b, gc, transpose_B=True, clear_accum=True)
                    T.copy(gc, gram[0, :, :], sub_blockid=0)
                    T.copy(gc, gram[0, :, :], sub_blockid=1)
                with T.Stage(2):
                    solve(0, v, beta, 0 if dynamic else h, gram, proj, delta, dt)
                    # Concatenate the two residuals along the value axis.
                    T.dual_copy(dt[0:32, :], dl)
                    emit(0, gram, qproj, delta, y, end, last_end)
                    if pad > 0:
                        if t == 0:
                            T.copy(y[: C - pad, :32], Y[b, : C - pad, h, col : col + 32])
                        else:
                            T.copy(y[:, :32], Y[b, off : off + C, h, col : col + 32])
                    else:
                        T.copy(y[:, :32], Y[b, off : off + C, h, col : col + 32])
                    # Return the update to the next state step.
                    T.copy(al[:C, D : D + width], update_a, transpose=True)
                    T.copy(dl, update_b, transpose=True)
                    T.gemm(update_a, update_b, uc, transpose_B=True, clear_accum=True, unit_flag_ctrl=3)
                    T.dual_copy(uc, upd, unit_flag_ctrl=3)
            drain(st, upd, last_end, start_k)
            T.copy(st, Final[b, h, start_k : start_k + rows, start_v : start_v + 64])

    return tilelang.compile(
        kda_chunk,
        target="ascend",
        pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True},
        out_idx=[8, 9],
    )


def _kernel(
    b,
    t,
    h,
    d,
    dv,
    dtype,
    norm,
    scale_value,
    device,
    *,
    use_gate=False,
    lower_bound=0.0,
    has_a_log=False,
    has_dt_bias=False,
    beta_is_logit=False,
):
    # B, T and H only select a family here. Never pass concrete extents
    # to the cached constructors, including during explicit warm-up.
    if not 1 <= d <= 128 or dv <= 0:
        raise ValueError("Expected 1 <= Dk <= 128 and Dv > 0")
    scale = d**-0.5 if scale_value <= 0 else float(scale_value)
    dtype = str(dtype).split(".")[-1]
    lb = float(lower_bound) if use_gate else 0.0
    if d in (64, 128) and dv in (64, 128) and dtype in ("float16", "bfloat16"):
        if t == 1:
            return decode(
                None,
                None,
                dtype,
                scale,
                d,
                dv,
                norm,
                _decode_aivs(device),
                8 if d == dv == 64 else 3,
                use_gate=use_gate,
                lower_bound=lb,
                has_a_log=has_a_log,
                has_dt_bias=has_dt_bias,
                beta_is_logit=beta_is_logit,
            )
        # Prefill: use mega-segmented two-stage WY (C=64, 64-AIV parallel Stage 1 +
        # Cube-MTE2-prefetched Stage 2) by default for D=V=128 BF16 when T >= 32;
        # set KDA_WY_MODE=single to select zero-workspace single-kernel wy_ring.
        if t >= 32 and norm and (not use_gate or lb >= -5.0):
            if d == dv == 128 and dtype == "bfloat16":
                full_head_mode = b * h > 16
                wy_mode = os.environ.get("KDA_WY_MODE", "twostage")
                if wy_mode == "single":
                    return wy_ring(
                        dtype,
                        scale,
                        d,
                        dv,
                        full_head_mode=full_head_mode,
                        use_gate=use_gate,
                        lower_bound=lb,
                        has_a_log=has_a_log,
                        has_dt_bias=has_dt_bias,
                        beta_is_logit=beta_is_logit,
                    )
                if wy_mode == "c32":
                    return wy_c32(
                        dtype,
                        scale,
                        d,
                        dv,
                        full_head_mode=full_head_mode,
                        use_gate=use_gate,
                        lower_bound=lb,
                        has_a_log=has_a_log,
                        has_dt_bias=has_dt_bias,
                        beta_is_logit=beta_is_logit,
                    )
                if wy_mode == "c32_fast":
                    merge_bf16 = os.environ.get("KDA_C32_FAST_MERGE", "fp32").lower() == "bf16"
                    batch_l2 = os.environ.get("KDA_C32_FAST_BATCH_L2", "1") != "0"
                    use_hf32 = os.environ.get("KDA_C32_FAST_HF32", "1") != "0"
                    return wy_c32_fast(
                        dtype,
                        scale,
                        d,
                        dv,
                        full_head_mode=full_head_mode,
                        use_gate=use_gate,
                        lower_bound=lb,
                        has_a_log=has_a_log,
                        has_dt_bias=has_dt_bias,
                        beta_is_logit=beta_is_logit,
                        merge_bf16=merge_bf16,
                        batch_l2=batch_l2,
                        use_hf32=use_hf32,
                    )
                if wy_mode == "c32_lb":
                    precompile_wy_c32_lb(
                        d,
                        dv,
                        dtype,
                        scale,
                        use_gate=use_gate,
                        lower_bound=lb,
                        has_a_log=has_a_log,
                        has_dt_bias=has_dt_bias,
                        beta_is_logit=beta_is_logit,
                    )
                    return ("wy_c32_lb", scale, use_gate, lb, has_a_log, has_dt_bias, beta_is_logit)
                wy_stage1(
                    dtype,
                    scale,
                    d,
                    dv,
                    use_gate=use_gate,
                    lower_bound=lb,
                    has_a_log=has_a_log,
                    has_dt_bias=has_dt_bias,
                    beta_is_logit=beta_is_logit,
                )
                wy_stage2(dtype, d, dv, full_head_mode=full_head_mode)
                return ("wy_twostage", scale, use_gate, lb, has_a_log, has_dt_bias, beta_is_logit)
            full_head_mode = (d == dv == 128) and (b * h > 16)
            return chunked(
                None,
                None,
                None,
                dtype,
                scale,
                d,
                dv,
                full_head_mode=full_head_mode,
                use_gate=use_gate,
                lower_bound=lb,
                has_a_log=has_a_log,
                has_dt_bias=has_dt_bias,
                beta_is_logit=beta_is_logit,
            )
    return packed(
        None,
        None,
        None,
        d,
        dv,
        dtype,
        norm,
        scale,
        use_gate=use_gate,
        lower_bound=lb,
        has_a_log=has_a_log,
        has_dt_bias=has_dt_bias,
        beta_is_logit=beta_is_logit,
    )


def precompile(
    dk,
    dv,
    dtype,
    *,
    device="npu",
    use_qk_l2norm=True,
    scaleValue=-1.0,
    use_gate_in_kernel=False,
    lower_bound=-5.0,
    has_a_log=None,
    has_dt_bias=None,
    beta_is_logit=False,
):
    """Prepare all launch families for one model configuration in this process.

    Call after setting the current NPU and its resource limit. This does not
    allocate example inputs or execute the kernels.
    """
    use_gate = bool(use_gate_in_kernel)
    beta_logit = bool(beta_is_logit)
    if use_gate:
        lb = float(lower_bound)
        if not lb < 0.0:
            raise ValueError(f"lower_bound must be negative when use_gate_in_kernel=True, got {lower_bound}")
        a_log_flag = True if has_a_log is None else bool(has_a_log)
        dt_bias_flag = True if has_dt_bias is None else bool(has_dt_bias)
    else:
        lb = 0.0
        a_log_flag = False
        dt_bias_flag = False

    device = torch.device(device)
    # Representatives reach all possible branches (incl. P=2 and P=1 full_head
    # for D128). Identical cache keys collapse for other configurations.
    with torch.npu.device(device):
        for t, h_rep in ((1, 1), (2, 1), (32, 1), (32, 17)):
            _kernel(
                1,
                t,
                h_rep,
                dk,
                dv,
                dtype,
                use_qk_l2norm,
                scaleValue,
                device,
                use_gate=use_gate,
                lower_bound=lb,
                has_a_log=a_log_flag,
                has_dt_bias=dt_bias_flag,
                beta_is_logit=beta_logit,
            )


def kimi_delta_attention(
    q,
    k,
    v,
    g,
    beta,
    initial_state,
    use_qk_l2norm=True,
    scaleValue=-1.0,
    A_log=None,
    dt_bias=None,
    use_gate_in_kernel=False,
    lower_bound=-5.0,
    beta_is_logit=False,
):
    """Return BTHV output and FP32 BHKV state with dynamic batch, time and heads."""
    b, t, h, d = q.shape
    if min(b, t, h) < 1:
        raise ValueError("Expected positive batch, sequence length and head count")
    if g.dtype != torch.float32:
        raise ValueError(f"Expected float32 g, got {g.dtype}")
    if beta.dtype != torch.float32:
        raise ValueError(f"Expected float32 beta, got {beta.dtype}")
    if not all(x.is_contiguous() for x in (q, k, v, g, beta, initial_state)):
        q, k, v, g, beta, initial_state = (x.contiguous() for x in (q, k, v, g, beta, initial_state))

    use_gate = bool(use_gate_in_kernel)
    beta_logit = bool(beta_is_logit)
    if use_gate:
        lb = float(lower_bound)
        if not lb < 0.0:
            raise ValueError(f"lower_bound must be negative when use_gate_in_kernel=True, got {lower_bound}")
        has_a_log = A_log is not None
        has_dt_bias = dt_bias is not None
        if has_a_log:
            if A_log.dtype != torch.float32:
                raise ValueError(f"Expected float32 A_log, got {A_log.dtype}")
            if A_log.numel() != h:
                raise ValueError(f"Expected A_log with {h} elements, got shape {tuple(A_log.shape)}")
            a_log_t = A_log.contiguous().view(h)
        else:
            a_log_t = beta[0, 0]
        if has_dt_bias:
            if dt_bias.dtype != torch.float32:
                raise ValueError(f"Expected float32 dt_bias, got {dt_bias.dtype}")
            if dt_bias.numel() != h * d:
                raise ValueError(f"Expected dt_bias with {h * d} elements, got shape {tuple(dt_bias.shape)}")
            dt_bias_t = dt_bias.contiguous().view(h, d)
        else:
            dt_bias_t = g[0, 0]
    else:
        lb = 0.0
        has_a_log = False
        has_dt_bias = False
        a_log_t = beta[0, 0]
        dt_bias_t = g[0, 0]

    kernel = _kernel(
        b,
        t,
        h,
        d,
        v.shape[-1],
        q.dtype,
        use_qk_l2norm,
        scaleValue,
        q.device,
        use_gate=use_gate,
        lower_bound=lb,
        has_a_log=has_a_log,
        has_dt_bias=has_dt_bias,
        beta_is_logit=beta_logit,
    )
    if isinstance(kernel, tuple) and kernel[0] == "wy_twostage":
        _, sc, ug, lb_v, hal, hdb, bl = kernel
        return run_wy_twostage(
            q,
            k,
            v,
            g,
            beta,
            initial_state,
            a_log_t,
            dt_bias_t,
            scale=sc,
            use_gate=ug,
            lower_bound=lb_v,
            has_a_log=hal,
            has_dt_bias=hdb,
            beta_is_logit=bl,
        )
    if isinstance(kernel, tuple) and kernel[0] == "wy_c32_lb":
        _, sc, ug, lb_v, hal, hdb, bl = kernel
        return run_wy_c32_lb(
            q,
            k,
            v,
            g,
            beta,
            initial_state,
            a_log_t,
            dt_bias_t,
            scale=sc,
            use_gate=ug,
            lower_bound=lb_v,
            has_a_log=hal,
            has_dt_bias=hdb,
            beta_is_logit=bl,
        )
    return kernel(q, k, v, g, beta, initial_state, a_log_t, dt_bias_t)


kimi_delta_attention_bench = kimi_delta_attention
