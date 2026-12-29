"""Shared decode-side primitives and the compact Decode kernel.

This module owns the short-input Decode route used for ``T <= 128``.  The public
entry point remains in :mod:`mega_gate`.
"""

import os
from functools import lru_cache

import tilelang
import torch_npu  # noqa: F401
from tilelang import tvm
from tilelang.ascend import language as T
from tilelang.ascend.language import simd as S
from tilelang.ascend.torch_exchange import install_torch_npu_stream_exchange
from tilelang.layout import make_ascend_l0c_layout, make_ascend_major_k_layout

H, E, K = 7168, 576, 8
# Select the target logical core count before importing this module.  The
# default remains the validated 32-core build.  Setting MEGAGATE_CORES=36
# builds the 36-core target and can be exercised on a 32-core device by
# scheduling the 36 logical blocks on the available hardware.
try:
    CORES = int(os.environ.get("MEGAGATE_CORES", "32"))
except ValueError as exc:
    raise ValueError("MEGAGATE_CORES must be 32 or 36") from exc
if CORES not in (32, 36):
    raise ValueError("MEGAGATE_CORES must be 32 or 36")
MAX_TOKENS = 1 << 20
L1_K_BLOCK = 128
L1_PIPELINE_SLOTS = 4
MAX_K_SPLITS = 4
VECTOR_BUFFER_ROWS = 48
SHORT_TILE_CAPACITY = 128
SHORT_VECTOR_BATCH = 2
SHORT_PREFETCH_ROWS = 32
PLAN_SMALL_MAX = 256
PLAN_SMALL_GAP_START = 512
PLAN_SMALL_GAP_MAX = 768
PLAN_MEDIUM_MAX = 2048
PLAN_SPLIT2_MAX = 10240
PLAN_SINGLE_SPLIT_MAX = 12288
REPLICA_HASH = 23333

# Nine-way sorting network used by the Top-8 selector.
_SORT_NINE = tuple((i, i + 1) for p in range(9) for i in range(p % 2, 8, 2))

@T.macro
def _sigmoid(logit, full):
    """Evaluate the router's FP32 sigmoid sequence in SIMD lanes."""
    # Match the Ascend C router's FP32 hardware exp/add/div sequence.
    exp = S.vexp(S.vmuls(logit, -1.0, full), full)
    prob = S.vdiv(S.vdup(1.0, "float32"), S.vadds(exp, 1.0, full), full, precision="ftz_true")
    # Non-finite logits rank last, but a selected NaN must propagate.
    return S.vadd(prob, S.vsub(logit, logit, full), full)


@T.macro
def _score(partials, r, col, parts, full):
    """Reduce split-K partials and return the corresponding sigmoid scores."""
    # Keep the reduced logit in FP32 through sigmoid and ranking.
    logit = S.alloc_var("float32")
    logit = S.vld(partials[r, col])
    if parts > 1:
        for split in T.unroll(parts - 1, explicit=True):
            logit = S.vadd(logit, S.vld(partials[r, (split + 1) * E + col]), full)
    return _sigmoid(logit, full)


# Offset successive rows by one 32-byte block across UB banks.  The extra eight
# FP32 elements provide the bank-safe padding used by the GatherB layout.
STRIDE = E + 8


# ---------------------------------------------------------------------------
# Long-input vector routing
# ---------------------------------------------------------------------------


@T.macro
def _sort_nine(ranked, ids, full):
    for a, b in _SORT_NINE:
        swap = S.vcmp(ranked[b], ranked[a], full, "gt")
        last = S.vsel(ids[a], ids[b], swap)
        ids[a] = S.vsel(ids[b], ids[a], swap)
        ids[b] = last
        smaller = S.vmin(ranked[a], ranked[b], full)
        ranked[a] = S.vmax(ranked[a], ranked[b], full)
        ranked[b] = smaller


@T.macro
def _normalize_and_store(chosen, scores, score_offset, weights, weight_row, ids, id_row, scale, top, wide):
    index = T.reinterpret("uint32x64", chosen)
    S.mem_bar("VST_VLD")
    selected = S.vgather2(scores[score_offset], index, top)
    S.mem_bar("VLD_VST")
    denom = S.vadds(S.vdupv(S.vcadd(selected, top), top), 1e-20, top)
    scaled = S.vmuls(S.vdiv(selected, denom, top, precision="ftz_true"), scale, top)
    S.vsts(weights[weight_row, 0], scaled, top, extent=K)
    if wide:
        pair, _ = S.vintlv(chosen, S.vdup(0, "int32"))
        S.vsts(ids[id_row, 0], pair, S.update_mask(2 * K), extent=2 * K)
    else:
        S.vsts(ids[id_row, 0], chosen, top, extent=K)


# ---------------------------------------------------------------------------
# Short-input routing and publication
# ---------------------------------------------------------------------------

@T.macro
def _top8(ranked, lane, full, batch):
    """Select eight experts from the nine candidates held by each lane."""
    # Nine experts per lane. Keep the ID as the secondary key for tied scores.
    ids = S.alloc_local((9,), "int32")
    for j in T.unroll(9, explicit=True):
        ids[j] = S.vci(j * 64, "int32")
    _sort_nine(ranked, ids, full)

    winners = S.alloc_var("int32")
    winners = S.vdup(0, "int32")
    for slot in T.serial(K) if batch == 1 else T.unroll(K):
        maximum = S.vdupv(S.vcmax(ranked[0], full), full)
        match = S.vcmp(ranked[0], maximum, full, "eq")
        winner = S.vdupv(S.vcmin(S.vsel(ids[0], S.vdup(E, "int32"), match), full), full)
        winners = S.vsel(winner, winners, S.vcmps(lane, slot, full, "eq"))
        pop = S.vcmp(ids[0], winner, full, "eq")
        for j in T.unroll(8, explicit=True):
            ranked[j] = S.vsel(ranked[j + 1], ranked[j], pop)
            ids[j] = S.vsel(ids[j + 1], ids[j], pop)
    return winners


def _fix_rows(acc, gm, rows, block, start, count, flag):
    """Publish a row range from L0C to the NZ-formatted partial buffer."""
    # NZ source pitch matches the full tile. Each row advances by 16 FP32
    # within the first channel block. Use logical row offsets here because
    # TileLang converts them to NZ offsets. GM pitch is 192 FP32.
    from tvm import tirx

    return tirx.call_intrin(
        "void",
        tirx.op.Op.get("tl.ascend_copy_matrix_cc_to_gm"),
        gm.access_ptr("w", offset=block * rows * 192 + start * 192, extent=(count - 1) * 192 + 144),
        acc.access_ptr("r", offset=start * 144, extent=count * 144),
        0,
        144,
        count,
        192,
        rows,
        0,
        0,
        flag,
        0,
        0,
        0,
        1,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
    )


@T.macro
def _prescore(partials, scores, bias, has_bias):
    """Score the first row of a two-row short-kernel pair."""
    with T.SimdVF():
        full = S.pset(32)

        for j in T.unroll(9, explicit=True):
            col = j * 64
            raw = _score(partials, 0, col, 8, full)
            S.vsts(scores[col], raw, full)
            rank = S.vadd(raw, S.vld(bias[col]), full) if has_bias else raw
            tmp_score = S.vsel(rank, S.vdup(-T.infinity(T.float32), "float32"), S.vcmp(rank, rank, full, "eq"))
            S.vsts(scores[2 * E + col], tmp_score, full)


# The rows have independent VCMAX/VCMIN chains. Interleave them to hide
# reduction latency. Each pop needs just 7-slot remaining candidates.
@T.macro
def _dual(partials, scores, ids, weights, bias, scale, has_bias, wide):
    """Route two short-kernel rows while interleaving their reductions."""
    with T.SimdVF():
        full = S.pset(32)
        top = S.update_mask(K)
        lane = S.vci(0, "int32")
        S.mem_bar("VST_VLD")
        ranked0 = S.alloc_local((9,), "float32")
        for j in T.unroll(9, explicit=True):
            ranked0[j] = S.vld(scores[2 * E + j * 64])
        # Nine experts per lane. Keep the ID as the secondary key for tied scores.
        ids0 = S.alloc_local((9,), "int32")
        for j in T.unroll(9, explicit=True):
            ids0[j] = S.vci(j * 64, "int32")
        _sort_nine(ranked0, ids0, full)

        winners0 = S.alloc_var("int32")
        winners0 = S.vdup(0, "int32")
        ranked1 = S.alloc_local((9,), "float32")
        for j in T.unroll(9, explicit=True):
            col = j * 64
            raw = _score(partials, 1, col, 8, full)
            S.vsts(scores[E + col], raw, full)
            rank = S.vadd(raw, S.vld(bias[col]), full) if has_bias else raw
            ranked1[j] = S.vsel(rank, S.vdup(-T.infinity(T.float32), "float32"), S.vcmp(rank, rank, full, "eq"))
        # Nine experts per lane. Keep the ID as the secondary key for tied scores.
        ids1 = S.alloc_local((9,), "int32")
        for j in T.unroll(9, explicit=True):
            ids1[j] = S.vci(j * 64, "int32")
        _sort_nine(ranked1, ids1, full)

        winners1 = S.alloc_var("int32")
        winners1 = S.vdup(0, "int32")
        for slot in (0, 1, 2, 3, 4, 5, 6, 7):
            maximum0 = S.vdupv(S.vcmax(ranked0[0], full), full)
            match0 = S.vcmp(ranked0[0], maximum0, full, "eq")
            winner0 = S.vdupv(S.vcmin(ids0[0], match0), full)
            winners0 = S.vsel(winner0, winners0, S.vcmps(lane, slot, full, "eq"))
            pop0 = S.vcmp(ids0[0], winner0, full, "eq")
            for j in T.unroll(7 - slot, explicit=True):
                ranked0[j] = S.vsel(ranked0[j + 1], ranked0[j], pop0)
                ids0[j] = S.vsel(ids0[j + 1], ids0[j], pop0)
            maximum1 = S.vdupv(S.vcmax(ranked1[0], full), full)
            match1 = S.vcmp(ranked1[0], maximum1, full, "eq")
            winner1 = S.vdupv(S.vcmin(ids1[0], match1), full)
            winners1 = S.vsel(winner1, winners1, S.vcmps(lane, slot, full, "eq"))
            pop1 = S.vcmp(ids1[0], winner1, full, "eq")
            for j in T.unroll(7 - slot, explicit=True):
                ranked1[j] = S.vsel(ranked1[j + 1], ranked1[j], pop1)
                ids1[j] = S.vsel(ids1[j + 1], ids1[j], pop1)
        _normalize_and_store(winners0, scores, 0, weights, 0, ids, 0, scale, top, wide)
        _normalize_and_store(winners1, scores, E, weights, 1, ids, 1, scale, top, wide)


@T.macro
def _route(
    partials, scores, ids, weights, bias, mask, parts, batch, valid, scale, has_bias, has_mask, wide, first=0, size=0
):
    """Route a short-kernel row or row range, including masked rows."""
    with T.SimdVF():
        full = S.pset(32)
        top = S.update_mask(K)
        for r in T.serial(first, first + (size if size else batch)):
            active = r < valid
            if has_mask:
                active = active and mask[r]
            if active:
                ranked = S.alloc_local((9,), "float32")
                for j in T.unroll(9, explicit=True):
                    col = j * 64
                    raw = _score(partials, r, col, parts, full)
                    S.vsts(scores[col], raw, full)
                    rank = S.vadd(raw, S.vld(bias[col]), full) if has_bias else raw
                    ranked[j] = S.vsel(rank, S.vdup(-T.infinity(T.float32), "float32"), S.vcmp(rank, rank, full, "eq"))
                chosen = _top8(ranked, S.vci(0, "int32"), full, batch)
                _normalize_and_store(chosen, scores, 0, weights, r, ids, r, scale, top, wide)
            elif has_mask:
                S.vsts(weights[r, 0], S.vdup(0.0, "float32"), top, extent=K)
                width = 2 * K if wide else K
                S.vsts(ids[r, 0], S.vdup(-1, "int32"), S.update_mask(width), extent=width)


@lru_cache(maxsize=8)
def _decode_kernel(has_bias, has_mask, wide):
    """Build the compact kernel used for inputs with at most 128 rows."""
    # One Cube block is assigned to each logical core. Each block owns 144
    # experts and 896 K values.
    t = T.dynamic("live_rows")
    m = ((t + 15) // 16) * 16
    # Use one row per AIV through T=16, then pairs. Without a mask, the
    # fast path splits FIX publication above 64 tokens to overlap the first
    # 32 rows and interleaves two rows in the Vector pipeline.
    cap = SHORT_TILE_CAPACITY
    batch = SHORT_VECTOR_BATCH
    first_rows = SHORT_PREFETCH_ROWS
    # Mask-free calls can overlap the tail weight load and route two rows at
    # once. Masked calls use the conservative publication order instead.
    stream_tail = not has_mask
    dual = not has_mask
    id_type = "int64" if wide else "int32"

    @T.prim_func
    def mega_gate_decode(
        x: T.Tensor((t, H), "bfloat16"),
        gate: T.Tensor((E, H), "bfloat16"),
        bias: T.Tensor((E,), "float32"),
        mask: T.Tensor((t,), "bool"),
        ids: T.Tensor((t, K), id_type),
        weights: T.Tensor((t, K), "float32"),
        scale: T.float32,
        partials: T.Tensor((m, CORES * 192), "float32"),
    ):
        with T.Kernel(CORES) as block:
            x1 = T.alloc_l1((7, cap, 128), "bfloat16")
            w1 = T.alloc_l1((7, 144, 128), "bfloat16")
            x0 = T.alloc_l0a((2, cap, 64), "bfloat16")
            w0 = T.alloc_l0b((2, 144, 64), "bfloat16")
            acc = T.alloc_l0c((cap, 144), "float32")
            b = T.alloc_shared((E,), "float32")
            p = T.alloc_shared((batch, CORES * 144), "float32")
            scores = T.alloc_shared((3 * E if dual else E,), "float32")
            out_i = T.alloc_shared((batch, K), id_type)
            words = T.view(out_i, (batch, 2 * K), "int32") if wide else out_i
            out_w = T.alloc_shared((batch, K), "float32")
            mask_ub = T.alloc_shared((batch,), "bool")
            n = block % 4 * 144
            k = block // 4 * 896
            # Each Cube writes m rows of its own 144 experts, padded to 192 FP32.
            gm = T.view(partials, (CORES, m, 192), "float32")
            ub = T.view(p, (batch, CORES, 144), "float32")
            with T.Cube():
                T.assume(0 < t and t <= cap)  # noqa: PLR1716
                # Seven stages fit in L1. Signal each pair as it becomes available.
                for c in T.unroll(7, explicit=True):
                    col = k + c * 128
                    if stream_tail and c == 6:
                        # The final weight tile can enter L0B while X is still in flight.
                        T.copy(gate[n : n + 144, col : col + 128], w1[c, :, :])
                        T.ascend_set_flag("MTE2_MTE1", 7)
                        T.copy(x[:, col : col + 128], x1[c, :t, :])
                    else:
                        T.copy(x[:, col : col + 128], x1[c, :t, :])
                        T.copy(gate[n : n + 144, col : col + 128], w1[c, :, :])
                    T.ascend_set_flag("MTE2_MTE1", c)
                for c in T.serial(7):
                    if stream_tail and c == 6:
                        T.ascend_wait_flag("MTE2_MTE1", 7)
                    else:
                        T.ascend_wait_flag("MTE2_MTE1", c)
                    for j in T.serial(2):
                        if c > 0:
                            T.ascend_wait_flag("M_MTE1", j)
                        if stream_tail:
                            T.copy(w1[c, :, j * 64 : j * 64 + 64], w0[j, :, :])
                            # Wait once for both 64-column halves of the last X tile.
                            if c == 6 and j == 0:
                                T.ascend_wait_flag("MTE2_MTE1", 6)
                            T.copy(x1[c, :m, j * 64 : j * 64 + 64], x0[j, :m, :])
                        else:
                            T.copy(x1[c, :m, j * 64 : j * 64 + 64], x0[j, :m, :])
                            T.copy(w1[c, :, j * 64 : j * 64 + 64], w0[j, :, :])
                        T.ascend_set_flag("MTE1_M", j)
                        T.ascend_wait_flag("MTE1_M", j)
                        T.gemm(
                            x0[j, :m, :],
                            w0[j, :, :],
                            acc[:m, :],
                            transpose_B=True,
                            clear_accum=c == 0 and j == 0,
                            unit_flag_ctrl=T.Select(c == 6 and j == 1, 3, 2),
                        )
                        if c < 6:
                            T.ascend_set_flag("M_MTE1", j)
                if has_mask or t <= 64:
                    T.copy(acc[:m, :], gm[block, :, :144], unit_flag_ctrl=3)
                    T.ascend_sync_inter_arrive("PIPE_FIX", 8)
                    T.ascend_sync_inter_wait("PIPE_FIX", 8)
                    for flag in (0, 16):
                        T.ascend_cross_core_set_flag(4, "PIPE_FIX", flag)
                else:
                    # The first FIX waits on only the first 32 rows via unit flags.
                    # Wait for the rest of the MAD before reading the independent tail.
                    T.ascend_set_flag("M_FIX", 0)
                    _fix_rows(acc, gm, m, block, 0, first_rows, 3)
                    T.ascend_sync_inter_arrive("PIPE_FIX", 8)
                    T.ascend_wait_flag("M_FIX", 0)
                    _fix_rows(acc, gm, m, block, first_rows, m - first_rows, 0)
                    T.ascend_sync_inter_arrive("PIPE_FIX", 9)
                    T.ascend_sync_inter_wait("PIPE_MTE1", 8)
                    for flag in (0, 16):
                        T.ascend_cross_core_set_flag(4, "PIPE_MTE1", flag)
                    T.ascend_sync_inter_wait("PIPE_MTE1", 9)
                    for flag in (1, 17):
                        T.ascend_cross_core_set_flag(4, "PIPE_MTE1", flag)
            with T.Vector(2) as sid:
                T.assume(0 < t and t <= cap)  # noqa: PLR1716
                # Spread pairs across four groups of 32 rows.
                lane = block * 2 + sid
                pair = ((lane % 4) * 16 + lane // 4) * 2
                row = T.Select(t <= 16, lane, pair)
                width = T.Select(t <= 16, 1, 2)
                if has_bias:
                    T.copy(bias, b)
                if has_mask and row < t:
                    count = T.min(width, t - row)
                    T.copy(mask[row : row + count], mask_ub[:count])
                # Inactive AIVs must also consume publication flags.
                T.ascend_cross_core_wait_flag(4, "PIPE_MTE2", 0)
                if not has_mask and t > 64:
                    if pair < first_rows:
                        T.copy(gm[:, pair, :144], ub[0, :, :])
                        T.ascend_set_flag("MTE2_V", 1)
                        T.copy(gm[:, pair + 1, :144], ub[1, :, :])
                    T.ascend_cross_core_wait_flag(4, "PIPE_MTE2", 1)
                if row < t:
                    if t <= 16:
                        T.copy(gm[:, lane, :144], ub[0, :, :])
                        T.ascend_set_flag("MTE2_V", 0)
                        T.ascend_wait_flag("MTE2_V", 0)
                        _route(p, scores, words, out_w, b, mask_ub, 8, 1, 1, scale, has_bias, has_mask, wide, 0, 1)
                    elif has_mask:
                        T.copy(gm[:, row, :144], ub[0, :, :])
                        T.ascend_set_flag("MTE2_V", 0)
                        T.copy(gm[:, row + 1, :144], ub[1, :, :])
                        T.ascend_set_flag("MTE2_V", 1)
                        T.ascend_wait_flag("MTE2_V", 0)
                        _route(p, scores, words, out_w, b, mask_ub, 8, 2, 2, scale, has_bias, has_mask, wide, 0, 1)
                        T.ascend_wait_flag("MTE2_V", 1)
                        if row + 1 < t:
                            _route(p, scores, words, out_w, b, mask_ub, 8, 2, 2, scale, has_bias, has_mask, wide, 1, 1)
                    else:
                        if t <= 64 or pair >= first_rows:
                            T.copy(gm[:, pair, :144], ub[0, :, :])
                            T.ascend_set_flag("MTE2_V", 1)
                            T.copy(gm[:, pair + 1, :144], ub[1, :, :])
                        T.ascend_wait_flag("MTE2_V", 1)
                        _prescore(p, scores, b, has_bias)
                        T.ascend_set_flag("MTE2_V", 0)
                        T.ascend_wait_flag("MTE2_V", 0)
                        _dual(p, scores, words, out_w, b, scale, has_bias, wide)
                    T.ascend_set_flag("V_MTE3", 0)
                    T.ascend_wait_flag("V_MTE3", 0)
                    # The second value of an odd pair is local padding only.
                    count = T.min(width, t - row)
                    T.copy(out_i[:count, :], ids[row : row + count, :])
                    T.copy(out_w[:count, :], weights[row : row + count, :])

    pass_configs = {
        tilelang.PassConfigKey.TL_ENABLE_AUTO_SCHEDULE: False,
    }
    if hasattr(tilelang.PassConfigKey, "TL_ENABLE_ASCEND_REPLICATE_ARGS"):
        pass_configs[tilelang.PassConfigKey.TL_ENABLE_ASCEND_REPLICATE_ARGS] = True
    compiled = tilelang.compile(
        mega_gate_decode,
        target="ascend",
        execution_backend="tvm_ffi",
        out_idx=[],
        pass_configs=pass_configs,
    )
    install_torch_npu_stream_exchange()
    executable = compiled.adapter.get_exportable_executable()
    if isinstance(executable, tvm.runtime.Executable):
        executable = executable.jit()
    launch = compiled.execution_backend_spec.wrap_callable(executable.main, compiled.prim_func)
    return compiled, launch


