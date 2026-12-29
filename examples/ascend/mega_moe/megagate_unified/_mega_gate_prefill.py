"""Long-input Prefill kernel for GLM MegaGate.

The builder in this module owns the long-input Prefill route used for ``T > 128``.
"""

from functools import lru_cache

import tilelang
import torch_npu  # noqa: F401
from tilelang import tvm
from tilelang.ascend import language as T
from tilelang.ascend.language import simd as S
from tilelang.ascend.torch_exchange import install_torch_npu_stream_exchange
from tilelang.layout import make_ascend_l0c_layout, make_ascend_major_k_layout

try:
    from ._mega_gate_decode import (
        H, E, K, CORES, L1_K_BLOCK, L1_PIPELINE_SLOTS, MAX_K_SPLITS,
        VECTOR_BUFFER_ROWS, PLAN_SMALL_MAX, PLAN_SMALL_GAP_START,
        PLAN_SMALL_GAP_MAX, PLAN_MEDIUM_MAX, PLAN_SPLIT2_MAX,
        PLAN_SINGLE_SPLIT_MAX, _score, _sigmoid,
    )
except ImportError:
    from _mega_gate_decode import (
        H, E, K, CORES, L1_K_BLOCK, L1_PIPELINE_SLOTS, MAX_K_SPLITS,
        VECTOR_BUFFER_ROWS, PLAN_SMALL_MAX, PLAN_SMALL_GAP_START,
        PLAN_SMALL_GAP_MAX, PLAN_MEDIUM_MAX, PLAN_SPLIT2_MAX,
        PLAN_SINGLE_SPLIT_MAX, _score, _sigmoid,
    )

STRIDE = E + 8

@T.macro
def _route8(partials, ranks, ids, weights, bias, mask, parts, batch, valid, scale, has_bias, has_mask, wide):
    """Route one eight-token SIMD group through ranking and normalization."""
    # One group covers eight tokens. Each lane maintains independent maxima
    # over columns c + 8*j and c + 288 + 8*j for j in [0, 36).
    with T.SimdVF():
        full = S.pset(32)
        lane = S.vci(0, "int32")
        rows = S.vshrs(lane, 3, full)
        cols = S.vand(lane, S.vdup(7, "int32"), full)
        base = S.vmuls(rows, STRIDE, full)
        # GatherB reads the first eight offsets in bytes, one per 32 B block.
        blocks = T.reinterpret("uint32x64", S.vmuls(lane, STRIDE * 4, full))
        lowest = S.vdup(-T.infinity(T.float32), "float32")
        invalid = S.vdup(E, "int32")
        removed = T.reinterpret("float32x64", S.vdup(0x7FC00000, "int32"))
        for group in T.serial((valid + 7) // 8):
            for r in T.serial(8):
                for j in T.serial(9):
                    col = j * 64
                    raw = _score(partials, group * 8 + r, col, parts, full)
                    rank = S.vadd(raw, S.vld(bias[col]), full) if has_bias else raw
                    key = S.vsel(rank, lowest, S.vcmp(rank, rank, full, "eq"))
                    S.vsts(ranks[r, col], key, full)
            S.mem_bar("VST_VLD")
            max0 = S.alloc_var("float32")
            max1 = S.alloc_var("float32")
            id0 = S.alloc_var("int32")
            id1 = S.alloc_var("int32")
            max0 = lowest
            max1 = lowest
            id0 = cols
            id1 = S.vadds(cols, 288, full)
            for groupcol in T.serial(9):
                for j in T.unroll(4, explicit=True):
                    off = groupcol * 32 + j * 8
                    a = S.vgatherb(ranks[0, off], blocks, full)
                    b = S.vgatherb(ranks[0, 288 + off], blocks, full)
                    id0 = S.vsel(S.vadds(cols, off, full), id0, S.vcmp(a, max0, full, "gt"))
                    id1 = S.vsel(S.vadds(cols, 288 + off, full), id1, S.vcmp(b, max1, full, "gt"))
                    max0 = S.vmax(max0, a, full)
                    max1 = S.vmax(max1, b, full)
            result = S.alloc_var("int32")
            result = S.vdup(0, "int32")
            for slot in T.serial(K):
                # IDs from the first half are always lower than those from the second.
                candidate = S.vsel(id1, id0, S.vcmp(max1, max0, full, "gt"))
                maxima = S.vmax(max0, max1, full)
                best = S.vselr(S.vcgmax(maxima, full), rows)
                tied = S.vsel(candidate, invalid, S.vcmp(best, maxima, full, "eq"))
                winner = S.vselr(S.vcgmin(tied, full), rows)
                result = S.vsel(winner, result, S.vcmps(cols, slot, full, "eq"))
                if slot < K - 1:
                    loc = T.reinterpret("uint32x64", S.vadd(base, winner, full))
                    S.mem_bar("VLD_VST")
                    S.vscatter(removed, ranks[0, 0], loc, S.vcmps(cols, 0, full, "eq"))
                    S.mem_bar("VST_VLD")
                    c = S.vand(winner, S.vdup(7, "int32"), full)
                    first = S.vcmps(winner, 288, full, "lt")
                    origin = S.vsel(c, S.vadds(c, 288, full), first)
                    start = S.vadd(S.vmuls(cols, 8, full), origin, full)
                    offsets = T.reinterpret("uint32x64", S.vadd(base, start, full))
                    # The last stripe holds four of the 36 candidates. Duplicate
                    # its four indices to avoid gathering across the half-row.
                    tail = S.vsel(S.vadds(start, 256, full), S.vadds(start, 224, full), S.vcmps(cols, 4, full, "lt"))
                    last = S.vgather2(ranks[0, 0], T.reinterpret("uint32x64", S.vadd(base, tail, full)), full)
                    keep = S.vcmp(last, last, full, "eq")
                    nextval = S.alloc_var("float32")
                    nextid = S.alloc_var("int32")
                    nextval = S.vsel(last, lowest, keep)
                    nextid = S.vsel(tail, invalid, keep)
                    # Descending order with >= keeps the lowest ID on ties.
                    # A removed NaN loses even to a valid -inf key.
                    for j in T.unroll(4, explicit=True):
                        value = S.vgather2(ranks[0, (3 - j) * 64], offsets, full)
                        take = S.vcmp(value, nextval, full, "ge")
                        nextid = S.vsel(S.vadds(start, (3 - j) * 64, full), nextid, take)
                        nextval = S.vsel(value, nextval, take)
                    m = S.vselr(S.vcgmax(nextval, full), rows)
                    ties = S.vsel(nextid, invalid, S.vcmp(nextval, m, full, "eq"))
                    idx = S.vselr(S.vcgmin(ties, full), rows)
                    pop0 = S.vcmp(id0, winner, full, "eq")
                    pop1 = S.vcmp(id1, winner, full, "eq")
                    max0 = S.vsel(m, max0, pop0)
                    max1 = S.vsel(m, max1, pop1)
                    id0 = S.vsel(idx, id0, pop0)
                    id1 = S.vsel(idx, id1, pop1)
            # Recover unbiased sigmoid scores for just the eight selected experts.
            raw_idx = T.reinterpret("uint32x64", S.vadd(S.vmuls(rows, parts * E, full), result, full))
            logit = S.alloc_var("float32")
            logit = S.vgather2(partials[group * 8, 0], raw_idx, full)
            if parts > 1:
                for split in T.unroll(parts - 1, explicit=True):
                    logit = S.vadd(logit, S.vgather2(partials[group * 8, (split + 1) * E], raw_idx, full), full)
            sel = _sigmoid(logit, full)
            S.mem_bar("VLD_VST")
            denom = S.vadds(S.vselr(S.vcgadd(sel, full), rows), 1e-20, full)
            scaled = S.vmuls(S.vdiv(sel, denom, full, precision="ftz_true"), scale, full)
            S.vsts(weights[group * 8, 0], scaled, full)
            if wide:
                lo, hi = S.vintlv(result, S.vdup(0, "int32"))
                S.vsts(ids[group * 8, 0], lo, full)
                S.vsts(ids[group * 8 + 4, 0], hi, full)
            else:
                S.vsts(ids[group * 8, 0], result, full)
    if has_mask:
        with T.SimdVF():
            top = S.update_mask(K)
            for r in T.serial(batch):
                if r < valid and not mask[r]:
                    S.vsts(weights[r, 0], S.vdup(0.0, "float32"), top, extent=K)
                    width = 2 * K if wide else K
                    S.vsts(ids[r, 0], S.vdup(-1, "int32"), S.update_mask(width), extent=width)




def _plan(t):
    """Return the ``(M, N, K-splits)`` plan for a long-input call.

    The ranges are tuned to keep the 32 Cube cores occupied at their wave
    boundaries.  The 144-expert tile is used around the small boundaries, the
    288-expert tile reduces split-K overhead through 12K, and the final plan
    uses one K split for the long prefill range.
    """
    # The narrower expert tile avoids wasting half a wave at 256 and 768.
    if t <= PLAN_SMALL_MAX or PLAN_SMALL_GAP_START < t <= PLAN_SMALL_GAP_MAX:
        return 128, 144, 4
    if t <= PLAN_MEDIUM_MAX:
        return 128, 288, 4
    if t <= PLAN_SPLIT2_MAX:
        return 256, 192, 2
    # At 12K, 64 tiles of 192 rows fill all four waves. A 256-row
    # tile would require a fifth wave with only half its cores active.
    if t <= PLAN_SINGLE_SPLIT_MAX:
        return 192, 288, 1
    return 256, 192, 1


# ---------------------------------------------------------------------------
# Long-input Cube/Vector pipeline
# ---------------------------------------------------------------------------

@lru_cache(maxsize=16)
def _prefill_kernel(has_bias, has_mask, wide, core_count=CORES):
    """Build the Prefill kernel used for inputs longer than 128 rows.

    All branches reuse the same buffers. Every core selects the same plan at
    runtime, and only the three boolean options enter the JIT cache key.
    """
    k_block, pipeline_slots = L1_K_BLOCK, L1_PIPELINE_SLOTS
    max_k_splits = MAX_K_SPLITS
    vector_capacity = VECTOR_BUFFER_ROWS
    live = T.dynamic("live_rows")
    scratch_rows = T.dynamic("scratch_rows")
    id_type = "int64" if wide else "int32"

    @T.macro
    def cube(x, gate, partials, l1, x0, w0, acc, block, bm, bn, parts, fragment):
        nt = E // bn
        row_tasks = nt * parts
        ks = H // parts
        chunks = ks // k_block
        l2_x = 0 if parts == 4 else 1
        ring = bm * core_count
        tasks = T.ceildiv(live, bm) * row_tasks
        waves = T.ceildiv(tasks, core_count)
        T.set_mmad_direction("n")
        for slot in T.unroll(pipeline_slots, explicit=True):
            T.ascend_set_flag("MTE1_MTE2", slot)
        for slot in T.unroll(2, explicit=True):
            T.ascend_set_flag("M_MTE1", slot)
        for wave in T.serial(waves):
            task = wave * core_count + block
            # Short split-K waves can leave a nearly full M tile idle. Distribute
            # their remaining rows over all N/K groups, aligned for the MAD.
            mt = core_count // row_tasks
            base = wave * mt * bm
            height = T.min(bm, T.ceildiv(live - base, 16 * mt) * 16) if parts == 4 else bm
            m = base + block // row_tasks * height if parts == 4 else task // row_tasks * bm
            if m < live:
                n = task // parts % nt * bn
                split = task % parts
                valid_m = T.min(height, live - m)
                for chunk in T.serial(chunks):
                    # Rotate the four L1 slots across 14, 28 or 56 chunks.
                    f = (wave * (chunks % pipeline_slots) + chunk) % pipeline_slots
                    col = split * ks + chunk * k_block
                    T.ascend_wait_flag("MTE1_MTE2", f)
                    T.copy(x[m : m + valid_m, col : col + k_block], l1[f, :valid_m, :], l2_cache_ctrl=l2_x)
                    T.copy(gate[n : n + bn, col : col + k_block], l1[f, bm : bm + bn, :], l2_cache_ctrl=0)
                    T.ascend_set_flag("MTE2_MTE1", f)
                    T.ascend_wait_flag("MTE2_MTE1", f)
                    for j in T.unroll(k_block // fragment, explicit=True):
                        q = j * fragment
                        stage = j % 2
                        T.ascend_wait_flag("M_MTE1", stage)
                        T.copy(l1[f, :height, q : q + fragment], x0[stage, :height, :fragment])
                        T.copy(l1[f, bm : bm + bn, q : q + fragment], w0[stage, :bn, :])
                        T.ascend_set_flag("MTE1_M", stage)
                        T.ascend_wait_flag("MTE1_M", stage)
                        T.gemm(
                            x0[stage, :height, :fragment],
                            w0[stage, :bn, :],
                            acc[:height, :],
                            transpose_B=True,
                            clear_accum=chunk == 0 and j == 0,
                            unit_flag_ctrl=T.Select(chunk == chunks - 1 and j == k_block // fragment - 1, 3, 2),
                        )
                        T.ascend_set_flag("M_MTE1", stage)
                    T.ascend_set_flag("MTE1_MTE2", f)
                dst = split * E + n
                p = m if parts == 4 else m % ring
                T.copy(acc[:height, :], partials[p : p + height, dst : dst + bn], unit_flag_ctrl=3)
            # Wait for both local AIVs to load the previous wave before the
            # global FIX barrier. By the next wave every core may reuse rows
            # published two waves ago. The shortest ring spans two waves.
            parity = wave % 2
            if wave >= 1:
                for off in (2, 18):
                    T.ascend_cross_core_wait_flag(4, "PIPE_FIX", off + (1 - parity))
            T.ascend_sync_inter_arrive("PIPE_FIX", 8 + parity)
            T.ascend_sync_inter_wait("PIPE_FIX", 8 + parity)
            for off in (0, 16):
                T.ascend_cross_core_set_flag(4, "PIPE_FIX", off + parity)
        for slot in T.unroll(pipeline_slots, explicit=True):
            T.ascend_wait_flag("MTE1_MTE2", slot)
        for slot in T.unroll(2, explicit=True):
            T.ascend_wait_flag("M_MTE1", slot)

    @T.macro
    def vector(
        partials,
        part_ub,
        bias,
        mask,
        ids,
        weights,
        scale,
        bias_ub,
        mask_ub,
        ranks,
        ids_ub,
        words,
        weights_ub,
        block,
        sid,
        bm,
        bn,
        parts,
    ):
        nt = E // bn
        row_tasks = nt * parts
        ring = bm * core_count
        max_blocks = (core_count + row_tasks - 1) // row_tasks
        batch = ((max_blocks * bm + 511) // 512) * 8
        tasks = T.ceildiv(live, bm) * row_tasks
        waves = T.ceildiv(tasks, core_count)
        if has_bias:
            T.copy(bias, bias_ub)
        for wave in T.serial(waves):
            # Publish only tiles whose final expert and split have landed.
            begin = (wave * core_count // row_tasks) * bm
            end = T.min(live, ((wave + 1) * core_count // row_tasks) * bm)
            step = T.ceildiv(end - begin, core_count * 2)
            row = begin + (block * 2 + sid) * step
            valid = T.min(step, end - row)
            if wave != 0:
                T.ascend_wait_flag("MTE3_MTE2", 0)
            if has_mask and row < end:
                T.copy(mask[row : row + valid], mask_ub[:valid])
            T.ascend_cross_core_wait_flag(4, "PIPE_MTE2", wave % 2)
            if row < end:
                at = row if parts == 4 else row % ring
                T.copy(partials[at : at + valid, :], part_ub[:valid, :])
            if wave + 1 < waves:
                T.ascend_cross_core_set_flag(4, "PIPE_MTE2", 2 + wave % 2 + 16 * sid)
            if row < end:
                T.ascend_set_flag("MTE2_V", 0)
                T.ascend_wait_flag("MTE2_V", 0)
                _route8(
                    part_ub,
                    ranks,
                    words,
                    weights_ub,
                    bias_ub,
                    mask_ub,
                    parts,
                    batch,
                    valid,
                    scale,
                    has_bias,
                    has_mask,
                    wide,
                )
                T.ascend_set_flag("V_MTE3", 0)
                T.ascend_wait_flag("V_MTE3", 0)
                T.copy(ids_ub[:valid, :], ids[row : row + valid, :])
                T.copy(weights_ub[:valid, :], weights[row : row + valid, :])
            if wave + 1 < waves:
                T.ascend_set_flag("MTE3_MTE2", 0)

    @T.macro
    def emit_vector_dispatch(
        live_rows,
        partials,
        gm1,
        gm2,
        part_ub,
        ub2,
        ub4,
        bias,
        mask,
        ids,
        weights,
        scale,
        bias_ub,
        mask_ub,
        ranks,
        ids_ub,
        words,
        weights_ub,
        block,
        sid,
    ):
        """Emit the Vector call selected by the long-input tile plan."""
        if (
            live_rows <= PLAN_SMALL_MAX
            or PLAN_SMALL_GAP_START < live_rows <= PLAN_SMALL_GAP_MAX
        ):
            vector(partials, ub4, bias, mask, ids, weights, scale,
                   bias_ub, mask_ub, ranks, ids_ub, words, weights_ub,
                   block, sid, 128, 144, 4)
        elif live_rows <= PLAN_MEDIUM_MAX:
            vector(partials, ub4, bias, mask, ids, weights, scale,
                   bias_ub, mask_ub, ranks, ids_ub, words, weights_ub,
                   block, sid, 128, 288, 4)
        elif live_rows <= PLAN_SPLIT2_MAX:
            vector(gm2, ub2, bias, mask, ids, weights, scale,
                   bias_ub, mask_ub, ranks, ids_ub, words, weights_ub,
                   block, sid, 256, 192, 2)
        elif live_rows <= PLAN_SINGLE_SPLIT_MAX:
            vector(gm1, part_ub, bias, mask, ids, weights, scale,
                   bias_ub, mask_ub, ranks, ids_ub, words, weights_ub,
                   block, sid, 192, 288, 1)
        else:
            vector(gm1, part_ub, bias, mask, ids, weights, scale,
                   bias_ub, mask_ub, ranks, ids_ub, words, weights_ub,
                   block, sid, 256, 192, 1)

    @T.prim_func
    def mega_gate_prefill(
        x: T.Tensor((live, H), "bfloat16"),
        gate: T.Tensor((E, H), "bfloat16"),
        bias: T.Tensor((E,), "float32"),
        mask: T.Tensor((live,), "bool"),
        ids: T.Tensor((live, K), id_type),
        weights: T.Tensor((live, K), "float32"),
        scale: T.float32,
        partials: T.Tensor((scratch_rows, max_k_splits * E), "float32"),
    ):
        with T.Kernel(core_count) as block:
            # Each slot holds X and W side by side in the NZ row dimension.
            l1 = T.alloc_l1((pipeline_slots, 480, k_block), "bfloat16")
            x0 = T.alloc_l0a((2, 256, 64), "bfloat16")
            w0 = T.alloc_l0b((2, 192, 64), "bfloat16")
            w0_wide = T.view(w0, (2, 384, 32), "bfloat16")
            acc = T.alloc_l0c((192, 288), "float32")
            acc_mid = T.view(acc, (384, 144), "float32")
            acc_narrow = T.view(acc, (288, 192), "float32")
            T.annotate_layout(
                {
                    l1: make_ascend_major_k_layout(l1),
                    w0_wide: make_ascend_major_k_layout(w0_wide),
                    acc_mid: make_ascend_l0c_layout(acc_mid),
                    acc_narrow: make_ascend_l0c_layout(acc_narrow),
                }
            )
            bias_ub = T.alloc_shared((E,), "float32")
            part_ub = T.alloc_shared((vector_capacity, E), "float32")
            ranks = T.alloc_shared((8, STRIDE), "float32")
            ids_ub = T.alloc_shared((vector_capacity, K), id_type)
            words = T.view(ids_ub, (vector_capacity, 2 * K), "int32") if wide else ids_ub
            weights_ub = T.alloc_shared((vector_capacity, K), "float32")
            mask_ub = T.alloc_shared((vector_capacity,), "bool")

            gm1 = T.view(partials, (scratch_rows * 4, E), "float32")
            gm2 = T.view(partials, (scratch_rows * 2, 2 * E), "float32")
            ub2 = T.view(part_ub, (vector_capacity // 2, 2 * E), "float32")
            ub4 = T.view(part_ub, (vector_capacity // 4, 4 * E), "float32")

            with T.Cube():
                if (
                    live <= PLAN_SMALL_MAX
                    or PLAN_SMALL_GAP_START < live <= PLAN_SMALL_GAP_MAX
                ):
                    cube(x, gate, partials, l1, x0, w0, acc_mid, block, 128, 144, 4, 64)
                elif live <= PLAN_MEDIUM_MAX:
                    cube(x, gate, partials, l1, x0, w0_wide, acc, block, 128, 288, 4, 32)
                elif live <= PLAN_SPLIT2_MAX:
                    cube(x, gate, gm2, l1, x0, w0, acc_narrow, block, 256, 192, 2, 64)
                elif live <= PLAN_SINGLE_SPLIT_MAX:
                    cube(x, gate, gm1, l1, x0, w0_wide, acc, block, 192, 288, 1, 32)
                else:
                    cube(x, gate, gm1, l1, x0, w0, acc_narrow, block, 256, 192, 1, 64)
            with T.Vector(2) as sid:
                emit_vector_dispatch(
                    live,
                    partials,
                    gm1,
                    gm2,
                    part_ub,
                    ub2,
                    ub4,
                    bias,
                    mask,
                    ids,
                    weights,
                    scale,
                    bias_ub,
                    mask_ub,
                    ranks,
                    ids_ub,
                    words,
                    weights_ub,
                    block,
                    sid,
                )

    pass_configs = {
        tilelang.PassConfigKey.TL_ENABLE_AUTO_SCHEDULE: False,
    }
    if hasattr(tilelang.PassConfigKey, "TL_ENABLE_ASCEND_REPLICATE_ARGS"):
        pass_configs[tilelang.PassConfigKey.TL_ENABLE_ASCEND_REPLICATE_ARGS] = True
    compiled = tilelang.compile(
        mega_gate_prefill,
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


