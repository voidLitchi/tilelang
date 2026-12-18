#!/usr/bin/env python3
"""Instruction-unit-level get_sys_cnt() timeline reconstructor for Stage 4 Mega-MoE (v2).

Reconstructs from 64-rank HBM binary dumps (`rank_*_prof.bin`):
  1. Per-role & per-instruction-unit cycle/us breakdown (compute DMA, compute Cube/Vec,
     cross-core sync waits, comm waits, comm DMA, final reduce, cleanup, residual bubbles).
  2. Cross-rank communication latency using the simultaneous-start assumption:
       latency = (B_recv - B_t0) - (A_send - A_t0)
     for:
       - Dispatch metadata observe (AIV0 MetaDone on src_rank -> AIV1 DispMetaObserved on dst_rank)
       - Dispatch payload UBMEM pull (AIV1 DispGm2Ub / DispUb2Gm per row)
       - Combine token all-route latency & critical-path (last-sender) latency
         (AIV1 CombSend on src_rank -> AIV0/AIV1 CombineRecvTokenStart/Done on dst_rank)
  3. Residual bubble attribution by exact transition (`prev_unit -> next_unit`) per role
     (AIC, AIV0, AIV1 separately) so compute and comm bubbles are directly actionable.
  4. Interactive Perfetto / `chrome://tracing` JSON timeline (`chrome_trace_r0_slowest.json`)
     for Rank 0 + Slowest Rank + Fastest Rank (configurable via `--trace-ranks`).
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import json
import math
from pathlib import Path
import re
import struct
from typing import Any

MAGIC = 0x544C5052
SUPPORTED_VERSIONS = (2, 3, 4)
ROLE_NAMES = {0: "AIC", 1: "AIV0", 2: "AIV1"}
HEADER_FMT = "<32I"
DESC_FMT = "<QIIIIQ"
EVENT_FMT_V2 = "<QIIII"
EVENT_FMT_V3 = "<QQ"

# Tag ID -> symbolic name (matches standalone_ops/mega_moe_stage4_prof.hpp v2)
TAG_NAMES: dict[int, str] = {
    1: "INIT_DONE",
    # AIC
    10: "AIC_WAIT_META_BEGIN",
    11: "AIC_WAIT_META_END",
    12: "AIC_TASK_BEGIN",
    13: "AIC_TASK_END",
    14: "AIC_WAIT_INPUT_BEGIN",
    15: "AIC_WAIT_INPUT_END",
    16: "AIC_WAIT_OUTPUT_BEGIN",
    17: "AIC_WAIT_OUTPUT_END",
    18: "AIC_L1_HANDOFF",
    20: "AIC_COPY_SH_B_BEGIN",
    21: "AIC_COPY_SH_B_END",
    22: "AIC_COPY_SF_BEGIN",
    23: "AIC_COPY_SF_END",
    24: "AIC_COPY_A_BEGIN",
    25: "AIC_COPY_A_END",
    26: "AIC_WAIT_L1B_BEGIN",
    27: "AIC_WAIT_L1B_END",
    28: "AIC_LOAD_L0A_BEGIN",
    29: "AIC_LOAD_L0A_END",
    30: "AIC_MAD_N0_BEGIN",
    31: "AIC_MAD_N0_END",
    32: "AIC_MAD_N1_BEGIN",
    33: "AIC_MAD_N1_END",
    34: "AIC_STORE_L0C_BEGIN",
    35: "AIC_STORE_L0C_END",
    36: "AIC_CLEANUP_WAIT_READY_BEGIN",
    37: "AIC_CLEANUP_WAIT_READY_END",
    38: "AIC_CLEANUP_INTERSYNC_BEGIN",
    39: "AIC_CLEANUP_INTERSYNC_END",
    40: "AIC_CLEANUP_ZERO_BEGIN",
    41: "AIC_CLEANUP_ZERO_END",
    # AIV0
    50: "AIV0_META_BEGIN",
    51: "AIV0_META_DONE",
    52: "AIV0_TASK_BEGIN",
    53: "AIV0_TASK_END",
    54: "AIV0_FP4_GM2UB_BEGIN",
    55: "AIV0_FP4_GM2UB_END",
    56: "AIV0_FP4_DEQUANT_BEGIN",
    57: "AIV0_FP4_DEQUANT_END",
    58: "AIV0_WAIT_L1B_EMPTY_BEGIN",
    59: "AIV0_WAIT_L1B_EMPTY_END",
    60: "AIV0_NZ_UB2L1_BEGIN",
    61: "AIV0_NZ_UB2L1_END",
    62: "AIV0_FINAL_REDUCE_BEGIN",
    63: "AIV0_FINAL_REDUCE_END",
    # AIV1
    70: "AIV1_INIT_DONE",
    72: "AIV1_EPI_SWIGLU_BEGIN",
    73: "AIV1_EPI_SWIGLU_END",
    74: "AIV1_EPI_FINISH_BEGIN",
    75: "AIV1_EPI_FINISH_END",
    76: "AIV1_EPI_L2_PUBLISH",
    80: "AIV1_DISP_WAIT_META_BEGIN",
    81: "AIV1_DISP_WAIT_META_END",
    82: "AIV1_DISP_META_OBSERVED",
    83: "AIV1_DISP_GM2UB_BEGIN",
    84: "AIV1_DISP_GM2UB_END",
    85: "AIV1_DISP_UB2GM_BEGIN",
    86: "AIV1_DISP_UB2GM_END",
    87: "AIV1_DISP_PUBLISH_BLK_BEGIN",
    88: "AIV1_DISP_PUBLISH_BLK_END",
    90: "AIV1_COMB_SEND",
    91: "AIV1_COMB_URMA_WQE_BEGIN",
    92: "AIV1_COMB_URMA_WQE_END",
    93: "AIV1_COMB_URMA_SUBMIT_BEGIN",
    94: "AIV1_COMB_URMA_SUBMIT_END",
    95: "AIV1_COMB_URMA_RETIRE_BEGIN",
    96: "AIV1_COMB_URMA_RETIRE_END",
    97: "AIV1_COMB_MTE_PUSH_BEGIN",
    98: "AIV1_COMB_MTE_PUSH_END",
    99: "AIV1_COMB_SEND_BLOCK",
    100: "AIV1_COMB_FINAL_SUBMIT_BEGIN",
    101: "AIV1_COMB_FINAL_SUBMIT_END",
    102: "AIV1_FINAL_REDUCE_BEGIN",
    103: "AIV1_FINAL_REDUCE_END",
    # Shared Final Reduce (AIV0 + AIV1)
    110: "RED_SENTINEL_RESET_BEGIN",
    111: "RED_SENTINEL_RESET_END",
    112: "RED_WAIT_SHARED_BEGIN",
    113: "RED_WAIT_SHARED_END",
    114: "RED_TOKEN_GM2UB_BEGIN",
    115: "RED_TOKEN_GM2UB_END",
    116: "RED_TOKEN_VEC_RMS_BEGIN",
    117: "RED_TOKEN_VEC_RMS_END",
    118: "RED_TOKEN_UB2GM_BEGIN",
    119: "RED_TOKEN_UB2GM_END",
    120: "COMBINE_RECV_TOKEN_START",
    121: "COMBINE_RECV_TOKEN_DONE",
    # v4: AIV1 coalesced waits + V4 opt + Selective Dispatch URMA
    122: "AIV1_IDLE_WAIT_BEGIN",
    123: "AIV1_IDLE_WAIT_END",
    124: "AIV1_DISP_URMA_LAUNCH_BEGIN",
    125: "AIV1_DISP_URMA_LAUNCH_END",
    126: "AIV1_DISP_URMA_WAIT_SENT_BEGIN",
    127: "AIV1_DISP_URMA_WAIT_SENT_END",
    128: "AIV1_DISP_URMA_READ_BEGIN",
    129: "AIV1_DISP_URMA_READ_END",
    130: "AIV1_DISP_RESET_BANK_BEGIN",
    131: "AIV1_DISP_RESET_BANK_END",
    132: "AIV1_DISP_DEFER_ROUTE_BEGIN",
    133: "AIV1_DISP_DEFER_ROUTE_END",
    134: "AIV1_EPI_WAIT_L2_BEGIN",
    135: "AIV1_EPI_WAIT_L2_END",
    136: "RED_PREREDUCE_BEGIN",
    137: "RED_PREREDUCE_END",
    138: "RED_WAIT_ROUTED_BEGIN",
    139: "RED_WAIT_ROUTED_END",
    140: "RED_WAIT_DRAIN_BEGIN",
    141: "RED_WAIT_DRAIN_END",
    142: "RED_PRELOAD_ROUTED_BEGIN",
    143: "RED_PRELOAD_ROUTED_END",
}

# Paired instruction units: (begin_tag, end_tag, unit_name, category, is_wrapper)
# Non-wrapper (leaf) units partition each core's active execution without double-counting.
# Categories:
#   compute_cube, compute_vec, compute_dma, comm_dma, comm_wait, sync_wait,
#   reduce_dma, reduce_vec, reduce_comm, meta, init, cleanup, tail_sync, wrapper
UNIT_SPECS: list[tuple[int, int, str, str, bool]] = [
    # AIC wrappers & leaf units
    (12, 13, "aic_task_wrap", "wrapper", True),
    (10, 11, "aic_wait_meta", "comm_wait", False),
    (14, 15, "aic_wait_input", "comm_wait", False),
    (16, 17, "aic_wait_output", "comm_wait", False),
    (20, 21, "aic_copy_sh_b", "compute_dma", False),
    (22, 23, "aic_copy_sf", "compute_dma", False),
    (24, 25, "aic_copy_a_sfa", "compute_dma", False),
    (26, 27, "aic_wait_l1b", "sync_wait", False),
    (28, 29, "aic_load_l0a", "compute_dma", False),
    (30, 31, "aic_mad_n0", "compute_cube", False),
    (32, 33, "aic_mad_n1", "compute_cube", False),
    (34, 35, "aic_store_l0c", "compute_dma", False),
    (36, 37, "aic_cleanup_wait_ready", "tail_sync", False),
    (38, 39, "aic_cleanup_intersync", "tail_sync", False),
    (40, 41, "aic_cleanup_zero", "cleanup", False),
    # AIV0 wrappers & leaf units
    (52, 53, "aiv0_task_wrap", "wrapper", True),
    (62, 63, "aiv0_final_reduce_wrap", "wrapper", True),
    (50, 51, "aiv0_meta_build", "meta", False),
    (54, 55, "aiv0_fp4_gm2ub", "compute_dma", False),
    (56, 57, "aiv0_fp4_dequant", "compute_vec", False),
    (58, 59, "aiv0_wait_l1b_empty", "sync_wait", False),
    (60, 61, "aiv0_nz_ub2l1", "compute_dma", False),
    # AIV1 wrappers & leaf units
    (102, 103, "aiv1_final_reduce_wrap", "wrapper", True),
    (72, 73, "aiv1_epi_swiglu_quant", "compute_vec", False),
    (74, 75, "aiv1_epi_finish_mte3", "compute_dma", False),
    (80, 81, "aiv1_disp_wait_meta", "comm_wait", False),
    (83, 84, "aiv1_disp_gm2ub", "comm_dma", False),
    (85, 86, "aiv1_disp_ub2gm", "comm_dma", False),
    (87, 88, "aiv1_disp_publish_blk", "comm_dma", False),
    (91, 92, "aiv1_comb_urma_wqe", "comm_dma", False),
    (93, 94, "aiv1_comb_urma_submit", "comm_dma", False),
    (95, 96, "aiv1_comb_urma_retire", "comm_wait", False),
    (97, 98, "aiv1_comb_mte_push", "comm_dma", False),
    (100, 101, "aiv1_comb_final_submit", "comm_dma", False),
    # Shared Final Reduce leaf units (AIV0 + AIV1)
    (110, 111, "red_sentinel_reset", "reduce_comm", False),
    (112, 113, "red_wait_shared", "comm_wait", False),
    (114, 115, "red_token_gm2ub", "reduce_dma", False),
    (116, 117, "red_token_vec_rms", "reduce_vec", False),
    (118, 119, "red_token_ub2gm", "reduce_dma", False),
    # v4 AIV1 & V4-reduce leaf units
    (122, 123, "aiv1_idle_wait", "sync_wait", False),
    (124, 125, "aiv1_disp_urma_launch", "comm_dma", False),
    (126, 127, "aiv1_disp_urma_wait_sent", "comm_wait", False),
    (128, 129, "aiv1_disp_urma_read", "comm_dma", False),
    (130, 131, "aiv1_disp_reset_bank", "cleanup", False),
    (132, 133, "aiv1_disp_defer_route", "comm_dma", False),
    (134, 135, "aiv1_epi_wait_l2", "sync_wait", False),
    (136, 137, "red_prereduce", "reduce_vec", False),
    (138, 139, "red_wait_routed", "comm_wait", False),
    (140, 141, "red_wait_drain", "tail_sync", False),
    (142, 143, "red_preload_routed", "reduce_dma", False),
]

BEGIN_TO_SPEC = {b: (e, name, cat, is_wrap) for (b, e, name, cat, is_wrap) in UNIT_SPECS}
END_TO_SPEC = {e: (b, name, cat, is_wrap) for (b, e, name, cat, is_wrap) in UNIT_SPECS}
UNIT_CATEGORY = {name: cat for (_, _, name, cat, _) in UNIT_SPECS}
UNIT_CATEGORY["aiv1_init"] = "init"
UNIT_CATEGORY["aic_init"] = "init"


def decode_aiv1_wait_name(mask: int) -> tuple[str, str]:
    """Decode AIV1 idle wait reason bitmask into (unit_name, category)."""
    parts = []
    if mask & (1 << 0):
        parts.append("meta")
    if mask & (1 << 1):
        parts.append("disp")
    if mask & (1 << 2):
        parts.append("epi_l1")
    if mask & (1 << 3):
        parts.append("epi_l2")
    if mask & (1 << 4):
        parts.append("comb_l2")
    label = "+".join(parts) if parts else f"mask{mask}"
    cat = "comm_wait" if (mask & ((1 << 0) | (1 << 1) | (1 << 4))) else "sync_wait"
    return f"aiv1_idle[{label}]", cat

# Rollup groups for high-level per-role summary
COMPUTE_CATS = {"compute_cube", "compute_vec", "compute_dma", "reduce_dma", "reduce_vec", "meta"}
COMM_DMA_CATS = {"comm_dma", "reduce_comm"}
COMM_WAIT_CATS = {"comm_wait"}
SYNC_WAIT_CATS = {"sync_wait", "tail_sync"}
OVERHEAD_CATS = {"init", "cleanup"}


def parse_rank_id(path: Path) -> int:
    m = re.search(r"rank[_-]?(\d+)", path.name)
    if not m:
        raise ValueError(f"Cannot infer rank id from filename: {path.name}")
    return int(m.group(1))


def load_rank_dump(path: Path) -> dict[str, Any]:
    raw = path.read_bytes()
    if len(raw) < 128:
        raise ValueError(f"{path}: file too small ({len(raw)} bytes)")
    hdr = struct.unpack_from(HEADER_FMT, raw, 0)
    if hdr[0] != MAGIC:
        raise ValueError(f"{path}: bad magic 0x{hdr[0]:08x}, expected 0x{MAGIC:08x}")
    version = hdr[1]
    if version not in SUPPORTED_VERSIONS:
        raise ValueError(f"{path}: unexpected version {version}, expected one of {SUPPORTED_VERSIONS}")

    num_roles = hdr[2]
    num_blocks = hdr[3]
    max_events = hdr[4]
    event_bytes = hdr[5]
    clock_mhz = hdr[6] or 1000
    flags = hdr[7]
    sync_mode = hdr[19]
    config = {
        "num_ranks": hdr[8],
        "num_experts": hdr[9],
        "num_shared_experts": hdr[10],
        "num_max_tokens": hdr[11],
        "num_topk": hdr[12],
        "hidden": hdr[13],
        "intermediate": hdr[14],
        "low_latency": bool(flags & (1 << 0)),
        "use_sentinel": bool(flags & (1 << 1)),
        "combine_urma": bool(flags & (1 << 2)),
        "has_rms_norm": bool(flags & (1 << 3)),
        "sglang_shared": bool(flags & (1 << 4)),
        "soft_clamp": bool(flags & (1 << 5)),
        "sync_mode": int(sync_mode),
        "dispatch_urma": bool(flags & (1 << 7)),
        "opt_meta": bool(flags & (1 << 8)),
        "opt_disp": bool(flags & (1 << 9)),
        "opt_aiv0_prereduce": bool(flags & (1 << 10)),
        "dispatch_urma_experts": int(hdr[20]) if version >= 4 else 0,
    }

    desc_base = 128
    desc_bytes = 32
    events_base = desc_base + num_roles * num_blocks * desc_bytes
    ev_unpack_v2 = struct.Struct(EVENT_FMT_V2).unpack_from
    ev_unpack_v3 = struct.Struct(EVENT_FMT_V3).unpack_from

    cores: list[dict[str, Any]] = []
    for role in range(num_roles):
        for core in range(num_blocks):
            idx = role * num_blocks + core
            t0, count, overflow, d_role, d_core, t_end = struct.unpack_from(
                DESC_FMT, raw, desc_base + idx * desc_bytes
            )
            valid_count = min(count, max_events)
            base_off = events_base + idx * max_events * event_bytes
            events: list[tuple[int, int, int, int, int]] = []
            if version >= 3:
                for i in range(valid_count):
                    ts, packed = ev_unpack_v3(raw, base_off + i * event_bytes)
                    rel = ts - t0 if ts >= t0 else 0
                    tag = packed & 0xFF
                    a0 = (packed >> 8) & 0xFFFF
                    a1 = (packed >> 24) & 0xFFFFFF
                    a2 = (packed >> 48) & 0xFFFF
                    events.append((rel, tag, a0, a1, a2))
            else:
                for i in range(valid_count):
                    ts, tag, a0, a1, a2 = ev_unpack_v2(raw, base_off + i * event_bytes)
                    rel = ts - t0 if ts >= t0 else 0
                    events.append((rel, tag, a0, a1, a2))
            dur = (t_end - t0) if (t_end >= t0 and t0 > 0) else (events[-1][0] if events else 0)
            cores.append(
                {
                    "role": role,
                    "role_name": ROLE_NAMES.get(role, f"R{role}"),
                    "core": core,
                    "t0": t0,
                    "t_end": t_end,
                    "duration": dur,
                    "count": count,
                    "overflow": overflow,
                    "events": events,
                }
            )

    return {
        "rank": parse_rank_id(path),
        "path": str(path),
        "version": version,
        "clock_mhz": clock_mhz,
        "num_roles": num_roles,
        "num_blocks": num_blocks,
        "max_events": max_events,
        "config": config,
        "cores": cores,
    }


def summarize_samples(vals: list[float], clock_mhz: float) -> dict[str, Any]:
    if not vals:
        return {"count": 0}
    s = sorted(vals)
    n = len(s)

    def pct(p: float) -> float:
        pos = min(n - 1, max(0, int(round((n - 1) * p))))
        return s[pos]

    mean_cyc = sum(s) / n
    return {
        "count": n,
        "min_us": s[0] / clock_mhz,
        "p50_us": pct(0.50) / clock_mhz,
        "mean_us": mean_cyc / clock_mhz,
        "p90_us": pct(0.90) / clock_mhz,
        "p99_us": pct(0.99) / clock_mhz,
        "max_us": s[-1] / clock_mhz,
    }


def merge_intervals(intervals: list[tuple[int, int, str]]) -> tuple[int, list[tuple[int, int, str, str]]]:
    """Return (covered_cycles, [(gap_start, gap_end, prev_unit, next_unit), ...])."""
    if not intervals:
        return 0, []
    ordered = sorted(intervals, key=lambda x: (x[0], x[1]))
    covered = 0
    gaps: list[tuple[int, int, str, str]] = []
    cur_s, cur_e, cur_name = ordered[0]
    if cur_s > 0:
        gaps.append((0, cur_s, "START", cur_name))
    for s, e, name in ordered[1:]:
        if s > cur_e:
            covered += cur_e - cur_s
            gaps.append((cur_e, s, cur_name, name))
            cur_s, cur_e, cur_name = s, e, name
        elif e > cur_e:
            cur_e = e
            cur_name = name
    covered += cur_e - cur_s
    return covered, gaps


def reconstruct_core_units(core_rec: dict[str, Any]) -> dict[str, Any]:
    """Pair Begin/End tags into leaf & wrapper intervals and extract comm timestamps."""
    role = core_rec["role"]
    dur = core_rec["duration"]
    open_stacks: dict[int, list[tuple[int, int, int, int]]] = defaultdict(list)

    leaf_spans: list[tuple[int, int, str, str, int, int, int]] = []
    wrap_spans: list[tuple[int, int, str, str, int, int, int]] = []
    unmatched = 0

    for rel, tag, a0, a1, a2 in core_rec["events"]:
        if tag == 1 and role == 0:
            # AIC init: [0, kEvInitDone]
            leaf_spans.append((0, rel, "aic_init", "init", a0, a1, a2))
        elif tag == 70 and role == 2:
            # AIV1 init: [0, kEvAiv1InitDone]
            leaf_spans.append((0, rel, "aiv1_init", "init", a0, a1, a2))
        elif tag in BEGIN_TO_SPEC:
            open_stacks[tag].append((rel, a0, a1, a2))
        elif tag in END_TO_SPEC:
            b_tag, name, cat, is_wrap = END_TO_SPEC[tag]
            stack = open_stacks.get(b_tag)
            if stack:
                s_rel, s_a0, s_a1, s_a2 = stack.pop()
                e_rel = max(rel, s_rel)
                span_name, span_cat = name, cat
                if b_tag == 122:
                    span_name, span_cat = decode_aiv1_wait_name(s_a0)
                    UNIT_CATEGORY.setdefault(span_name, span_cat)
                    s_a2 = a1  # spin iterations from End event
                elif b_tag in (112, 138, 140) and a1 > 0:
                    s_a2 = a1  # spin iterations from End event
                span = (s_rel, e_rel, span_name, span_cat, s_a0, s_a1, s_a2)
                if is_wrap:
                    wrap_spans.append(span)
                else:
                    leaf_spans.append(span)
            else:
                unmatched += 1

    # Close any still-open intervals at dur (defensive)
    for b_tag, stack in open_stacks.items():
        if not stack:
            continue
        _, name, cat, is_wrap = BEGIN_TO_SPEC[b_tag]
        for s_rel, s_a0, s_a1, s_a2 in stack:
            unmatched += 1
            span = (s_rel, max(dur, s_rel), name, cat, s_a0, s_a1, s_a2)
            if is_wrap:
                wrap_spans.append(span)
            else:
                leaf_spans.append(span)

    # Per-unit and per-category sums on this core
    unit_totals: dict[str, int] = defaultdict(int)
    unit_counts: dict[str, int] = defaultdict(int)
    cat_totals: dict[str, int] = defaultdict(int)
    for s, e, name, cat, *_ in leaf_spans:
        dt = e - s
        unit_totals[name] += dt
        unit_counts[name] += 1
        cat_totals[cat] += dt

    wrap_totals: dict[str, int] = defaultdict(int)
    wrap_counts: dict[str, int] = defaultdict(int)
    task_wraps: list[tuple[int, int, str]] = []
    for s, e, name, _cat, *_ in wrap_spans:
        wrap_totals[name] += e - s
        wrap_counts[name] += 1
        if name in ("aic_task_wrap", "aiv0_task_wrap"):
            task_wraps.append((s, e, name))

    # For sampled K-loop: unsampled tasks still execute compute inside aic_task_wrap / aiv0_task_wrap.
    # Compute accurate active coverage by including task_wraps alongside leaf_spans, and derive
    # task-level compute = task_wrap_dur - (comm_wait + sync_wait inside task_wraps).
    if task_wraps:
        task_covered, _ = merge_intervals(task_wraps)
        inner_waits: list[tuple[int, int, str]] = []
        for s, e, name, cat, *_ in leaf_spans:
            if cat in COMM_WAIT_CATS or cat in SYNC_WAIT_CATS:
                # Clip to any containing task_wrap
                for ws, we, _ in task_wraps:
                    ov_s = max(s, ws)
                    ov_e = min(e, we)
                    if ov_e > ov_s:
                        inner_waits.append((ov_s, ov_e, name))
        inner_wait_cyc, _ = merge_intervals(inner_waits)
        non_task_compute_cyc = 0
        for s, e, name, cat, *_ in leaf_spans:
            if cat in COMPUTE_CATS and not any(ws <= s and e <= we for ws, we, _ in task_wraps):
                non_task_compute_cyc += e - s
        effective_compute_cyc = max(0, task_covered - inner_wait_cyc) + non_task_compute_cyc
    else:
        effective_compute_cyc = sum(cat_totals[c] for c in COMPUTE_CATS)

    active_intervals = [(s, e, name) for (s, e, name, *_rest) in leaf_spans] + task_wraps
    covered, gaps = merge_intervals(active_intervals)
    if active_intervals:
        last_item = max(active_intervals, key=lambda x: x[1])
        if dur > last_item[1]:
            gaps.append((last_item[1], dur, last_item[2], "END"))
    elif dur > 0:
        gaps.append((0, dur, "START", "END"))

    idle_cycles = max(0, dur - covered)
    return {
        "leaf_spans": leaf_spans,
        "wrap_spans": wrap_spans,
        "unit_totals": unit_totals,
        "unit_counts": unit_counts,
        "cat_totals": cat_totals,
        "effective_compute_cyc": effective_compute_cyc,
        "wrap_totals": wrap_totals,
        "wrap_counts": wrap_counts,
        "covered": covered,
        "idle": idle_cycles,
        "gaps": gaps,
        "unmatched": unmatched,
    }


def export_chrome_trace(
    selected_ranks: list[int],
    dumps_by_rank: dict[int, dict[str, Any]],
    recon_by_rank_core: dict[tuple[int, int, int], dict[str, Any]],
    clock_mhz: float,
    out_path: Path,
    rank_labels: dict[int, str],
) -> None:
    """Export Perfetto / chrome://tracing JSON for selected ranks (all 96 cores per rank)."""
    trace_events: list[dict[str, Any]] = []
    for pid_idx, rank in enumerate(selected_ranks):
        dump = dumps_by_rank[rank]
        pid = rank
        label = rank_labels.get(rank, f"Rank {rank:02d}")
        trace_events.append(
            {
                "name": "process_name",
                "ph": "M",
                "pid": pid,
                "args": {"name": label},
            }
        )
        trace_events.append(
            {
                "name": "process_sort_index",
                "ph": "M",
                "pid": pid,
                "args": {"sort_index": pid_idx},
            }
        )
        for core_rec in dump["cores"]:
            role = core_rec["role"]
            core = core_rec["core"]
            tid = role * 100 + core
            tname = f"{core_rec['role_name']} c{core:02d}"
            trace_events.append(
                {
                    "name": "thread_name",
                    "ph": "M",
                    "pid": pid,
                    "tid": tid,
                    "args": {"name": tname},
                }
            )
            trace_events.append(
                {
                    "name": "thread_sort_index",
                    "ph": "M",
                    "pid": pid,
                    "tid": tid,
                    "args": {"sort_index": tid},
                }
            )
            rec = recon_by_rank_core[(rank, role, core)]
            for s, e, name, cat, a0, a1, a2 in rec["wrap_spans"]:
                dt = max(1, e - s)
                trace_events.append(
                    {
                        "name": name,
                        "cat": cat,
                        "ph": "X",
                        "pid": pid,
                        "tid": tid,
                        "ts": round(s / clock_mhz, 3),
                        "dur": round(dt / clock_mhz, 3),
                        "args": {"a0": a0, "a1": a1, "a2": a2, "cyc": e - s},
                    }
                )
            for s, e, name, cat, a0, a1, a2 in rec["leaf_spans"]:
                dt = max(1, e - s)
                trace_events.append(
                    {
                        "name": name,
                        "cat": cat,
                        "ph": "X",
                        "pid": pid,
                        "tid": tid,
                        "ts": round(s / clock_mhz, 3),
                        "dur": round(dt / clock_mhz, 3),
                        "args": {"a0": a0, "a1": a1, "a2": a2, "cyc": e - s},
                    }
                )
    out_path.write_text(json.dumps({"traceEvents": trace_events, "displayTimeUnit": "ns"}), encoding="utf-8")


def analyze(
    in_dir: Path,
    out_dir: Path,
    clock_mhz_override: float | None = None,
    write_events_csv: bool = False,
    trace_ranks_arg: str = "auto",
) -> dict[str, Any]:
    files = sorted(in_dir.glob("rank_*_prof.bin"), key=parse_rank_id)
    if not files:
        raise FileNotFoundError(f"No rank_*_prof.bin files found in {in_dir}")

    dumps = [load_rank_dump(f) for f in files]
    dumps_by_rank = {d["rank"]: d for d in dumps}
    ref = dumps[0]
    clock_mhz = float(clock_mhz_override if clock_mhz_override is not None else ref["clock_mhz"])
    cfg = ref["config"]
    num_max_tokens = int(cfg["num_max_tokens"])

    out_dir.mkdir(parents=True, exist_ok=True)

    # Aggregation containers
    role_core_rows: list[dict[str, Any]] = []
    role_stats: dict[str, dict[str, Any]] = {
        r: {
            "cores": 0,
            "duration": 0,
            "compute": 0,
            "comm_dma": 0,
            "comm_wait": 0,
            "sync_wait": 0,
            "overhead": 0,
            "idle": 0,
            "overflow_cores": 0,
            "overflow_events": 0,
            "unmatched_events": 0,
        }
        for r in ROLE_NAMES.values()
    }

    # Per (role_name, unit_name) metrics across all cores & all calls
    unit_core_sum: dict[tuple[str, str], int] = defaultdict(int)
    unit_call_samples: dict[tuple[str, str], list[int]] = defaultdict(list)
    wrap_core_sum: dict[tuple[str, str], int] = defaultdict(int)
    wrap_call_samples: dict[tuple[str, str], list[int]] = defaultdict(list)

    # Bubbles: per-role individual & transition aggregates
    bubbles_by_role: dict[str, list[tuple[int, int, int, int, int, str, str]]] = defaultdict(list)
    trans_bubbles: dict[tuple[str, str, str], list[int]] = defaultdict(list)

    # Per-rank makespan summary
    rank_makespan: dict[int, dict[str, float]] = {}

    # Cross-rank comm pairing maps
    # 1. Dispatch metadata: src_rank AIV0 MetaDone (tag 51) -> dst_rank AIV1 DispMetaObserved (tag 82, a0=src_rank)
    aiv0_meta_done_by_rank: dict[int, list[int]] = defaultdict(list)
    disp_meta_obs_events: list[tuple[int, int, int]] = []  # (src_rank, dst_rank, dst_rel)
    disp_gm2ub_samples: list[int] = []
    disp_ub2gm_samples: list[int] = []

    # 2. Combine: src AIV1 CombSend (tag 90: a0=dst_rank, a1=combine_m_idx) -> dst CombineRecvTokenStart/Done (120/121: a0=tok)
    comb_sends_by_dst_tok: dict[tuple[int, int], list[int]] = defaultdict(list)
    comb_recv_start: dict[tuple[int, int], int] = {}
    comb_recv_done: dict[tuple[int, int], int] = {}

    recon_by_rank_core: dict[tuple[int, int, int], dict[str, Any]] = {}

    events_writer = None
    events_fh = None
    if write_events_csv:
        events_fh = (out_dir / "events.csv").open("w", newline="", encoding="utf-8")
        events_writer = csv.writer(events_fh)
        events_writer.writerow(["rank", "role", "core", "rel_cyc", "rel_us", "tag_id", "tag_name", "a0", "a1", "a2"])

    try:
        for dump in dumps:
            rank = dump["rank"]
            r_aic_max = 0
            r_aiv0_max = 0
            r_aiv1_max = 0
            for core_rec in dump["cores"]:
                role = core_rec["role"]
                role_name = core_rec["role_name"]
                core = core_rec["core"]
                dur = core_rec["duration"]

                if role == 0:
                    r_aic_max = max(r_aic_max, dur)
                elif role == 1:
                    r_aiv0_max = max(r_aiv0_max, dur)
                elif role == 2:
                    r_aiv1_max = max(r_aiv1_max, dur)

                recon = reconstruct_core_units(core_rec)
                recon_by_rank_core[(rank, role, core)] = recon

                # Collect per-call samples for leaf & wrapper units
                for s, e, name, _cat, *_ in recon["leaf_spans"]:
                    dt = e - s
                    unit_core_sum[(role_name, name)] += dt
                    unit_call_samples[(role_name, name)].append(dt)
                    if name == "aiv1_disp_gm2ub":
                        disp_gm2ub_samples.append(dt)
                    elif name == "aiv1_disp_ub2gm":
                        disp_ub2gm_samples.append(dt)
                for s, e, name, _cat, *_ in recon["wrap_spans"]:
                    dt = e - s
                    wrap_core_sum[(role_name, name)] += dt
                    wrap_call_samples[(role_name, name)].append(dt)

                # Extract point events for cross-rank comm pairing + optional CSV
                for rel, tag, a0, a1, a2 in core_rec["events"]:
                    if events_writer is not None:
                        events_writer.writerow(
                            [rank, role_name, core, rel, f"{rel / clock_mhz:.3f}", tag, TAG_NAMES.get(tag, str(tag)), a0, a1, a2]
                        )
                    if tag == 51:
                        aiv0_meta_done_by_rank[rank].append(rel)
                    elif tag == 82:
                        disp_meta_obs_events.append((a0, rank, rel))
                    elif tag == 90:
                        tok_idx = a1 % num_max_tokens if num_max_tokens > 0 else a1
                        comb_sends_by_dst_tok[(a0, tok_idx)].append(rel)
                    elif tag == 120:
                        key = (rank, a0)
                        prev = comb_recv_start.get(key)
                        if prev is None or rel < prev:
                            comb_recv_start[key] = rel
                    elif tag == 121:
                        key = (rank, a0)
                        prev = comb_recv_done.get(key)
                        if prev is None or rel > prev:
                            comb_recv_done[key] = rel

                # Category rollups
                ct = recon["cat_totals"]
                compute_cyc = recon["effective_compute_cyc"]
                comm_dma_cyc = sum(ct[c] for c in COMM_DMA_CATS)
                comm_wait_cyc = sum(ct[c] for c in COMM_WAIT_CATS)
                sync_wait_cyc = sum(ct[c] for c in SYNC_WAIT_CATS)
                overhead_cyc = sum(ct[c] for c in OVERHEAD_CATS)
                idle_cyc = recon["idle"]

                rs = role_stats[role_name]
                rs["cores"] += 1
                rs["duration"] += dur
                rs["compute"] += compute_cyc
                rs["comm_dma"] += comm_dma_cyc
                rs["comm_wait"] += comm_wait_cyc
                rs["sync_wait"] += sync_wait_cyc
                rs["overhead"] += overhead_cyc
                rs["idle"] += idle_cyc
                if core_rec["overflow"] > 0:
                    rs["overflow_cores"] += 1
                    rs["overflow_events"] += core_rec["overflow"]
                rs["unmatched_events"] += recon["unmatched"]

                # Record gaps / bubbles
                for gs, ge, prev_u, next_u in recon["gaps"]:
                    gdt = ge - gs
                    if gdt > 0:
                        bubbles_by_role[role_name].append((gdt, rank, core, gs, ge, prev_u, next_u))
                        trans_bubbles[(role_name, prev_u, next_u)].append(gdt)

                role_core_rows.append(
                    {
                        "rank": rank,
                        "role": role_name,
                        "core": core,
                        "duration_us": dur / clock_mhz,
                        "compute_us": compute_cyc / clock_mhz,
                        "comm_dma_us": comm_dma_cyc / clock_mhz,
                        "comm_wait_us": comm_wait_cyc / clock_mhz,
                        "sync_wait_us": sync_wait_cyc / clock_mhz,
                        "overhead_us": overhead_cyc / clock_mhz,
                        "idle_us": idle_cyc / clock_mhz,
                        "events": core_rec["count"],
                        "overflow": core_rec["overflow"],
                    }
                )

            rank_makespan[rank] = {
                "aic_max_us": r_aic_max / clock_mhz,
                "aiv0_max_us": r_aiv0_max / clock_mhz,
                "aiv1_max_us": r_aiv1_max / clock_mhz,
                "overall_us": max(r_aic_max, r_aiv0_max, r_aiv1_max) / clock_mhz,
            }
    finally:
        if events_fh is not None:
            events_fh.close()

    # Cross-rank communication latency computations
    # 1) Dispatch metadata latency: (B_obs - B_t0) - (A_meta_done_med - A_t0)
    src_meta_done_med: dict[int, float] = {}
    for rk, vals in aiv0_meta_done_by_rank.items():
        sv = sorted(vals)
        src_meta_done_med[rk] = float(sv[len(sv) // 2])

    disp_meta_lat: list[float] = []
    for src_rk, _dst_rk, dst_rel in disp_meta_obs_events:
        if src_rk in src_meta_done_med:
            disp_meta_lat.append(float(dst_rel) - src_meta_done_med[src_rk])

    # 2) Combine latency: all-route & critical-path (last sender per token)
    comb_all_start_lat: list[float] = []
    comb_all_done_lat: list[float] = []
    comb_crit_start_lat: list[float] = []
    comb_crit_done_lat: list[float] = []
    for key, send_list in comb_sends_by_dst_tok.items():
        if not send_list:
            continue
        r_start = comb_recv_start.get(key)
        r_done = comb_recv_done.get(key)
        max_send = max(send_list)
        if r_start is not None:
            comb_crit_start_lat.append(float(r_start - max_send))
            for st in send_list:
                comb_all_start_lat.append(float(r_start - st))
        if r_done is not None:
            comb_crit_done_lat.append(float(r_done - max_send))
            for st in send_list:
                comb_all_done_lat.append(float(r_done - st))

    # Write core_summary.csv
    with (out_dir / "core_summary.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(role_core_rows[0].keys()))
        w.writeheader()
        w.writerows(role_core_rows)

    # Build unit_breakdown rows & write unit_breakdown.csv
    unit_breakdown_rows: list[dict[str, Any]] = []
    for role_name in ("AIC", "AIV0", "AIV1"):
        n_cores = max(1, role_stats[role_name]["cores"])
        role_mean_dur = role_stats[role_name]["duration"] / n_cores
        items = [(u, tot) for (r, u), tot in unit_core_sum.items() if r == role_name]
        items.sort(key=lambda x: x[1], reverse=True)
        for u, tot in items:
            samples = unit_call_samples[(role_name, u)]
            st_s = summarize_samples([float(v) for v in samples], clock_mhz)
            mean_per_core_us = (tot / n_cores) / clock_mhz
            pct_dur = (100.0 * (tot / n_cores) / role_mean_dur) if role_mean_dur > 0 else 0.0
            unit_breakdown_rows.append(
                {
                    "role": role_name,
                    "unit": u,
                    "category": UNIT_CATEGORY.get(u, "other"),
                    "calls_total": len(samples),
                    "calls_per_core": round(len(samples) / n_cores, 2),
                    "mean_per_core_us": round(mean_per_core_us, 3),
                    "pct_of_role_dur": round(pct_dur, 2),
                    "call_p50_us": round(st_s.get("p50_us", 0.0), 3),
                    "call_mean_us": round(st_s.get("mean_us", 0.0), 3),
                    "call_p90_us": round(st_s.get("p90_us", 0.0), 3),
                    "call_max_us": round(st_s.get("max_us", 0.0), 3),
                }
            )
    with (out_dir / "unit_breakdown.csv").open("w", newline="", encoding="utf-8") as fh:
        if unit_breakdown_rows:
            w = csv.DictWriter(fh, fieldnames=list(unit_breakdown_rows[0].keys()))
            w.writeheader()
            w.writerows(unit_breakdown_rows)

    # Build transition bubble summary & write bubbles_by_role.csv
    trans_rows: list[dict[str, Any]] = []
    for (role_name, prev_u, next_u), vals in trans_bubbles.items():
        n_cores = max(1, role_stats[role_name]["cores"])
        tot = sum(vals)
        sv = sorted(vals)
        trans_rows.append(
            {
                "role": role_name,
                "transition": f"{prev_u} -> {next_u}",
                "count": len(vals),
                "mean_per_core_us": round((tot / n_cores) / clock_mhz, 3),
                "p50_us": round(sv[len(sv) // 2] / clock_mhz, 3),
                "p90_us": round(sv[min(len(sv) - 1, int(round((len(sv) - 1) * 0.90)))] / clock_mhz, 3),
                "max_us": round(sv[-1] / clock_mhz, 3),
            }
        )
    trans_rows.sort(key=lambda x: (x["role"], -x["mean_per_core_us"]))
    with (out_dir / "bubbles_by_role.csv").open("w", newline="", encoding="utf-8") as fh:
        if trans_rows:
            w = csv.DictWriter(fh, fieldnames=list(trans_rows[0].keys()))
            w.writeheader()
            w.writerows(trans_rows)

    # Determine slowest & fastest ranks + export Perfetto / Chrome Trace JSON
    ranks_sorted = sorted(rank_makespan.items(), key=lambda kv: kv[1]["overall_us"])
    fastest_rank = ranks_sorted[0][0]
    slowest_rank = ranks_sorted[-1][0]
    median_rank = ranks_sorted[len(ranks_sorted) // 2][0]

    if trace_ranks_arg == "auto":
        sel_ranks: list[int] = []
        for rk in (0, fastest_rank, median_rank, slowest_rank):
            if rk in dumps_by_rank and rk not in sel_ranks:
                sel_ranks.append(rk)
    elif trace_ranks_arg == "none":
        sel_ranks = []
    else:
        sel_ranks = [int(x.strip()) for x in trace_ranks_arg.split(",") if x.strip() and int(x.strip()) in dumps_by_rank]

    rank_labels: dict[int, str] = {}
    for rk in sel_ranks:
        tags = []
        if rk == 0:
            tags.append("Rank0")
        if rk == fastest_rank:
            tags.append("Fastest")
        if rk == median_rank:
            tags.append("Median")
        if rk == slowest_rank:
            tags.append("Slowest")
        tag_str = ",".join(tags) if tags else f"Rank{rk}"
        rank_labels[rk] = f"Rank {rk:02d} ({tag_str}: {rank_makespan[rk]['overall_us']:.1f}us)"

    chrome_trace_path = out_dir / "chrome_trace_r0_slowest.json"
    if sel_ranks:
        export_chrome_trace(sel_ranks, dumps_by_rank, recon_by_rank_core, clock_mhz, chrome_trace_path, rank_labels)

    # Top individual gaps per role
    top_gaps_per_role: dict[str, list[dict[str, Any]]] = {}
    for role_name in ("AIC", "AIV0", "AIV1"):
        glist = sorted(bubbles_by_role[role_name], key=lambda x: x[0], reverse=True)[:15]
        top_gaps_per_role[role_name] = [
            {
                "rank": rk,
                "core": c,
                "start_us": round(gs / clock_mhz, 3),
                "end_us": round(ge / clock_mhz, 3),
                "dur_us": round(gdt / clock_mhz, 3),
                "transition": f"{pu} -> {nu}",
            }
            for (gdt, rk, c, gs, ge, pu, nu) in glist
        ]

    # Compile final summary JSON
    role_summary_json: dict[str, Any] = {}
    for role_name in ("AIC", "AIV0", "AIV1"):
        rs = role_stats[role_name]
        n = max(1, rs["cores"])
        dur_avg = rs["duration"] / n
        role_summary_json[role_name] = {
            "cores": rs["cores"],
            "mean_duration_us": round(dur_avg / clock_mhz, 3),
            "compute_us": round((rs["compute"] / n) / clock_mhz, 3),
            "compute_pct": round(100.0 * (rs["compute"] / n) / dur_avg, 2) if dur_avg else 0.0,
            "comm_dma_us": round((rs["comm_dma"] / n) / clock_mhz, 3),
            "comm_dma_pct": round(100.0 * (rs["comm_dma"] / n) / dur_avg, 2) if dur_avg else 0.0,
            "comm_wait_us": round((rs["comm_wait"] / n) / clock_mhz, 3),
            "comm_wait_pct": round(100.0 * (rs["comm_wait"] / n) / dur_avg, 2) if dur_avg else 0.0,
            "sync_wait_us": round((rs["sync_wait"] / n) / clock_mhz, 3),
            "sync_wait_pct": round(100.0 * (rs["sync_wait"] / n) / dur_avg, 2) if dur_avg else 0.0,
            "overhead_us": round((rs["overhead"] / n) / clock_mhz, 3),
            "idle_bubble_us": round((rs["idle"] / n) / clock_mhz, 3),
            "idle_bubble_pct": round(100.0 * (rs["idle"] / n) / dur_avg, 2) if dur_avg else 0.0,
            "overflow_cores": rs["overflow_cores"],
            "overflow_events": rs["overflow_events"],
            "unmatched_events": rs["unmatched_events"],
        }

    summary = {
        "ranks_loaded": len(dumps),
        "blocks_per_rank": ref["num_blocks"],
        "clock_mhz": clock_mhz,
        "config": cfg,
        "makespan": {
            "fastest_rank": fastest_rank,
            "fastest_us": round(rank_makespan[fastest_rank]["overall_us"], 3),
            "median_rank": median_rank,
            "median_us": round(rank_makespan[median_rank]["overall_us"], 3),
            "slowest_rank": slowest_rank,
            "slowest_us": round(rank_makespan[slowest_rank]["overall_us"], 3),
            "spread_us": round(
                rank_makespan[slowest_rank]["overall_us"] - rank_makespan[fastest_rank]["overall_us"], 3
            ),
            "rank0_us": round(rank_makespan[0]["overall_us"], 3) if 0 in rank_makespan else None,
        },
        "role_summary": role_summary_json,
        "unit_breakdown": unit_breakdown_rows,
        "comm_latency": {
            "dispatch_metadata_observe": summarize_samples(disp_meta_lat, clock_mhz),
            "dispatch_gm2ub_pull_per_call": summarize_samples([float(x) for x in disp_gm2ub_samples], clock_mhz),
            "dispatch_ub2gm_store_per_call": summarize_samples([float(x) for x in disp_ub2gm_samples], clock_mhz),
            "combine_all_routes_to_recv_start": summarize_samples(comb_all_start_lat, clock_mhz),
            "combine_all_routes_to_recv_done": summarize_samples(comb_all_done_lat, clock_mhz),
            "combine_critical_last_sender_to_recv_start": summarize_samples(comb_crit_start_lat, clock_mhz),
            "combine_critical_last_sender_to_recv_done": summarize_samples(comb_crit_done_lat, clock_mhz),
        },
        "top_transition_bubbles": {
            r: [x for x in trans_rows if x["role"] == r][:12] for r in ("AIC", "AIV0", "AIV1")
        },
        "top_individual_bubbles": top_gaps_per_role,
        "chrome_trace_ranks": sel_ranks,
        "chrome_trace_path": str(chrome_trace_path) if sel_ranks else None,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def print_report(summary: dict[str, Any]) -> None:
    cfg = summary["config"]
    ms = summary["makespan"]
    sync_label = "PIPE_SYNC (exact per-pipe)" if cfg["sync_mode"] else "OVERLAP (zero extra pipe syncs)"
    print("=" * 102)
    print("Mega-MoE Stage 4 (feat/mega-moe-stage4-clean) Instruction-Unit Timeline Profile (v2)")
    print("=" * 102)
    print(
        f"ranks={summary['ranks_loaded']} blocks/rank={summary['blocks_per_rank']} clock={summary['clock_mhz']:.0f} MHz "
        f"sync_mode={sync_label}"
    )
    print(
        f"config: EP={cfg['num_ranks']} E={cfg['num_experts']} SH={cfg['num_shared_experts']} "
        f"T={cfg['num_max_tokens']} K={cfg['num_topk']} H={cfg['hidden']} I={cfg['intermediate']} "
        f"LL={cfg['low_latency']} sentinel={cfg['use_sentinel']} urma={cfg['combine_urma']}"
    )
    print(
        f"64-card makespan (get_sys_cnt): fastest=R{ms['fastest_rank']:02d} {ms['fastest_us']:.2f}us | "
        f"median=R{ms['median_rank']:02d} {ms['median_us']:.2f}us | "
        f"slowest=R{ms['slowest_rank']:02d} {ms['slowest_us']:.2f}us | spread={ms['spread_us']:.2f}us"
    )
    print()

    print("1. Per-Role Time Partition (mean per core across all ranks, us and % of core duration):")
    print(
        f"  {'Role':<5} {'Dur(us)':>8} {'Compute':>15} {'CommDMA':>15} {'CommWait':>15} "
        f"{'SyncWait':>15} {'IdleBubble':>15} {'Ovfl':>5}"
    )
    for role_name in ("AIC", "AIV0", "AIV1"):
        r = summary["role_summary"][role_name]
        print(
            f"  {role_name:<5} {r['mean_duration_us']:8.2f} "
            f"{r['compute_us']:7.2f}({r['compute_pct']:5.1f}%) "
            f"{r['comm_dma_us']:7.2f}({r['comm_dma_pct']:5.1f}%) "
            f"{r['comm_wait_us']:7.2f}({r['comm_wait_pct']:5.1f}%) "
            f"{r['sync_wait_us']:7.2f}({r['sync_wait_pct']:5.1f}%) "
            f"{r['idle_bubble_us']:7.2f}({r['idle_bubble_pct']:5.1f}%) "
            f"{r['overflow_events']:5d}"
        )
    print()

    print("2. Instruction-Unit-Level Breakdown (mean us / core, sorted by cost within each role):")
    for role_name in ("AIC", "AIV0", "AIV1"):
        print(f"  [{role_name}]")
        print(
            f"    {'Unit':<26} {'Category':<13} {'Calls/c':>8} {'Mean/c(us)':>11} {'%Dur':>6} "
            f"{'p50(us)':>8} {'p90(us)':>8} {'max(us)':>8}"
        )
        rows = [x for x in summary["unit_breakdown"] if x["role"] == role_name]
        for x in rows:
            print(
                f"    {x['unit']:<26} {x['category']:<13} {x['calls_per_core']:8.1f} "
                f"{x['mean_per_core_us']:11.3f} {x['pct_of_role_dur']:5.1f}% "
                f"{x['call_p50_us']:8.3f} {x['call_p90_us']:8.3f} {x['call_max_us']:8.3f}"
            )
    print()

    print("3. Cross-Rank Communication Latency  [ (B_recv - B_t0) - (A_send - A_t0) ]:")
    for label, key in (
        ("Dispatch metadata observe (AIV0_MetaDone -> AIV1_Obs)", "dispatch_metadata_observe"),
        ("Dispatch UBMEM GM->UB pull (per call)", "dispatch_gm2ub_pull_per_call"),
        ("Dispatch local UB->GM store (per call)", "dispatch_ub2gm_store_per_call"),
        ("Combine ALL routes (CombSend -> RecvStart)", "combine_all_routes_to_recv_start"),
        ("Combine ALL routes (CombSend -> RecvDone)", "combine_all_routes_to_recv_done"),
        ("Combine CRITICAL last-sender -> RecvStart", "combine_critical_last_sender_to_recv_start"),
        ("Combine CRITICAL last-sender -> RecvDone", "combine_critical_last_sender_to_recv_done"),
    ):
        st = summary["comm_latency"].get(key, {})
        if st.get("count", 0) == 0:
            print(f"  {label:<52}: n=0")
        else:
            print(
                f"  {label:<52}: n={st['count']:6d} "
                f"min={st['min_us']:6.2f} p50={st['p50_us']:6.2f} mean={st['mean_us']:6.2f} "
                f"p90={st['p90_us']:6.2f} p99={st['p99_us']:6.2f} max={st['max_us']:6.2f} us"
            )
    print()

    print("4. Top Residual Bubble Transitions by Role (mean us / core):")
    for role_name in ("AIC", "AIV0", "AIV1"):
        trows = summary["top_transition_bubbles"].get(role_name, [])[:8]
        print(f"  [{role_name}]")
        for t in trows:
            print(
                f"    {t['transition']:<52} cnt={t['count']:7d} mean/c={t['mean_per_core_us']:7.2f}us "
                f"(p50={t['p50_us']:6.2f} p90={t['p90_us']:6.2f} max={t['max_us']:6.2f} us)"
            )
    print()

    if summary.get("chrome_trace_path"):
        print(f"5. Interactive Perfetto / chrome://tracing JSON: {summary['chrome_trace_path']}")
        print(f"   Included ranks: {summary['chrome_trace_ranks']}")
    print("=" * 102)


def main() -> None:
    ap = argparse.ArgumentParser(description="Analyze Stage 4 Mega-MoE instruction-unit get_sys_cnt() dumps")
    ap.add_argument("--in-dir", type=Path, required=True, help="Directory containing rank_*_prof.bin")
    ap.add_argument("--out-dir", type=Path, default=None, help="Output directory (defaults to <in-dir>/analysis)")
    ap.add_argument("--clock-mhz", type=float, default=None, help="Override clock MHz (default: header value 1000)")
    ap.add_argument("--events-csv", action="store_true", help="Also emit full raw events.csv (can be large)")
    ap.add_argument(
        "--trace-ranks",
        type=str,
        default="auto",
        help="Ranks to export to Perfetto/Chrome Trace JSON: 'auto' (R0+Fastest+Median+Slowest), 'none', or comma list e.g. '0,15,61'",
    )
    args = ap.parse_args()
    out_dir = args.out_dir if args.out_dir is not None else (args.in_dir / "analysis")
    summary = analyze(
        args.in_dir,
        out_dir,
        clock_mhz_override=args.clock_mhz,
        write_events_csv=args.events_csv,
        trace_ranks_arg=args.trace_ranks,
    )
    print_report(summary)


if __name__ == "__main__":
    main()
