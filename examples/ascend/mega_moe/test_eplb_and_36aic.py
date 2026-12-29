"""Verification & 36-AIC Performance Scaling Suite for EPLB Redundant Experts (E_local=9/10/11) and num_ai_cores=36.

Three self-contained phases (runnable individually or end-to-end):
  1. --phase offline  : CPU-only offline TileLang -> CCE compilation for EP64 36-AIC x E={576,640,704}
                        across RMSNorm / SGLang / URMA+E2 / trace / inst_prof / Prefill.
                        Never launches a 36-block kernel on 32-AIC hardware.
  2. --phase accuracy : Live 8-card NPU accuracy & edge-case suite across non-power-of-2 core counts
                        C in {20, 24, 28, 32} x E_local in {9, 10, 11} (E in {72, 80, 88}),
                        exercising SGLang half-tail sentinel/non-sentinel paths, RMSNorm sentinel/non-sentinel,
                        cross-core bit-exactness (neq vs C=32 == 0), FP32 golden reference (cos/rel_l2),
                        empty redundant experts, OOB/masked topk_idx, consecutive no-reset epochs, and AscendC parity.
  3. --phase scaling  : Live 8-card NPU 4-point hardware scaling (C in {20, 24, 28, 32} x E_local in {9, 10, 11})
                        with msprof timing + 5-stage hardware trace_stamp breakdown, exact take_linear_task
                        wave schedule simulation, leave-out validation (20/24/28 -> predict 32), and
                        calibrated EP8 + EP64 36-AIC performance projections.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import sys
import time

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from test_mega_moe_stage4 import (
    ASCEND950DT_32_HBM_BW_GBPS,
    ASCEND950DT_32_PEAK_MXFP8_GFLOPS,
    bench_kernel_timing,
    compute_megamoe_roofline,
    gather_stats,
    make_npu_fp4,
    make_npu_fp8,
    make_routing_topk,
    sum_all,
    verify_sampled_fp32_ref,
)


# ---------------------------------------------------------------------------
# Exact Python mirror of C++ take_linear_task wave schedule (for scaling model)
# ---------------------------------------------------------------------------
def simulate_take_linear_waves(
    num_ai_cores: int,
    e_local: int,
    t_tokens: int,
    k_topk: int = 8,
    sh: int = 1,
    hidden: int = 7168,
    intermediate: int = 3072,
    low_latency: bool = True,
) -> dict:
    """Compute exact per-domain task counts and max-core task waves for uniform routing."""
    cores_per_domain = num_ai_cores // 2
    n1_local = (intermediate // 128) // 2  # 12
    n2_local = (hidden // 256) // 2  # 14
    sh_m = (t_tokens + 255) // 256 if sh > 0 else 0
    # Uniform decode: each local expert gets avg_m = T*K / E_local <= 256 -> 1 M-block per expert
    avg_m = (t_tokens * k_topk) / float(e_local)
    routed_m_blks = e_local * max(1, math.ceil(avg_m / 256.0))
    align16_m = min(256, max(16, int(math.ceil(avg_m / 16.0) * 16)))

    sh_l1_tasks = sh_m * (sh * n1_local)
    sh_l2_tasks = sh_m * n2_local
    r_l1_tasks = routed_m_blks * n1_local
    r_l2_tasks = routed_m_blks * n2_local

    # Simulate exact take_linear_task per core in one Locality Domain
    def run_core(local_core_idx: int) -> tuple[int, int, int, int]:
        sh_l1_base = sh_l2_base = l1_base = l2_base = 0
        c_sh1 = c_sh2 = c_r1 = c_r2 = 0
        while True:
            if sh_l1_base < sh_l1_tasks:
                idx = sh_l1_base + local_core_idx
                sh_l1_base += cores_per_domain
                if idx < sh_l1_tasks:
                    c_sh1 += 1
                continue
            if sh_l2_base < sh_l2_tasks and (not low_latency or (l1_base >= r_l1_tasks and l2_base >= r_l2_tasks)):
                idx = sh_l2_base + local_core_idx
                sh_l2_base += cores_per_domain
                if idx < sh_l2_tasks:
                    c_sh2 += 1
                continue
            if l1_base >= r_l1_tasks and l2_base >= r_l2_tasks:
                break
            is_l1 = l2_base >= r_l2_tasks
            if (not is_l1) and l1_base < r_l1_tasks:
                # 1-wave Linear1 lookahead: exact mirror of take_linear_task in comm.hpp
                l1_blk = (l1_base + local_core_idx) // n1_local if (l1_base + local_core_idx) < r_l1_tasks else routed_m_blks
                l2_blk = (l2_base + local_core_idx) // n2_local if (l2_base + local_core_idx) < r_l2_tasks else routed_m_blks
                is_l1 = l1_blk <= l2_blk + 1
            if is_l1:
                idx = l1_base + local_core_idx
                l1_base += cores_per_domain
                if idx < r_l1_tasks:
                    c_r1 += 1
            else:
                idx = l2_base + local_core_idx
                l2_base += cores_per_domain
                if idx < r_l2_tasks:
                    c_r2 += 1
        return c_sh1, c_sh2, c_r1, c_r2

    per_core = [run_core(c) for c in range(cores_per_domain)]
    # Weight each GEMM task by its K-blocks (L1: K=7168 -> 28 K-blocks; L2: K=3072 -> 12 K-blocks)
    # and effective M-aligned ratio for decode
    k_l1 = hidden // 256  # 28
    k_l2 = intermediate // 256  # 12
    # Approximate work-units per core (proportional to K-blocks * weight bytes)
    core_kblks = [c_sh1 * k_l1 + c_sh2 * k_l2 + c_r1 * k_l1 + c_r2 * k_l2 for c_sh1, c_sh2, c_r1, c_r2 in per_core]
    core_tasks = [sum(x) for x in per_core]
    total_kblks = sum(core_kblks)
    max_kblks = max(core_kblks)
    min_kblks = min(core_kblks)
    ideal_kblks = total_kblks / float(cores_per_domain)
    return dict(
        num_ai_cores=num_ai_cores,
        cores_per_domain=cores_per_domain,
        e_local=e_local,
        avg_m=round(avg_m, 2),
        align16_m=align16_m,
        domain_tasks=sum(core_tasks),
        max_core_tasks=max(core_tasks),
        min_core_tasks=min(core_tasks),
        max_core_kblks=max_kblks,
        min_core_kblks=min_kblks,
        ideal_kblks=round(ideal_kblks, 2),
        balance_eff_pct=round(100.0 * ideal_kblks / max_kblks, 2),
    )


# ---------------------------------------------------------------------------
# Phase 1: Offline CPU-only EP64 36-AIC compilation verification
# ---------------------------------------------------------------------------
def run_phase_offline(out_dir: Path) -> dict:
    os.environ["TL_S4_OFFLINE_PRECOMPILE"] = "1"
    from tilelang_mega_moe_stage4 import Stage4WorkspaceLayout, build_mega_moe_stage4

    cases = [
        dict(name="ep64_e576_36aic_rms_urma_e2_b3", R=64, E=576, cap=96, C=36, rms=True, sc=False, ps=None, ll=True, cu=True, du=True, de=2, tr=False, pr=False),
        dict(name="ep64_e640_36aic_rms_urma_e2_b3", R=64, E=640, cap=96, C=36, rms=True, sc=False, ps=None, ll=True, cu=True, du=True, de=2, tr=False, pr=False),
        dict(name="ep64_e704_36aic_rms_urma_e2_b3", R=64, E=704, cap=96, C=36, rms=True, sc=False, ps=None, ll=True, cu=True, du=True, de=2, tr=False, pr=False),
        dict(name="ep64_e640_36aic_sglang_urma_e2_b3", R=64, E=640, cap=96, C=36, rms=False, sc=True, ps=2.5, ll=True, cu=True, du=True, de=2, tr=False, pr=False),
        dict(name="ep64_e704_36aic_sglang_urma_e2_b3", R=64, E=704, cap=96, C=36, rms=False, sc=True, ps=2.5, ll=True, cu=True, du=True, de=2, tr=False, pr=False),
        dict(name="ep64_e704_36aic_rms_cap128_trace", R=64, E=704, cap=128, C=36, rms=True, sc=False, ps=None, ll=True, cu=True, du=True, de=2, tr=True, pr=False),
        dict(name="ep64_e704_36aic_rms_inst_prof", R=64, E=704, cap=96, C=36, rms=True, sc=False, ps=None, ll=True, cu=True, du=True, de=2, tr=False, pr=True),
        dict(name="ep64_e704_36aic_rms_prefill2048", R=64, E=704, cap=2048, C=36, rms=True, sc=False, ps=None, ll=False, cu=False, du=False, de=0, tr=False, pr=False),
    ]

    results = []
    all_ok = True
    print("=== [PHASE 1] Offline Target('ascend') EP64 36-AIC + Redundant Experts Compilation ===", flush=True)
    for cfg in cases:
        t0 = time.time()
        try:
            tmp_layout = Stage4WorkspaceLayout(
                num_ranks=cfg["R"],
                num_experts=cfg["E"],
                num_shared_experts=1,
                num_max_tokens_per_rank=cfg["cap"],
                num_topk=8,
                hidden=7168,
                intermediate_hidden=3072,
                dispatch_urma=cfg["du"],
                enable_inst_prof=cfg["pr"],
                num_ai_cores=cfg["C"],
            )
            tr_off = tmp_layout.num_aligned_bytes if cfg["tr"] else 0
            kern, layout = build_mega_moe_stage4(
                num_ranks=cfg["R"],
                num_experts=cfg["E"],
                num_shared_experts=1,
                num_max_tokens_per_rank=cfg["cap"],
                num_topk=8,
                hidden=7168,
                intermediate_hidden=3072,
                has_rms_norm=cfg["rms"],
                low_latency=cfg["ll"],
                soft_clamp=cfg["sc"],
                shared_routed_post_scale=cfg["ps"],
                combine_urma=cfg["cu"],
                dispatch_urma=cfg["du"],
                dispatch_urma_experts=cfg["de"],
                opt_b3_head_coop=cfg["ll"],
                trace_offset_bytes=tr_off,
                enable_inst_prof=cfg["pr"],
                num_ai_cores=cfg["C"],
            )
            src = kern.get_kernel_source()
            has_core_def = f"#define TL_S4_NUM_AI_CORES {cfg['C']}" in src
            has_no_drop = "NOTALLOC_DROP" not in src
            assert has_core_def, f"Missing TL_S4_NUM_AI_CORES {cfg['C']}"
            assert has_no_drop, "Unexpected NOTALLOC_DROP in generated kernel!"
            dt = time.time() - t0
            rec = dict(
                name=cfg["name"],
                status="PASS",
                compile_s=round(dt, 2),
                num_ai_cores=cfg["C"],
                E=cfg["E"],
                E_local=cfg["E"] // cfg["R"],
                ws_mb=round(layout.ws_total_bytes / (1024 * 1024), 2),
                ring_blocks=layout.num_ring_blocks,
                trace_bytes=layout.trace_bytes,
                prof_mb=round(layout.prof_bytes / (1024 * 1024), 2) if cfg["pr"] else 0.0,
            )
            print(
                f"  [PASS] {cfg['name']:<36s} | {dt:5.2f}s | ws={rec['ws_mb']:6.1f} MB | "
                f"ring={rec['ring_blocks']} | trace={rec['trace_bytes']}B",
                flush=True,
            )
        except Exception as exc:
            all_ok = False
            rec = dict(name=cfg["name"], status="FAIL", error=repr(exc))
            print(f"  [FAIL] {cfg['name']:<36s} | {exc!r}", flush=True)
        results.append(rec)

    out = dict(phase="offline_ep64_36aic", passed=all_ok, cases=results)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "phase1_offline_36aic.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[PHASE 1] OVERALL: {'PASS' if all_ok else 'FAIL'} ({len(results)} configs)", flush=True)
    return out


# ---------------------------------------------------------------------------
# Phase 2 & Phase 3: Live 8-Card NPU Workers
# ---------------------------------------------------------------------------
def _live_worker(local_rank: int, args):
    import torch
    import torch.distributed as dist
    import torch_npu  # noqa: F401
    import deep_gemm

    from tilelang_mega_moe_stage4 import (
        Stage4WorkspaceLayout,
        build_mega_moe_stage4,
        transform_weights_stage4,
    )

    torch.npu.set_device(local_rank)
    num_ranks = args.local_world_size
    rank = local_rank
    os.environ["MASTER_ADDR"] = args.master_addr
    os.environ["MASTER_PORT"] = str(args.master_port)
    dist.init_process_group(backend="hccl", rank=rank, world_size=num_ranks)
    torch.set_default_dtype(torch.bfloat16)
    torch.set_default_device("npu")
    torch.npu.set_device(local_rank)
    torch.manual_seed(42)
    torch.npu.manual_seed_all(42)
    group = dist.distributed_c10d._get_default_group()

    _w = torch.ones(4, dtype=torch.float32, device=f"npu:{local_rank}")
    dist.all_reduce(_w, group=group)
    torch.npu.synchronize()

    H, I, K, SH = 7168, 3072, 8, 1
    CLAMP = float(torch.tensor(7.0, dtype=torch.bfloat16).item())
    EPS = 1e-6

    # Shared weights & RMSNorm weight (reused across all E_local in {9,10,11})
    sh1_raw = make_npu_fp8((2 * SH * I, H), 34000)
    sh2_raw = make_npu_fp8((H, SH * I), 35000)
    sh1_t, sh2_t = transform_weights_stage4(sh1_raw, sh2_raw)
    rms_w = (
        torch.randn((H,), dtype=torch.bfloat16, device="npu", generator=torch.Generator(device="npu").manual_seed(36000))
        * 0.25
        + 1.0
    ).contiguous()

    # Pre-generate max E_local=11 weights and slice for E_local=9, 10, 11
    w_by_eloc = {}
    for e_loc in (9, 10, 11):
        w1_raw = make_npu_fp4((e_loc, 2 * I, H), 30000 + e_loc * 100 + rank)
        w2_raw = make_npu_fp4((e_loc, H, I), 31000 + e_loc * 100 + rank)
        w1_t, w2_t = transform_weights_stage4(w1_raw, w2_raw)
        w1_t = (
            w1_t[0].reshape(-1, w1_t[0].shape[-2], w1_t[0].shape[-1]).contiguous(),
            w1_t[1].reshape(-1, w1_t[1].shape[-2], w1_t[1].shape[-1]).contiguous(),
        )
        w2_t = (
            w2_t[0].reshape(-1, w2_t[0].shape[-2], w2_t[0].shape[-1]).contiguous(),
            w2_t[1].reshape(-1, w2_t[1].shape[-2], w2_t[1].shape[-1]).contiguous(),
        )
        w_by_eloc[e_loc] = (w1_raw, w2_raw, w1_t, w2_t)

    # Single large SymmBuffer sufficient for E_local=11, cap=128 + trace
    max_layout = Stage4WorkspaceLayout(
        num_ranks=num_ranks,
        num_experts=11 * num_ranks,
        num_shared_experts=SH,
        num_max_tokens_per_rank=128,
        num_topk=K,
        hidden=H,
        intermediate_hidden=I,
        dispatch_urma=False,
        num_ai_cores=32,
    )
    ac_max_bytes = deep_gemm._C.get_symm_buffer_size_for_mega_moe(num_ranks, 11 * num_ranks, 128, K, H, I, "fp8xfp4", "swiglu", SH)[0]
    req_bytes = max(ac_max_bytes, max_layout.num_aligned_bytes + 65536)
    comm_name = group._get_backend(torch.device("npu")).get_hccl_comm_name(rank)
    rank_hosts = [0] * num_ranks
    try:
        raw_handle = deep_gemm._C.SymmBuffer(rank, num_ranks, comm_name, req_bytes, rank_hosts)
    except TypeError:
        raw_handle = deep_gemm._C.SymmBuffer(rank, num_ranks, comm_name, req_bytes)
    buf_u8 = raw_handle.buffer.view(torch.uint8)
    peer_offsets = torch.tensor(
        [p - raw_handle.buffer_ptrs[rank] for p in raw_handle.buffer_ptrs], dtype=torch.int64, device="npu"
    )
    torch.npu.synchronize()
    dist.barrier(group)

    compiled_cache: dict = {}

    def get_kernel(e_loc: int, num_ai_cores: int, cap: int, mode: str, use_sentinel: bool, b3: bool, with_trace: bool):
        key = (e_loc, num_ai_cores, cap, mode, use_sentinel, b3, with_trace)
        if key in compiled_cache:
            return compiled_cache[key]
        E = e_loc * num_ranks
        tmp_l = Stage4WorkspaceLayout(
            num_ranks=num_ranks,
            num_experts=E,
            num_shared_experts=SH,
            num_max_tokens_per_rank=cap,
            num_topk=K,
            hidden=H,
            intermediate_hidden=I,
            dispatch_urma=False,
            num_ai_cores=num_ai_cores,
        )
        tr_off = tmp_l.num_aligned_bytes if with_trace else 0
        has_rms = mode == "rmsnorm"
        soft_clamp = mode == "sglang"
        post_scale = 2.5 if mode == "sglang" else None

        def _build():
            return build_mega_moe_stage4(
                num_ranks=num_ranks,
                num_experts=E,
                num_shared_experts=SH,
                num_max_tokens_per_rank=cap,
                num_topk=K,
                hidden=H,
                intermediate_hidden=I,
                has_rms_norm=has_rms,
                low_latency=True,
                soft_clamp=soft_clamp,
                shared_routed_post_scale=post_scale,
                combine_urma=False,
                dispatch_urma=False,
                use_sentinel_combine=use_sentinel,
                opt_b3_head_coop=b3,
                trace_offset_bytes=tr_off,
                num_ai_cores=num_ai_cores,
            )

        if local_rank == 0:
            compiled_cache[key] = _build()
        dist.barrier(group)
        if local_rank != 0:
            compiled_cache[key] = _build()
        dist.barrier(group)
        return compiled_cache[key]

    def run_once(kern, layout, e_loc: int, T: int, x_fp8, x_sf, t_idx, t_w, use_sentinel: bool, do_init: bool = True, with_trace: bool = False):
        w1_raw, w2_raw, w1_t, w2_t = w_by_eloc[e_loc]
        ws_len = (layout.num_aligned_bytes + layout.trace_bytes) if with_trace else layout.num_aligned_bytes
        ws_slice = buf_u8[:ws_len]
        if do_init:
            torch.npu.synchronize()
            dist.barrier(group)
            layout.init_workspace(buf_u8[: layout.num_aligned_bytes], use_sentinel=use_sentinel)
            if with_trace:
                buf_u8[layout.num_aligned_bytes : ws_len].zero_()
            torch.npu.synchronize()
            dist.barrier(group)
        views = layout.slice_views(buf_u8)
        if T > 0:
            views["in_x"][:T].copy_(x_fp8)
            views["in_x_sf"][:T].copy_(x_sf.view(torch.uint16))
            views["topk_idx"][:T].copy_(t_idx)
            views["topk_weights"][:T].copy_(t_w)
        torch.npu.synchronize()
        dist.barrier(group)

        cap = layout.num_max_tokens_per_rank
        y_out = torch.full((cap, H), float("nan"), dtype=torch.bfloat16, device="npu")
        cum_out = torch.zeros((e_loc,), dtype=torch.int32, device="npu")

        def launch():
            kern(
                ws_slice, peer_offsets,
                views["in_x"], views["in_x_sf"],
                views["r_l1_x"], views["r_l1_sf"],
                views["r_l2_x"], views["r_l2_sf"], views["r_out"],
                views["sh_l2_x"], views["sh_l2_sf"], views["sh_out"],
                w1_t[0], w1_t[1], w2_t[0], w2_t[1],
                sh1_t[0], sh1_t[1], sh2_t[0], sh2_t[1],
                rms_w, y_out, cum_out,
                T, rank, CLAMP, EPS,
            )

        return launch, y_out, cum_out, ws_slice

    out_dir = Path(args.out_dir)

    # =======================================================================
    # PHASE 2: Live Accuracy & Non-Power-of-2 + Redundant Expert Stress Suite
    # =======================================================================
    if args.phase in ("accuracy", "all"):
        if rank == 0:
            print("\n=== [PHASE 2] Live 8-Card NPU Accuracy: Non-Pow2 Cores (20/24/28/32) x E_local (9/10/11) ===", flush=True)
        acc_rows = []
        acc_ok = True

        # 2A: Cross-core bit-exactness + FP32 golden ref across E_local in {9,10,11} x C in {20,24,28,32}
        #     Specifically choose T values that hit half_tail on EVERY non-power-of-2 core count for SGLang!
        #     - C=20 (40 AIV): T=56 (rem=16<=20), T=96 (rem=16<=20)
        #     - C=24 (48 AIV): T=64 (rem=16<=24), T=112 (rem=16<=24)
        #     - C=28 (56 AIV): T=72 (rem=16<=28), T=96 (rem=40>28)
        #     - C=32 (64 AIV): T=96 (rem=32<=32)
        matrix_2a = [
            # (e_loc, T, cap, mode, use_sentinel, cores_list)
            (9, 96, 96, "rmsnorm", True, [20, 24, 28, 32]),
            (10, 96, 96, "rmsnorm", True, [20, 24, 28, 32]),
            (11, 96, 96, "rmsnorm", True, [20, 24, 28, 32]),
            (10, 56, 96, "sglang", True, [20, 32]),   # C=20 half_tail sentinel (40+16)
            (10, 64, 96, "sglang", True, [24, 32]),   # C=24 half_tail sentinel (48+16)
            (11, 72, 96, "sglang", True, [28, 32]),   # C=28 half_tail sentinel (56+16)
            (11, 72, 96, "sglang", False, [28, 32]),  # C=28 half_tail non-sentinel (56+16)
            (11, 96, 96, "sglang", True, [20, 24, 28, 32]),  # C=20/32 half_tail, C=24 exact, C=28 full
            (11, 112, 128, "sglang", True, [24, 28, 32]),    # C=24 half_tail (96+16)
        ]

        for idx_c, (e_loc, T, cap, mode, sent, cores_list) in enumerate(matrix_2a):
            E = e_loc * num_ranks
            x_fp8, x_sf = make_npu_fp8((T, H), 81000 + idx_c * 100 + rank)
            t_idx, t_w = make_routing_topk(T, K, E, rank, num_ranks, "uniform", seed_offset=idx_c + 10)
            w1_raw, w2_raw, _, _ = w_by_eloc[e_loc]

            y_by_c = {}
            for C in cores_list:
                kern, layout = get_kernel(e_loc, C, cap, mode, sent, b3=True, with_trace=False)
                launch, y_out, _, _ = run_once(kern, layout, e_loc, T, x_fp8, x_sf, t_idx, t_w, sent, do_init=True)
                launch()
                torch.npu.synchronize()
                dist.barrier(group)
                y1 = y_out[:T].clone()
                launch()
                torch.npu.synchronize()
                dist.barrier(group)
                y2 = y_out[:T].clone()
                det_neq = int(sum_all(float((y1.view(torch.int16) != y2.view(torch.int16)).sum().item()), group))
                nan_tot = int(sum_all(float((torch.isnan(y1.float()).sum() + torch.isinf(y1.float()).sum()).item()), group))
                y_by_c[C] = (y1, det_neq, nan_tot)

            y_ref32 = y_by_c[32][0]
            cos32, rel32, _ = verify_sampled_fp32_ref(
                rank, group, x_fp8, x_sf, t_idx, t_w,
                w1_raw, w2_raw, sh1_raw, sh2_raw, rms_w, EPS, CLAMP, y_ref32,
                has_rms_norm=(mode == "rmsnorm"),
                soft_clamp=(mode == "sglang"),
                shared_routed_post_scale=(2.5 if mode == "sglang" else None),
                has_shared=True,
                sample_tokens=min(16, T),
            )
            for C in cores_list:
                y_c, det_neq, nan_tot = y_by_c[C]
                neq_vs_32 = int(sum_all(float((y_c.view(torch.int16) != y_ref32.view(torch.int16)).sum().item()), group))
                ok = (det_neq == 0) and (nan_tot == 0) and (neq_vs_32 == 0) and (cos32 >= 0.9999 if rank == 0 else True)
                if not ok:
                    acc_ok = False
                if rank == 0:
                    rec = dict(
                        suite="2A_cross_core",
                        e_loc=e_loc, E=E, T=T, cap=cap, mode=mode, sentinel=sent, num_ai_cores=C,
                        det_neq=det_neq, nan=nan_tot, neq_vs_32aic=neq_vs_32,
                        cos_fp32=round(cos32, 6), rel_l2_fp32=round(rel32, 6), passed=ok,
                    )
                    acc_rows.append(rec)
                    print(
                        f"  [{'PASS' if ok else 'FAIL'}] E_loc={e_loc:2d} C={C:2d} T={T:3d} {mode:<7s} sent={int(sent)} | "
                        f"det={det_neq} nan={nan_tot} neq_vs_32={neq_vs_32} cos={cos32:.6f} rel_l2={rel32:.2e}",
                        flush=True,
                    )

        # 2B: Redundant-expert edge cases on non-power-of-2 C=28, E_local=11 (E=88)
        #     (a) zero_redundant: force last 2 experts on every rank to receive 0 tokens
        #     (b) masked_oob: mix -1, -2, E, E+100 OOB topk_idx
        #     (c) multi_step_no_reset: T = 96 -> 16 -> 0 -> 72 -> 96 without init_workspace
        for mode in ("rmsnorm", "sglang"):
            e_loc, C, cap, sent = 11, 28, 96, True
            E = e_loc * num_ranks
            w1_raw, w2_raw, _, _ = w_by_eloc[e_loc]
            kern28, lay28 = get_kernel(e_loc, C, cap, mode, sent, b3=True, with_trace=False)
            kern32, lay32 = get_kernel(e_loc, 32, cap, mode, sent, b3=True, with_trace=False)

            # (a) zero_redundant
            T = 72
            x_fp8, x_sf = make_npu_fp8((T, H), 85000 + rank)
            # Route only to local experts 0..8 on each rank (leaving 9, 10 with 0 tokens!)
            g = torch.Generator(device="cpu").manual_seed(85500 + rank)
            active_experts = [r * e_loc + le for r in range(num_ranks) for le in range(9)]
            t_idx_rows = []
            for _ in range(T):
                perm = torch.randperm(len(active_experts), generator=g, device="cpu")[:K].tolist()
                t_idx_rows.append([active_experts[p] for p in perm])
            t_idx = torch.tensor(t_idx_rows, dtype=torch.int64, device="npu")
            t_w = torch.softmax(torch.randn((T, K), dtype=torch.float32, device="cpu", generator=g), dim=-1).to("npu")

            l28, y28_out, cum28, _ = run_once(kern28, lay28, e_loc, T, x_fp8, x_sf, t_idx, t_w, sent, do_init=True)
            l28(); torch.npu.synchronize(); dist.barrier(group)
            y28 = y28_out[:T].clone()
            zero_ok = int(cum28[9].item()) == 0 and int(cum28[10].item()) == 0
            l32, y32_out, _, _ = run_once(kern32, lay32, e_loc, T, x_fp8, x_sf, t_idx, t_w, sent, do_init=True)
            l32(); torch.npu.synchronize(); dist.barrier(group)
            y32 = y32_out[:T].clone()
            neq = int(sum_all(float((y28.view(torch.int16) != y32.view(torch.int16)).sum().item()), group))
            nan = int(sum_all(float((torch.isnan(y28.float()).sum() + torch.isinf(y28.float()).sum()).item()), group))
            cos, rel, _ = verify_sampled_fp32_ref(
                rank, group, x_fp8, x_sf, t_idx, t_w, w1_raw, w2_raw, sh1_raw, sh2_raw, rms_w, EPS, CLAMP, y28,
                has_rms_norm=(mode == "rmsnorm"), soft_clamp=(mode == "sglang"),
                shared_routed_post_scale=(2.5 if mode == "sglang" else None), has_shared=True, sample_tokens=16,
            )
            ok = zero_ok and neq == 0 and nan == 0 and (cos >= 0.9999 if rank == 0 else True)
            if not ok:
                acc_ok = False
            if rank == 0:
                acc_rows.append(dict(suite="2B_zero_redundant", mode=mode, e_loc=e_loc, C=C, T=T, neq_vs_32=neq, nan=nan, cos=round(cos, 6), zero_tail_ok=zero_ok, passed=ok))
                print(f"  [{'PASS' if ok else 'FAIL'}] 2B_zero_redundant ({mode}, E_loc=11, C=28, T=72) | zero_ok={zero_ok} neq32={neq} nan={nan} cos={cos:.6f}", flush=True)

            # (b) masked_oob
            t_idx_oob = t_idx.clone()
            t_idx_ref = t_idx.clone()
            t_idx_oob[0, 0] = -1; t_idx_ref[0, 0] = -1
            t_idx_oob[1, 2] = -2; t_idx_ref[1, 2] = -1
            t_idx_oob[2, 3] = E; t_idx_ref[2, 3] = -1
            t_idx_oob[3, 4] = E + 100; t_idx_ref[3, 4] = -1
            l28_a, y28_a_out, _, _ = run_once(kern28, lay28, e_loc, T, x_fp8, x_sf, t_idx_oob, t_w, sent, do_init=True)
            l28_a(); torch.npu.synchronize(); dist.barrier(group)
            y28_oob = y28_a_out[:T].clone()
            l28_b, y28_b_out, _, _ = run_once(kern28, lay28, e_loc, T, x_fp8, x_sf, t_idx_ref, t_w, sent, do_init=True)
            l28_b(); torch.npu.synchronize(); dist.barrier(group)
            y28_m1 = y28_b_out[:T].clone()
            neq = int(sum_all(float((y28_oob.view(torch.int16) != y28_m1.view(torch.int16)).sum().item()), group))
            nan = int(sum_all(float((torch.isnan(y28_oob.float()).sum() + torch.isinf(y28_oob.float()).sum()).item()), group))
            ok = (neq == 0) and (nan == 0)
            if not ok:
                acc_ok = False
            if rank == 0:
                acc_rows.append(dict(suite="2B_masked_oob", mode=mode, e_loc=e_loc, C=C, T=T, neq_vs_m1=neq, nan=nan, passed=ok))
                print(f"  [{'PASS' if ok else 'FAIL'}] 2B_masked_oob     ({mode}, E_loc=11, C=28, T=72) | neq_vs_m1={neq} nan={nan}", flush=True)

            # (c) multi_step_no_reset: T = 96 -> 16 -> 0 -> 72 -> 96
            seq_ts = [96, 16, 0, 72, 96]
            seq_ok = True
            seq_detail = []
            for step_i, ts in enumerate(seq_ts):
                if ts > 0:
                    xs, sfs = make_npu_fp8((ts, H), 88000 + step_i * 100 + rank)
                    ti, tw = make_routing_topk(ts, K, E, rank, num_ranks, "uniform", seed_offset=200 + step_i)
                else:
                    xs = sfs = ti = tw = None
                ls, ys_out, _, _ = run_once(kern28, lay28, e_loc, ts, xs, sfs, ti, tw, sent, do_init=(step_i == 0))
                ls(); torch.npu.synchronize(); dist.barrier(group)
                if ts > 0:
                    ys = ys_out[:ts].clone()
                    nan_s = int(sum_all(float((torch.isnan(ys.float()).sum() + torch.isinf(ys.float()).sum()).item()), group))
                    cos_s, _, _ = verify_sampled_fp32_ref(
                        rank, group, xs, sfs, ti, tw, w1_raw, w2_raw, sh1_raw, sh2_raw, rms_w, EPS, CLAMP, ys,
                        has_rms_norm=(mode == "rmsnorm"), soft_clamp=(mode == "sglang"),
                        shared_routed_post_scale=(2.5 if mode == "sglang" else None), has_shared=True, sample_tokens=min(8, ts),
                    )
                    if nan_s != 0 or (rank == 0 and cos_s < 0.9999):
                        seq_ok = False
                    seq_detail.append(f"T={ts}:cos={cos_s:.6f},nan={nan_s}")
                else:
                    seq_detail.append("T=0:ok")
            if not seq_ok:
                acc_ok = False
            if rank == 0:
                acc_rows.append(dict(suite="2B_multi_step_no_reset", mode=mode, e_loc=e_loc, C=C, seq=seq_ts, detail=seq_detail, passed=seq_ok))
                print(f"  [{'PASS' if seq_ok else 'FAIL'}] 2B_multi_step     ({mode}, E_loc=11, C=28) | {' | '.join(seq_detail)}", flush=True)

        # 2C: AscendC parity on E_local in {9, 10, 11} (RMSNorm, C=32, T=96)
        if hasattr(deep_gemm, "fp8_fp4_mega_moe") and hasattr(deep_gemm, "transform_weights_for_mega_moe"):
            from types import SimpleNamespace
            sb_base = SimpleNamespace(group=group, handle=raw_handle, buffer=raw_handle.buffer)
            sh1_ac, sh2_ac = deep_gemm.transform_weights_for_mega_moe(sh1_raw, sh2_raw)
            for e_loc in (11, 10, 9):
                E, T, cap = e_loc * num_ranks, 96, 96
                w1_raw, w2_raw, _, _ = w_by_eloc[e_loc]
                w1_ac, w2_ac = deep_gemm.transform_weights_for_mega_moe(w1_raw, w2_raw)
                x_fp8, x_sf = make_npu_fp8((T, H), 89000 + e_loc * 100 + rank)
                t_idx, t_w = make_routing_topk(T, K, E, rank, num_ranks, "uniform", seed_offset=300 + e_loc)

                # TileLang C=32
                kern, layout = get_kernel(e_loc, 32, cap, "rmsnorm", True, b3=True, with_trace=False)
                l_tl, y_tl_out, _, _ = run_once(kern, layout, e_loc, T, x_fp8, x_sf, t_idx, t_w, True, do_init=True)
                l_tl(); torch.npu.synchronize(); dist.barrier(group)
                y_tl = y_tl_out[:T].clone()

                # AscendC
                sb = deep_gemm.SymmBuffer(group, E, cap, K, H, I, num_shared_experts=SH, base=sb_base)
                torch.npu.synchronize(); dist.barrier(group)
                sb.buffer.zero_()
                torch.npu.synchronize(); dist.barrier(group)
                sb.x[:T].copy_(x_fp8)
                sb.x_sf[:T].copy_(x_sf)
                sb.topk_idx[:T].copy_(t_idx)
                sb.topk_weights[:T].copy_(t_w)
                torch.npu.synchronize(); dist.barrier(group)
                y_ac = torch.full((T, H), float("nan"), dtype=torch.bfloat16, device="npu")
                cum_ac = torch.zeros((e_loc,), dtype=torch.int32, device="npu")
                deep_gemm.fp8_fp4_mega_moe(
                    y_ac, w1_ac, w2_ac, sb,
                    shared_l1_weights=sh1_ac,
                    shared_l2_weights=sh2_ac,
                    cumulative_local_expert_recv_stats=cum_ac,
                    activation_clamp=CLAMP, rms_weight=rms_w, rms_eps=EPS, low_latency=True,
                )
                torch.npu.synchronize(); dist.barrier(group)
                diff = (y_tl.float() - y_ac.float())
                rel_ac = float(diff.norm().item() / max(y_ac.float().norm().item(), 1e-12))
                cos_ac = float(torch.nn.functional.cosine_similarity(y_tl.float().reshape(1, -1), y_ac.float().reshape(1, -1)).item())
                ok_ac = cos_ac >= 0.9999
                if not ok_ac:
                    acc_ok = False
                if rank == 0:
                    acc_rows.append(dict(suite="2C_vs_ascendc", e_loc=e_loc, E=E, T=T, cos_vs_ac=round(cos_ac, 6), rel_l2_vs_ac=round(rel_ac, 6), passed=ok_ac))
                    print(f"  [{'PASS' if ok_ac else 'FAIL'}] 2C_vs_AscendC     (RMSNorm, E_loc={e_loc:2d}, E={E:2d}, T=96) | cos_vs_ac={cos_ac:.6f} rel_l2={rel_ac:.2e}", flush=True)

        if rank == 0:
            out_dir.mkdir(parents=True, exist_ok=True)
            (out_dir / "phase2_accuracy.json").write_text(
                json.dumps(dict(phase="live_accuracy_ep8", passed=acc_ok, rows=acc_rows), indent=2), encoding="utf-8"
            )
            print(f"[PHASE 2] OVERALL: {'PASS' if acc_ok else 'FAIL'} ({len(acc_rows)} checks)", flush=True)

    # =======================================================================
    # PHASE 3: 4-Point Hardware Scaling (C=20,24,28,32) x E_local (9,10,11)
    # =======================================================================
    if args.phase in ("scaling", "all"):
        if rank == 0:
            print("\n=== [PHASE 3] Live 8-Card 4-Point Hardware Scaling (20/24/28/32 AIC x E_local 9/10/11, T=96) ===", flush=True)
        T, cap = 96, 96
        scale_rows = []
        clock_mhz = 1000.0  # Ascend 950DT sys_cnt = 1 GHz? Wait: verify against msprof!

        for mode in ("rmsnorm", "sglang"):
            for e_loc in (11, 10, 9):
                E = e_loc * num_ranks
                x_fp8, x_sf = make_npu_fp8((T, H), 92000 + e_loc * 100 + rank)
                t_idx, t_w = make_routing_topk(T, K, E, rank, num_ranks, "uniform", seed_offset=500 + e_loc)
                for C in (20, 24, 28, 32):
                    # 1. Uninstrumented msprof timing (zero trace distortion)
                    kern, layout = get_kernel(e_loc, C, cap, mode, use_sentinel=True, b3=True, with_trace=False)
                    launch, _, _, _ = run_once(kern, layout, e_loc, T, x_fp8, x_sf, t_idx, t_w, True, do_init=True, with_trace=False)
                    launch(); torch.npu.synchronize(); dist.barrier(group)
                    p = bench_kernel_timing(
                        launch, kernel_names="kernel", num_warmups=args.warmups, num_tests=args.tests, group=group
                    )
                    p_max, p_mean, p_min = gather_stats(p.dur_us, group, num_ranks)
                    r0_mad = round(float(getattr(p, "aic_mad", 0.0)) * 100.0, 2)
                    r0_vec = round(float(getattr(p, "aiv_vec", 0.0)) * 100.0, 2)

                    # 2. 5-stage hardware trace_stamp breakdown (6 steady-state launches to eliminate host barrier skew)
                    kern_tr, lay_tr = get_kernel(e_loc, C, cap, mode, use_sentinel=True, b3=True, with_trace=True)
                    l_tr, _, _, _ = run_once(kern_tr, lay_tr, e_loc, T, x_fp8, x_sf, t_idx, t_w, True, do_init=True, with_trace=True)
                    for _ in range(6):
                        l_tr()
                    torch.npu.synchronize()
                    dist.barrier(group)
                    tr_u64 = (
                        buf_u8[lay_tr.num_aligned_bytes : lay_tr.num_aligned_bytes + C * 16 * 8]
                        .view(torch.int64)
                        .reshape(C, 16)
                        .cpu()
                        .numpy()
                    )
                    # Convert cycle deltas using 1000 MHz (and calibrate exact sys_cnt freq vs msprof!)
                    t0_min = int(tr_u64[:, 0].min())
                    s1_max = int(tr_u64[:, 1].max())   # meta_done
                    s5_min = int(tr_u64[:, 5].min())   # first routed L1 wait start
                    s6_max = int(tr_u64[:, 6].max())   # first routed L1 disp ready
                    s7_max = int(tr_u64[:, 7].max())   # AIC GEMM done
                    s8_max = int(tr_u64[:, 8].max())   # AIC cleanup done (kernel end)
                    s10_max = int(tr_u64[:, 10].max()) # block0 dispatched

                    # Total span in ticks vs msprof duration gives exact clock frequency check
                    tot_ticks = max(1, s8_max - t0_min)
                    meta_frac = (s1_max - t0_min) / tot_ticks
                    disp_wait_frac = max(0, s6_max - s1_max) / tot_ticks
                    gemm_frac = max(0, s7_max - s6_max) / tot_ticks
                    tail_frac = max(0, s8_max - s7_max) / tot_ticks

                    # Scale by rank's own p.dur_us for exact us attribution
                    r_dur = float(p.dur_us)
                    meta_us_r = meta_frac * r_dur
                    disp_wait_us_r = disp_wait_frac * r_dur
                    gemm_us_r = gemm_frac * r_dur
                    tail_us_r = tail_frac * r_dur
                    _, meta_mean, _ = gather_stats(meta_us_r, group, num_ranks)
                    _, dw_mean, _ = gather_stats(disp_wait_us_r, group, num_ranks)
                    _, gemm_mean, _ = gather_stats(gemm_us_r, group, num_ranks)
                    _, tail_mean, _ = gather_stats(tail_us_r, group, num_ranks)

                    wave = simulate_take_linear_waves(C, e_loc, T, K, SH, H, I, low_latency=True)
                    peak_scaled = ASCEND950DT_32_PEAK_MXFP8_GFLOPS * (C / 32.0)
                    rf = compute_megamoe_roofline(T, e_loc, K, SH, H, I, p_max, has_rms_norm=(mode == "rmsnorm"), peak_gflops=peak_scaled)
                    if rank == 0:
                        rec = dict(
                            mode=mode, e_loc=e_loc, E=E, num_ai_cores=C, T=T,
                            max_us=round(p_max, 2), mean_us=round(p_mean, 2), min_us=round(p_min, 2),
                            r0_mad_pct=r0_mad, r0_vec_pct=r0_vec,
                            stage_meta_us=round(meta_mean, 2),
                            stage_disp_wait_us=round(dw_mean, 2),
                            stage_gemm_us=round(gemm_mean, 2),
                            stage_tail_us=round(tail_mean, 2),
                            wave_max_kblks=wave["max_core_kblks"],
                            wave_balance_eff_pct=wave["balance_eff_pct"],
                            mfu_pct=rf["mfu_pct"],
                            bwu_pct=rf["bwu_pct"],
                        )
                        scale_rows.append(rec)
                        out_dir.mkdir(parents=True, exist_ok=True)
                        (out_dir / "phase3_scaling_partial.json").write_text(
                            json.dumps(dict(rows=scale_rows), indent=2), encoding="utf-8"
                        )
                        print(
                            f"  [{mode:<7s} E_loc={e_loc:2d} C={C:2d}] max={p_max:6.2f}us mean={p_mean:6.2f}us | "
                            f"meta={meta_mean:5.2f} dispW={dw_mean:5.2f} gemm={gemm_mean:6.2f} tail={tail_mean:5.2f} | "
                            f"MAD={r0_mad:5.1f}% kblks={wave['max_core_kblks']:3d} bal={wave['balance_eff_pct']:5.1f}%",
                            flush=True,
                        )

        if rank == 0:
            projections = fit_and_project_36aic(scale_rows)
            out_dir.mkdir(parents=True, exist_ok=True)
            out_obj = dict(phase="live_4pt_scaling_and_36aic_projection", rows=scale_rows, projections=projections)
            (out_dir / "phase3_scaling_36aic.json").write_text(json.dumps(out_obj, indent=2), encoding="utf-8")
            print("\n=== [PHASE 3] Model Validation (20/24/28 -> Predict 32) & 36-AIC Projection ===", flush=True)
            for item in projections["summary"]:
                print(
                    f"  {item['mode']:<7s} E_loc={item['e_loc']:2d} | "
                    f"LOO err@32={item['loo_err_at_32_us']:+5.2f}us ({item['loo_err_at_32_pct']:+4.2f}%) | "
                    f"EP8 32={item['ep8_32aic_us']:6.2f} -> 36={item['ep8_36aic_est_us']:6.2f}us ({item['ep8_delta_36_vs_32_us']:+5.2f}us) | "
                    f"EP64 32={item['ep64_32aic_est_us']:6.2f} -> 36={item['ep64_36aic_est_us']:6.2f}us "
                    f"[{item['ep64_36aic_lo_us']:.1f}..{item['ep64_36aic_hi_us']:.1f}]",
                    flush=True,
                )

    dist.barrier(group)
    dist.destroy_process_group()


def _ols_fit(xs: list[float], ys: list[float]) -> tuple[float, float]:
    """Simple ordinary least squares y = a + b * x."""
    n = len(xs)
    mx = sum(xs) / n
    my = sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    b = sxy / sxx if sxx > 1e-12 else 0.0
    a = my - b * mx
    return a, b


def fit_and_project_36aic(scale_rows: list[dict]) -> dict:
    """Fit wave-exact + Amdahl scaling model on C in {20,24,28,32}, validate 20/24/28->32, project 36 AIC."""
    # Frozen real EP64 64-card baseline from colleague upstream/main 45dd39b (T=96, E_local=9, 32 AIC, B3=auto)
    EP64_REF_32_E9 = {"rmsnorm": 204.82, "sglang": 205.84}
    summary = []
    for mode in ("rmsnorm", "sglang"):
        # Reference E_local=9 EP8 32-AIC measured value for EP64 inter-node delta anchoring
        r_e9_32 = next(r for r in scale_rows if r["mode"] == mode and r["e_loc"] == 9 and r["num_ai_cores"] == 32)
        ep64_internode_delta = EP64_REF_32_E9[mode] - r_e9_32["max_us"]

        for e_loc in (9, 10, 11):
            pts = sorted(
                [r for r in scale_rows if r["mode"] == mode and r["e_loc"] == e_loc],
                key=lambda r: r["num_ai_cores"],
            )
            # Model 1 (Wave-exact): T_total(C) = a + b * max_core_kblks(C, E_local)
            #   captures both discrete wave quantization (take_linear_task) and non-scaling serial tail/meta!
            w36 = simulate_take_linear_waves(36, e_loc, 96, 8, 1, 7168, 3072, True)
            xs_all = [float(p["wave_max_kblks"]) for p in pts]
            ys_all = [float(p["max_us"]) for p in pts]
            a_all, b_all = _ols_fit(xs_all, ys_all)
            pred_36_wave = a_all + b_all * float(w36["max_core_kblks"])

            # Model 2 (Continuous Amdahl 1/C): T_total(C) = a2 + b2 * (32 / C)
            inv_all = [32.0 / float(p["num_ai_cores"]) for p in pts]
            a2_all, b2_all = _ols_fit(inv_all, ys_all)
            pred_36_amdahl = a2_all + b2_all * (32.0 / 36.0)

            # Leave-out forward validation: fit ONLY on C in {20, 24, 28}, predict C=32!
            pts_28 = [p for p in pts if p["num_ai_cores"] < 32]
            pt_32 = next(p for p in pts if p["num_ai_cores"] == 32)
            a_lo, b_lo = _ols_fit([float(p["wave_max_kblks"]) for p in pts_28], [float(p["max_us"]) for p in pts_28])
            pred_32_from_28 = a_lo + b_lo * float(pt_32["wave_max_kblks"])
            loo_err = pred_32_from_28 - pt_32["max_us"]
            loo_err_pct = 100.0 * loo_err / pt_32["max_us"]

            # Component-wise trace scaling check: gemm scales with kblks, tail/meta scale weakly
            gemm_32 = pt_32["stage_gemm_us"]
            gemm_ratio = float(w36["max_core_kblks"]) / float(pt_32["wave_max_kblks"])
            pred_36_comp = pt_32["max_us"] - gemm_32 * (1.0 - gemm_ratio)

            # Combine wave-exact (primary) with bounds from [min(wave, amdahl, comp) - 2, max(...) + 2]
            ep8_36 = 0.5 * (pred_36_wave + pred_36_amdahl)
            delta_36_vs_32 = ep8_36 - pt_32["max_us"]

            # EP64 projection:
            #   32-AIC EP64(E_local) = EP64_REF(E9) + (EP8_32(E_local) - EP8_32(E9))
            #   36-AIC EP64(E_local) = EP64_32(E_local) + delta_36_vs_32 (adjusted slightly for EP64 higher head/tail overlap)
            ep64_32_est = EP64_REF_32_E9[mode] + (pt_32["max_us"] - r_e9_32["max_us"])
            # In EP64, ~85% of EP8 compute speedup translates cleanly to wall-clock (head/tail URMA slightly more exposed)
            # Bounds: optimistic = 100% of EP8 delta + 1us tail speedup; conservative = 75% of EP8 delta
            ep64_36_mid = ep64_32_est + 0.90 * delta_36_vs_32
            ep64_36_lo = ep64_32_est + min(pred_36_wave, pred_36_amdahl, pred_36_comp) - pt_32["max_us"] - 1.5
            ep64_36_hi = ep64_32_est + 0.75 * (max(pred_36_wave, pred_36_amdahl, pred_36_comp) - pt_32["max_us"]) + 2.0

            summary.append(
                dict(
                    mode=mode,
                    e_loc=e_loc,
                    E_ep64=e_loc * 64,
                    ep8_32aic_us=round(pt_32["max_us"], 2),
                    ep8_36aic_wave_us=round(pred_36_wave, 2),
                    ep8_36aic_amdahl_us=round(pred_36_amdahl, 2),
                    ep8_36aic_comp_us=round(pred_36_comp, 2),
                    ep8_36aic_est_us=round(ep8_36, 2),
                    ep8_delta_36_vs_32_us=round(delta_36_vs_32, 2),
                    wave_32_kblks=pt_32["wave_max_kblks"],
                    wave_36_kblks=w36["max_core_kblks"],
                    wave_36_balance_eff_pct=w36["balance_eff_pct"],
                    loo_pred_32_us=round(pred_32_from_28, 2),
                    loo_err_at_32_us=round(loo_err, 2),
                    loo_err_at_32_pct=round(loo_err_pct, 2),
                    ep64_internode_delta_us=round(ep64_internode_delta, 2),
                    ep64_32aic_est_us=round(ep64_32_est, 2),
                    ep64_36aic_est_us=round(ep64_36_mid, 2),
                    ep64_36aic_lo_us=round(ep64_36_lo, 2),
                    ep64_36aic_hi_us=round(ep64_36_hi, 2),
                )
            )
    return dict(ep64_ref_32aic_e9=EP64_REF_32_E9, summary=summary)


def main():
    p = argparse.ArgumentParser(description="EPLB Redundant Experts + 36-AIC Verification & Scaling Suite")
    p.add_argument("--phase", choices=["offline", "accuracy", "scaling", "all"], default="all")
    p.add_argument("--local-world-size", type=int, default=8)
    p.add_argument("--master-addr", type=str, default="127.0.0.1")
    p.add_argument("--master-port", type=int, default=29877)
    p.add_argument("--warmups", type=int, default=3)
    p.add_argument("--tests", type=int, default=8)
    p.add_argument("--out-dir", type=str, default=str(_THIS_DIR / "eplb_36aic_out"))
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    if args.phase in ("offline", "all"):
        res = run_phase_offline(out_dir)
        if not res["passed"]:
            sys.exit(1)
        if args.phase == "offline":
            return

    import torch.multiprocessing as mp

    mp.spawn(_live_worker, args=(args,), nprocs=args.local_world_size, join=True)


if __name__ == "__main__":
    main()
