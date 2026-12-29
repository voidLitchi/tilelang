"""End-to-End Chained Verification & Benchmark: MegaGate -> Mega-MoE (Single Redundant Expert EPLB).

Validates and benchmarks continuous dynamic single-redundant-expert scheduling
(`E_local = 9 -> 10`, i.e., `E = 72 -> 80` on 1-node EP8 and `E = 576 -> 640` on 8-node EP64)
by chaining:
    bf16_mega_gate (Decode + SIMT physical_map, ids_dtype='int64')
        --[zero-copy topk_idx/topk_weights into SymmBuffer]-->
    TileLang Stage 4 Mega-MoE (RMSNorm default, cum_stats atomic hotspot accumulation)
        --[cum_stats all-gather -> phy2log -> greedy EPLB remap (no workspace reset)]-->
    bf16_mega_gate (updated to_physical_map / logical_count) -> Mega-MoE (continuous next window)

Key measurements (all reported separately per scenario: uniform & hotspot):
  1. MegaGate standalone (`mega_gate_decode` + `mega_gate_physical_map`, msprof us)
  2. Mega-MoE standalone (`kernel`, msprof max/mean/min us + HotRank MFU% + explicit Delta vs E9 & PreEPLB)
  3. E2E Chain (`bf16_mega_gate -> mega-moe` same-stream steady-state wall-clock us + Delta vs E9 & PreEPLB)
  4. Accuracy & Stats: cum_stats exactness (diff == 0 across all ranks & continuous steps),
     cross-remap equivalence (PostEPLB vs PreEPLB & E9), FP32 golden ref (cos / rel_l2), det=0, nan=0.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
from pathlib import Path
import sys
import time

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))
_DEFAULT_MEGAGATE_DIR = _THIS_DIR / "megagate_unified"
if _DEFAULT_MEGAGATE_DIR.is_dir() and str(_DEFAULT_MEGAGATE_DIR) not in sys.path:
    sys.path.insert(0, str(_DEFAULT_MEGAGATE_DIR))

from test_mega_moe_stage4 import (
    ASCEND950DT_32_HBM_BW_GBPS,
    ASCEND950DT_32_PEAK_MXFP8_GFLOPS,
    bench_kernel_timing,
    gather_stats,
    make_npu_fp4,
    make_npu_fp8,
    resolve_b3_kwargs,
    resolve_comm_flags,
    sum_all,
    verify_sampled_fp32_ref,
)


def quantize_bf16_to_mxfp8_npu(x_bf16):
    """Quantize BF16 [T, H] -> (fp8_e4m3fn [T, H], uint16 [T, H//64]) matching Stage 4 UE8M0 1x32 format."""
    import torch

    T, H = x_bf16.shape
    assert H % 64 == 0
    blk = x_bf16.float().reshape(T, H // 32, 32)
    amax = blk.abs().amax(dim=-1, keepdim=True).clamp_min(1e-4)
    bits = amax.view(torch.int32) + 0x001FFFFF
    exp_bits = ((bits & 0x7F800000) - 0x04000000).clamp_max(0x7F000000)
    inv_scale = (0x7F000000 - exp_bits).to(torch.int32).view(torch.float32)
    fp8 = (blk * inv_scale).to(torch.float8_e4m3fn).reshape(T, H).contiguous()
    sf_u8 = (exp_bits >> 23).squeeze(-1).to(torch.uint8).contiguous()
    sf_u16 = sf_u8.view(torch.uint16).reshape(T, H // 64).contiguous()
    return fp8, sf_u16


def build_base_expert_weights_for_logical_ids(logical_ids: list[int], H: int, I: int):
    """Deterministically materialize FP4 (w1_raw, w2_raw) for a list of logical expert IDs.

    Because weights are seeded purely by `logical_id`, any rank holding a replica of logical
    expert `e` materializes the bit-identical FP4 weight tensor without needing inter-rank weight sync.
    """
    import torch

    w1_list = []
    w2_list = []
    w1_sf_list = []
    w2_sf_list = []
    for log_e in logical_ids:
        if log_e < 0:
            # Unused redundant slot before EPLB: fill with deterministic dummy weights
            w1_d, w1_s = make_npu_fp4((1, 2 * I, H), 990000)
            w2_d, w2_s = make_npu_fp4((1, H, I), 995000)
        else:
            w1_d, w1_s = make_npu_fp4((1, 2 * I, H), 300000 + int(log_e) * 13)
            w2_d, w2_s = make_npu_fp4((1, H, I), 500000 + int(log_e) * 17)
        w1_list.append(w1_d)
        w1_sf_list.append(w1_s)
        w2_list.append(w2_d)
        w2_sf_list.append(w2_s)
    w1_raw = (torch.cat(w1_list, dim=0).contiguous(), torch.cat(w1_sf_list, dim=0).contiguous())
    w2_raw = (torch.cat(w2_list, dim=0).contiguous(), torch.cat(w2_sf_list, dim=0).contiguous())
    return w1_raw, w2_raw


def greedy_eplb_assign_redundant(
    logical_loads: list[int],
    num_ranks: int,
    e_local_base: int,
    redundant_per_rank: int,
    max_replicas: int,
) -> tuple[list[list[int]], list[int], list[int]]:
    """Greedy EPLB allocator driven by `cum_stats`-derived logical expert loads.

    Keeps base slots `0 .. e_local_base - 1` fixed on each rank (`r * e_local_base + s`),
    and assigns the `num_ranks * redundant_per_rank` redundant slots (`r * e_local_eplb + e_local_base + k`)
    to the hottest logical experts on the coolest ranks that do not yet hold that expert.

    Returns:
      - `to_phys`: [576][max_replicas] int32 table (active logical IDs mapped to physical IDs in [0, E_phys-1])
      - `log_cnt`: [576] int32 replica counts in [1, max_replicas]
      - `phy2log`: [E_phys] int32 reverse map (-1 for unused slots)
    """
    e_local_eplb = e_local_base + redundant_per_rank
    e_log_active = num_ranks * e_local_base
    e_phys = num_ranks * e_local_eplb

    # Start from 1:1 base placement
    replicas_by_log: list[list[int]] = []
    phy2log = [-1] * e_phys
    rank_est_load = [0.0] * num_ranks
    rank_has_log: list[set[int]] = [set() for _ in range(num_ranks)]
    rank_free_slots: list[list[int]] = [
        [r * e_local_eplb + e_local_base + k for k in range(redundant_per_rank)]
        for r in range(num_ranks)
    ]

    for log_e in range(e_log_active):
        r = log_e // e_local_base
        s = log_e % e_local_base
        phys_id = r * e_local_eplb + s
        replicas_by_log.append([phys_id])
        phy2log[phys_id] = log_e
        rank_has_log[r].add(log_e)
        rank_est_load[r] += float(logical_loads[log_e])

    # Greedily assign every redundant slot to the highest (load / current_replicas) expert
    total_redundant = num_ranks * redundant_per_rank
    for _ in range(total_redundant):
        # Find coolest rank that still has a free redundant slot
        avail_ranks = [r for r in range(num_ranks) if rank_free_slots[r]]
        if not avail_ranks:
            break
        # Pick hottest eligible logical expert with replicas < max_replicas
        best_e = -1
        best_score = -1.0
        for log_e in range(e_log_active):
            cnt = len(replicas_by_log[log_e])
            if cnt >= max_replicas:
                continue
            # Must exist at least one available rank not already holding log_e
            if not any(log_e not in rank_has_log[r] for r in avail_ranks):
                continue
            score = float(logical_loads[log_e]) / float(cnt)
            if score > best_score:
                best_score = score
                best_e = log_e
        if best_e < 0:
            break
        # Choose the coolest available rank that does not already hold best_e
        cand_ranks = [r for r in avail_ranks if best_e not in rank_has_log[r]]
        dst_r = min(cand_ranks, key=lambda r: (rank_est_load[r], r))
        phys_id = rank_free_slots[dst_r].pop(0)

        # Update estimated rank loads when best_e splits from cnt -> cnt + 1 replicas
        old_cnt = len(replicas_by_log[best_e])
        new_cnt = old_cnt + 1
        old_share = float(logical_loads[best_e]) / float(old_cnt)
        new_share = float(logical_loads[best_e]) / float(new_cnt)
        for existing_p in replicas_by_log[best_e]:
            rank_est_load[existing_p // e_local_eplb] -= (old_share - new_share)
        rank_est_load[dst_r] += new_share

        replicas_by_log[best_e].append(phys_id)
        phy2log[phys_id] = best_e
        rank_has_log[dst_r].add(best_e)

    # Pad to 576 logical experts for bf16_mega_gate
    to_phys = []
    log_cnt = []
    for e in range(576):
        if e < e_log_active:
            reps = replicas_by_log[e]
            row = reps + [reps[0]] * (max_replicas - len(reps))
            to_phys.append(row)
            log_cnt.append(len(reps))
        else:
            # Inactive logical experts (only possible when num_ranks < 64, masked out via bias=-1e4)
            to_phys.append([0] * max_replicas)
            log_cnt.append(1)
    return to_phys, log_cnt, phy2log


def build_1to1_eplb_map(num_ranks: int, e_local_base: int, e_local_phys: int, max_replicas: int):
    """Build 1:1 logical->physical mapping (redundant slots unused)."""
    e_log_active = num_ranks * e_local_base
    e_phys = num_ranks * e_local_phys
    phy2log = [-1] * e_phys
    to_phys = []
    log_cnt = []
    for e in range(576):
        if e < e_log_active:
            r = e // e_local_base
            s = e % e_local_base
            p = r * e_local_phys + s
            phy2log[p] = e
            to_phys.append([p] * max_replicas)
            log_cnt.append(1)
        else:
            to_phys.append([0] * max_replicas)
            log_cnt.append(1)
    return to_phys, log_cnt, phy2log


def bench_e2e_events(fn, num_warmups: int, num_tests: int, group) -> float:
    """Measure steady-state same-stream E2E wall-clock latency (us) via torch.npu.Event."""
    import torch
    import torch.distributed as dist

    for _ in range(num_warmups):
        fn()
    torch.npu.synchronize()
    dist.barrier(group)

    ev0 = torch.npu.Event(enable_timing=True)
    ev1 = torch.npu.Event(enable_timing=True)
    ev0.record()
    for _ in range(num_tests):
        fn()
    ev1.record()
    torch.npu.synchronize()
    return float(ev0.elapsed_time(ev1)) * 1000.0 / float(num_tests)


def run_precompile(args):
    os.environ["TL_S4_OFFLINE_PRECOMPILE"] = "1"
    from tilelang_mega_moe_stage4 import build_mega_moe_stage4, ensure_urma_lib

    num_ranks = args.num_nodes * args.local_world_size
    e_base = 9 * num_ranks
    e_eplb = (9 + args.redundant_per_rank) * num_ranks
    combine_urma, dispatch_urma, disp_exp, use_sentinel = resolve_comm_flags(args, num_ranks)
    b3_kw = resolve_b3_kwargs(args.b3_mode, True)
    has_rms = args.mode == "rmsnorm"
    soft_clamp = args.mode == "sglang"
    post_scale = float(args.post_scale) if args.mode == "sglang" else None

    if combine_urma:
        ensure_urma_lib()

    t0 = time.time()
    for E in (e_base, e_eplb):
        print(
            f"[PRECOMPILE] EP{num_ranks} E={E} (E_local={E // num_ranks}) cap={args.tokens} "
            f"cores={args.num_ai_cores} mode={args.mode} combine_urma={combine_urma} dispatch_urma={dispatch_urma}",
            flush=True,
        )
        build_mega_moe_stage4(
            num_ranks=num_ranks,
            num_experts=E,
            num_shared_experts=1,
            num_max_tokens_per_rank=args.tokens,
            num_topk=8,
            hidden=7168,
            intermediate_hidden=3072,
            has_rms_norm=has_rms,
            low_latency=True,
            soft_clamp=soft_clamp,
            shared_routed_post_scale=post_scale,
            combine_urma=combine_urma,
            dispatch_urma=dispatch_urma,
            dispatch_urma_experts=disp_exp,
            use_sentinel_combine=use_sentinel,
            num_ai_cores=args.num_ai_cores,
            **b3_kw,
        )
    print(f"[PRECOMPILE] Done in {time.time() - t0:.2f}s (Note: MegaGate compiles on NPU in ~15s at startup)", flush=True)


def worker(local_rank: int, args):
    import torch
    import torch.distributed as dist
    import torch_npu  # noqa: F401
    import deep_gemm

    if args.megagate_dir and str(args.megagate_dir) not in sys.path:
        sys.path.insert(0, str(args.megagate_dir))
    from mega_gate import bf16_mega_gate
    from tilelang_mega_moe_stage4 import (
        UrmaChannelManager,
        build_mega_moe_stage4,
        ensure_urma_lib,
        transform_weights_stage4,
    )

    torch.npu.set_device(local_rank)
    num_ranks = args.num_nodes * args.local_world_size
    rank = args.node_rank * args.local_world_size + local_rank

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
    T = args.tokens
    e_local_base = 9
    e_local_eplb = e_local_base + args.redundant_per_rank
    E_base = e_local_base * num_ranks
    E_eplb = e_local_eplb * num_ranks
    E_log_active = E_base
    max_replicas = max(4, args.max_replicas)
    CLAMP = float(torch.tensor(7.0, dtype=torch.bfloat16).item())
    EPS = 1e-6

    has_rms = args.mode == "rmsnorm"
    soft_clamp = args.mode == "sglang"
    post_scale = float(args.post_scale) if args.mode == "sglang" else None
    # CRITICAL contract alignment:
    #   RMSNorm mode: Mega-MoE applies NO post-scale -> MegaGate applies routed_scaling_factor = 2.5
    #   SGLang mode : Mega-MoE applies shared_routed_post_scale = 2.5 -> MegaGate uses 1.0 (avoid 6.25x!)
    gate_scale = 2.5 if has_rms else 1.0

    combine_urma, dispatch_urma, disp_exp, use_sentinel = resolve_comm_flags(args, num_ranks)
    b3_kw = resolve_b3_kwargs(args.b3_mode, True)
    scenarios = [s.strip() for s in args.scenarios.split(",") if s.strip()]

    if rank == 0:
        print(
            f"[EPLB CHAIN] EP{num_ranks} ({args.num_nodes}x{args.local_world_size}) | "
            f"cores={args.num_ai_cores} | T={T} | mode={args.mode} (rms={has_rms}, gate_scale={gate_scale}, post_scale={post_scale})\n"
            f"             E_base={E_base} (E_local={e_local_base}) -> E_eplb={E_eplb} (E_local={e_local_eplb}, +{args.redundant_per_rank} redundant/rank)\n"
            f"             comm: combine_urma={combine_urma}, dispatch_urma={dispatch_urma} (E<{disp_exp}), b3={args.b3_mode} | scenarios={scenarios}",
            flush=True,
        )

    # NFS-safe URMA helper build
    if combine_urma:
        if rank == 0:
            ensure_urma_lib()
        dist.barrier(group)
        if local_rank == 0 and rank != 0:
            ensure_urma_lib()
        dist.barrier(group)
        if local_rank != 0:
            ensure_urma_lib()
        dist.barrier(group)

    # Compile Mega-MoE kernels (E_base and E_eplb) on local_rank 0 first
    t_c0 = time.time()
    moe_kernels = {}

    def _compile_moe():
        for tag, E_val in (("E9", E_base), ("E10", E_eplb)):
            moe_kernels[tag] = build_mega_moe_stage4(
                num_ranks=num_ranks,
                num_experts=E_val,
                num_shared_experts=SH,
                num_max_tokens_per_rank=T,
                num_topk=K,
                hidden=H,
                intermediate_hidden=I,
                has_rms_norm=has_rms,
                low_latency=True,
                soft_clamp=soft_clamp,
                shared_routed_post_scale=post_scale,
                combine_urma=combine_urma,
                dispatch_urma=dispatch_urma,
                dispatch_urma_experts=disp_exp,
                use_sentinel_combine=use_sentinel,
                num_ai_cores=args.num_ai_cores,
                **b3_kw,
            )

    if local_rank == 0:
        _compile_moe()
    dist.barrier(group)
    if local_rank != 0:
        _compile_moe()
    dist.barrier(group)

    # Pre-compile MegaGate kernels (decode + physical_map) on local_rank 0 first
    _tmp_x = torch.randn((T, H), dtype=torch.bfloat16, device="npu")
    _tmp_w = torch.randn((576, H), dtype=torch.bfloat16, device="npu")
    _tmp_b = torch.zeros((576,), dtype=torch.float32, device="npu")
    _tmp_mp = torch.zeros((576, max_replicas), dtype=torch.int32, device="npu")
    _tmp_lc = torch.ones((576,), dtype=torch.int32, device="npu")

    def _compile_gate():
        bf16_mega_gate(_tmp_x, _tmp_w, bias=_tmp_b, ids_dtype="int64", routed_scaling_factor=gate_scale)
        bf16_mega_gate(
            _tmp_x, _tmp_w, bias=_tmp_b, ids_dtype="int64", routed_scaling_factor=gate_scale,
            to_physical_map=_tmp_mp, logical_count=_tmp_lc, ep_rank=rank,
        )
        torch.npu.synchronize()

    if local_rank == 0:
        _compile_gate()
    dist.barrier(group)
    if local_rank != 0:
        _compile_gate()
    dist.barrier(group)
    del _tmp_x, _tmp_w, _tmp_b, _tmp_mp, _tmp_lc

    if rank == 0:
        print(f"[EPLB CHAIN] Compiled/loaded Mega-MoE (E9/E10) + MegaGate (decode+pmap) in {time.time() - t_c0:.2f}s", flush=True)

    # Allocate SymmBuffer large enough for E10
    kern_e9, lay_e9 = moe_kernels["E9"]
    kern_e10, lay_e10 = moe_kernels["E10"]
    req_bytes = max(lay_e9.num_aligned_bytes, lay_e10.num_aligned_bytes) + lay_e10.trace_bytes
    rank_hosts = [r // args.local_world_size for r in range(num_ranks)]
    comm_name = group._get_backend(torch.device("npu")).get_hccl_comm_name(rank)
    try:
        raw_handle = deep_gemm._C.SymmBuffer(rank, num_ranks, comm_name, req_bytes, rank_hosts)
    except TypeError:
        raw_handle = deep_gemm._C.SymmBuffer(rank, num_ranks, comm_name, req_bytes)
    buf_u8 = raw_handle.buffer.view(torch.uint8)
    peer_offsets = torch.tensor(
        [p - raw_handle.buffer_ptrs[rank] for p in raw_handle.buffer_ptrs], dtype=torch.int64, device="npu"
    )
    urma_mgr = None
    if combine_urma:
        urma_mgr = UrmaChannelManager(
            hccl_group_name=comm_name,
            buf_u8=buf_u8,
            rank_idx=rank,
            num_ranks=num_ranks,
            rank_hosts=rank_hosts,
            buffer_name="tl_mega_moe_eplb_chain",
            num_jetties=args.num_ai_cores,
        )
    torch.npu.synchronize()
    dist.barrier(group)

    # Shared weights, RMS weight, and Gate weight (identical across ranks)
    sh1_raw = make_npu_fp8((2 * SH * I, H), 34000)
    sh2_raw = make_npu_fp8((H, SH * I), 35000)
    sh1_t, sh2_t = transform_weights_stage4(sh1_raw, sh2_raw)
    rms_w = (
        torch.randn((H,), dtype=torch.bfloat16, device="npu", generator=torch.Generator(device="npu").manual_seed(36000))
        * 0.25
        + 1.0
    ).contiguous()
    gate_w = (
        torch.randn((576, H), dtype=torch.bfloat16, device="cpu", generator=torch.Generator(device="cpu").manual_seed(77777))
        * (1.0 / math.sqrt(H))
    ).to("npu").contiguous()

    # Base E9 weights for this rank (logical IDs rank*9 .. rank*9+8)
    base_log_ids = [rank * e_local_base + s for s in range(e_local_base)]
    w1_e9_raw, w2_e9_raw = build_base_expert_weights_for_logical_ids(base_log_ids, H, I)
    w1_e9_t, w2_e9_t = transform_weights_stage4(w1_e9_raw, w2_e9_raw)
    w1_e9_t = (
        w1_e9_t[0].reshape(-1, w1_e9_t[0].shape[-2], w1_e9_t[0].shape[-1]).contiguous(),
        w1_e9_t[1].reshape(-1, w1_e9_t[1].shape[-2], w1_e9_t[1].shape[-1]).contiguous(),
    )
    w2_e9_t = (
        w2_e9_t[0].reshape(-1, w2_e9_t[0].shape[-2], w2_e9_t[0].shape[-1]).contiguous(),
        w2_e9_t[1].reshape(-1, w2_e9_t[1].shape[-2], w2_e9_t[1].shape[-1]).contiguous(),
    )

    def materialize_e10_weights(phy2log: list[int]):
        my_log_ids = [phy2log[rank * e_local_eplb + s] for s in range(e_local_eplb)]
        w1_r, w2_r = build_base_expert_weights_for_logical_ids(my_log_ids, H, I)
        w1_t, w2_t = transform_weights_stage4(w1_r, w2_r)
        w1_t = (
            w1_t[0].reshape(-1, w1_t[0].shape[-2], w1_t[0].shape[-1]).contiguous(),
            w1_t[1].reshape(-1, w1_t[1].shape[-2], w1_t[1].shape[-1]).contiguous(),
        )
        w2_t = (
            w2_t[0].reshape(-1, w2_t[0].shape[-2], w2_t[0].shape[-1]).contiguous(),
            w2_t[1].reshape(-1, w2_t[1].shape[-2], w2_t[1].shape[-1]).contiguous(),
        )
        return w1_r, w2_r, w1_t, w2_t

    def make_scenario_inputs(scenario: str, step_idx: int):
        g = torch.Generator(device="cpu").manual_seed(120000 + step_idx * 1000 + rank)
        x_bf16 = (torch.randn((T, H), dtype=torch.float32, generator=g, device="cpu") * 0.5).to(torch.bfloat16).to("npu").contiguous()
        x_fp8, x_sf = quantize_bf16_to_mxfp8_npu(x_bf16)

        bias = torch.zeros((576,), dtype=torch.float32, device="cpu")
        if E_log_active < 576:
            bias[E_log_active:] = -1e4
        if scenario == "hotspot":
            # Concentrate hot logical experts onto hot ranks (rank 0 on EP8; ranks 0..7 on EP64)
            # so pre-EPLB hot rank receives ~2.2x-2.8x load, and 1 redundant slot/rank can split them!
            num_hot_ranks = max(1, num_ranks // 8)
            for hr in range(num_hot_ranks):
                for s in range(8):
                    hot_e = hr * e_local_base + s
                    bias[hot_e] = float(args.hotspot_bias)
        return x_bf16, x_fp8, x_sf, bias.to("npu").contiguous()

    def exact_physical_recv_counts(topk_idx_local, e_phys: int, e_local: int):
        """Compute ground-truth physical token receive count on THIS rank across all ranks."""
        local_hist = torch.bincount(topk_idx_local.reshape(-1).clamp(min=0), minlength=e_phys).to(torch.int32)
        # Exclude masked (-1) entries explicitly
        valid_mask = (topk_idx_local >= 0) & (topk_idx_local < e_phys)
        local_hist = torch.bincount(topk_idx_local[valid_mask], minlength=e_phys).to(torch.int32)
        dist.all_reduce(local_hist, group=group)
        my_slice = local_hist[rank * e_local : (rank + 1) * e_local].contiguous()
        return my_slice, local_hist

    def make_moe_launcher(kern, layout, w1_t, w2_t, y_out, cum_out):
        ws_slice = buf_u8[: layout.num_aligned_bytes]
        views = layout.slice_views(buf_u8)

        def launch():
            common = (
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
            if combine_urma:
                kern(*common, urma_mgr.device_channels_addr, urma_mgr.urma_rows)
            else:
                kern(*common)

        return launch, views

    def measure_state(
        label: str,
        scenario: str,
        kern,
        layout,
        e_local: int,
        w1_t,
        w2_t,
        x_bf16,
        x_fp8,
        x_sf,
        bias,
        to_phys_t,
        log_cnt_t,
        use_pmap: bool,
        do_init: bool = True,
    ):
        ws_slice = buf_u8[: layout.num_aligned_bytes]
        if do_init:
            torch.npu.synchronize()
            dist.barrier(group)
            layout.init_workspace(ws_slice, use_sentinel=use_sentinel)
            torch.npu.synchronize()
            dist.barrier(group)

        y_out = torch.full((T, H), float("nan"), dtype=torch.bfloat16, device="npu")
        cum_out = torch.zeros((e_local,), dtype=torch.int32, device="npu")
        launch_moe, views = make_moe_launcher(kern, layout, w1_t, w2_t, y_out, cum_out)
        views["in_x"][:T].copy_(x_fp8)
        views["in_x_sf"][:T].copy_(x_sf.view(torch.uint16))

        def launch_gate():
            if use_pmap:
                bf16_mega_gate(
                    x_bf16, gate_w, bias=bias, ids_dtype="int64", routed_scaling_factor=gate_scale,
                    to_physical_map=to_phys_t, logical_count=log_cnt_t, ep_rank=rank,
                    out=(views["topk_idx"][:T], views["topk_weights"][:T]),
                )
            else:
                bf16_mega_gate(
                    x_bf16, gate_w, bias=bias, ids_dtype="int64", routed_scaling_factor=gate_scale,
                    out=(views["topk_idx"][:T], views["topk_weights"][:T]),
                )

        def launch_chain():
            launch_gate()
            launch_moe()

        # 1. Functional run + determinism + exact cum_stats check
        launch_chain()
        torch.npu.synchronize()
        dist.barrier(group)
        y1 = y_out[:T].clone()
        gt_my, global_hist = exact_physical_recv_counts(views["topk_idx"][:T], e_local * num_ranks, e_local)
        cum_err_1 = int(sum_all(float((cum_out - gt_my).abs().sum().item()), group))

        launch_chain()
        torch.npu.synchronize()
        dist.barrier(group)
        y2 = y_out[:T].clone()
        cum_err_2 = int(sum_all(float((cum_out - 2 * gt_my).abs().sum().item()), group))

        det_neq = int(sum_all(float((y1.view(torch.int16) != y2.view(torch.int16)).sum().item()), group))
        nan_tot = int(sum_all(float((torch.isnan(y1.float()).sum() + torch.isinf(y1.float()).sum()).item()), group))

        # Rank load distribution stats
        per_rank_toks = global_hist.view(num_ranks, e_local).sum(dim=1)
        max_rank_tok = int(per_rank_toks.max().item())
        min_rank_tok = int(per_rank_toks.min().item())
        hot_rank = int(per_rank_toks.argmax().item())
        avg_rank_tok = float(T * K)
        imbal_ratio = max_rank_tok / avg_rank_tok
        redundant_slot_toks = int(global_hist.view(num_ranks, e_local)[:, e_local_base:].sum().item()) if e_local > e_local_base else 0

        # 2. Standalone MegaGate timing (decode + physical_map separately via msprof)
        p_gdec = bench_kernel_timing(
            launch_gate, kernel_names="mega_gate_decode",
            num_warmups=args.warmups, num_tests=args.tests, group=group,
        )
        gdec_max, gdec_mean, _ = gather_stats(p_gdec.dur_us, group, num_ranks)
        if use_pmap:
            p_gmap = bench_kernel_timing(
                launch_gate, kernel_names="mega_gate_physical_map",
                num_warmups=args.warmups, num_tests=args.tests, group=group,
            )
            gmap_max, gmap_mean, _ = gather_stats(p_gmap.dur_us, group, num_ranks)
        else:
            gmap_max = gmap_mean = 0.0

        # 3. Standalone Mega-MoE timing (msprof on `kernel` ONLY — zero gate/quant contamination!)
        # Re-populate views["topk_idx"] / ["topk_weights"] once before standalone MoE bench
        launch_gate()
        torch.npu.synchronize()
        dist.barrier(group)
        p_moe = bench_kernel_timing(
            launch_moe, kernel_names="kernel",
            num_warmups=args.warmups, num_tests=args.tests, group=group,
        )
        moe_max, moe_mean, moe_min = gather_stats(p_moe.dur_us, group, num_ranks)
        # Gather hot-rank MAD%
        mad_local = float(getattr(p_moe, "aic_mad", 0.0)) * 100.0
        mad_list = [torch.zeros(1, dtype=torch.float32, device="npu") for _ in range(num_ranks)]
        dist.all_gather(mad_list, torch.tensor([mad_local], dtype=torch.float32, device="npu"), group=group)
        hot_mad_pct = round(float(mad_list[hot_rank].item()), 2)

        # Hot-rank MFU% based on actual hot_rank FLOPs (routed + shared)
        hot_ops = 6 * (max_rank_tok + T * SH) * H * I
        peak_gflops = ASCEND950DT_32_PEAK_MXFP8_GFLOPS * (args.num_ai_cores / 32.0)
        hot_mfu_pct = round(100.0 * (hot_ops / ((moe_max / 1000.0) * 1e6)) / peak_gflops, 2) if moe_max > 0 else 0.0

        # 4. E2E Chained wall-clock timing (same-stream Gate -> MoE via torch.npu.Event)
        e2e_local = bench_e2e_events(launch_chain, args.warmups, args.tests, group)
        e2e_max, e2e_mean, _ = gather_stats(e2e_local, group, num_ranks)

        rec = dict(
            scenario=scenario,
            state=label,
            E_local=e_local,
            E_phys=e_local * num_ranks,
            T=T,
            mode=args.mode,
            hot_rank=hot_rank,
            max_rank_tok=max_rank_tok,
            min_rank_tok=min_rank_tok,
            imbalance_ratio=round(imbal_ratio, 2),
            redundant_slot_toks=redundant_slot_toks,
            gate_decode_us=round(gdec_max, 2),
            gate_pmap_us=round(gmap_max, 2),
            gate_sum_us=round(gdec_max + gmap_max, 2),
            moe_max_us=round(moe_max, 2),
            moe_mean_us=round(moe_mean, 2),
            moe_min_us=round(moe_min, 2),
            kernel_sum_us=round(gdec_max + gmap_max + moe_max, 2),
            hot_mad_pct=hot_mad_pct,
            hot_mfu_pct=hot_mfu_pct,
            e2e_max_us=round(e2e_max, 2),
            e2e_mean_us=round(e2e_mean, 2),
            det_neq=det_neq,
            nan=nan_tot,
            cum_err_1step=cum_err_1,
            cum_err_2step=cum_err_2,
        )
        return y1, rec, views["topk_idx"][:T].clone(), views["topk_weights"][:T].clone()

    all_rows = []
    eplb_summaries = []
    any_fail = False

    for sc_idx, scenario in enumerate(scenarios):
        if rank == 0:
            print(f"\n==================== SCENARIO: {scenario.upper()} (T={T}, {args.mode}) ====================", flush=True)

        # Generate 6 steps of inputs (steps 0..2 pre-EPLB, steps 3..5 post-EPLB; step 0 also used for A/B timing & parity)
        x0_bf16, x0_fp8, x0_sf, bias_sc = make_scenario_inputs(scenario, step_idx=sc_idx * 10 + 0)

        # --- State 1: Baseline E9 (No redundant experts, No physical_map) ---
        y_e9, rec_e9, _, _ = measure_state(
            "Baseline_E9", scenario, kern_e9, lay_e9, e_local_base, w1_e9_t, w2_e9_t,
            x0_bf16, x0_fp8, x0_sf, bias_sc, None, None, use_pmap=False, do_init=True,
        )
        rec_e9["delta_moe_vs_e9_us"] = 0.0
        rec_e9["delta_moe_vs_pre_us"] = 0.0
        rec_e9["delta_e2e_vs_e9_us"] = 0.0

        # --- State 2: E10 Pre-EPLB (1 redundant slot/rank compiled, 1:1 physical map, redundant slots idle) ---
        to_phys_pre, log_cnt_pre, phy2log_pre = build_1to1_eplb_map(num_ranks, e_local_base, e_local_eplb, max_replicas)
        to_phys_t = torch.tensor(to_phys_pre, dtype=torch.int32, device="npu").contiguous()
        log_cnt_t = torch.tensor(log_cnt_pre, dtype=torch.int32, device="npu").contiguous()
        w1_pre_r, w2_pre_r, w1_pre_t, w2_pre_t = materialize_e10_weights(phy2log_pre)

        y_pre, rec_pre, _, _ = measure_state(
            "E10_PreEPLB", scenario, kern_e10, lay_e10, e_local_eplb, w1_pre_t, w2_pre_t,
            x0_bf16, x0_fp8, x0_sf, bias_sc, to_phys_t, log_cnt_t, use_pmap=True, do_init=True,
        )
        neq_pre_vs_e9 = int(sum_all(float((y_pre.view(torch.int16) != y_e9.view(torch.int16)).sum().item()), group))
        rec_pre["neq_vs_e9"] = neq_pre_vs_e9
        rec_pre["delta_moe_vs_e9_us"] = round(rec_pre["moe_max_us"] - rec_e9["moe_max_us"], 2)
        rec_pre["delta_moe_vs_pre_us"] = 0.0
        rec_pre["delta_e2e_vs_e9_us"] = round(rec_pre["e2e_max_us"] - rec_e9["e2e_max_us"], 2)

        # --- Continuous Closed-Loop EPLB Demonstration (NO workspace reset between pre-steps -> remap -> post-steps!) ---
        # Window 1 (3 continuous steps): run megagate -> mega-moe, accumulate cum_stats, verify exactness
        ws_e10 = buf_u8[: lay_e10.num_aligned_bytes]
        torch.npu.synchronize()
        dist.barrier(group)
        lay_e10.init_workspace(ws_e10, use_sentinel=use_sentinel)
        torch.npu.synchronize()
        dist.barrier(group)

        y_loop = torch.full((T, H), float("nan"), dtype=torch.bfloat16, device="npu")
        cum_loop = torch.zeros((e_local_eplb,), dtype=torch.int32, device="npu")
        launch_moe_pre, views_e10 = make_moe_launcher(kern_e10, lay_e10, w1_pre_t, w2_pre_t, y_loop, cum_loop)
        gt_cum_pre = torch.zeros((e_local_eplb,), dtype=torch.int32, device="npu")

        for s_i in range(3):
            xs_bf16, xs_fp8, xs_sf, bs = make_scenario_inputs(scenario, step_idx=sc_idx * 10 + s_i)
            views_e10["in_x"][:T].copy_(xs_fp8)
            views_e10["in_x_sf"][:T].copy_(xs_sf.view(torch.uint16))
            bf16_mega_gate(
                xs_bf16, gate_w, bias=bs, ids_dtype="int64", routed_scaling_factor=gate_scale,
                to_physical_map=to_phys_t, logical_count=log_cnt_t, ep_rank=rank,
                out=(views_e10["topk_idx"][:T], views_e10["topk_weights"][:T]),
            )
            launch_moe_pre()
            torch.npu.synchronize()
            dist.barrier(group)
            gt_step, _ = exact_physical_recv_counts(views_e10["topk_idx"][:T], E_eplb, e_local_eplb)
            gt_cum_pre += gt_step

        pre_3step_cum_err = int(sum_all(float((cum_loop - gt_cum_pre).abs().sum().item()), group))

        # Gather cum_stats across all ranks -> aggregate physical -> logical loads -> greedy EPLB remap!
        gathered_cum = [torch.zeros((e_local_eplb,), dtype=torch.int32, device="npu") for _ in range(num_ranks)]
        dist.all_gather(gathered_cum, cum_loop, group=group)
        all_phy_loads = torch.cat(gathered_cum, dim=0).cpu().tolist()
        logical_loads = [0] * E_log_active
        for p_id, cnt in enumerate(all_phy_loads):
            le = phy2log_pre[p_id]
            if 0 <= le < E_log_active:
                logical_loads[le] += int(cnt)

        to_phys_post, log_cnt_post, phy2log_post = greedy_eplb_assign_redundant(
            logical_loads, num_ranks, e_local_base, args.redundant_per_rank, max_replicas
        )
        # Update device mapping tables IN PLACE + update redundant slot weights + reset cum_stats (NO workspace reset!)
        to_phys_t.copy_(torch.tensor(to_phys_post, dtype=torch.int32, device="npu"))
        log_cnt_t.copy_(torch.tensor(log_cnt_post, dtype=torch.int32, device="npu"))
        w1_post_r, w2_post_r, w1_post_t, w2_post_t = materialize_e10_weights(phy2log_post)
        cum_loop.zero_()
        launch_moe_post, _ = make_moe_launcher(kern_e10, lay_e10, w1_post_t, w2_post_t, y_loop, cum_loop)

        # Window 2 (3 continuous steps WITHOUT init_workspace!): verify seamless dynamic scheduling!
        gt_cum_post = torch.zeros((e_local_eplb,), dtype=torch.int32, device="npu")
        y_post_step0 = None
        for s_i in range(3):
            xs_bf16, xs_fp8, xs_sf, bs = make_scenario_inputs(scenario, step_idx=sc_idx * 10 + s_i)
            views_e10["in_x"][:T].copy_(xs_fp8)
            views_e10["in_x_sf"][:T].copy_(xs_sf.view(torch.uint16))
            bf16_mega_gate(
                xs_bf16, gate_w, bias=bs, ids_dtype="int64", routed_scaling_factor=gate_scale,
                to_physical_map=to_phys_t, logical_count=log_cnt_t, ep_rank=rank,
                out=(views_e10["topk_idx"][:T], views_e10["topk_weights"][:T]),
            )
            launch_moe_post()
            torch.npu.synchronize()
            dist.barrier(group)
            if s_i == 0:
                y_post_step0 = y_loop[:T].clone()
            gt_step, _ = exact_physical_recv_counts(views_e10["topk_idx"][:T], E_eplb, e_local_eplb)
            gt_cum_post += gt_step

        post_3step_cum_err = int(sum_all(float((cum_loop - gt_cum_post).abs().sum().item()), group))

        # --- State 3: E10 Post-EPLB Timing + Cross-Remap Equivalence + FP32 Golden Ref ---
        y_post, rec_post, post_tidx, post_tw = measure_state(
            "E10_PostEPLB", scenario, kern_e10, lay_e10, e_local_eplb, w1_post_t, w2_post_t,
            x0_bf16, x0_fp8, x0_sf, bias_sc, to_phys_t, log_cnt_t, use_pmap=True, do_init=False,
        )
        # Check continuous-loop step0 output matches steady-state post output bit-exact
        neq_cont_vs_post = int(sum_all(float((y_post_step0.view(torch.int16) != y_post.view(torch.int16)).sum().item()), group))
        # Check mathematical equivalence: Post-EPLB (split across replicas on different ranks) vs Pre-EPLB & E9!
        diff_post_pre = (y_post.float() - y_pre.float())
        cos_post_vs_pre_local = float(
            torch.nn.functional.cosine_similarity(y_post.float().reshape(1, -1), y_pre.float().reshape(1, -1)).item()
        )
        rel_post_vs_pre_local = float(diff_post_pre.norm().item() / max(y_pre.float().norm().item(), 1e-12))
        _, cos_post_vs_pre, _ = gather_stats(cos_post_vs_pre_local, group, num_ranks)
        rel_post_vs_pre, _, _ = gather_stats(rel_post_vs_pre_local, group, num_ranks)

        # Verify against full FP32 golden reference using post-EPLB physical weights & mapped topk_idx
        cos_fp32, rel_fp32, _ = verify_sampled_fp32_ref(
            rank, group, x0_fp8, x0_sf, post_tidx, post_tw,
            w1_post_r, w2_post_r, sh1_raw, sh2_raw, rms_w, EPS, CLAMP, y_post,
            has_rms_norm=has_rms, soft_clamp=soft_clamp, shared_routed_post_scale=post_scale,
            has_shared=True, sample_tokens=min(16, T),
        )

        rec_post["delta_moe_vs_e9_us"] = round(rec_post["moe_max_us"] - rec_e9["moe_max_us"], 2)
        rec_post["delta_moe_vs_pre_us"] = round(rec_post["moe_max_us"] - rec_pre["moe_max_us"], 2)
        rec_post["delta_e2e_vs_e9_us"] = round(rec_post["e2e_max_us"] - rec_e9["e2e_max_us"], 2)
        rec_post["delta_e2e_vs_pre_us"] = round(rec_post["e2e_max_us"] - rec_pre["e2e_max_us"], 2)
        rec_post["cos_vs_pre_eplb"] = round(cos_post_vs_pre, 6)
        rec_post["rel_l2_vs_pre_eplb"] = round(rel_post_vs_pre, 6)
        rec_post["cos_fp32"] = round(cos_fp32, 6) if rank == 0 else 0.0
        rec_post["rel_l2_fp32"] = round(rel_fp32, 6) if rank == 0 else 0.0
        rec_post["neq_cont_vs_post"] = neq_cont_vs_post
        rec_post["pre_3step_cum_err"] = pre_3step_cum_err
        rec_post["post_3step_cum_err"] = post_3step_cum_err

        sc_ok = (
            rec_e9["det_neq"] == 0 and rec_e9["nan"] == 0 and rec_e9["cum_err_2step"] == 0
            and rec_pre["det_neq"] == 0 and rec_pre["nan"] == 0 and rec_pre["cum_err_2step"] == 0 and neq_pre_vs_e9 == 0
            and rec_post["det_neq"] == 0 and rec_post["nan"] == 0 and rec_post["cum_err_2step"] == 0
            and pre_3step_cum_err == 0 and post_3step_cum_err == 0 and neq_cont_vs_post == 0
            and cos_post_vs_pre >= 0.9999 and (cos_fp32 >= 0.9999 if rank == 0 else True)
        )
        if not sc_ok:
            any_fail = True

        all_rows.extend([rec_e9, rec_pre, rec_post])
        num_replicated_log = sum(1 for c in log_cnt_post[:E_log_active] if c > 1)
        eplb_summaries.append(dict(
            scenario=scenario,
            replicated_logical_experts=num_replicated_log,
            pre_3step_cum_err=pre_3step_cum_err,
            post_3step_cum_err=post_3step_cum_err,
            neq_pre_vs_e9=neq_pre_vs_e9,
            neq_cont_vs_post=neq_cont_vs_post,
            cos_post_vs_pre=round(cos_post_vs_pre, 6),
            rel_l2_post_vs_pre=round(rel_post_vs_pre, 6),
            cos_fp32=round(cos_fp32, 6) if rank == 0 else 0.0,
            rel_l2_fp32=round(rel_fp32, 6) if rank == 0 else 0.0,
            passed=sc_ok,
        ))

        if rank == 0:
            for r in (rec_e9, rec_pre, rec_post):
                print(
                    f"  [{r['state']:<13s}] E_loc={r['E_local']:2d} | "
                    f"HotTok={r['max_rank_tok']:4d} ({r['imbalance_ratio']:.2f}x) RedTok={r['redundant_slot_toks']:4d} | "
                    f"Gate={r['gate_decode_us']:5.2f}+{r['gate_pmap_us']:4.2f}={r['gate_sum_us']:5.2f}us | "
                    f"MoE={r['moe_max_us']:6.2f}us (dE9={r['delta_moe_vs_e9_us']:+6.2f}, dPre={r['delta_moe_vs_pre_us']:+6.2f}) | "
                    f"E2E={r['e2e_max_us']:6.2f}us (dE9={r['delta_e2e_vs_e9_us']:+6.2f}) | "
                    f"HotMAD={r['hot_mad_pct']:5.1f}% HotMFU={r['hot_mfu_pct']:5.1f}% | "
                    f"det={r['det_neq']} nan={r['nan']} cumErr={r['cum_err_2step']}",
                    flush=True,
                )
            print(
                f"  [CLOSED-LOOP CHECK] {'PASS' if sc_ok else 'FAIL'} | replicated={num_replicated_log} | "
                f"3step_cum_err(pre={pre_3step_cum_err}, post={post_3step_cum_err}) | "
                f"neq(Pre vs E9)={neq_pre_vs_e9} neq(Cont vs Post)={neq_cont_vs_post} | "
                f"Post vs Pre: cos={cos_post_vs_pre:.6f} rel_l2={rel_post_vs_pre:.2e} | "
                f"FP32: cos={cos_fp32:.6f} rel_l2={rel_fp32:.2e}",
                flush=True,
            )

    if rank == 0:
        out_dir = Path(args.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        res_obj = dict(
            meta=dict(
                num_nodes=args.num_nodes,
                local_world_size=args.local_world_size,
                num_ranks=num_ranks,
                num_ai_cores=args.num_ai_cores,
                T=T,
                mode=args.mode,
                has_rms_norm=has_rms,
                gate_scale=gate_scale,
                post_scale=post_scale,
                E_base=E_base,
                E_eplb=E_eplb,
                redundant_per_rank=args.redundant_per_rank,
                combine_urma=combine_urma,
                dispatch_urma=dispatch_urma,
                dispatch_urma_experts=disp_exp,
                b3_mode=args.b3_mode,
                hotspot_bias=args.hotspot_bias,
                passed=(not any_fail),
            ),
            eplb_summaries=eplb_summaries,
            rows=all_rows,
        )
        jp = out_dir / "eplb_chain_results.json"
        cp = out_dir / "eplb_chain_results.csv"
        mp_path = out_dir / "eplb_chain_summary.md"
        jp.write_text(json.dumps(res_obj, indent=2), encoding="utf-8")

        cols = [
            "scenario", "state", "E_local", "E_phys", "T", "hot_rank", "max_rank_tok", "imbalance_ratio",
            "redundant_slot_toks", "gate_decode_us", "gate_pmap_us", "gate_sum_us",
            "moe_max_us", "moe_mean_us", "moe_min_us", "delta_moe_vs_e9_us", "delta_moe_vs_pre_us",
            "kernel_sum_us", "e2e_max_us", "e2e_mean_us", "delta_e2e_vs_e9_us",
            "hot_mad_pct", "hot_mfu_pct", "det_neq", "nan", "cum_err_2step",
        ]
        with cp.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
            w.writeheader()
            for r in all_rows:
                w.writerow(r)

        md = [
            f"# MegaGate + Mega-MoE Single-Redundant-Expert EPLB Chain Report (EP{num_ranks}, {args.num_ai_cores}-AIC, {args.mode}, T={T})",
            "",
            f"- Overall Status: **{'PASS' if not any_fail else 'FAIL'}**",
            f"- Topology: `{args.num_nodes}x{args.local_world_size} = EP{num_ranks}` | `E_base={E_base} (E_local=9)` -> `E_eplb={E_eplb} (E_local={e_local_eplb})` | `URMA={combine_urma}`, `DispURMA={dispatch_urma}(E<{disp_exp})`, `B3={args.b3_mode}`",
            "",
            "| Scenario | State | E_loc | HotTok (Imbal) | RedTok | Gate Dec+Map (us) | **Mega-MoE Max (us)** | **Δ MoE vs E9** | **Δ MoE vs Pre** | KernelSum (us) | E2E Event (us) | HotMAD% | HotMFU% |",
            "|:---|:---|---:|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for r in all_rows:
            md.append(
                f"| {r['scenario']} | `{r['state']}` | {r['E_local']} | {r['max_rank_tok']} ({r['imbalance_ratio']:.2f}x) | "
                f"{r['redundant_slot_toks']} | {r['gate_decode_us']:.2f}+{r['gate_pmap_us']:.2f} | "
                f"**{r['moe_max_us']:.2f}** | **{r['delta_moe_vs_e9_us']:+.2f}** | **{r['delta_moe_vs_pre_us']:+.2f}** | "
                f"{r['kernel_sum_us']:.2f} | {r['e2e_max_us']:.2f} | {r['hot_mad_pct']:.1f}% | {r['hot_mfu_pct']:.1f}% |"
            )
        md.append("")
        mp_path.write_text("\n".join(md), encoding="utf-8")
        print(f"\n[EPLB CHAIN] Saved -> {mp_path} | {cp} | {jp}", flush=True)
        print(f"[EPLB CHAIN] OVERALL STATUS: {'PASS' if not any_fail else 'FAIL'}", flush=True)

    if urma_mgr is not None:
        urma_mgr.destroy()
    dist.barrier(group)
    dist.destroy_process_group()
    if any_fail and rank == 0:
        sys.exit(1)


def main():
    p = argparse.ArgumentParser(description="Chained MegaGate + Mega-MoE Single-Redundant-Expert EPLB Benchmark")
    p.add_argument("--num-nodes", type=int, default=int(os.environ.get("NNODES", "1")))
    p.add_argument("--node-rank", type=int, default=int(os.environ.get("NODE_RANK", os.environ.get("RUN_NODE_ID", "0"))))
    p.add_argument("--local-world-size", type=int, default=int(os.environ.get("LOCAL_WORLD_SIZE", "8")))
    p.add_argument("--master-addr", type=str, default=os.environ.get("MASTER_ADDR", "127.0.0.1"))
    p.add_argument("--master-port", type=int, default=int(os.environ.get("MASTER_PORT", "29873")))

    p.add_argument("--tokens", type=int, default=96)
    p.add_argument("--num-ai-cores", type=int, default=32)
    p.add_argument("--redundant-per-rank", type=int, default=1)
    p.add_argument("--max-replicas", type=int, default=4)
    p.add_argument("--mode", choices=["rmsnorm", "sglang"], default="rmsnorm")
    p.add_argument("--post-scale", type=float, default=2.5)
    p.add_argument("--prefill", action="store_true", help="Unused (decode low_latency=True); kept for resolve_comm_flags")
    p.add_argument("--scenarios", type=str, default="uniform,hotspot")
    p.add_argument("--hotspot-bias", type=float, default=0.18, help="Positive logit bias on hot logical experts (~3x realistic imbalance)")
    p.add_argument("--b3-mode", choices=["auto", "off", "force"], default="auto")
    p.add_argument("--combine-urma", choices=["auto", "on", "off"], default="auto")
    p.add_argument("--dispatch-urma", choices=["auto", "on", "off"], default="auto")
    p.add_argument("--dispatch-urma-experts", type=int, default=2)
    p.add_argument("--megagate-dir", type=str, default=str(_DEFAULT_MEGAGATE_DIR))
    p.add_argument("--warmups", type=int, default=3)
    p.add_argument("--tests", type=int, default=8)
    p.add_argument("--out-dir", type=str, default=str(_THIS_DIR / "eplb_chain_out"))
    p.add_argument("--precompile-only", action="store_true")
    args = p.parse_args()

    if args.precompile_only:
        run_precompile(args)
        return

    import torch.multiprocessing as mp

    mp.spawn(worker, args=(args,), nprocs=args.local_world_size, join=True)


if __name__ == "__main__":
    main()
