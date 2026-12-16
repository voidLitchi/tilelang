"""Single-Node 8-Card EP64 Decode Proxy Benchmark, 5-Stage Profiler & White-Box Predictor.

Emulates EP64 (E=576 -> E_local=9, 8 nodes x 8 cards) Decode workloads on a single 8x Ascend950DT node
and benchmarks TileLang Stage 4 vs DeepGEMM-Ascend 1:1 to serve as the frozen Decode optimization baseline.

Components:
  1. Layer 1 Proxy Matrix (zero-kernel-change 8-card E=72 -> E_local=9 + E=576 stress):
     - P1_ep64_uniform_r98  : T=96 (B=16, s=6), 98.4% remote routes (matching EP64 63/64 = 16.2 MB/rank)
     - P2_ep64_skew_worst8  : T=96, replays EP64 64-rank Zipf/skew extreme rank & hot experts (>128 / >256)
     - P3_cap1024_ll1       : T=96, SymmBuffer registered capacity=1024 with explicit low_latency=True
     - G1..G6 generalized   : T=4, 16, 24, 192, 384, 768 (E_local=9, 98.4% remote, ll=True)
     - S1_E576_local72      : T=96, full single-node E=576 (E_local=72) AIV0 weight-pipeline stress
  2. Layer 2 5-Stage Hardware Breakdown (opt-in asc_get_system_cycle trace):
     - Splits T_meta, T_first_wave_wait, T_compute_main, T_aiv0_weights, T_tail_comm, T_final_reduce, T_cleanup
  3. Layer 2 White-Box EP64 Predictor + Dynamic Slow-Network Stress Injection:
     - Evaluates Optimistic / Neutral / Pessimistic EP64 inter-node comm scenarios
"""

import argparse
from functools import partial
import json
import math
import os
from pathlib import Path
import sys
import time

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch_npu  # noqa: F401

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import deep_gemm
try:
    from deep_gemm.testing import bench_msprof
    from deep_gemm.testing.envs import init_dist
except ImportError:
    bench_msprof = None
    init_dist = None

from tilelang_mega_moe_stage4 import (
    Stage4WorkspaceLayout,
    build_mega_moe_stage4,
    transform_weights_stage4,
)

PEAK_FP8_TFLOPS = 865.0
NOMINAL_HBM_GBS = 4000.0
PRACTICAL_HBM_GBS = 3463.0

# Calibratable EP64 inter-node communication parameter presets (optimistic / neutral / pessimistic)
# Designed to be replaced directly by 8-node measurements when available.
EP64_COMM_PRESETS = {
    "optimistic": {
        "delta_meta_us": 10.0,
        "delta_rtt_us": 4.0,
        "bw_inter_gbs": 140.0,
        "delta_bar_us": 6.0,
    },
    "neutral": {
        "delta_meta_us": 18.0,
        "delta_rtt_us": 8.0,
        "bw_inter_gbs": 100.0,
        "delta_bar_us": 12.0,
    },
    "pessimistic": {
        "delta_meta_us": 30.0,
        "delta_rtt_us": 15.0,
        "bw_inter_gbs": 70.0,
        "delta_bar_us": 22.0,
    },
}


def make_npu_fp8(shape: tuple[int, ...], seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    torch.npu.manual_seed(seed)
    data = (torch.randn(shape, dtype=torch.bfloat16, device="npu") * 32).to(torch.float8_e4m3fn)
    sf_exp = torch.randint(123, 131, (shape[0], shape[1] // 32), dtype=torch.uint8, device="npu")
    return data, sf_exp.view(torch.int16)


def make_npu_fp4(shape: tuple[int, int, int], seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    torch.npu.manual_seed(seed)
    data = torch.randint(-128, 128, (*shape[:-1], shape[-1] // 2), dtype=torch.int8, device="npu")
    sf_exp = torch.randint(123, 131, (*shape[:-1], shape[-1] // 32), dtype=torch.uint8, device="npu")
    return data, sf_exp.view(torch.int16)


def make_ep64_proxy_topk(
    num_tokens: int,
    num_topk: int,
    num_experts: int,
    rank: int,
    num_ranks: int,
    routing_mode: str,
    seed_offset: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Generate deterministic topk_idx/topk_weights with unique experts per token (safe for low_latency=True).

    Modes:
      - 'uniform'          : standard DeepGEMM uniform routing
      - 'uniform_r98'      : uniform routing with local-rank probability scaled to 1/64 (~98.4% remote, matching EP64)
      - 'ep64_skew_worst8' : offline 64-rank x 576-expert Zipf/skew simulation; maps EP64's busiest/lightest ranks
                             (preserving exact max-of-64 rank & hot-expert counts) onto 8 physical ranks with ~98.4% remote.
    """
    e_local = num_experts // num_ranks
    if routing_mode == "uniform":
        gen = torch.Generator(device="npu").manual_seed(23000 + seed_offset + rank)
        scores = torch.randn((num_tokens, num_experts), dtype=torch.float32, device="npu", generator=gen)
        topk_scores, topk_idx = torch.topk(scores, num_topk, dim=-1, sorted=False)
        return topk_idx.to(torch.int64), torch.softmax(topk_scores, dim=-1)

    if routing_mode == "uniform_r98":
        # Gumbel-top-k with exact marginal weights: local experts get prob 1/64, remote experts share 63/64.
        gen = torch.Generator(device="cpu").manual_seed(23100 + seed_offset + rank)
        probs = torch.full((num_experts,), (63.0 / 64.0) / (num_experts - e_local), dtype=torch.float32, device="cpu")
        probs[rank * e_local : (rank + 1) * e_local] = (1.0 / 64.0) / e_local
        u_rand = torch.empty((num_tokens, num_experts), dtype=torch.float32, device="cpu").uniform_(1e-7, 1.0 - 1e-7, generator=gen)
        scores = probs.log().unsqueeze(0) - (-u_rand.log()).log()
        topk_scores, topk_idx = torch.topk(scores, num_topk, dim=-1, sorted=False)
        return topk_idx.to(device="npu", dtype=torch.int64), torch.softmax(topk_scores, dim=-1).to(device="npu")

    if routing_mode == "ep64_skew_worst8":
        # 1) Simulate full EP64 (64 ranks x 576 experts) skewed popularity matching DeepGEMM test_mega_moe.py
        ep64_ranks = 64
        ep64_experts = ep64_ranks * e_local
        u = (torch.arange(ep64_experts, dtype=torch.float32, device="cpu") + 0.5) / ep64_experts
        base_w = (-u.log()).pow(0.80)
        shared_gen = torch.Generator(device="cpu").manual_seed(26000 + seed_offset)
        grid = base_w.view(e_local, ep64_ranks).clone()
        grid[1::2] = grid[1::2].flip(1)
        rank_perm = torch.randn((ep64_ranks,), dtype=torch.float32, device="cpu", generator=shared_gen).argsort()
        rank_drift = torch.randn((ep64_ranks, 1), dtype=torch.float32, device="cpu", generator=shared_gen).mul(0.15).exp()
        ep64_w = (grid.t()[rank_perm] * rank_drift).reshape(ep64_ranks, e_local)

        # Sample expected rank loads by drawing 64-rank popularity weights; pick top-4 busiest + bottom-4 lightest
        # ranks so the physical 8-rank system keeps total routes conserved while rank 0..3 hit exact EP64 p95-p100 load!
        rank_totals = ep64_w.sum(dim=1)
        order = torch.argsort(rank_totals, descending=True)
        selected_ranks = torch.cat([order[: num_ranks // 2], order[-(num_ranks - num_ranks // 2) :]])
        selected_w = ep64_w[selected_ranks].reshape(num_experts).clone()

        # Also suppress local-rank probability to 1/64 (matching EP64 remote ratio)
        local_slice = slice(rank * e_local, (rank + 1) * e_local)
        remote_sum = selected_w.sum() - selected_w[local_slice].sum()
        local_sum = selected_w[local_slice].sum().clamp_min(1e-12)
        selected_w_for_rank = selected_w.clone()
        selected_w_for_rank[local_slice] *= (remote_sum / 63.0) / local_sum

        gen = torch.Generator(device="cpu").manual_seed(23200 + seed_offset + rank)
        u_rand = torch.empty((num_tokens, num_experts), dtype=torch.float32, device="cpu").uniform_(1e-7, 1.0 - 1e-7, generator=gen)
        scores = selected_w_for_rank.clamp_min(1e-12).log().unsqueeze(0) - (-u_rand.log()).log()
        topk_scores, topk_idx = torch.topk(scores, num_topk, dim=-1, sorted=False)
        return topk_idx.to(device="npu", dtype=torch.int64), torch.softmax(topk_scores, dim=-1).to(device="npu")

    raise ValueError(f"Unknown routing_mode: {routing_mode}")


def predict_ep64_whitebox(stage_us: dict[str, float], comm_mb_64: float, intra_comm_gbs: float) -> dict[str, dict[str, float]]:
    """Predict EP64 end-to-end latency from measured 8-card 5-stage breakdown under Optimistic/Neutral/Pessimistic presets."""
    t_meta = stage_us["T_meta"]
    t_first = stage_us["T_first_wave_wait"]
    t_comp = stage_us["T_compute_main"]
    t_tail = stage_us["T_tail_comm"]
    t_red = stage_us["T_final_reduce"]
    t_cln = stage_us["T_cleanup"]
    # Estimate effective intra-node comm BW observed during the 8-card run (bounded conservatively at 180 GB/s)
    bw_intra = max(intra_comm_gbs, 160.0)
    out = {}
    for name, p in EP64_COMM_PRESETS.items():
        bw_inter = p["bw_inter_gbs"]
        meta_64 = t_meta + p["delta_meta_us"]
        first_64 = t_first + p["delta_rtt_us"]
        # Steady overlapped window: max(compute, cross-node data time)
        comm_data_64_us = (comm_mb_64 * 1e3) / bw_inter  # MB / (GB/s) * 1e3 = us
        steady_64 = max(t_comp, comm_data_64_us * 0.75)  # ~75% of pull+push overlaps steady compute, ~25% in first/tail
        tail_64 = t_tail * (bw_intra / bw_inter) + p["delta_bar_us"]
        total_64 = meta_64 + first_64 + steady_64 + tail_64 + t_red + t_cln
        out[name] = {
            "pred_total_us": round(total_64, 2),
            "meta_64_us": round(meta_64, 2),
            "first_64_us": round(first_64, 2),
            "steady_64_us": round(steady_64, 2),
            "tail_64_us": round(tail_64, 2),
            "reduce_cleanup_us": round(t_red + t_cln, 2),
            "comm_data_floor_us": round(comm_data_64_us, 2),
        }
    return out


def parse_stage_trace(trace_u64: torch.Tensor, measured_dur_us: float) -> dict[str, float]:
    """Decode [32, 16] uint64 asc_get_system_cycle() timestamps into calibrated microsecond phase durations."""
    arr = trace_u64.cpu().to(torch.int64).numpy()
    # Slots:
    # AIV0: 0=start, 1=meta_done, 2=weights_done, 3=end
    # AIC : 4=start, 5=first_r_wait_in, 6=first_r_wait_out, 7=gemms_done, 8=cleanup_done
    # AIV1: 9=start, 10=first_pull_done, 11=main_loop_done, 12=sentinel_sent, 13=end
    t0 = int(min(arr[:, 0].min(), arr[:, 4].min(), arr[:, 9].min()))
    t_end = int(max(arr[:, 3].max(), arr[:, 8].max(), arr[:, 13].max()))
    total_ticks = max(t_end - t0, 1)
    ticks_per_us = total_ticks / max(measured_dur_us, 1e-3)

    def us(ticks: float) -> float:
        return round(float(ticks) / ticks_per_us, 2)

    meta_done = int(arr[:, 1].max())
    # Cores that processed routed block 0 have non-zero slots 5 & 6
    valid_w = arr[:, 6] > 0
    if valid_w.any():
        first_wait_in = int(arr[valid_w, 5].min())
        first_wait_out = int(arr[valid_w, 6].max())
        first_wait_stall = max(0, first_wait_out - first_wait_in)
    else:
        first_wait_in = meta_done
        first_wait_out = meta_done
        first_wait_stall = 0

    first_pull_done = int(arr[:, 10].max()) if (arr[:, 10] > 0).any() else meta_done
    aiv0_w_done = int(arr[:, 2].max())
    aic_gemms_done = int(arr[:, 7].max())
    aiv1_main_done = int(arr[:, 11].max())
    sentinel_sent = int(arr[:, 12].max())
    reduce_end = int(max(arr[:, 3].max(), arr[:, 13].max()))
    cleanup_end = int(arr[:, 8].max())

    # Partition timeline into non-overlapping additive phases summing to measured_dur_us:
    # [t0 -> meta_done] -> [meta_done -> first_wait_out] -> [first_wait_out -> aic_gemms_done]
    # -> [aic_gemms_done -> sentinel_sent] -> [sentinel_sent -> reduce_end] -> [reduce_end -> cleanup_end]
    p_meta = max(0, meta_done - t0)
    p_first = max(0, first_wait_out - meta_done)
    p_comp = max(0, aic_gemms_done - max(first_wait_out, meta_done))
    p_tail = max(0, sentinel_sent - max(aic_gemms_done, first_wait_out))
    p_red = max(0, reduce_end - max(sentinel_sent, aic_gemms_done))
    p_cln = max(0, cleanup_end - reduce_end)

    return {
        "ticks_per_us": round(float(ticks_per_us), 3),
        "T_total_cal": round(measured_dur_us, 2),
        "T_meta": us(p_meta),
        "T_first_wave_wait": us(p_first),
        "T_aic_wait_b0_stall": us(first_wait_stall),
        "T_first_pull_from_meta": us(max(0, first_pull_done - meta_done)),
        "T_compute_main": us(p_comp),
        "T_aiv0_weights_span": us(max(0, aiv0_w_done - meta_done)),
        "T_aiv1_main_span": us(max(0, aiv1_main_done - t0)),
        "T_tail_comm": us(p_tail),
        "T_final_reduce": us(p_red),
        "T_cleanup": us(p_cln),
    }


def worker(local_rank: int, args):
    torch.npu.set_device(local_rank)
    rank, num_ranks, group = init_dist(local_rank, args.world_size)
    # Warm up ProcessGroupHCCL before SymmBuffer acquires AIV UBMEM channels
    _hccl_warm = torch.ones(4, dtype=torch.float32, device=f"npu:{local_rank}")
    dist.all_reduce(_hccl_warm, group=group)
    torch.npu.synchronize()
    H, I, K, SH = args.hidden, args.intermediate, args.topk, args.shared
    CLAMP = float(torch.tensor(args.clamp, dtype=torch.bfloat16).item())
    EPS = args.rms_eps

    # Build the complete benchmark suite
    suite = [
        # --- Primary EP64 Proxy Cases (E=72 -> E_local=9, T=96 = B16 x s6) ---
        {"tag": "P1_ep64_uniform_r98",  "E": 72,  "T": 96,  "cap": 96,   "routing": "uniform_r98",      "ll": True, "trace": True},
        {"tag": "P2_ep64_skew_worst8",  "E": 72,  "T": 96,  "cap": 96,   "routing": "ep64_skew_worst8", "ll": True, "trace": True},
        {"tag": "P3_ep64_cap1024_ll1",  "E": 72,  "T": 96,  "cap": 1024, "routing": "uniform_r98",      "ll": True, "trace": False},
        # --- Generalized EP64 Decode Shapes (E=72 -> E_local=9, 98.4% remote) ---
        {"tag": "G1_ep64_B4_s1",        "E": 72,  "T": 4,   "cap": 4,    "routing": "uniform_r98",      "ll": True, "trace": False},
        {"tag": "G2_ep64_B16_s1",       "E": 72,  "T": 16,  "cap": 16,   "routing": "uniform_r98",      "ll": True, "trace": False},
        {"tag": "G3_ep64_B4_s6",        "E": 72,  "T": 24,  "cap": 24,   "routing": "uniform_r98",      "ll": True, "trace": False},
        {"tag": "G4_ep64_B32_s6",       "E": 72,  "T": 192, "cap": 192,  "routing": "uniform_r98",      "ll": True, "trace": False},
        {"tag": "G5_ep64_B64_s6",       "E": 72,  "T": 384, "cap": 384,  "routing": "uniform_r98",      "ll": True, "trace": False},
        {"tag": "G6_ep64_B128_s6",      "E": 72,  "T": 768, "cap": 768,  "routing": "uniform_r98",      "ll": True, "trace": False},
        # --- Single-Node Full-E Weight-Pipeline Stress (E=576 -> E_local=72, T=96) ---
        {"tag": "S1_E576_local72_B16s6","E": 576, "T": 96,  "cap": 96,   "routing": "uniform",          "ll": True, "trace": True},
    ]
    if args.only_tags:
        wanted = set(args.only_tags)
        suite = [c for c in suite if c["tag"] in wanted]

    # Allocate SymmBuffer sized to the larger of AscendC and dual-bank TileLang workspace (+ trace headroom).
    from types import SimpleNamespace
    from tilelang_mega_moe_stage4 import Stage4WorkspaceLayout

    max_e = max(c["E"] for c in suite)
    max_cap = max(c["cap"] for c in suite)
    req_bytes = deep_gemm._C.get_symm_buffer_size_for_mega_moe(
        num_ranks, max_e, max_cap, K, H, I, "fp8xfp4", "swiglu", SH
    )[0]
    for c in suite:
        ac_nb = deep_gemm._C.get_symm_buffer_size_for_mega_moe(
            num_ranks, c["E"], c["cap"], K, H, I, "fp8xfp4", "swiglu", SH
        )[0]
        tl_nb = Stage4WorkspaceLayout(num_ranks, c["E"], SH, c["cap"], K, H, I).num_aligned_bytes
        if c["trace"]:
            tl_nb += 4096
        req_bytes = max(req_bytes, ac_nb, tl_nb)
    comm_name = group._get_backend(torch.device("npu")).get_hccl_comm_name(rank)
    raw_handle = deep_gemm._C.SymmBuffer(rank, num_ranks, comm_name, req_bytes)
    torch.npu.synchronize()
    dist.barrier(group)
    raw_base = SimpleNamespace(group=group, handle=raw_handle, buffer=raw_handle.buffer)
    # Latch max (E, cap) progress_blocks on the underlying C++ SymmBuffer first!
    base = deep_gemm.SymmBuffer(group, max_e, max_cap, K, H, I, num_shared_experts=SH, base=raw_base)

    # Pre-compile TileLang Stage 4 kernels on rank 0 first (avoid concurrent JIT cache race), then load on all ranks
    unique_tl_keys = []
    for c in suite:
        key = (c["E"], c["cap"], c["ll"])
        if key not in unique_tl_keys:
            unique_tl_keys.append(key)

    tl_kernels = {}
    t_comp0 = time.time()
    if rank == 0:
        for (E, cap, ll) in unique_tl_keys:
            tl_kernels[(E, cap, ll)] = build_mega_moe_stage4(
                num_ranks=num_ranks, num_experts=E, num_shared_experts=SH,
                num_max_tokens_per_rank=cap, num_topk=K, hidden=H, intermediate_hidden=I,
                has_rms_norm=True, low_latency=ll,
            )
    dist.barrier(group)
    if rank != 0:
        for (E, cap, ll) in unique_tl_keys:
            tl_kernels[(E, cap, ll)] = build_mega_moe_stage4(
                num_ranks=num_ranks, num_experts=E, num_shared_experts=SH,
                num_max_tokens_per_rank=cap, num_topk=K, hidden=H, intermediate_hidden=I,
                has_rms_norm=True, low_latency=ll,
            )
    dist.barrier(group)
    if rank == 0:
        print(f"[EP64-PROXY] Compiled/loaded {len(unique_tl_keys)} TileLang kernels in {time.time() - t_comp0:.2f}s", flush=True)

    # Pre-compile AscendC kernels across ranks
    deep_gemm._C.set_dry_run(True)
    try:
        for c in suite[rank::num_ranks]:
            sb_tmp = deep_gemm.SymmBuffer(group, c["E"], c["cap"], K, H, I, num_shared_experts=SH, base=base)
            e_loc = c["E"] // num_ranks
            w1_raw = make_npu_fp4((e_loc, 2 * I, H), 20000)
            w2_raw = make_npu_fp4((e_loc, H, I), 21000)
            w1_t, w2_t = deep_gemm.transform_weights_for_mega_moe(w1_raw, w2_raw)
            sh1_t, sh2_t = deep_gemm.transform_weights_for_mega_moe(
                make_npu_fp8((2 * SH * I, H), 24000), make_npu_fp8((H, SH * I), 25000)
            )
            y_tmp = torch.empty((c["T"], H), dtype=torch.bfloat16, device="npu")
            rms_tmp = torch.ones((H,), dtype=torch.bfloat16, device="npu")
            deep_gemm.fp8_fp4_mega_moe(
                y_tmp, w1_t, w2_t, sb_tmp,
                shared_l1_weights=sh1_t, shared_l2_weights=sh2_t,
                activation_clamp=CLAMP, rms_weight=rms_tmp, rms_eps=EPS, low_latency=c["ll"],
            )
            sb_tmp.destroy()
    finally:
        deep_gemm._C.set_dry_run(False)
    dist.barrier(group)

    # Cache weights per E
    weights_cache = {}
    def get_weights(E: int):
        if E not in weights_cache:
            e_loc = E // num_ranks
            w1_raw = make_npu_fp4((e_loc, 2 * I, H), 20000 + rank)
            w2_raw = make_npu_fp4((e_loc, H, I), 21000 + rank)
            w1_t, w2_t = transform_weights_stage4(w1_raw, w2_raw)
            w1_t = (
                w1_t[0].reshape(-1, w1_t[0].shape[-2], w1_t[0].shape[-1]).contiguous(),
                w1_t[1].reshape(-1, w1_t[1].shape[-2], w1_t[1].shape[-1]).contiguous(),
            )
            w2_t = (
                w2_t[0].reshape(-1, w2_t[0].shape[-2], w2_t[0].shape[-1]).contiguous(),
                w2_t[1].reshape(-1, w2_t[1].shape[-2], w2_t[1].shape[-1]).contiguous(),
            )
            sh1_raw = make_npu_fp8((2 * SH * I, H), 24000)
            sh2_raw = make_npu_fp8((H, SH * I), 25000)
            sh1_t, sh2_t = transform_weights_stage4(sh1_raw, sh2_raw)
            w1_ac, w2_ac = deep_gemm.transform_weights_for_mega_moe(w1_raw, w2_raw)
            sh1_ac, sh2_ac = deep_gemm.transform_weights_for_mega_moe(sh1_raw, sh2_raw)
            weights_cache[E] = (w1_t, w2_t, sh1_t, sh2_t, w1_ac, w2_ac, sh1_ac, sh2_ac)
        return weights_cache[E]

    rms_w = torch.randn((H,), dtype=torch.bfloat16, device="npu", generator=torch.Generator(device="npu").manual_seed(26000))
    all_records = []

    for c in suite:
        tag, E, T, cap, routing, ll = c["tag"], c["E"], c["T"], c["cap"], c["routing"], c["ll"]
        e_loc = E // num_ranks
        w1_t, w2_t, sh1_t, sh2_t, w1_ac, w2_ac, sh1_ac, sh2_ac = get_weights(E)
        kernel_tl, ws_layout = tl_kernels[(E, cap, ll)]

        sb = deep_gemm.SymmBuffer(group, E, cap, K, H, I, num_shared_experts=SH, base=base)
        buf_u8 = sb.buffer.view(torch.uint8)
        peer_offsets = torch.tensor(
            [p - sb.handle.buffer_ptrs[rank] for p in sb.handle.buffer_ptrs], dtype=torch.int64, device="npu"
        )

        x_fp8, x_sf = make_npu_fp8((T, H), 22000 + rank)
        topk_idx, topk_w = make_ep64_proxy_topk(T, K, E, rank, num_ranks, routing, seed_offset=0)

        # Clean zero & fill for TileLang
        torch.npu.synchronize()
        dist.barrier(group)
        buf_u8[: ws_layout.num_aligned_bytes].zero_()
        torch.npu.synchronize()
        dist.barrier(group)
        views = ws_layout.slice_views(buf_u8)
        views["in_x"][:T].copy_(x_fp8)
        views["in_x_sf"][:T].copy_(x_sf.view(torch.uint16))
        views["topk_idx"][:T].copy_(topk_idx)
        views["topk_weights"][:T].copy_(topk_w)
        torch.npu.synchronize()
        dist.barrier(group)

        y_tl = torch.full((cap, H), float("nan"), dtype=torch.bfloat16, device="npu")
        y_ac = torch.full((T, H), float("nan"), dtype=torch.bfloat16, device="npu")
        cum_tl = torch.zeros((e_loc,), dtype=torch.int32, device="npu")
        cum_ac = torch.zeros((e_loc,), dtype=torch.int32, device="npu")

        def run_tl():
            kernel_tl(
                buf_u8[: ws_layout.num_aligned_bytes],
                peer_offsets,
                views["in_x"], views["in_x_sf"],
                views["r_l1_x"], views["r_l1_sf"],
                views["r_l2_x"], views["r_l2_sf"], views["r_out"],
                views["sh_l2_x"], views["sh_l2_sf"], views["sh_out"],
                w1_t[0], w1_t[1], w2_t[0], w2_t[1],
                sh1_t[0], sh1_t[1], sh2_t[0], sh2_t[1],
                rms_w, y_tl, cum_tl,
                T, rank, CLAMP, EPS,
            )

        def run_ac():
            deep_gemm.fp8_fp4_mega_moe(
                y_ac, w1_ac, w2_ac, sb,
                shared_l1_weights=sh1_ac, shared_l2_weights=sh2_ac,
                cumulative_local_expert_recv_stats=cum_ac,
                activation_clamp=CLAMP, rms_weight=rms_w, rms_eps=EPS, low_latency=ll,
            )

        # 1) TileLang warmup + benchmark + output snapshot
        for _ in range(3):
            run_tl()
        torch.npu.synchronize()
        dist.barrier(group)
        y_tl_ref = y_tl[:T].clone()
        p_tl = bench_msprof(run_tl, kernel_names="kernel", barrier_comm_profiling=True, backend="fast")

        # Routing & memory stats from TileLang's completed recv stats
        rc = views["expert_recv_stats"].cpu()
        per_exp = rc.sum(dim=0)
        num_recv = int(per_exp.sum())
        num_touched = int((per_exp > 0).sum())
        num_remote = num_recv - int(rc[rank].sum())
        max_exp = int(per_exp.max())
        m_blks = int(((per_exp + 255) // 256).sum())
        exp_gt128 = int((per_exp > 128).sum())

        flops = 6 * H * I * (num_recv + T * SH)
        w_routed_b = 3 * H * I * num_touched / 2
        w_shared_b = 3 * H * I * SH
        act_b = num_recv * (3 * H + 2 * I) + T * (3 * H + 2 * I * SH)
        sf_b = (3 * H * I * (num_touched + SH) / 32) + (num_recv + T * SH) * (H + I) / 32
        hbm_b = w_routed_b + w_shared_b + act_b + sf_b
        comm_b = num_remote * H * 3

        # 2) Optional Layer 2: 5-stage hardware cycle breakdown on TileLang (while views are populated)
        stage_breakdown = None
        ep64_pred = None
        if c["trace"]:
            trace_off = ws_layout.num_aligned_bytes
            assert buf_u8.numel() >= trace_off + 4096, "Base buffer too small for trace_off"
            if rank == 0:
                k_tr, _ = build_mega_moe_stage4(
                    num_ranks=num_ranks, num_experts=E, num_shared_experts=SH,
                    num_max_tokens_per_rank=cap, num_topk=K, hidden=H, intermediate_hidden=I,
                    has_rms_norm=True, low_latency=ll, trace_offset_bytes=trace_off,
                )
            dist.barrier(group)
            if rank != 0:
                k_tr, _ = build_mega_moe_stage4(
                    num_ranks=num_ranks, num_experts=E, num_shared_experts=SH,
                    num_max_tokens_per_rank=cap, num_topk=K, hidden=H, intermediate_hidden=I,
                    has_rms_norm=True, low_latency=ll, trace_offset_bytes=trace_off,
                )
            dist.barrier(group)
            trace_view = buf_u8[trace_off : trace_off + 32 * 16 * 8].view(torch.int64).view(32, 16)
            trace_view.zero_()
            def run_tr():
                k_tr(
                    buf_u8[: trace_off + 4096],
                    peer_offsets,
                    views["in_x"], views["in_x_sf"],
                    views["r_l1_x"], views["r_l1_sf"],
                    views["r_l2_x"], views["r_l2_sf"], views["r_out"],
                    views["sh_l2_x"], views["sh_l2_sf"], views["sh_out"],
                    w1_t[0], w1_t[1], w2_t[0], w2_t[1],
                    sh1_t[0], sh1_t[1], sh2_t[0], sh2_t[1],
                    rms_w, y_tl, cum_tl,
                    T, rank, CLAMP, EPS,
                )
            for _ in range(2):
                run_tr()
            torch.npu.synchronize()
            dist.barrier(group)
            trace_view.zero_()
            p_tr = bench_msprof(run_tr, kernel_names="kernel", barrier_comm_profiling=True, backend="fast")
            torch.npu.synchronize()
            st_local = parse_stage_trace(trace_view, p_tr.dur_us)
            tr_vec = torch.tensor(
                [
                    p_tr.dur_us, st_local["ticks_per_us"], st_local["T_meta"], st_local["T_first_wave_wait"],
                    st_local["T_aic_wait_b0_stall"], st_local["T_first_pull_from_meta"],
                    st_local["T_compute_main"], st_local["T_aiv0_weights_span"],
                    st_local["T_tail_comm"], st_local["T_final_reduce"], st_local["T_cleanup"],
                ],
                dtype=torch.float64, device="npu",
            )
            tr_g = [torch.empty_like(tr_vec) for _ in range(num_ranks)]
            dist.all_gather(tr_g, tr_vec, group=group)
            tr_mat = torch.stack(tr_g).cpu()
            slow_r = int(tr_mat[:, 0].argmax().item())
            sr = tr_mat[slow_r].tolist()
            stage_breakdown = {
                "slowest_rank": slow_r,
                "dur_us": round(sr[0], 2),
                "ticks_per_us": round(sr[1], 3),
                "T_meta": round(sr[2], 2),
                "T_first_wave_wait": round(sr[3], 2),
                "T_aic_wait_b0_stall": round(sr[4], 2),
                "T_first_pull_from_meta": round(sr[5], 2),
                "T_compute_main": round(sr[6], 2),
                "T_aiv0_weights_span": round(sr[7], 2),
                "T_tail_comm": round(sr[8], 2),
                "T_final_reduce": round(sr[9], 2),
                "T_cleanup": round(sr[10], 2),
            }

        # 3) Clean zero & fill for AscendC on identical inputs/weights
        torch.npu.synchronize()
        dist.barrier(group)
        sb.buffer.zero_()
        torch.npu.synchronize()
        dist.barrier(group)
        sb.x[:T].copy_(x_fp8)
        sb.x_sf[:T].copy_(x_sf)
        sb.topk_idx[:T].copy_(topk_idx)
        sb.topk_weights[:T].copy_(topk_w)
        torch.npu.synchronize()
        dist.barrier(group)

        for _ in range(3):
            run_ac()
        torch.npu.synchronize()
        dist.barrier(group)
        y_ac_ref = y_ac.clone()
        p_ac = bench_msprof(run_ac, kernel_names="mega_moe_impl", barrier_comm_profiling=True, backend="fast")

        neq_local = int((y_tl_ref.view(torch.int16) != y_ac_ref.view(torch.int16)).sum().item())
        nan_local = int((torch.isnan(y_tl_ref.float()).sum() + torch.isinf(y_tl_ref.float()).sum()).item())

        # Gather across all 8 ranks
        vec = torch.tensor(
            [
                p_tl.dur_us, p_ac.dur_us, float(neq_local), float(nan_local),
                float(flops), float(hbm_b), float(comm_b),
                float(num_recv), float(num_remote), float(num_touched),
                float(max_exp), float(m_blks), float(exp_gt128),
            ],
            dtype=torch.float64, device="npu",
        )
        gathered = [torch.empty_like(vec) for _ in range(num_ranks)]
        dist.all_gather(gathered, vec, group=group)
        mat = torch.stack(gathered).cpu()

        if stage_breakdown is not None and E == 72:
            comm_mb_64 = float(mat[:, 6].mean()) / 1e6
            intra_comm_gbs = float(mat[:, 6].mean()) / float(mat[:, 0].max()) / 1e3
            ep64_pred = predict_ep64_whitebox(stage_breakdown, comm_mb_64, intra_comm_gbs)

        if rank == 0:
            tl_max, tl_mean, tl_min = float(mat[:, 0].max()), float(mat[:, 0].mean()), float(mat[:, 0].min())
            ac_max, ac_mean, ac_min = float(mat[:, 1].max()), float(mat[:, 1].mean()), float(mat[:, 1].min())
            neq_tot = int(mat[:, 2].sum())
            nan_tot = int(mat[:, 3].sum())
            mean_flops = float(mat[:, 4].mean())
            mean_hbm = float(mat[:, 5].mean())
            mean_comm = float(mat[:, 6].mean())
            remote_pct = 100.0 * float(mat[:, 8].sum()) / max(float(mat[:, 7].sum()), 1.0)
            rec = {
                "tag": tag, "E": E, "E_local": e_loc, "T": T, "cap": cap, "routing": routing, "ll": ll,
                "tl_max_us": round(tl_max, 2), "tl_mean_us": round(tl_mean, 2), "tl_min_us": round(tl_min, 2),
                "ac_max_us": round(ac_max, 2), "ac_mean_us": round(ac_mean, 2), "ac_min_us": round(ac_min, 2),
                "tl_over_ac": round(tl_max / ac_max, 4),
                "neq_total": neq_tot, "nan_inf_total": nan_tot,
                "tl_tflops_card": round(mean_flops / tl_max / 1e6, 2),
                "tl_mfu_pct": round(100.0 * (mean_flops / tl_max / 1e6) / PEAK_FP8_TFLOPS, 2),
                "tl_hbm_gbs": round(mean_hbm / tl_max / 1e3, 1),
                "tl_comm_gbs": round(mean_comm / tl_max / 1e3, 1),
                "remote_pct": round(remote_pct, 2),
                "recv_range": [int(mat[:, 7].min()), int(mat[:, 7].max())],
                "touched_exp_mean": round(float(mat[:, 9].mean()), 1),
                "max_exp_tokens": int(mat[:, 10].max()),
                "m_blks_range": [int(mat[:, 11].min()), int(mat[:, 11].max())],
                "exp_gt128_max": int(mat[:, 12].max()),
                "rank0_tl_prof": str(p_tl),
                "rank0_ac_prof": str(p_ac),
                "stage_breakdown": stage_breakdown,
                "ep64_whitebox_pred": ep64_pred,
            }
            all_records.append(rec)
            print(
                f"[{tag:21s}] TL={tl_max:7.2f} us | AC={ac_max:7.2f} us | TL/AC={tl_max/ac_max:.4f}x | "
                f"neq={neq_tot} | MFU={rec['tl_mfu_pct']:5.1f}% | HBM={rec['tl_hbm_gbs']:6.1f} GB/s | "
                f"Comm={rec['tl_comm_gbs']:5.1f} GB/s ({remote_pct:4.1f}% rem) | "
                f"recv={rec['recv_range']} maxE={rec['max_exp_tokens']} mblk={rec['m_blks_range']}",
                flush=True,
            )
            if stage_breakdown is not None:
                sb_d = stage_breakdown
                print(
                    f"    5-STAGE (rank{sb_d['slowest_rank']}, {sb_d['dur_us']:.2f}us, {sb_d['ticks_per_us']:.1f} ticks/us): "
                    f"meta={sb_d['T_meta']:.1f} | first_wave={sb_d['T_first_wave_wait']:.1f} (wait_b0={sb_d['T_aic_wait_b0_stall']:.1f}) | "
                    f"compute={sb_d['T_compute_main']:.1f} (aiv0_w={sb_d['T_aiv0_weights_span']:.1f}) | "
                    f"tail_comm={sb_d['T_tail_comm']:.1f} | reduce_rms={sb_d['T_final_reduce']:.1f} | cleanup={sb_d['T_cleanup']:.1f}",
                    flush=True,
                )
            if ep64_pred is not None:
                p_str = " | ".join(f"{k}={v['pred_total_us']:.1f}us" for k, v in ep64_pred.items())
                print(f"    EP64 WHITE-BOX PRED: {p_str}", flush=True)

        sb.destroy()
        torch.npu.synchronize()
        dist.barrier(group)

    # Optional Layer 2 Dynamic Slow-Network Stress Sweep on P1 (E=72, T=96, uniform_r98, ll=True)
    stress_records = []
    if args.run_stress_sweep:
        # Calibrate asc_get_system_cycle tick rate from P1 trace (fallback 50.0 ticks/us if untrace)
        ticks_per_us = 50.0
        for r in all_records:
            if r["tag"] == "P1_ep64_uniform_r98" and r["stage_breakdown"]:
                ticks_per_us = r["stage_breakdown"]["ticks_per_us"]
                break
        # Broadcast ticks_per_us to all ranks
        tpu_t = torch.tensor([ticks_per_us], dtype=torch.float64, device="npu")
        dist.broadcast(tpu_t, src=0, group=group)
        ticks_per_us = float(tpu_t.item())

        E, T, cap, ll = 72, 96, 96, True
        e_loc = E // num_ranks
        w1_t, w2_t, sh1_t, sh2_t, *_ = get_weights(E)
        sb = deep_gemm.SymmBuffer(group, E, cap, K, H, I, num_shared_experts=SH, base=base)
        buf_u8 = sb.buffer.view(torch.uint8)
        peer_offsets = torch.tensor(
            [p - sb.handle.buffer_ptrs[rank] for p in sb.handle.buffer_ptrs], dtype=torch.int64, device="npu"
        )
        x_fp8, x_sf = make_npu_fp8((T, H), 22000 + rank)
        topk_idx, topk_w = make_ep64_proxy_topk(T, K, E, rank, num_ranks, "uniform_r98", seed_offset=0)
        y_tl = torch.empty((cap, H), dtype=torch.bfloat16, device="npu")
        cum_tl = torch.zeros((e_loc,), dtype=torch.int32, device="npu")

        # Compute per-remote-token pull/push delay cycles to throttle 32 AIV1s to target BW_inter_eff
        # Each remote token moves 7.168 KB on pull and 14.336 KB on push across 32 AIV1 cores (~24 tok/core at T=96).
        # Target extra latency per token per core = (bytes_per_tok / (BW_inter / 32)) - (bytes_per_tok / (BW_intra / 32))
        bw_intra_est = 220.0  # GB/s aggregate intra-node UBMEM
        for pname, p in EP64_COMM_PRESETS.items():
            bw_inter = p["bw_inter_gbs"]
            pull_extra_us = max(0.0, (7.168 / (bw_inter / 32.0) - 7.168 / (bw_intra_est / 32.0)))
            push_extra_us = max(0.0, (14.336 / (bw_inter / 32.0) - 14.336 / (bw_intra_est / 32.0)))
            d_meta = int(round(p["delta_meta_us"] * ticks_per_us))
            d_pull = int(round(pull_extra_us * ticks_per_us))
            d_push = int(round(push_extra_us * ticks_per_us))
            d_tail = int(round(p["delta_bar_us"] * ticks_per_us))

            if rank == 0:
                k_sim, ws_l = build_mega_moe_stage4(
                    num_ranks=num_ranks, num_experts=E, num_shared_experts=SH,
                    num_max_tokens_per_rank=cap, num_topk=K, hidden=H, intermediate_hidden=I,
                    has_rms_norm=True, low_latency=ll,
                    sim_meta_delay_cycles=d_meta, sim_pull_delay_cycles=d_pull,
                    sim_push_delay_cycles=d_push, sim_tail_delay_cycles=d_tail,
                )
            dist.barrier(group)
            if rank != 0:
                k_sim, ws_l = build_mega_moe_stage4(
                    num_ranks=num_ranks, num_experts=E, num_shared_experts=SH,
                    num_max_tokens_per_rank=cap, num_topk=K, hidden=H, intermediate_hidden=I,
                    has_rms_norm=True, low_latency=ll,
                    sim_meta_delay_cycles=d_meta, sim_pull_delay_cycles=d_pull,
                    sim_push_delay_cycles=d_push, sim_tail_delay_cycles=d_tail,
                )
            dist.barrier(group)
            torch.npu.synchronize()
            dist.barrier(group)
            buf_u8[: ws_l.num_aligned_bytes].zero_()
            torch.npu.synchronize()
            dist.barrier(group)
            views = ws_l.slice_views(buf_u8)
            views["in_x"][:T].copy_(x_fp8)
            views["in_x_sf"][:T].copy_(x_sf.view(torch.uint16))
            views["topk_idx"][:T].copy_(topk_idx)
            views["topk_weights"][:T].copy_(topk_w)
            torch.npu.synchronize()
            dist.barrier(group)

            def run_sim():
                k_sim(
                    buf_u8[: ws_l.num_aligned_bytes],
                    peer_offsets,
                    views["in_x"], views["in_x_sf"],
                    views["r_l1_x"], views["r_l1_sf"],
                    views["r_l2_x"], views["r_l2_sf"], views["r_out"],
                    views["sh_l2_x"], views["sh_l2_sf"], views["sh_out"],
                    w1_t[0], w1_t[1], w2_t[0], w2_t[1],
                    sh1_t[0], sh1_t[1], sh2_t[0], sh2_t[1],
                    rms_w, y_tl, cum_tl,
                    T, rank, CLAMP, EPS,
                )
            for _ in range(3):
                run_sim()
            torch.npu.synchronize()
            dist.barrier(group)
            p_sim = bench_msprof(run_sim, kernel_names="kernel", barrier_comm_profiling=True, backend="fast")
            sv = torch.tensor([p_sim.dur_us], dtype=torch.float64, device="npu")
            sg = [torch.empty_like(sv) for _ in range(num_ranks)]
            dist.all_gather(sg, sv, group=group)
            sm = torch.stack(sg).cpu()
            if rank == 0:
                srec = {
                    "preset": pname, "bw_inter_gbs": bw_inter,
                    "d_meta_us": p["delta_meta_us"], "d_pull_us_tok": round(pull_extra_us, 2),
                    "d_push_us_tok": round(push_extra_us, 2), "d_tail_us": p["delta_bar_us"],
                    "sim_max_us": round(float(sm.max()), 2), "sim_mean_us": round(float(sm.mean()), 2),
                    "rank0_prof": str(p_sim),
                }
                stress_records.append(srec)
                print(
                    f"[STRESS-{pname:11s}] BW_inter={bw_inter:5.1f} GB/s | sim_max={srec['sim_max_us']:7.2f} us "
                    f"(mean={srec['sim_mean_us']:7.2f} us) | r0={p_sim}",
                    flush=True,
                )
        sb.destroy()

    if rank == 0 and args.output_json:
        payload = {
            "meta": {
                "world_size": num_ranks, "hidden": H, "intermediate": I, "topk": K, "shared": SH,
                "clamp": CLAMP, "rms_eps": EPS, "ep64_comm_presets": EP64_COMM_PRESETS,
            },
            "records": all_records,
            "stress_sweep": stress_records,
        }
        Path(args.output_json).write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"[EP64-PROXY] Wrote JSON baseline to {args.output_json}", flush=True)

    base.destroy()
    dist.destroy_process_group()


def main():
    p = argparse.ArgumentParser(description="Single-node 8-card EP64 Decode proxy benchmark (TileLang vs AscendC)")
    p.add_argument("--world-size", type=int, default=8)
    p.add_argument("--hidden", type=int, default=7168)
    p.add_argument("--intermediate", type=int, default=3072)
    p.add_argument("--topk", type=int, default=8)
    p.add_argument("--shared", type=int, default=1)
    p.add_argument("--clamp", type=float, default=7.0)
    p.add_argument("--rms-eps", type=float, default=1e-6)
    p.add_argument("--only-tags", type=str, nargs="*", default=None)
    p.add_argument("--run-stress-sweep", action="store_true")
    p.add_argument("--output-json", type=str, default=None)
    p.add_argument("--port", type=int, default=29698)
    args = p.parse_args()
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ["MASTER_PORT"] = str(args.port)
    mp.spawn(worker, args=(args,), nprocs=args.world_size, join=True)


if __name__ == "__main__":
    main()
