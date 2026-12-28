"""Real 8-Node (64-Card EP64) Accuracy, Performance, and Proxy-Model Calibration Suite
for TileLang Stage 4 Mega-MoE (URMA + Dual-Bank Sentinel + GLM soft_clamp + SGLang).

Run across 8 nodes x 8 NPUs (64 ranks total):
  NODE_RANK=0..7 MASTER_ADDR=172.27.9.101 MASTER_PORT=29861 WORLD_SIZE=8 \
  TASK_QUEUE_ENABLE=0 CPLUS_INCLUDE_PATH=/usr/include/c++/11:/usr/include/aarch64-linux-gnu/c++/11 \
  python3 -u bench_ep64_stage4.py --output-json /home/z00957040/mega_moe_ws/bench/ep64_b09_results.json
"""

from __future__ import annotations

import argparse
import csv
import inspect
import json
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch_npu  # noqa: F401

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import deep_gemm

try:
    from deep_gemm.testing import bench_msprof as _dg_bench_msprof
    from deep_gemm.testing.envs import init_dist as _dg_init_dist, init_seed as _dg_init_seed
    _HAS_DG_TESTING = True
except ImportError:
    _dg_bench_msprof = None
    _dg_init_dist = None
    _dg_init_seed = None
    _HAS_DG_TESTING = False


def init_seed(seed: int = 42):
    if _dg_init_seed is not None:
        return _dg_init_seed(seed)
    torch.manual_seed(seed)
    torch.npu.manual_seed_all(seed)


def init_dist(local_rank: int, local_world_size: int, seed: int = 42):
    if _dg_init_dist is not None:
        return _dg_init_dist(local_rank, local_world_size, seed=seed)
    node_rank = int(os.environ.get("RANK", os.environ.get("NODE_RANK", "0")))
    num_nodes = int(os.environ.get("WORLD_SIZE", os.environ.get("NNODES", "1")))
    global_rank = node_rank * local_world_size + local_rank
    world_size = num_nodes * local_world_size
    dist.init_process_group(backend="hccl", rank=global_rank, world_size=world_size)
    torch.set_default_dtype(torch.bfloat16)
    torch.set_default_device("npu")
    torch.npu.set_device(local_rank)
    init_seed(seed)
    return global_rank, world_size, dist.distributed_c10d._get_default_group()


def bench_kernel_timing(fn, *, kernel_names: str, num_warmups: int, num_tests: int, group):
    if _dg_bench_msprof is not None:
        return _dg_bench_msprof(
            fn,
            kernel_names=kernel_names,
            num_warmups=num_warmups,
            num_tests=num_tests,
            barrier_comm_profiling=True,
            backend="fast",
        )
    # Fallback when production SGLang container ships deep_gemm without deep_gemm.testing
    for _ in range(max(num_warmups, 1)):
        fn()
    torch.npu.synchronize()
    dist.barrier(group)
    samples_us = []
    for _ in range(max(num_tests, 1)):
        s_ev = torch.npu.Event(enable_timing=True)
        e_ev = torch.npu.Event(enable_timing=True)
        dist.barrier(group)
        s_ev.record()
        fn()
        e_ev.record()
        torch.npu.synchronize()
        samples_us.append(float(s_ev.elapsed_time(e_ev)) * 1000.0)
    samples_us.sort()
    dur_us = samples_us[len(samples_us) // 2]
    return SimpleNamespace(
        dur_us=dur_us,
        aic_mad=0.0,
        aic_mte2=0.0,
        aic_mte1=0.0,
        aic_fixpipe=0.0,
        aiv_vec=0.0,
        aiv_mte2=0.0,
        aiv_mte3=0.0,
        aic_total_cycles=0,
        aiv_total_cycles=0,
    )

from tilelang_mega_moe_stage4 import (
    Stage4WorkspaceLayout,
    UrmaChannelManager,
    build_mega_moe_stage4,
    ensure_urma_lib,
    transform_weights_stage4,
)
from stage4_ep64_proxy_bench import make_npu_fp4, make_npu_fp8
from test_stage4_glm_sglang_parity import verify_sampled_reference


def make_ep64_topk(
    T: int,
    K: int,
    E: int,
    rank: int,
    mode: str = "uniform",
    seed_offset: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Generate realistic 64-rank EP64 top-k routing (unique experts per token)."""
    gen = torch.Generator(device="cpu").manual_seed(50000 + seed_offset * 1000 + rank * 17)
    if mode == "uniform":
        probs = torch.full((E,), 1.0 / E, dtype=torch.float64, device="cpu")
    elif mode == "skew":
        # DeepGEMM-matched EP64 snake-shuffled skewed popularity (-log u)^0.80 across all 64 ranks
        # (avoids concentrating all top-9 hot experts onto rank 0; realistic max_expert_tokens ~ 300-400)
        e_local = 9 if (E % 9 == 0) else (E // 64 if E % 64 == 0 else max(1, E // 8))
        n_ranks = E // e_local
        u = (torch.arange(E, dtype=torch.float32, device="cpu") + 0.5) / E
        base_w = (-u.log()).pow(0.80)
        shared_gen = torch.Generator(device="cpu").manual_seed(26000 + seed_offset)
        grid = base_w.view(e_local, n_ranks).clone()
        grid[1::2] = grid[1::2].flip(1)
        rank_perm = torch.randn((n_ranks,), dtype=torch.float32, device="cpu", generator=shared_gen).argsort()
        rank_drift = torch.randn((n_ranks, 1), dtype=torch.float32, device="cpu", generator=shared_gen).mul(0.15).exp()
        probs = (grid.t()[rank_perm] * rank_drift).reshape(E).to(torch.float64)
        probs = probs / probs.sum()
    elif mode in ("imb_2x", "imb_3x", "imb_single_hot", "imb_6x", "imb_ring52"):
        # Graduated no-EPLB hot-rank collision cases (hot experts spread across e<2 and e>=2 on Rank 0)
        e_local = 9 if (E % 9 == 0) else max(1, E // 64)
        n_ranks = max(1, E // e_local)
        hot_cfg = {
            "imb_2x":         ([0, 4],                min(0.55, 1.15 / n_ranks)),
            "imb_3x":         ([0, 2, 5],             min(0.65, 2.30 / n_ranks)),
            "imb_single_hot": ([3],                   min(0.40, 3.50 / n_ranks)),
            "imb_6x":         ([0, 2, 3, 5, 7],       min(0.75, 6.20 / n_ranks)),
            "imb_ring52":     ([0, 1, 2, 3, 5, 6, 7], min(0.92, 18.0 / n_ranks)),
        }
        hot_local, share = hot_cfg[mode]
        hot_ids = [le for le in hot_local if le < e_local]
        probs = torch.full((E,), (1.0 - share) / max(1, E - len(hot_ids)), dtype=torch.float64, device="cpu")
        for le in hot_ids:
            probs[le] = share / len(hot_ids)
        probs = probs / probs.sum()
    elif mode == "imb_zipf085":
        # Realistic whole-layer no-EPLB Zipf(alpha=0.85) with random (unbalanced, non-snake) rank placement
        ranks_e = torch.arange(1, E + 1, dtype=torch.float64, device="cpu")
        w_zipf = ranks_e.pow(-0.85)
        perm_gen = torch.Generator(device="cpu").manual_seed(31085 + seed_offset)
        perm = torch.randperm(E, generator=perm_gen, device="cpu")
        probs = w_zipf[perm]
        probs = probs / probs.sum()
    else:
        raise ValueError(f"Unknown routing mode: {mode}")
    idx_rows = [torch.multinomial(probs, K, replacement=False, generator=gen) for _ in range(T)]
    topk_idx = torch.stack(idx_rows, dim=0).to(dtype=torch.int64, device="npu").contiguous()
    w = torch.rand((T, K), generator=gen, dtype=torch.float32, device="cpu") + 0.1
    topk_w = (w / w.sum(dim=-1, keepdim=True)).to(device="npu", dtype=torch.float32).contiguous()
    return topk_idx, topk_w


def gather_stats(val: float, group, num_ranks: int) -> tuple[float, float, float]:
    t = torch.tensor([val], dtype=torch.float64, device="npu")
    g = [torch.empty_like(t) for _ in range(num_ranks)]
    dist.all_gather(g, t, group=group)
    arr = torch.stack(g).view(-1).cpu()
    return float(arr.max().item()), float(arr.mean().item()), float(arr.min().item())


def sum_all(val: float, group) -> float:
    t = torch.tensor([val], dtype=torch.float64, device="npu")
    dist.all_reduce(t, op=dist.ReduceOp.SUM, group=group)
    return float(t.item())


def decode_trace_stages(trace_u64: torch.Tensor, freq_mhz: float) -> dict[str, float]:
    """Parse 32-core x 16-slot system cycle timestamps into 7 stage durations (us).

    Slot map (mega_moe_stage4_comm.hpp):
      0: aiv0_init start       1: aiv0 metadata done       2: aiv0 final_reduce start   3: aiv0 final_reduce end
      4: aic first task start  5: aic first routed wait    6: aic first routed wake     7: aic all tasks done
      8: aic cleanup done      9: aiv1_init done          10: aiv1 first pull block    11: aiv1 final_reduce start
     12: aiv1 push retired    13: aiv1 final_reduce end
    """
    tr = trace_u64.cpu().to(torch.int64)
    # Use core-level extrema across all 32 AI cores
    t0 = tr[:, 0]
    t0_valid = t0[t0 > 0]
    if t0_valid.numel() == 0:
        return {}
    base = int(t0_valid.min().item())

    def rel_max(slot: int) -> int:
        v = tr[:, slot]
        v = v[v > 0]
        return int(v.max().item() - base) if v.numel() > 0 else 0

    def rel_min(slot: int) -> int:
        v = tr[:, slot]
        v = v[v > 0]
        return int(v.min().item() - base) if v.numel() > 0 else 0

    def rel_diff_max(s_end: int, s_start: int) -> int:
        a, b = tr[:, s_end], tr[:, s_start]
        m = (a > 0) & (b > 0) & (a >= b)
        return int((a[m] - b[m]).max().item()) if m.any() else 0

    t_meta = rel_max(1)
    t_e0_meta = rel_min(1)
    t_aiv1_init = rel_max(9)
    t_first_wave = rel_diff_max(6, 5)
    t_aic_done = rel_max(7)
    t_aiv0_end_w = rel_max(2)
    t_aiv1_push_sub = rel_max(11)
    t_push_done = rel_max(12)
    t_push_ref = t_push_done if t_push_done > 0 else t_aiv1_push_sub
    t_reduce_end = max(rel_max(3), rel_max(13))
    t_cleanup_end = rel_max(8)

    scale = 1.0 / freq_mhz  # cycles -> us
    return {
        "T_e0_meta_us": round(t_e0_meta * scale, 3),
        "T_meta_us": round(t_meta * scale, 3),
        "T_aiv1_init_us": round(t_aiv1_init * scale, 3),
        "T_first_wave_wait_us": round(t_first_wave * scale, 3),
        "T_compute_main_us": round(max(t_aic_done - t_meta, 0) * scale, 3),
        "T_aiv0_weights_us": round(max(t_aiv0_end_w - t_meta, 0) * scale, 3),
        "T_aiv1_push_sub_us": round(max(t_aiv1_push_sub - t_aic_done, 0) * scale, 3),
        "T_tail_comm_us": round(max(t_push_ref - t_aic_done, 0) * scale, 3),
        "T_final_reduce_us": round(max(t_reduce_end - max(t_aic_done, t_push_ref), 0) * scale, 3),
        "T_cleanup_us": round(max(t_cleanup_end - t_reduce_end, 0) * scale, 3),
        "T_total_cyc_us": round(t_cleanup_end * scale, 3),
    }


# Fixed Full-Spec Matrix: fused RMSNorm, BS={1,2,4,8,16} x tokens={4,6,8} (15 combinations, 11 unique T)
FULL_SPEC_BS = (1, 2, 4, 8, 16)
FULL_SPEC_TOKENS = (4, 6, 8)
FULL_SPEC_GRID = [(bs, tok) for bs in FULL_SPEC_BS for tok in FULL_SPEC_TOKENS]

IMBALANCE_SWEEP_CASES = (
    "uniform",
    "skew",
    "imb_2x",
    "imb_3x",
    "imb_single_hot",
    "imb_zipf085",
    "imb_6x",
    "imb_ring52",
)

SPEC_PRESETS: dict[str, dict] = {
    "e0": dict(
        low_latency=True, combine_urma=True, dispatch_urma=False, use_sentinel_combine=True,
    ),
    "e2": dict(
        low_latency=True, combine_urma=True, dispatch_urma=True, dispatch_urma_experts=2, use_sentinel_combine=True,
    ),
    "e2_int": dict(
        low_latency=True, combine_urma=True, dispatch_urma=True, dispatch_urma_experts=2, use_sentinel_combine=True,
        opt_scalar_disp_pub=True, opt_coop_disp_aiv0=16, opt_coop_disp_blks=0, opt_hybrid_sharded_reduce=True,
    ),
    "e2_int_d1": dict(
        low_latency=True, combine_urma=True, dispatch_urma=True, dispatch_urma_experts=2, use_sentinel_combine=True,
        opt_scalar_disp_pub=True, opt_coop_disp_aiv0=16, opt_coop_disp_blks=0, opt_hybrid_sharded_reduce=True,
        opt_disp_pipe=True,
    ),
    "e2_c48_d1p": dict(
        low_latency=True, combine_urma=True, dispatch_urma=True, dispatch_urma_experts=2, use_sentinel_combine=True,
        opt_scalar_disp_pub=True, opt_coop_disp_aiv0=16, opt_coop_disp_blks=0, opt_hybrid_sharded_reduce=True,
        opt_disp_pipe=True, opt_coop_w1_preload=True,
    ),
    "e2_c52_d1p": dict(
        low_latency=True, combine_urma=True, dispatch_urma=True, dispatch_urma_experts=2, use_sentinel_combine=True,
        opt_scalar_disp_pub=True, opt_coop_disp_aiv0=20, opt_coop_disp_blks=0, opt_hybrid_sharded_reduce=True,
        opt_disp_pipe=True, opt_coop_w1_preload=True,
    ),
    "e2_c55_b2_d1p": dict(
        low_latency=True, combine_urma=True, dispatch_urma=True, dispatch_urma_experts=2, use_sentinel_combine=True,
        opt_scalar_disp_pub=True, opt_coop_disp_aiv0=23, opt_coop_disp_blks=0, opt_hybrid_sharded_reduce=True,
        opt_disp_pipe=True, opt_coop_w1_preload=True,
    ),
}


def resolve_full_spec_variants(spec_variants_str: str) -> list[str]:
    sig_params = set(inspect.signature(build_mega_moe_stage4).parameters.keys())
    raw = [s.strip().lower() for s in spec_variants_str.split(",") if s.strip()]
    if not raw or raw == ["auto"]:
        if {"opt_disp_pipe", "opt_coop_disp_aiv0", "opt_scalar_disp_pub", "opt_hybrid_sharded_reduce"} <= sig_params:
            return ["e2_int_d1"]
        if "dispatch_urma" in sig_params:
            return ["e2"]
        return ["e0"]
    resolved = []
    for name in raw:
        if name == "auto":
            resolved.extend(resolve_full_spec_variants("auto"))
            continue
        if name not in SPEC_PRESETS:
            raise ValueError(f"Unknown --spec-variants preset '{name}'; valid: auto, {', '.join(SPEC_PRESETS.keys())}")
        missing = [k for k in SPEC_PRESETS[name] if k not in sig_params]
        if missing:
            raise ValueError(
                f"Preset '{name}' requires build_mega_moe_stage4 args {missing} not present in this checkout; "
                f"use --spec-variants auto or e2/e0."
            )
        if name not in resolved:
            resolved.append(name)
    return resolved


def full_spec_cap_for_t(T: int, per_shape_cap: bool) -> int:
    if per_shape_cap:
        return T
    return 96 if T <= 96 else 128


def full_spec_caps(per_shape_cap: bool) -> list[int]:
    return sorted({full_spec_cap_for_t(bs * tok, per_shape_cap) for bs, tok in FULL_SPEC_GRID})


def build_full_spec_kernel_specs(variants: list[str], caps: list[int], use_urma: bool = True) -> list[tuple[str, dict]]:
    sig_params = set(inspect.signature(build_mega_moe_stage4).parameters.keys())
    out = []
    for v in variants:
        preset = dict(SPEC_PRESETS[v])
        if not use_urma:
            preset["combine_urma"] = False
            preset["dispatch_urma"] = False
            preset.pop("dispatch_urma_experts", None)
        for cap_v in caps:
            kw = dict(
                cap=cap_v,
                has_rms_norm=True,
                soft_clamp=False,
                shared_routed_post_scale=None,
                trace_offset_bytes=0,
                **preset,
            )
            if "early_shared_l2" in sig_params:
                kw["early_shared_l2"] = False
            out.append((f"fs_{v}_{cap_v}", kw))
    return out


def build_default_kernel_specs(trace_off96: int, trace_off96_du: int, include_t192: bool) -> list[tuple[str, dict]]:
    _int_d1_kw  = dict(opt_scalar_disp_pub=True, opt_coop_disp_aiv0=16, opt_coop_disp_blks=0, opt_hybrid_sharded_reduce=True, opt_disp_pipe=True)
    _c48_d1p_kw = dict(**_int_d1_kw, opt_coop_w1_preload=True)
    _c52_d1p_kw = dict(opt_scalar_disp_pub=True, opt_coop_disp_aiv0=20, opt_coop_disp_blks=0, opt_hybrid_sharded_reduce=True, opt_disp_pipe=True, opt_coop_w1_preload=True)
    _c55_b2_kw  = dict(opt_scalar_disp_pub=True, opt_coop_disp_aiv0=23, opt_coop_disp_blks=0, opt_hybrid_sharded_reduce=True, opt_disp_pipe=True, opt_coop_w1_preload=True)
    POST_SCALE = 2.5
    specs = [
        ("urma_sent_96",           dict(cap=96,  has_rms_norm=True,  low_latency=True, combine_urma=True,  dispatch_urma=False, use_sentinel_combine=True,  soft_clamp=False, shared_routed_post_scale=None,       early_shared_l2=False, trace_offset_bytes=0)),
        ("urma_du2_96",            dict(cap=96,  has_rms_norm=True,  low_latency=True, combine_urma=True,  dispatch_urma=True,  dispatch_urma_experts=2, use_sentinel_combine=True, soft_clamp=False, shared_routed_post_scale=None, early_shared_l2=False, trace_offset_bytes=0)),
        ("urma_du2_int_d1_96",     dict(cap=96,  has_rms_norm=True,  low_latency=True, combine_urma=True,  dispatch_urma=True,  dispatch_urma_experts=2, **_int_d1_kw,  use_sentinel_combine=True, soft_clamp=False, shared_routed_post_scale=None, early_shared_l2=False, trace_offset_bytes=0)),
        ("urma_du2_c48_d1p_96",    dict(cap=96,  has_rms_norm=True,  low_latency=True, combine_urma=True,  dispatch_urma=True,  dispatch_urma_experts=2, **_c48_d1p_kw, use_sentinel_combine=True, soft_clamp=False, shared_routed_post_scale=None, early_shared_l2=False, trace_offset_bytes=0)),
        ("urma_du2_c52_d1p_96",    dict(cap=96,  has_rms_norm=True,  low_latency=True, combine_urma=True,  dispatch_urma=True,  dispatch_urma_experts=2, **_c52_d1p_kw, use_sentinel_combine=True, soft_clamp=False, shared_routed_post_scale=None, early_shared_l2=False, trace_offset_bytes=0)),
        ("urma_du2_c55_b2_d1p_96", dict(cap=96,  has_rms_norm=True,  low_latency=True, combine_urma=True,  dispatch_urma=True,  dispatch_urma_experts=2, **_c55_b2_kw,  use_sentinel_combine=True, soft_clamp=False, shared_routed_post_scale=None, early_shared_l2=False, trace_offset_bytes=0)),
        ("mte_sent_96",            dict(cap=96,  has_rms_norm=True,  low_latency=True, combine_urma=False, dispatch_urma=False, use_sentinel_combine=True,  soft_clamp=False, shared_routed_post_scale=None,       early_shared_l2=False, trace_offset_bytes=0)),
        ("mte_nosent_96",          dict(cap=96,  has_rms_norm=True,  low_latency=True, combine_urma=False, dispatch_urma=False, use_sentinel_combine=False, soft_clamp=False, shared_routed_post_scale=None,       early_shared_l2=False, trace_offset_bytes=0)),
        ("urma_sc_96",             dict(cap=96,  has_rms_norm=True,  low_latency=True, combine_urma=True,  dispatch_urma=False, use_sentinel_combine=True,  soft_clamp=True,  shared_routed_post_scale=None,       early_shared_l2=False, trace_offset_bytes=0)),
        ("urma_sglang_96",         dict(cap=96,  has_rms_norm=False, low_latency=True, combine_urma=True,  dispatch_urma=False, use_sentinel_combine=True,  soft_clamp=True,  shared_routed_post_scale=POST_SCALE, early_shared_l2=False, trace_offset_bytes=0)),
        ("urma_sglang_96_du2",     dict(cap=96,  has_rms_norm=False, low_latency=True, combine_urma=True,  dispatch_urma=True,  dispatch_urma_experts=2, use_sentinel_combine=True, soft_clamp=True, shared_routed_post_scale=POST_SCALE, early_shared_l2=False, trace_offset_bytes=0)),
        ("urma_sglang_96_int_d1",  dict(cap=96,  has_rms_norm=False, low_latency=True, combine_urma=True,  dispatch_urma=True,  dispatch_urma_experts=2, **_int_d1_kw,  use_sentinel_combine=True, soft_clamp=True, shared_routed_post_scale=POST_SCALE, early_shared_l2=False, trace_offset_bytes=0)),
        ("urma_sglang_96_c48_d1p", dict(cap=96,  has_rms_norm=False, low_latency=True, combine_urma=True,  dispatch_urma=True,  dispatch_urma_experts=2, **_c48_d1p_kw, use_sentinel_combine=True, soft_clamp=True, shared_routed_post_scale=POST_SCALE, early_shared_l2=False, trace_offset_bytes=0)),
        ("urma_sglang_96_c52_d1p", dict(cap=96,  has_rms_norm=False, low_latency=True, combine_urma=True,  dispatch_urma=True,  dispatch_urma_experts=2, **_c52_d1p_kw, use_sentinel_combine=True, soft_clamp=True, shared_routed_post_scale=POST_SCALE, early_shared_l2=False, trace_offset_bytes=0)),
        ("tr_urma_96",             dict(cap=96,  has_rms_norm=True,  low_latency=True, combine_urma=True,  dispatch_urma=False, use_sentinel_combine=True,  soft_clamp=False, shared_routed_post_scale=None,       early_shared_l2=False, trace_offset_bytes=trace_off96)),
        ("tr_urma_du2_96",         dict(cap=96,  has_rms_norm=True,  low_latency=True, combine_urma=True,  dispatch_urma=True,  dispatch_urma_experts=2, use_sentinel_combine=True, soft_clamp=False, shared_routed_post_scale=None, early_shared_l2=False, trace_offset_bytes=trace_off96_du)),
        ("tr_urma_du2_int_d1_96",  dict(cap=96,  has_rms_norm=True,  low_latency=True, combine_urma=True,  dispatch_urma=True,  dispatch_urma_experts=2, **_int_d1_kw,  use_sentinel_combine=True, soft_clamp=False, shared_routed_post_scale=None, early_shared_l2=False, trace_offset_bytes=trace_off96_du)),
        ("tr_urma_du2_c48_d1p_96", dict(cap=96,  has_rms_norm=True,  low_latency=True, combine_urma=True,  dispatch_urma=True,  dispatch_urma_experts=2, **_c48_d1p_kw, use_sentinel_combine=True, soft_clamp=False, shared_routed_post_scale=None, early_shared_l2=False, trace_offset_bytes=trace_off96_du)),
        ("tr_urma_du2_c52_d1p_96", dict(cap=96,  has_rms_norm=True,  low_latency=True, combine_urma=True,  dispatch_urma=True,  dispatch_urma_experts=2, **_c52_d1p_kw, use_sentinel_combine=True, soft_clamp=False, shared_routed_post_scale=None, early_shared_l2=False, trace_offset_bytes=trace_off96_du)),
        ("tr_urma_du2_c55_b2_96",  dict(cap=96,  has_rms_norm=True,  low_latency=True, combine_urma=True,  dispatch_urma=True,  dispatch_urma_experts=2, **_c55_b2_kw,  use_sentinel_combine=True, soft_clamp=False, shared_routed_post_scale=None, early_shared_l2=False, trace_offset_bytes=trace_off96_du)),
    ]
    if include_t192:
        specs.extend([
            ("urma_sent_192",           dict(cap=192, has_rms_norm=True, low_latency=True, combine_urma=True, dispatch_urma=False, use_sentinel_combine=True, soft_clamp=False, shared_routed_post_scale=None, trace_offset_bytes=0)),
            ("urma_du2_192",            dict(cap=192, has_rms_norm=True, low_latency=True, combine_urma=True, dispatch_urma=True, dispatch_urma_experts=2, use_sentinel_combine=True, soft_clamp=False, shared_routed_post_scale=None, trace_offset_bytes=0)),
            ("urma_du2_int_d1_192",     dict(cap=192, has_rms_norm=True, low_latency=True, combine_urma=True, dispatch_urma=True, dispatch_urma_experts=2, **_int_d1_kw,  use_sentinel_combine=True, soft_clamp=False, shared_routed_post_scale=None, trace_offset_bytes=0)),
            ("urma_du2_c48_d1p_192",    dict(cap=192, has_rms_norm=True, low_latency=True, combine_urma=True, dispatch_urma=True, dispatch_urma_experts=2, **_c48_d1p_kw, use_sentinel_combine=True, soft_clamp=False, shared_routed_post_scale=None, trace_offset_bytes=0)),
            ("urma_du2_c52_d1p_192",    dict(cap=192, has_rms_norm=True, low_latency=True, combine_urma=True, dispatch_urma=True, dispatch_urma_experts=2, **_c52_d1p_kw, use_sentinel_combine=True, soft_clamp=False, shared_routed_post_scale=None, trace_offset_bytes=0)),
            ("urma_du2_c55_b2_d1p_192", dict(cap=192, has_rms_norm=True, low_latency=True, combine_urma=True, dispatch_urma=True, dispatch_urma_experts=2, **_c55_b2_kw,  use_sentinel_combine=True, soft_clamp=False, shared_routed_post_scale=None, trace_offset_bytes=0)),
        ])
    return specs


def write_full_spec_reports(results: dict, out_json: Path) -> tuple[Path, Path]:
    meta = results["meta"]
    variants = meta["spec_variants"]
    rows = results["full_spec_rows"]
    ac_mode = meta["ascendc_combine_mode"]
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")

    stem = out_json.stem
    base_name = stem[:-len("_results")] if stem.endswith("_results") else stem
    md_path = out_json.parent / f"{base_name}_summary.md"
    csv_path = out_json.parent / f"{base_name}_results.csv"

    md_lines = [
        "# Mega-MoE Stage 4 Full-Spec Benchmark Summary (Fused RMSNorm, 15 Shapes)",
        "",
        f"- **Cluster**: `{meta['num_nodes']}x{meta['local_world_size']} = {meta['num_ranks']} ranks` | "
        f"`E={meta['E']} (E_local={meta['E_local']})`, `H={meta['H']}`, `I={meta['I']}`, `K={meta['K']}`, `SH={meta['SH']}`",
        f"- **Mode**: `has_rms_norm=True`, `soft_clamp=False`, `routing={meta['spec_routing']}`, "
        f"`cap_buckets={meta['cap_buckets']}`, `dedup_T={meta['dedup_t']}`",
        f"- **Variants**: `{', '.join(variants)}` | **AscendC Mode**: `{ac_mode}` | "
        f"`warmups={meta['warmups']}`, `tests={meta['tests']}`",
        "",
    ]
    header = ["BS", "Tokens", "T", "Cap"]
    align = ["---:", "---:", "---:", "---:"]
    for v in variants:
        header.extend([f"{v} Max (us)", f"{v} Mean", f"{v} MAD%", f"{v} Check"])
        align.extend(["---:", "---:", "---:", ":---"])
    if ac_mode != "SKIPPED":
        header.extend([f"AC({ac_mode}) Max", f"AC Mean", f"{variants[0]}/AC"])
        align.extend(["---:", "---:", "---:"])
    md_lines.append("| " + " | ".join(header) + " |")
    md_lines.append("| " + " | ".join(align) + " |")

    csv_fields = ["bs", "tokens", "T", "cap", "dedup_alias"]
    for v in variants:
        csv_fields.extend([
            f"{v}_max_us", f"{v}_mean_us", f"{v}_min_us", f"{v}_spread_us",
            f"{v}_r0_aic_mad", f"{v}_r0_aiv_vec", f"{v}_det", f"{v}_nan", f"{v}_neq_vs_ac", f"{v}_cos_fp32",
        ])
    if ac_mode != "SKIPPED":
        csv_fields.extend(["ac_max_us", "ac_mean_us", "ac_min_us", "ratio_vs_ac"])

    csv_rows = []
    for row in rows:
        cols = [str(row["bs"]), str(row["tokens"]), str(row["T"]), str(row["cap"])]
        crow = {"bs": row["bs"], "tokens": row["tokens"], "T": row["T"], "cap": row["cap"], "dedup_alias": row["dedup_alias"]}
        for v in variants:
            vd = row["variants"][v]
            chk = f"det={vd['det_neq']},nan={vd['nan']}"
            if vd.get("neq_vs_ac", -1) >= 0:
                chk += f",neq={vd['neq_vs_ac']}"
            if vd.get("cos_fp32") is not None:
                chk += f",cos={vd['cos_fp32']:.6f}"
            cols.extend([f"**{vd['max_us']:.2f}**", f"{vd['mean_us']:.2f}", f"{vd['r0_aic_mad']:.1f}%", chk])
            crow.update({
                f"{v}_max_us": vd["max_us"],
                f"{v}_mean_us": vd["mean_us"],
                f"{v}_min_us": vd["min_us"],
                f"{v}_spread_us": vd["spread_us"],
                f"{v}_r0_aic_mad": vd["r0_aic_mad"],
                f"{v}_r0_aiv_vec": vd["r0_aiv_vec"],
                f"{v}_det": vd["det_neq"],
                f"{v}_nan": vd["nan"],
                f"{v}_neq_vs_ac": vd.get("neq_vs_ac", -1),
                f"{v}_cos_fp32": vd.get("cos_fp32", ""),
            })
        if ac_mode != "SKIPPED":
            acd = row["ascendc"]
            ratio = row["variants"][variants[0]]["max_us"] / acd["max_us"] if acd["max_us"] > 0 else 0.0
            cols.extend([f"{acd['max_us']:.2f}", f"{acd['mean_us']:.2f}", f"{ratio:.4f}x"])
            crow.update({
                "ac_max_us": acd["max_us"],
                "ac_mean_us": acd["mean_us"],
                "ac_min_us": acd["min_us"],
                "ratio_vs_ac": round(ratio, 4),
            })
        md_lines.append("| " + " | ".join(cols) + " |")
        csv_rows.append(crow)

    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=csv_fields)
        writer.writeheader()
        writer.writerows(csv_rows)
    return md_path, csv_path


def resolve_imbalance_variants(imb_variants_str: str) -> list[str]:
    sig_params = set(inspect.signature(build_mega_moe_stage4).parameters.keys())
    raw = [s.strip().lower() for s in imb_variants_str.split(",") if s.strip()]
    if not raw or raw == ["auto"]:
        out = ["e0"]
        if {"opt_disp_pipe", "opt_coop_disp_aiv0", "opt_scalar_disp_pub", "opt_hybrid_sharded_reduce"} <= sig_params:
            out.append("e2_int_d1")
        elif "dispatch_urma" in sig_params:
            out.append("e2")
        return out
    return resolve_full_spec_variants(imb_variants_str)


def build_imbalance_kernel_specs(
    variants: list[str],
    cap_v: int,
    trace_off_by_du: dict[bool, int],
    *,
    use_urma: bool = True,
    sglang_mode: bool = False,
) -> list[tuple[str, dict]]:
    sig_params = set(inspect.signature(build_mega_moe_stage4).parameters.keys())
    out = []
    for v in variants:
        preset = dict(SPEC_PRESETS[v])
        if not use_urma:
            preset["combine_urma"] = False
            preset["dispatch_urma"] = False
            preset.pop("dispatch_urma_experts", None)
        is_du = bool(preset.get("dispatch_urma", False))
        base_kw = dict(
            cap=cap_v,
            has_rms_norm=(not sglang_mode),
            soft_clamp=sglang_mode,
            shared_routed_post_scale=(2.5 if sglang_mode else None),
            **preset,
        )
        if "early_shared_l2" in sig_params:
            base_kw["early_shared_l2"] = False
        out.append((f"imb_{v}", {**base_kw, "trace_offset_bytes": 0}))
        out.append((f"tr_imb_{v}", {**base_kw, "trace_offset_bytes": trace_off_by_du[is_du]}))
    return out


def write_imbalance_reports(results: dict, out_json: Path) -> tuple[Path, Path]:
    meta = results["meta"]
    variants = meta["imb_variants"]
    rows = results["imbalance_rows"]
    ac_mode = meta["ascendc_combine_mode"]
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")

    stem = out_json.stem
    base_name = stem[:-len("_results")] if stem.endswith("_results") else stem
    md_path = out_json.parent / f"{base_name}_summary.md"
    csv_path = out_json.parent / f"{base_name}_results.csv"

    md_lines = [
        "# Mega-MoE Stage 4 Extreme Expert Imbalance Sweep (No-EPLB Stress Test)",
        "",
        f"- **Cluster**: `{meta['num_nodes']}x{meta['local_world_size']} = {meta['num_ranks']} ranks` | "
        f"`E={meta['E']} (E_local={meta['E_local']})`, `T={meta['T']}`, `H={meta['H']}`, `I={meta['I']}`, `K={meta['K']}`, `SH={meta['SH']}`",
        f"- **Mode**: `{'SGLang+GLM' if meta['sglang_mode'] else 'Fused RMSNorm'}` | "
        f"**Variants**: `{', '.join(variants)}` | **AscendC Mode**: `{ac_mode}` | `ring_blocks={meta['ring_blocks']}`",
        "",
        "## 1. End-to-End Latency vs Load Imbalance",
        "",
    ]
    header = ["Case", "HotRank", "max_e (xMean)", "max_rank_tok (xMean)", "mblk256 (avg)"]
    align = [":---", "---:", "---:", "---:", "---:"]
    for v in variants:
        header.extend([f"{v} Max (us)", f"{v} Mean", f"{v} HotMAD%", f"{v} HotMFU% (TF)", f"{v} Check"])
        align.extend(["---:", "---:", "---:", "---:", ":---"])
    if ac_mode != "SKIPPED":
        header.extend([f"AC({ac_mode}) Max", "AC HotMAD%", "AC HotMFU%"])
        align.extend(["---:", "---:", "---:"])
    md_lines.append("| " + " | ".join(header) + " |")
    md_lines.append("| " + " | ".join(align) + " |")

    csv_fields = [
        "case", "T", "hot_rank", "max_e", "max_e_ratio", "p95_e", "max_rank_tok", "max_rank_ratio",
        "min_rank_tok", "max_mblks", "mean_mblks",
    ]
    for v in variants:
        csv_fields.extend([
            f"{v}_max_us", f"{v}_mean_us", f"{v}_min_us", f"{v}_spread_us",
            f"{v}_hot_us", f"{v}_hot_aic_mad", f"{v}_hot_mfu", f"{v}_hot_tflops", f"{v}_hot_peak_tflops",
            f"{v}_r0_aic_mad", f"{v}_det", f"{v}_nan", f"{v}_neq_vs_ac",
            f"{v}_tr_meta", f"{v}_tr_fw_wait", f"{v}_tr_cmp", f"{v}_tr_aiv0_w",
            f"{v}_tr_tail_comm", f"{v}_tr_reduce", f"{v}_tr_tot",
        ])
    if ac_mode != "SKIPPED":
        csv_fields.extend(["ac_max_us", "ac_mean_us", "ac_hot_aic_mad", "ac_hot_mfu", "ac_hot_tflops"])

    csv_rows = []
    for r in rows:
        st = r["routing_stats"]
        cols = [
            f"`{r['case']}`",
            f"R{st.get('hot_rank', 0)}",
            f"{st['max_e']} (`{st['max_e_ratio']:.1f}x`)",
            f"**{st['max_rank_tok']}** (`{st['max_rank_ratio']:.2f}x`)",
            f"{st['max_mblks']} ({st['mean_mblks']:.1f})",
        ]
        crow = {
            "case": r["case"], "T": meta["T"], "hot_rank": st.get("hot_rank", 0),
            "max_e": st["max_e"], "max_e_ratio": st["max_e_ratio"], "p95_e": st["p95_e"],
            "max_rank_tok": st["max_rank_tok"], "max_rank_ratio": st["max_rank_ratio"],
            "min_rank_tok": st["min_rank_tok"], "max_mblks": st["max_mblks"], "mean_mblks": st["mean_mblks"],
        }
        for v in variants:
            vd = r["variants"][v]
            tr = r["traces"].get(v, {})
            chk = f"det={vd['det_neq']},nan={vd['nan']}"
            if vd.get("neq_vs_ac", -1) >= 0:
                chk += f",neq={vd['neq_vs_ac']}"
            h_mad = vd.get("hot_aic_mad", vd["r0_aic_mad"])
            h_mfu = vd.get("hot_mfu", 0.0)
            h_tf = vd.get("hot_tflops", 0.0)
            cols.extend([f"**{vd['max_us']:.2f}**", f"{vd['mean_us']:.2f}", f"{h_mad:.1f}%", f"{h_mfu:.1f}% ({h_tf:.0f})", chk])
            crow.update({
                f"{v}_max_us": vd["max_us"], f"{v}_mean_us": vd["mean_us"],
                f"{v}_min_us": vd["min_us"], f"{v}_spread_us": vd["spread_us"],
                f"{v}_hot_us": vd.get("hot_us", vd["r0_us"]),
                f"{v}_hot_aic_mad": h_mad, f"{v}_hot_mfu": h_mfu,
                f"{v}_hot_tflops": h_tf, f"{v}_hot_peak_tflops": vd.get("hot_peak_tflops", 0.0),
                f"{v}_r0_aic_mad": vd["r0_aic_mad"], f"{v}_det": vd["det_neq"],
                f"{v}_nan": vd["nan"], f"{v}_neq_vs_ac": vd.get("neq_vs_ac", -1),
                f"{v}_tr_meta": tr.get("T_meta_us", {}).get("max", ""),
                f"{v}_tr_fw_wait": tr.get("T_first_wave_wait_us", {}).get("max", ""),
                f"{v}_tr_cmp": tr.get("T_compute_main_us", {}).get("max", ""),
                f"{v}_tr_aiv0_w": tr.get("T_aiv0_weights_us", {}).get("max", ""),
                f"{v}_tr_tail_comm": tr.get("T_tail_comm_us", {}).get("max", ""),
                f"{v}_tr_reduce": tr.get("T_final_reduce_us", {}).get("max", ""),
                f"{v}_tr_tot": tr.get("T_total_cyc_us", {}).get("max", ""),
            })
        if ac_mode != "SKIPPED":
            acd = r["ascendc"]
            ac_hmad = acd.get("hot_aic_mad", acd.get("r0_aic_mad", 0.0))
            ac_hmfu = acd.get("hot_mfu", 0.0)
            cols.extend([f"{acd['max_us']:.2f}", f"{ac_hmad:.1f}%", f"{ac_hmfu:.1f}%"])
            crow.update({
                "ac_max_us": acd["max_us"], "ac_mean_us": acd["mean_us"],
                "ac_hot_aic_mad": ac_hmad, "ac_hot_mfu": ac_hmfu,
                "ac_hot_tflops": acd.get("hot_tflops", 0.0),
            })
        md_lines.append("| " + " | ".join(cols) + " |")
        csv_rows.append(crow)

    md_lines.extend([
        "",
        "## 2. 5-Stage Hardware Trace Breakdown (Max / Mean across Ranks, us)",
        "",
        "| Case | Variant | `T_meta` | `T_fw_wait` | `T_compute_main` | `T_aiv0_weights` | `T_tail_comm` | `T_final_reduce` | `T_total` |",
        "|:---|:---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for r in rows:
        for v in variants:
            tr = r["traces"].get(v)
            if not tr:
                continue
            def fmt(k):
                return f"{tr[k]['max']:.1f} ({tr[k]['mean']:.1f})"
            md_lines.append(
                f"| `{r['case']}` | `{v}` | {fmt('T_meta_us')} | {fmt('T_first_wave_wait_us')} "
                f"| {fmt('T_compute_main_us')} | {fmt('T_aiv0_weights_us')} | {fmt('T_tail_comm_us')} "
                f"| {fmt('T_final_reduce_us')} | **{fmt('T_total_cyc_us')}** |"
            )

    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=csv_fields)
        writer.writeheader()
        writer.writerows(csv_rows)
    return md_path, csv_path


def worker(local_rank: int, args):
    torch.npu.set_device(local_rank)
    if args.init_file:
        ws = args.num_nodes * args.local_world_size
        rk = args.node_rank * args.local_world_size + local_rank
        store = dist.FileStore(args.init_file, ws)
        dist.init_process_group(backend="hccl", store=store, world_size=ws, rank=rk)
        torch.set_default_dtype(torch.bfloat16)
        torch.set_default_device("npu")
        torch.npu.set_device(local_rank)
        init_seed(42)
        rank, num_ranks, group = dist.get_rank(), dist.get_world_size(), dist.distributed_c10d._get_default_group()
    else:
        os.environ["RANK"] = str(args.node_rank)
        os.environ["WORLD_SIZE"] = str(args.num_nodes)
        os.environ["MASTER_ADDR"] = args.master_addr
        os.environ["MASTER_PORT"] = str(args.master_port)
        rank, num_ranks, group = init_dist(local_rank, args.local_world_size, seed=42)
    # Warm up ProcessGroupHCCL before SymmBuffer / URMA
    _w = torch.ones(4, dtype=torch.float32, device=f"npu:{local_rank}")
    dist.all_reduce(_w, group=group)
    torch.npu.synchronize()

    H, I, K, SH = 7168, 3072, 8, 1
    E = int(args.experts)
    e_loc = E // num_ranks
    assert E % num_ranks == 0, f"E={E} not divisible by num_ranks={num_ranks}"
    CLAMP = float(torch.tensor(7.0, dtype=torch.bfloat16).item())
    EPS = 1e-6
    POST_SCALE = 2.5

    if rank == 0:
        extra_tag = ""
        if args.full_spec:
            extra_tag = f" | FULL-SPEC (RMSNorm, 15 BSxTok shapes, variants={args.spec_variants}, routing={args.spec_routing})"
        elif args.imbalance_sweep:
            extra_tag = f" | IMBALANCE-SWEEP (T={args.imb_tokens}, sglang={args.imb_sglang}, variants={args.imb_variants})"
        print(
            f"[EP64] Initialized world_size={num_ranks} (nodes={args.num_nodes}x{args.local_world_size}), "
            f"E={E} (E_local={e_loc}), H={H}, I={I}, K={K}, SH={SH}{extra_tag}",
            flush=True,
        )

    # Compile URMA helper once per node (into node-local cache) before other ranks dlopen it
    if local_rank == 0:
        ensure_urma_lib()
    dist.barrier(group)
    if local_rank != 0:
        ensure_urma_lib()

    # Prepare weights (exact realistic FP4 routed + FP8 shared)
    w1_raw = make_npu_fp4((e_loc, 2 * I, H), 30000 + rank)
    w2_raw = make_npu_fp4((e_loc, H, I), 31000 + rank)
    w1_t, w2_t = transform_weights_stage4(w1_raw, w2_raw)
    w1_t = (
        w1_t[0].reshape(-1, w1_t[0].shape[-2], w1_t[0].shape[-1]).contiguous(),
        w1_t[1].reshape(-1, w1_t[1].shape[-2], w1_t[1].shape[-1]).contiguous(),
    )
    w2_t = (
        w2_t[0].reshape(-1, w2_t[0].shape[-2], w2_t[0].shape[-1]).contiguous(),
        w2_t[1].reshape(-1, w2_t[1].shape[-2], w2_t[1].shape[-1]).contiguous(),
    )
    sh1_raw = make_npu_fp8((2 * SH * I, H), 34000)
    sh2_raw = make_npu_fp8((H, SH * I), 35000)
    sh1_t, sh2_t = transform_weights_stage4(sh1_raw, sh2_raw)
    w1_ac = w2_ac = sh1_ac = sh2_ac = None
    run_ascendc = (not args.skip_ascendc) and hasattr(deep_gemm, "fp8_fp4_mega_moe") and hasattr(deep_gemm, "transform_weights_for_mega_moe")
    if run_ascendc:
        w1_ac, w2_ac = deep_gemm.transform_weights_for_mega_moe(w1_raw, w2_raw)
        sh1_ac, sh2_ac = deep_gemm.transform_weights_for_mega_moe(sh1_raw, sh2_raw)
    rms_w = (
        torch.randn((H,), dtype=torch.bfloat16, device="npu", generator=torch.Generator(device="npu").manual_seed(36000))
        * 0.25
        + 1.0
    ).contiguous()

    # Compute workspace sizes and build kernel specs
    use_urma_fs = (args.num_nodes >= 2)
    if args.full_spec:
        fs_variants = resolve_full_spec_variants(args.spec_variants)
        fs_caps = full_spec_caps(args.per_shape_cap)
        specs = build_full_spec_kernel_specs(fs_variants, fs_caps, use_urma=use_urma_fs)
        max_cap = max(fs_caps)
        any_du = use_urma_fs and any(SPEC_PRESETS[v].get("dispatch_urma", False) for v in fs_variants)
        lay96 = Stage4WorkspaceLayout(num_ranks, E, SH, min(96, max_cap), K, H, I, dispatch_urma=False)
        lay96_du = Stage4WorkspaceLayout(num_ranks, E, SH, min(96, max_cap), K, H, I, dispatch_urma=any_du)
        lay_max_tl = Stage4WorkspaceLayout(num_ranks, E, SH, max_cap, K, H, I, dispatch_urma=any_du)
        ac_bytes_max = deep_gemm._C.get_symm_buffer_size_for_mega_moe(
            num_ranks, E, max_cap, K, H, I, "fp8xfp4", "swiglu", SH
        )[0]
        req_bytes = max(ac_bytes_max, lay_max_tl.num_aligned_bytes + 4096)
    elif args.imbalance_sweep:
        imb_variants = resolve_imbalance_variants(args.imb_variants)
        imb_cap = max(96, int(args.imb_tokens))
        any_du = use_urma_fs and any(SPEC_PRESETS[v].get("dispatch_urma", False) for v in imb_variants)
        lay96 = Stage4WorkspaceLayout(num_ranks, E, SH, imb_cap, K, H, I, dispatch_urma=False)
        lay96_du = Stage4WorkspaceLayout(num_ranks, E, SH, imb_cap, K, H, I, dispatch_urma=any_du)
        imb_trace_off = {False: lay96.num_aligned_bytes, True: lay96_du.num_aligned_bytes}
        specs = build_imbalance_kernel_specs(
            imb_variants, imb_cap, imb_trace_off, use_urma=use_urma_fs, sglang_mode=args.imb_sglang
        )
        max_cap = imb_cap
        ac_bytes_max = deep_gemm._C.get_symm_buffer_size_for_mega_moe(
            num_ranks, E, max_cap, K, H, I, "fp8xfp4", "swiglu", SH
        )[0]
        req_bytes = max(ac_bytes_max, max(lay96.num_aligned_bytes, lay96_du.num_aligned_bytes) + 4096)
    else:
        lay96 = Stage4WorkspaceLayout(num_ranks, E, SH, 96, K, H, I, dispatch_urma=False)
        lay96_du = Stage4WorkspaceLayout(num_ranks, E, SH, 96, K, H, I, dispatch_urma=True)
        lay192_du = Stage4WorkspaceLayout(num_ranks, E, SH, 192, K, H, I, dispatch_urma=True)
        trace_off96 = lay96.num_aligned_bytes
        trace_off96_du = lay96_du.num_aligned_bytes
        max_cap = 192 if args.include_t192 else 96
        ac_bytes_max = deep_gemm._C.get_symm_buffer_size_for_mega_moe(
            num_ranks, E, max_cap, K, H, I, "fp8xfp4", "swiglu", SH
        )[0]
        tl_bytes_max = (lay192_du.num_aligned_bytes if args.include_t192 else lay96_du.num_aligned_bytes) + 4096
        req_bytes = max(ac_bytes_max, tl_bytes_max)
        specs = build_default_kernel_specs(trace_off96, trace_off96_du, args.include_t192)

    kernels = {}
    t_c0 = time.time()
    if local_rank == 0:
        for name, kw in specs:
            cap_v = kw["cap"]
            bkw = {k: v for k, v in kw.items() if k != "cap"}
            kernels[name] = build_mega_moe_stage4(
                num_ranks=num_ranks, num_experts=E, num_shared_experts=SH,
                num_max_tokens_per_rank=cap_v, num_topk=K, hidden=H, intermediate_hidden=I,
                **bkw,
            )
    dist.barrier(group)
    if local_rank != 0:
        for name, kw in specs:
            cap_v = kw["cap"]
            bkw = {k: v for k, v in kw.items() if k != "cap"}
            kernels[name] = build_mega_moe_stage4(
                num_ranks=num_ranks, num_experts=E, num_shared_experts=SH,
                num_max_tokens_per_rank=cap_v, num_topk=K, hidden=H, intermediate_hidden=I,
                **bkw,
            )
    dist.barrier(group)
    if rank == 0:
        print(f"[EP64] Compiled/loaded {len(specs)} TileLang variants across 8 nodes in {time.time() - t_c0:.2f}s", flush=True)

    # Detect whether installed deep_gemm supports URMA Combine in fp8_fp4_mega_moe / SymmBuffer
    ac_urma_kwargs: dict = {}
    ac_urma_supported = False
    if run_ascendc:
        try:
            sig_params = inspect.signature(deep_gemm.fp8_fp4_mega_moe).parameters
            for k_u in ("combine_urma", "use_urma", "enable_urma", "urma"):
                if k_u in sig_params:
                    ac_urma_kwargs[k_u] = True
                    ac_urma_supported = True
                    break
            if not ac_urma_supported and "combine_mode" in sig_params:
                ac_urma_kwargs["combine_mode"] = "urma"
                ac_urma_supported = True
        except Exception:
            pass
    # Also check SymmBuffer / raw_handle for explicit URMA initialization hooks in newer deep_gemm builds
    ac_sb_urma_kwargs: dict = {}
    try:
        sb_params = inspect.signature(deep_gemm.SymmBuffer.__init__).parameters
        for k_u in ("combine_urma", "use_urma", "enable_urma", "urma"):
            if k_u in sb_params:
                ac_sb_urma_kwargs[k_u] = True
                ac_urma_supported = True
                break
    except Exception:
        pass
    ascendc_combine_mode = "URMA" if ac_urma_supported else ("SKIPPED" if not run_ascendc else "MTE")

    # Allocate ONE shared SymmBuffer base and ONE 2-lane UrmaChannelManager for the entire run
    comm_name = group._get_backend(torch.device("npu")).get_hccl_comm_name(rank)
    raw_handle = deep_gemm._C.SymmBuffer(rank, num_ranks, comm_name, req_bytes)
    if ac_urma_supported and hasattr(raw_handle, "init_urma"):
        try:
            raw_handle.init_urma(32)
        except Exception:
            pass
    torch.npu.synchronize()
    dist.barrier(group)
    sb_base = SimpleNamespace(group=group, handle=raw_handle, buffer=raw_handle.buffer)
    # Create the largest-capacity SymmBuffer view FIRST so C++ SymmBuffer latches max progress_blocks!
    sb_by_cap: dict[int, object] = {}
    if args.full_spec:
        for cap_c in sorted(fs_caps, reverse=True):
            sb_by_cap[cap_c] = deep_gemm.SymmBuffer(group, E, cap_c, K, H, I, num_shared_experts=SH, base=sb_base, **ac_sb_urma_kwargs)
        sb192 = None
        sb96 = sb_by_cap[min(fs_caps)]
    elif args.imbalance_sweep:
        sb96 = deep_gemm.SymmBuffer(group, E, imb_cap, K, H, I, num_shared_experts=SH, base=sb_base, **ac_sb_urma_kwargs)
        sb192 = None
    else:
        sb192 = deep_gemm.SymmBuffer(group, E, 192, K, H, I, num_shared_experts=SH, base=sb_base, **ac_sb_urma_kwargs) if args.include_t192 else None
        sb96 = deep_gemm.SymmBuffer(group, E, 96, K, H, I, num_shared_experts=SH, base=sb_base, **ac_sb_urma_kwargs)

    buf_u8 = raw_handle.buffer.view(torch.uint8)
    peer_offsets = torch.tensor(
        [p - raw_handle.buffer_ptrs[rank] for p in raw_handle.buffer_ptrs], dtype=torch.int64, device="npu"
    )
    rank_hosts = [r // args.local_world_size for r in range(num_ranks)]
    urma_mgr = None
    if ((not args.full_spec) and (not args.imbalance_sweep)) or use_urma_fs:
        urma_mgr = UrmaChannelManager(
            hccl_group_name=comm_name,
            buf_u8=buf_u8,
            rank_idx=rank,
            num_ranks=num_ranks,
            rank_hosts=rank_hosts,
            buffer_name="tl_ep64_stage4_bench",
        )
    torch.npu.synchronize()
    dist.barrier(group)
    if rank == 0:
        urma_tag = "2-lane UrmaChannelManager ready" if urma_mgr is not None else "single-node MTE mode (no URMA)"
        print(
            f"[EP64] SymmBuffer ({req_bytes:,} B) + {urma_tag} (ws96={lay96.num_aligned_bytes:,} B, ws96_du={lay96_du.num_aligned_bytes:,} B) | AscendC deep_gemm mode={ascendc_combine_mode}",
            flush=True,
        )
        if ascendc_combine_mode == "MTE":
            print(
                "[EP64] NOTE: Installed deep_gemm has no URMA Combine API (running MTE-only). "
                "For 1:1 URMA-vs-URMA comparison, set DEEP_GEMM_PATH to a URMA-enabled DeepGEMM-Ascend build, "
                "or compare TL_URMA_Sentinel against the frozen B09 URMA AscendC reference (220.83 us max / 212.07 us mean).",
                flush=True,
            )

    results: dict = {
        "meta": {
            "num_ranks": num_ranks,
            "num_nodes": args.num_nodes,
            "local_world_size": args.local_world_size,
            "E": E,
            "E_local": e_loc,
            "H": H,
            "I": I,
            "K": K,
            "SH": SH,
            "ws96_bytes": lay96.num_aligned_bytes,
            "ws96_du_bytes": lay96_du.num_aligned_bytes,
            "master_addr": args.master_addr,
            "ascendc_combine_mode": ascendc_combine_mode,
            "ascendc_urma_ref_t96": {
                "source": "B09 64-card DeepGEMM-Ascend URMA (Private-ascend README)",
                "max_us": 220.83,
                "mean_us": 212.07,
                "min_us": 204.14,
                "r0_aic_mad": 73.94,
                "r0_aiv_vec": 31.10,
                "r0_aiv_mte3": 30.53,
            },
        },
        "cases": {},
        "traces": {},
    }

    def enrich_hot_rank(prof_info: dict, p, hot_rank: int | None, hot_rank_tok: int | None, T: int):
        if hot_rank is None:
            return
        vec = torch.tensor(
            [float(p.dur_us), float(p.aic_mad), float(p.aiv_vec), float(p.aic_total_cycles)],
            dtype=torch.float64, device="npu",
        )
        gathered = [torch.empty_like(vec) for _ in range(num_ranks)]
        dist.all_gather(gathered, vec, group=group)
        arr = torch.stack(gathered).cpu()
        h_dur = float(arr[hot_rank, 0].item())
        h_mad = float(arr[hot_rank, 1].item()) * 100.0
        h_vec = float(arr[hot_rank, 2].item()) * 100.0
        h_cyc = float(arr[hot_rank, 3].item())
        max_mad = float(arr[:, 1].max().item()) * 100.0
        prof_info["hot_rank"] = int(hot_rank)
        prof_info["hot_us"] = round(h_dur, 2)
        prof_info["hot_aic_mad"] = round(h_mad, 2)
        prof_info["hot_aiv_vec"] = round(h_vec, 2)
        prof_info["hot_aic_cycles"] = int(h_cyc)
        prof_info["max_aic_mad"] = round(max_mad, 2)
        if hot_rank_tok is not None and h_dur > 0.0:
            # Useful FLOPs on hot rank: Gate+Up (2*M*H*2I) + Down (2*M*I*H) + Shared = 6*(M_hot + T*SH)*H*I
            hot_flops = 6.0 * (float(hot_rank_tok) + float(T * SH)) * float(H) * float(I)
            hot_tf = hot_flops / (h_dur * 1e-6) / 1e12
            # Measured hardware FP8 Cube peak at actual sustained AIC frequency (16x16x32x2 = 16384 FLOPs/cycle/AIC)
            hot_peak_tf = (h_cyc / (h_dur * 1e-6)) * 16384.0 / 1e12 if h_cyc > 0.0 else 0.0
            hot_mfu = (100.0 * hot_tf / hot_peak_tf) if hot_peak_tf > 0.0 else 0.0
            prof_info["hot_tflops"] = round(hot_tf, 1)
            prof_info["hot_peak_tflops"] = round(hot_peak_tf, 1)
            prof_info["hot_mfu"] = round(hot_mfu, 2)

    def run_tl(
        kname: str,
        T: int,
        x_fp8: torch.Tensor,
        x_sf: torch.Tensor,
        t_idx: torch.Tensor,
        t_w: torch.Tensor,
        *,
        is_urma: bool,
        use_sentinel: bool,
        det_runs: int = 3,
        do_bench: bool = True,
        trace_off: int = 0,
        hot_rank: int | None = None,
        hot_rank_tok: int | None = None,
    ):
        kern, layout = kernels[kname]
        ws_slice = buf_u8[: max(layout.num_aligned_bytes, trace_off + 4096) if trace_off else layout.num_aligned_bytes]
        torch.npu.synchronize()
        dist.barrier(group)
        layout.init_workspace(buf_u8[: layout.num_aligned_bytes], use_sentinel=use_sentinel)
        if trace_off:
            buf_u8[trace_off : trace_off + 4096].zero_()
        torch.npu.synchronize()
        dist.barrier(group)
        views = layout.slice_views(buf_u8)
        views["in_x"][:T].copy_(x_fp8)
        views["in_x_sf"][:T].copy_(x_sf.view(torch.uint16))
        views["topk_idx"][:T].copy_(t_idx)
        views["topk_weights"][:T].copy_(t_w)
        torch.npu.synchronize()
        dist.barrier(group)

        cap_v = layout.num_max_tokens_per_rank
        y_first = torch.full((cap_v, H), float("nan"), dtype=torch.bfloat16, device="npu")
        y_tmp = torch.full((cap_v, H), float("nan"), dtype=torch.bfloat16, device="npu")
        cum = torch.zeros((e_loc,), dtype=torch.int32, device="npu")

        def launch(out_t):
            if is_urma:
                kern(
                    ws_slice, peer_offsets,
                    views["in_x"], views["in_x_sf"],
                    views["r_l1_x"], views["r_l1_sf"],
                    views["r_l2_x"], views["r_l2_sf"], views["r_out"],
                    views["sh_l2_x"], views["sh_l2_sf"], views["sh_out"],
                    w1_t[0], w1_t[1], w2_t[0], w2_t[1],
                    sh1_t[0], sh1_t[1], sh2_t[0], sh2_t[1],
                    rms_w, out_t, cum, T, rank, CLAMP, EPS,
                    urma_mgr.device_channels_addr, urma_mgr.urma_rows,
                )
            else:
                kern(
                    ws_slice, peer_offsets,
                    views["in_x"], views["in_x_sf"],
                    views["r_l1_x"], views["r_l1_sf"],
                    views["r_l2_x"], views["r_l2_sf"], views["r_out"],
                    views["sh_l2_x"], views["sh_l2_sf"], views["sh_out"],
                    w1_t[0], w1_t[1], w2_t[0], w2_t[1],
                    sh1_t[0], sh1_t[1], sh2_t[0], sh2_t[1],
                    rms_w, out_t, cum, T, rank, CLAMP, EPS,
                )

        launch(y_first)
        torch.npu.synchronize()
        dist.barrier(group)
        urma_rows_sum = int(sum_all(float(urma_mgr.urma_rows.sum().item()) if is_urma else 0.0, group))

        det_neq = 0
        for _ in range(det_runs):
            y_tmp.fill_(float("nan"))
            launch(y_tmp)
            torch.npu.synchronize()
            dist.barrier(group)
            det_neq += int((y_first[:T].view(torch.int16) != y_tmp[:T].view(torch.int16)).sum().item())
        det_tot = int(sum_all(float(det_neq), group))
        nan_tot = int(sum_all(float((torch.isnan(y_first[:T].float()).sum() + torch.isinf(y_first[:T].float()).sum()).item()), group))

        prof_info = {}
        if do_bench:
            p = bench_kernel_timing(
                lambda: launch(y_first),
                kernel_names="kernel",
                num_warmups=args.warmups,
                num_tests=args.tests,
                group=group,
            )
            p_max, p_mean, p_min = gather_stats(p.dur_us, group, num_ranks)
            prof_info = {
                "max_us": round(p_max, 2),
                "mean_us": round(p_mean, 2),
                "min_us": round(p_min, 2),
                "spread_us": round(p_max - p_min, 2),
                "r0_us": round(p.dur_us, 2),
                "r0_aic_mad": round(p.aic_mad * 100, 2),
                "r0_aic_mte2": round(p.aic_mte2 * 100, 2),
                "r0_aic_mte1": round(p.aic_mte1 * 100, 2),
                "r0_aic_fix": round(p.aic_fixpipe * 100, 2),
                "r0_aiv_vec": round(p.aiv_vec * 100, 2),
                "r0_aiv_mte2": round(p.aiv_mte2 * 100, 2),
                "r0_aiv_mte3": round(p.aiv_mte3 * 100, 2),
                "r0_aic_cycles": int(p.aic_total_cycles),
                "r0_aiv_cycles": int(p.aiv_total_cycles),
            }
            enrich_hot_rank(prof_info, p, hot_rank, hot_rank_tok, T)

        trace_raw = None
        if trace_off:
            # Run 3 back-to-back launches on the same stream (zero host barrier between iter 1->2->3)
            # so iter 3 hardware-aligns across all 64 ranks without host dist.barrier launch skew.
            torch.npu.synchronize()
            dist.barrier(group)
            launch(y_tmp)
            launch(y_tmp)
            buf_u8[trace_off : trace_off + 4096].zero_()
            launch(y_tmp)
            torch.npu.synchronize()
            dist.barrier(group)
            trace_raw = buf_u8[trace_off : trace_off + 4096].view(torch.int64).reshape(32, 16).clone()

        return y_first[:T].clone(), det_tot, nan_tot, urma_rows_sum, prof_info, trace_raw

    def run_ac(
        sb_use,
        T: int,
        x_fp8: torch.Tensor,
        x_sf: torch.Tensor,
        t_idx: torch.Tensor,
        t_w: torch.Tensor,
        *,
        hot_rank: int | None = None,
        hot_rank_tok: int | None = None,
    ):
        if not run_ascendc:
            return None, {
                "max_us": 0.0, "mean_us": 0.0, "min_us": 0.0, "spread_us": 0.0,
                "r0_us": 0.0, "r0_aic_mad": 0.0, "r0_aic_mte2": 0.0, "r0_aic_mte1": 0.0,
                "r0_aic_fix": 0.0, "r0_aiv_vec": 0.0, "r0_aiv_mte2": 0.0, "r0_aiv_mte3": 0.0,
                "r0_aic_cycles": 0, "r0_aiv_cycles": 0, "skipped": True,
            }
        torch.npu.synchronize()
        dist.barrier(group)
        sb_use.buffer.zero_()
        torch.npu.synchronize()
        dist.barrier(group)
        sb_use.x[:T].copy_(x_fp8)
        sb_use.x_sf[:T].copy_(x_sf)
        sb_use.topk_idx[:T].copy_(t_idx)
        sb_use.topk_weights[:T].copy_(t_w)
        torch.npu.synchronize()
        dist.barrier(group)
        y_ac = torch.full((T, H), float("nan"), dtype=torch.bfloat16, device="npu")
        cum_ac = torch.zeros((e_loc,), dtype=torch.int32, device="npu")

        def launch_ac():
            deep_gemm.fp8_fp4_mega_moe(
                y_ac, w1_ac, w2_ac, sb_use,
                shared_l1_weights=sh1_ac, shared_l2_weights=sh2_ac,
                cumulative_local_expert_recv_stats=cum_ac,
                activation_clamp=CLAMP, rms_weight=rms_w, rms_eps=EPS, low_latency=True,
                **ac_urma_kwargs,
            )

        for _ in range(3):
            launch_ac()
        torch.npu.synchronize()
        dist.barrier(group)
        y_ref = y_ac.clone()
        p = bench_kernel_timing(
            launch_ac,
            kernel_names="mega_moe_impl",
            num_warmups=args.warmups,
            num_tests=args.tests,
            group=group,
        )
        p_max, p_mean, p_min = gather_stats(p.dur_us, group, num_ranks)
        prof_info = {
            "max_us": round(p_max, 2),
            "mean_us": round(p_mean, 2),
            "min_us": round(p_min, 2),
            "spread_us": round(p_max - p_min, 2),
            "r0_us": round(p.dur_us, 2),
            "r0_aic_mad": round(p.aic_mad * 100, 2),
            "r0_aic_mte2": round(p.aic_mte2 * 100, 2),
            "r0_aic_mte1": round(p.aic_mte1 * 100, 2),
            "r0_aic_fix": round(p.aic_fixpipe * 100, 2),
            "r0_aiv_vec": round(p.aiv_vec * 100, 2),
            "r0_aiv_mte2": round(p.aiv_mte2 * 100, 2),
            "r0_aiv_mte3": round(p.aiv_mte3 * 100, 2),
            "r0_aic_cycles": int(p.aic_total_cycles),
            "r0_aiv_cycles": int(p.aiv_total_cycles),
        }
        enrich_hot_rank(prof_info, p, hot_rank, hot_rank_tok, T)
        return y_ref, prof_info

    # ==================================================================
    # OPTIONAL FULL-SPEC MODE: Fused RMSNorm, BS={1,2,4,8,16} x tokens={4,6,8} (15 shapes)
    # ==================================================================
    if args.full_spec:
        results["meta"].update({
            "mode": "full_spec_rmsnorm_15",
            "has_rms_norm": True,
            "spec_variants": fs_variants,
            "spec_routing": args.spec_routing,
            "cap_buckets": fs_caps,
            "dedup_t": (not args.no_dedup_t),
            "warmups": args.warmups,
            "tests": args.tests,
        })
        if rank == 0:
            print(
                f"\n=== [FULL-SPEC] Fused RMSNorm | 15 Shapes BS={list(FULL_SPEC_BS)} x Tokens={list(FULL_SPEC_TOKENS)} "
                f"| variants={fs_variants} | caps={fs_caps} | dedup_T={not args.no_dedup_t} ===",
                flush=True,
            )
        measured_by_t: dict[int, dict] = {}
        full_spec_rows: list[dict] = []
        for bs_v, tok_v in FULL_SPEC_GRID:
            T_v = bs_v * tok_v
            cap_v = full_spec_cap_for_t(T_v, args.per_shape_cap)
            if (not args.no_dedup_t) and (T_v in measured_by_t):
                cached = measured_by_t[T_v]
                row_entry = {
                    "bs": bs_v, "tokens": tok_v, "T": T_v, "cap": cap_v, "dedup_alias": True,
                    "variants": cached["variants"], "ascendc": cached["ascendc"],
                }
                full_spec_rows.append(row_entry)
                if rank == 0:
                    v0 = fs_variants[0]
                    vd0 = cached["variants"][v0]
                    print(
                        f"  BS={bs_v:<2d} x tok={tok_v} -> T={T_v:<3d} (cap={cap_v:<3d}, reuse T={T_v}) | "
                        f"{v0}: max={vd0['max_us']:6.2f} mean={vd0['mean_us']:6.2f} us | mad={vd0['r0_aic_mad']:5.1f}%",
                        flush=True,
                    )
                continue

            xt, xtsf = make_npu_fp8((T_v, H), 46000 + T_v * 100 + rank)
            idxt, wt = make_ep64_topk(T_v, K, E, rank, args.spec_routing, seed_offset=T_v)
            y_ac_t, prof_ac_t = run_ac(sb_by_cap[cap_v], T_v, xt, xtsf, idxt, wt)
            var_out: dict[str, dict] = {}
            y_v0 = None
            for vi, vname in enumerate(fs_variants):
                kn = f"fs_{vname}_{cap_v}"
                y_v, det_v, nan_v, wqe_v, prof_v, _ = run_tl(
                    kn, T_v, xt, xtsf, idxt, wt, is_urma=use_urma_fs, use_sentinel=True, det_runs=2
                )
                if vi == 0:
                    y_v0 = y_v
                neq_ac = int(sum_all(float((y_v.view(torch.int16) != y_ac_t.view(torch.int16)).sum().item()), group)) if y_ac_t is not None else -1
                neq_v0 = 0 if vi == 0 else int(sum_all(float((y_v0.view(torch.int16) != y_v.view(torch.int16)).sum().item()), group))
                cos_v = None
                rel_v = None
                if vi == 0 and T_v in (96, 128):
                    cos_v, rel_v, _ = verify_sampled_reference(
                        rank, num_ranks, group, xt, xtsf, idxt, wt,
                        w1_raw, w2_raw, sh1_raw, sh2_raw, rms_w, EPS, CLAMP, y_v,
                        has_rms_norm=True, soft_clamp=False, shared_routed_post_scale=None,
                        sample_tokens=min(16, T_v),
                    )
                entry_v = {
                    **prof_v,
                    "det_neq": det_v,
                    "nan": nan_v,
                    "urma_rows": wqe_v,
                    "neq_vs_ac": neq_ac,
                    "neq_vs_v0": neq_v0,
                }
                if cos_v is not None:
                    entry_v["cos_fp32"] = round(cos_v, 6)
                    entry_v["rel_l2_fp32"] = rel_v
                var_out[vname] = entry_v

            measured_by_t[T_v] = {"variants": var_out, "ascendc": prof_ac_t}
            row_entry = {
                "bs": bs_v, "tokens": tok_v, "T": T_v, "cap": cap_v, "dedup_alias": False,
                "variants": var_out, "ascendc": prof_ac_t,
            }
            full_spec_rows.append(row_entry)
            results["cases"][f"T{T_v}_{args.spec_routing}"] = {
                **var_out, "AscendC_DeepGEMM": prof_ac_t,
            }
            if rank == 0:
                v_str = " | ".join(
                    f"{vn}={var_out[vn]['max_us']:6.2f}/{var_out[vn]['mean_us']:6.2f} "
                    f"(mad={var_out[vn]['r0_aic_mad']:4.1f}%,det={var_out[vn]['det_neq']},neq={var_out[vn]['neq_vs_ac']})"
                    for vn in fs_variants
                )
                ac_str = f" | AC={prof_ac_t['max_us']:6.2f}" if (run_ascendc and prof_ac_t["max_us"] > 0) else ""
                print(f"  BS={bs_v:<2d} x tok={tok_v} -> T={T_v:<3d} (cap={cap_v:<3d}) | {v_str}{ac_str}", flush=True)

        results["full_spec_rows"] = full_spec_rows
        if rank == 0 and args.output_json:
            out_p = Path(args.output_json)
            md_p, csv_p = write_full_spec_reports(results, out_p)
            print(f"\n[FULL-SPEC] Saved JSON -> {out_p}", flush=True)
            print(f"[FULL-SPEC] Saved MD   -> {md_p}", flush=True)
            print(f"[FULL-SPEC] Saved CSV  -> {csv_p}", flush=True)

        if urma_mgr is not None:
            urma_mgr.destroy()
        for sb_v in sb_by_cap.values():
            sb_v.destroy()
        dist.barrier(group)
        dist.destroy_process_group()
        return

    # ==================================================================
    # OPTIONAL IMBALANCE-SWEEP MODE: Graduated No-EPLB Extreme Imbalance Stress Test
    # ==================================================================
    if args.imbalance_sweep:
        T_imb = int(args.imb_tokens)
        case_list = [c.strip() for c in args.imb_cases.split(",") if c.strip()] if args.imb_cases else list(IMBALANCE_SWEEP_CASES)
        results["meta"].update({
            "mode": "imbalance_sweep_no_eplb",
            "T": T_imb,
            "sglang_mode": bool(args.imb_sglang),
            "imb_variants": imb_variants,
            "imb_cases": case_list,
            "ring_blocks": lay96.num_ring_blocks,
            "warmups": args.warmups,
            "tests": args.tests,
        })
        if rank == 0:
            print(
                f"\n=== [IMBALANCE-SWEEP] T={T_imb} | mode={'SGLang+GLM' if args.imb_sglang else 'RMSNorm'} "
                f"| variants={imb_variants} | cases={case_list} | ring_blocks={lay96.num_ring_blocks} ===",
                flush=True,
            )
        x_imb, x_imb_sf = make_npu_fp8((T_imb, H), 42000 + rank)
        sys_freq_mhz = 1000.0
        freq_calibrated = False
        imb_rows: list[dict] = []
        mean_e_glob = float(num_ranks * T_imb * K) / float(E)
        mean_r_glob = float(T_imb * K)

        for ci, cname in enumerate(case_list):
            idx_c, w_c = make_ep64_topk(T_imb, K, E, rank, cname, seed_offset=ci)
            cnt_e = torch.bincount(idx_c.reshape(-1), minlength=E).to(torch.int64)
            dist.all_reduce(cnt_e, op=dist.ReduceOp.SUM, group=group)
            cnt_e_cpu = cnt_e.cpu()
            cnt_r_cpu = cnt_e_cpu.view(num_ranks, e_loc).sum(dim=1)
            mblks_cpu = ((cnt_e_cpu + 255) // 256).view(num_ranks, e_loc).sum(dim=1)
            hot_rank = int(cnt_r_cpu.argmax().item())
            max_r_tok = int(cnt_r_cpu[hot_rank].item())
            r_stats = {
                "hot_rank": hot_rank,
                "max_e": int(cnt_e_cpu.max().item()),
                "max_e_ratio": round(float(cnt_e_cpu.max().item()) / max(mean_e_glob, 1e-6), 2),
                "p95_e": int(torch.quantile(cnt_e_cpu.float(), 0.95).item()),
                "max_rank_tok": max_r_tok,
                "max_rank_ratio": round(float(max_r_tok) / max(mean_r_glob, 1e-6), 2),
                "min_rank_tok": int(cnt_r_cpu.min().item()),
                "max_mblks": int(mblks_cpu.max().item()),
                "mean_mblks": round(float(mblks_cpu.float().mean().item()), 2),
            }

            y_ac_c = None
            prof_ac_c = {"max_us": 0.0, "mean_us": 0.0, "min_us": 0.0, "spread_us": 0.0, "skipped": True}
            if run_ascendc and (not args.imb_sglang):
                y_ac_c, prof_ac_c = run_ac(
                    sb96, T_imb, x_imb, x_imb_sf, idx_c, w_c,
                    hot_rank=hot_rank, hot_rank_tok=max_r_tok,
                )

            var_out: dict[str, dict] = {}
            tr_out: dict[str, dict] = {}
            y_v0 = None
            for vi, vname in enumerate(imb_variants):
                y_v, det_v, nan_v, wqe_v, prof_v, _ = run_tl(
                    f"imb_{vname}", T_imb, x_imb, x_imb_sf, idx_c, w_c,
                    is_urma=use_urma_fs, use_sentinel=True, det_runs=2,
                    hot_rank=hot_rank, hot_rank_tok=max_r_tok,
                )
                if vi == 0:
                    y_v0 = y_v
                neq_ac = int(sum_all(float((y_v.view(torch.int16) != y_ac_c.view(torch.int16)).sum().item()), group)) if y_ac_c is not None else -1
                neq_v0 = 0 if vi == 0 else int(sum_all(float((y_v0.view(torch.int16) != y_v.view(torch.int16)).sum().item()), group))
                var_out[vname] = {
                    **prof_v, "det_neq": det_v, "nan": nan_v, "urma_rows": wqe_v,
                    "neq_vs_ac": neq_ac, "neq_vs_v0": neq_v0,
                }
                is_du_v = use_urma_fs and bool(SPEC_PRESETS[vname].get("dispatch_urma", False))
                tr_off_v = imb_trace_off[is_du_v]
                _, _, _, _, _, tr_raw = run_tl(
                    f"tr_imb_{vname}", T_imb, x_imb, x_imb_sf, idx_c, w_c,
                    is_urma=use_urma_fs, use_sentinel=True, det_runs=0, do_bench=False, trace_off=tr_off_v,
                )
                if not freq_calibrated:
                    t0_v = tr_raw[:, 0].cpu().to(torch.int64)
                    t8_v = tr_raw[:, 8].cpu().to(torch.int64)
                    raw_cyc = float((t8_v[t8_v > 0].max() - t0_v[t0_v > 0].min()).item())
                    est_mhz = raw_cyc / max(prof_v["r0_us"], 1.0)
                    if 44.0 <= est_mhz <= 56.0:
                        sys_freq_mhz = 50.0
                    elif 880.0 <= est_mhz <= 1120.0:
                        sys_freq_mhz = 1000.0
                    else:
                        ft = torch.tensor([est_mhz], dtype=torch.float64, device="npu")
                        dist.broadcast(ft, src=0, group=group)
                        sys_freq_mhz = float(ft.item())
                    results["meta"]["sys_counter_freq_mhz"] = round(sys_freq_mhz, 2)
                    freq_calibrated = True
                st_loc = decode_trace_stages(tr_raw, sys_freq_mhz)
                tr_agg = {}
                for ks, vs in st_loc.items():
                    mx, mn, mi = gather_stats(vs, group, num_ranks)
                    tr_agg[ks] = {"max": round(mx, 2), "mean": round(mn, 2), "min": round(mi, 2)}
                tr_out[vname] = tr_agg

            row_entry = {
                "case": cname, "routing_stats": r_stats, "variants": var_out, "traces": tr_out, "ascendc": prof_ac_c,
            }
            imb_rows.append(row_entry)
            results["cases"][cname] = {**var_out, "routing_stats": r_stats, "AscendC_DeepGEMM": prof_ac_c}
            results["traces"][cname] = tr_out
            if rank == 0:
                v_str = " | ".join(
                    f"{vn}={var_out[vn]['max_us']:6.1f}/{var_out[vn]['mean_us']:6.1f} "
                    f"(hotMAD={var_out[vn].get('hot_aic_mad', var_out[vn]['r0_aic_mad']):4.1f}%,"
                    f"hotMFU={var_out[vn].get('hot_mfu', 0.0):4.1f}%[{var_out[vn].get('hot_tflops', 0.0):.0f}TF],"
                    f"fw={tr_out[vn]['T_first_wave_wait_us']['max']:4.1f},"
                    f"cmp={tr_out[vn]['T_compute_main_us']['max']:5.1f},red={tr_out[vn]['T_final_reduce_us']['max']:5.1f},"
                    f"det={var_out[vn]['det_neq']},neq={var_out[vn]['neq_vs_ac']})"
                    for vn in imb_variants
                )
                ac_str = (
                    f" | AC={prof_ac_c['max_us']:6.1f}(hotMAD={prof_ac_c.get('hot_aic_mad', 0.0):4.1f}%,hotMFU={prof_ac_c.get('hot_mfu', 0.0):4.1f}%)"
                    if (run_ascendc and not args.imb_sglang and prof_ac_c["max_us"] > 0) else ""
                )
                print(
                    f"  {cname:<14s} (R{hot_rank:<2d}) | max_e={r_stats['max_e']:4d}({r_stats['max_e_ratio']:4.1f}x) "
                    f"max_r={r_stats['max_rank_tok']:5d}({r_stats['max_rank_ratio']:5.2f}x) mblk={r_stats['max_mblks']:2d} "
                    f"| {v_str}{ac_str}",
                    flush=True,
                )

        results["imbalance_rows"] = imb_rows
        if rank == 0 and args.output_json:
            out_p = Path(args.output_json)
            md_p, csv_p = write_imbalance_reports(results, out_p)
            print(f"\n[IMBALANCE-SWEEP] Saved JSON -> {out_p}", flush=True)
            print(f"[IMBALANCE-SWEEP] Saved MD   -> {md_p}", flush=True)
            print(f"[IMBALANCE-SWEEP] Saved CSV  -> {csv_p}", flush=True)

        if urma_mgr is not None:
            urma_mgr.destroy()
        sb96.destroy()
        dist.barrier(group)
        dist.destroy_process_group()
        return

    # ==================================================================
    # PART 1: Primary EP64 Spec T=96 (B=16, s=6), Uniform Routing
    # ==================================================================
    x96, x96_sf = make_npu_fp8((96, H), 42000 + rank)
    idx96_u, w96_u = make_ep64_topk(96, K, E, rank, "uniform", seed_offset=0)

    # 1a. TileLang URMA + Sentinel (E0 baseline) & Blk0..1 + D1 + CoopFP4Preload sweep (aiv0=16/20/23)
    y_urma, det_u, nan_u, urma_rows_u, prof_urma, _ = run_tl(
        "urma_sent_96", 96, x96, x96_sf, idx96_u, w96_u, is_urma=True, use_sentinel=True, det_runs=3
    )
    p0_tags_96 = [
        ("E2",            "urma_du2_96",             "TL_URMA_DispURMA_E2"),
        ("E2_Int_D1",     "urma_du2_int_d1_96",      "TL_URMA_DispURMA_E2_Int_D1"),
        ("E2_C48_D1P",    "urma_du2_c48_d1p_96",     "TL_URMA_DispURMA_E2_C48_D1P"),
        ("E2_C52_D1P",    "urma_du2_c52_d1p_96",     "TL_URMA_DispURMA_E2_C52_D1P"),
        ("E2_C55_B2_D1P", "urma_du2_c55_b2_d1p_96",  "TL_URMA_DispURMA_E2_C55_B2_D1P"),
    ]
    p0_res_96 = {}
    for short_t, kname_t, json_t in p0_tags_96:
        y_t, det_t, nan_t, wqe_t, prof_t, _ = run_tl(
            kname_t, 96, x96, x96_sf, idx96_u, w96_u, is_urma=True, use_sentinel=True, det_runs=4
        )
        neq_t = int(sum_all(float((y_urma.view(torch.int16) != y_t.view(torch.int16)).sum().item()), group))
        p0_res_96[short_t] = (json_t, det_t, nan_t, wqe_t, neq_t, prof_t)
    # 1b. TileLang MTE + Sentinel
    y_msent, det_ms, nan_ms, _, prof_msent, _ = run_tl(
        "mte_sent_96", 96, x96, x96_sf, idx96_u, w96_u, is_urma=False, use_sentinel=True, det_runs=2
    )
    # 1c. TileLang MTE non-Sentinel (Round 3A)
    y_mnos, det_mn, nan_mn, _, prof_mnos, _ = run_tl(
        "mte_nosent_96", 96, x96, x96_sf, idx96_u, w96_u, is_urma=False, use_sentinel=False, det_runs=2
    )
    # 1d. DeepGEMM-Ascend
    y_ac96, prof_ac96 = run_ac(sb96, 96, x96, x96_sf, idx96_u, w96_u)

    neq_urma_msent = int(sum_all(float((y_urma.view(torch.int16) != y_msent.view(torch.int16)).sum().item()), group))
    neq_urma_mnos = int(sum_all(float((y_urma.view(torch.int16) != y_mnos.view(torch.int16)).sum().item()), group))
    neq_urma_ac = int(sum_all(float((y_urma.view(torch.int16) != y_ac96.view(torch.int16)).sum().item()), group)) if y_ac96 is not None else -1
    cos_u, rel_u, max_u = verify_sampled_reference(
        rank, num_ranks, group, x96, x96_sf, idx96_u, w96_u,
        w1_raw, w2_raw, sh1_raw, sh2_raw, rms_w, EPS, CLAMP, y_urma,
        has_rms_norm=True, soft_clamp=False, shared_routed_post_scale=None, sample_tokens=16,
    )

    results["cases"]["T96_uniform"] = {
        "TL_URMA_Sentinel": {**prof_urma, "det_neq_4runs": det_u, "nan": nan_u, "urma_rows": urma_rows_u, "cos_fp32": round(cos_u, 6), "rel_l2_fp32": rel_u, "max_abs_fp32": round(max_u, 5)},
        **{
            p0_res_96[st][0]: {**p0_res_96[st][5], "det_neq_5runs": p0_res_96[st][1], "nan": p0_res_96[st][2], "urma_rows": p0_res_96[st][3], "neq_vs_base": p0_res_96[st][4]}
            for st, _, _ in p0_tags_96
        },
        "TL_MTE_Sentinel": {**prof_msent, "det_neq": det_ms, "nan": nan_ms, "neq_vs_urma": neq_urma_msent},
        "TL_MTE_NoSentinel": {**prof_mnos, "det_neq": det_mn, "nan": nan_mn, "neq_vs_urma": neq_urma_mnos},
        "AscendC_DeepGEMM": {**prof_ac96, "neq_vs_tl_urma": neq_urma_ac},
    }
    if rank == 0:
        e2_ref_us = p0_res_96["E2"][5]["max_us"]
        print("\n=== [PART 1] Primary EP64 T=96 Uniform (E=576, K=8, H=7168, I=3072, SH=1) ===", flush=True)
        print(f"  TL URMA+Sent : max={prof_urma['max_us']:.2f} mean={prof_urma['mean_us']:.2f} min={prof_urma['min_us']:.2f} sp={prof_urma['spread_us']:.2f} us | det4={det_u} nan={nan_u} urma_rows={urma_rows_u} | fp32 cos={cos_u:.6f} rel_l2={rel_u:.4e} | mad={prof_urma['r0_aic_mad']}%", flush=True)
        for short_t, _, _ in p0_tags_96:
            _, det_t, nan_t, wqe_t, neq_t, prof_t = p0_res_96[short_t]
            print(f"  TL {short_t:<10s}: max={prof_t['max_us']:.2f} mean={prof_t['mean_us']:.2f} min={prof_t['min_us']:.2f} sp={prof_t['spread_us']:.2f} us | det5={det_t} nan={nan_t} neq={neq_t} wqe={wqe_t} | vsE0={prof_t['max_us']-prof_urma['max_us']:+.2f} vsE2={prof_t['max_us']-e2_ref_us:+.2f} us | mad={prof_t['r0_aic_mad']}%", flush=True)
        print(f"  TL MTE+Sent  : max={prof_msent['max_us']:.2f} mean={prof_msent['mean_us']:.2f} min={prof_msent['min_us']:.2f} us | det={det_ms} neq_vs_urma={neq_urma_msent}", flush=True)
        print(f"  TL MTE NoSent: max={prof_mnos['max_us']:.2f} mean={prof_mnos['mean_us']:.2f} min={prof_mnos['min_us']:.2f} us | det={det_mn} neq_vs_urma={neq_urma_mnos}", flush=True)
        if run_ascendc and prof_ac96["max_us"] > 0:
            print(
                f"  AscendC ({ascendc_combine_mode:<4s}): max={prof_ac96['max_us']:.2f} mean={prof_ac96['mean_us']:.2f} min={prof_ac96['min_us']:.2f} us | "
                f"neq_vs_tl_urma={neq_urma_ac} | TL_URMA/AC={prof_urma['max_us']/prof_ac96['max_us']:.4f}x | mad={prof_ac96['r0_aic_mad']}%",
                flush=True,
            )
            if ascendc_combine_mode == "MTE":
                ref_u = results["meta"]["ascendc_urma_ref_t96"]
                print(
                    f"  [1:1 Compare] MTE-vs-MTE: TL_MTE_NoSent/AC_MTE = {prof_mnos['max_us']/prof_ac96['max_us']:.4f}x ({prof_mnos['max_us']-prof_ac96['max_us']:+.2f} us) | "
                    f"URMA-vs-URMA_Ref(220.83): TL_URMA/AC_URMA_Ref = {prof_urma['max_us']/ref_u['max_us']:.4f}x ({prof_urma['max_us']-ref_u['max_us']:+.2f} us)",
                    flush=True,
                )
        else:
            print("  AscendC DG   : SKIPPED", flush=True)

    # 1e. GLM soft_clamp=True + URMA
    y_sc, det_sc, nan_sc, urma_sc, prof_sc, _ = run_tl(
        "urma_sc_96", 96, x96, x96_sf, idx96_u, w96_u, is_urma=True, use_sentinel=True, det_runs=2
    )
    cos_sc, rel_sc, max_sc = verify_sampled_reference(
        rank, num_ranks, group, x96, x96_sf, idx96_u, w96_u,
        w1_raw, w2_raw, sh1_raw, sh2_raw, rms_w, EPS, CLAMP, y_sc,
        has_rms_norm=True, soft_clamp=True, shared_routed_post_scale=None, sample_tokens=16,
    )
    results["cases"]["T96_uniform_GLM_soft_clamp"] = {
        **prof_sc, "det_neq": det_sc, "nan": nan_sc, "urma_rows": urma_sc,
        "cos_fp32": round(cos_sc, 6), "rel_l2_fp32": rel_sc, "max_abs_fp32": round(max_sc, 5),
    }

    # 1f. SGLang post_scale=2.5 + soft_clamp=True + URMA (all-valid & masked -1)
    y_sg, det_sg, nan_sg, urma_sg, prof_sg, _ = run_tl(
        "urma_sglang_96", 96, x96, x96_sf, idx96_u, w96_u, is_urma=True, use_sentinel=True, det_runs=2
    )
    cos_sg, rel_sg, max_sg = verify_sampled_reference(
        rank, num_ranks, group, x96, x96_sf, idx96_u, w96_u,
        w1_raw, w2_raw, sh1_raw, sh2_raw, rms_w, EPS, CLAMP, y_sg,
        has_rms_norm=False, soft_clamp=True, shared_routed_post_scale=POST_SCALE, sample_tokens=16,
    )
    idx96_m = idx96_u.clone()
    gen_m = torch.Generator(device="cpu").manual_seed(9900 + rank)
    drop_m = (torch.rand((96, K), generator=gen_m, device="cpu") < 0.25).to(device="npu")
    drop_m[0, :] = True
    drop_m[1, :4] = True
    idx96_m[drop_m] = -1
    y_sgm, det_sgm, nan_sgm, urma_sgm, _, _ = run_tl(
        "urma_sglang_96", 96, x96, x96_sf, idx96_m, w96_u, is_urma=True, use_sentinel=True, det_runs=2, do_bench=False
    )
    cos_sgm, rel_sgm, max_sgm = verify_sampled_reference(
        rank, num_ranks, group, x96, x96_sf, idx96_m, w96_u,
        w1_raw, w2_raw, sh1_raw, sh2_raw, rms_w, EPS, CLAMP, y_sgm,
        has_rms_norm=False, soft_clamp=True, shared_routed_post_scale=POST_SCALE, sample_tokens=16,
    )
    results["cases"]["T96_uniform_SGLang_GLM"] = {
        **prof_sg, "det_neq": det_sg, "nan": nan_sg, "urma_rows": urma_sg,
        "cos_fp32": round(cos_sg, 6), "rel_l2_fp32": rel_sg,
        "masked_det_neq": det_sgm, "masked_nan": nan_sgm, "masked_cos_fp32": round(cos_sgm, 6), "masked_rel_l2_fp32": rel_sgm,
    }
    y_sg_du2, det_sgdu2, nan_sgdu2, urma_sgdu2, prof_sg_du2, _ = run_tl(
        "urma_sglang_96_du2", 96, x96, x96_sf, idx96_u, w96_u, is_urma=True, use_sentinel=True, det_runs=3
    )
    neq_sg_du2 = int(sum_all(float((y_sg.view(torch.int16) != y_sg_du2.view(torch.int16)).sum().item()), group))
    y_sgm_du2, det_sgmdu2, nan_sgmdu2, urma_sgmdu2, _, _ = run_tl(
        "urma_sglang_96_du2", 96, x96, x96_sf, idx96_m, w96_u, is_urma=True, use_sentinel=True, det_runs=3, do_bench=False
    )
    neq_sgm_du2 = int(sum_all(float((y_sgm.view(torch.int16) != y_sgm_du2.view(torch.int16)).sum().item()), group))
    results["cases"]["T96_uniform_SGLang_GLM_DispURMA_E2"] = {
        **prof_sg_du2, "det_neq": det_sgdu2, "nan": nan_sgdu2, "urma_rows": urma_sgdu2, "neq_vs_base": neq_sg_du2,
        "masked_det_neq": det_sgmdu2, "masked_nan": nan_sgmdu2, "masked_neq_vs_base": neq_sgm_du2, "masked_urma_rows": urma_sgmdu2,
    }
    sg_extras = [
        ("E2_Int_D1",  "urma_sglang_96_int_d1",  "T96_uniform_SGLang_GLM_DispURMA_E2_Int_D1"),
        ("E2_C48_D1P", "urma_sglang_96_c48_d1p", "T96_uniform_SGLang_GLM_DispURMA_E2_C48_D1P"),
        ("E2_C52_D1P", "urma_sglang_96_c52_d1p", "T96_uniform_SGLang_GLM_DispURMA_E2_C52_D1P"),
    ]
    sg_extra_res = {}
    for stag, skname, sjson in sg_extras:
        y_se, det_se, nan_se, wqe_se, prof_se, _ = run_tl(
            skname, 96, x96, x96_sf, idx96_u, w96_u, is_urma=True, use_sentinel=True, det_runs=3
        )
        neq_se = int(sum_all(float((y_sg.view(torch.int16) != y_se.view(torch.int16)).sum().item()), group))
        y_sem, det_sem, nan_sem, wqe_sem, _, _ = run_tl(
            skname, 96, x96, x96_sf, idx96_m, w96_u, is_urma=True, use_sentinel=True, det_runs=3, do_bench=False
        )
        neq_sem = int(sum_all(float((y_sgm.view(torch.int16) != y_sem.view(torch.int16)).sum().item()), group))
        results["cases"][sjson] = {
            **prof_se, "det_neq": det_se, "nan": nan_se, "urma_rows": wqe_se, "neq_vs_base": neq_se,
            "masked_det_neq": det_sem, "masked_nan": nan_sem, "masked_neq_vs_base": neq_sem, "masked_urma_rows": wqe_sem,
        }
        sg_extra_res[stag] = (prof_se, det_se, nan_se, neq_se, det_sem, neq_sem)
    if rank == 0:
        print(f"  TL URMA GLM soft_clamp: max={prof_sc['max_us']:.2f} mean={prof_sc['mean_us']:.2f} us | det={det_sc} nan={nan_sc} | cos={cos_sc:.6f} rel_l2={rel_sc:.4e}", flush=True)
        print(f"  TL URMA SGLang+GLM    : max={prof_sg['max_us']:.2f} mean={prof_sg['mean_us']:.2f} us | det={det_sg} nan={nan_sg} cos={cos_sg:.6f} | masked(-1): det={det_sgm} cos={cos_sgm:.6f}", flush=True)
        print(f"  TL SGLang+GLM E2      : max={prof_sg_du2['max_us']:.2f} mean={prof_sg_du2['mean_us']:.2f} us | det={det_sgdu2} nan={nan_sgdu2} neq={neq_sg_du2} vsE0={prof_sg_du2['max_us']-prof_sg['max_us']:+.2f} us | masked(-1): det={det_sgmdu2} neq={neq_sgm_du2}", flush=True)
        for stag, _, _ in sg_extras:
            prof_se, det_se, nan_se, neq_se, det_sem, neq_sem = sg_extra_res[stag]
            print(f"  TL SGLang {stag:<12s}: max={prof_se['max_us']:.2f} mean={prof_se['mean_us']:.2f} us | det={det_se} nan={nan_se} neq={neq_se} vsE0={prof_se['max_us']-prof_sg['max_us']:+.2f} vsE2={prof_se['max_us']-prof_sg_du2['max_us']:+.2f} us | masked(-1): det={det_sem} neq={neq_sem}", flush=True)

    # ==================================================================
    # PART 2: Skew Stress (T=96 Zipf p=1.1) & Generalized Shapes (T=4,16,24,192)
    # ==================================================================
    idx96_s, w96_s = make_ep64_topk(96, K, E, rank, "skew", seed_offset=1)
    # Measure exact global expert load distribution across all 64 ranks
    cnt_local = torch.bincount(idx96_s.reshape(-1), minlength=E).to(torch.int64)
    dist.all_reduce(cnt_local, op=dist.ReduceOp.SUM, group=group)
    max_exp_toks = int(cnt_local.max().item())
    p95_exp_toks = int(torch.quantile(cnt_local.float().cpu(), 0.95).item())

    y_sk_u, det_sku, nan_sku, urma_sku, prof_sk_u, _ = run_tl(
        "urma_sent_96", 96, x96, x96_sf, idx96_s, w96_s, is_urma=True, use_sentinel=True, det_runs=2
    )
    sk_res = {}
    for short_t, kname_t, json_t in p0_tags_96:
        y_sk_t, det_sk_t, nan_sk_t, wqe_sk_t, prof_sk_t, _ = run_tl(
            kname_t, 96, x96, x96_sf, idx96_s, w96_s, is_urma=True, use_sentinel=True, det_runs=3
        )
        neq_sk_t = int(sum_all(float((y_sk_u.view(torch.int16) != y_sk_t.view(torch.int16)).sum().item()), group))
        sk_res[short_t] = (json_t, det_sk_t, nan_sk_t, wqe_sk_t, neq_sk_t, prof_sk_t)
    y_sk_ac, prof_sk_ac = run_ac(sb96, 96, x96, x96_sf, idx96_s, w96_s)
    neq_sk = int(sum_all(float((y_sk_u.view(torch.int16) != y_sk_ac.view(torch.int16)).sum().item()), group)) if y_sk_ac is not None else -1
    results["cases"]["T96_skew_p1.1"] = {
        "max_expert_tokens": max_exp_toks,
        "p95_expert_tokens": p95_exp_toks,
        "TL_URMA_Sentinel": {**prof_sk_u, "det_neq": det_sku, "nan": nan_sku, "urma_rows": urma_sku},
        **{
            sk_res[st][0]: {**sk_res[st][5], "det_neq": sk_res[st][1], "nan": sk_res[st][2], "urma_rows": sk_res[st][3], "neq_vs_base": sk_res[st][4]}
            for st, _, _ in p0_tags_96
        },
        "AscendC_DeepGEMM": {**prof_sk_ac, "neq_vs_tl_urma": neq_sk},
    }
    if rank == 0:
        print(f"\n=== [PART 2] Skew & Generalized EP64 Shapes ===", flush=True)
        ac_sk_str = f"AC={prof_sk_ac['max_us']:.2f} (mean {prof_sk_ac['mean_us']:.2f}) | TL/AC={prof_sk_u['max_us']/prof_sk_ac['max_us']:.4f}x | neq={neq_sk}" if (run_ascendc and prof_sk_ac["max_us"] > 0) else "AC=SKIPPED"
        sk_e2_us = sk_res["E2"][5]["max_us"]
        sk_p0_str = " | ".join(
            f"{st}={sk_res[st][5]['max_us']:.2f} (vsE2={sk_res[st][5]['max_us']-sk_e2_us:+.2f}, neq={sk_res[st][4]})"
            for st, _, _ in p0_tags_96
        )
        print(f"  T=96  skew(p1.1, max_e={max_exp_toks}): E0={prof_sk_u['max_us']:.2f} | {sk_p0_str} | {ac_sk_str}", flush=True)

    for T_g, kname_g, sb_g in [
        (4, "urma_sent_96", sb96),
        (16, "urma_sent_96", sb96),
        (24, "urma_sent_96", sb96),
    ] + ([(192, "urma_sent_192", sb192)] if args.include_t192 else []):
        xg, xgsf = make_npu_fp8((T_g, H), 45000 + T_g * 100 + rank)
        idxg, wg = make_ep64_topk(T_g, K, E, rank, "uniform", seed_offset=T_g)
        yg_tl, det_g, nan_g, urma_g, prof_g_tl, _ = run_tl(
            kname_g, T_g, xg, xgsf, idxg, wg, is_urma=True, use_sentinel=True, det_runs=1
        )
        cap_s = 192 if T_g == 192 else 96
        extra_list = [
            ("E2",            f"urma_du2_{cap_s}",            "TL_URMA_DispURMA_E2"),
            ("E2_Int_D1",     f"urma_du2_int_d1_{cap_s}",     "TL_URMA_DispURMA_E2_Int_D1"),
            ("E2_C48_D1P",    f"urma_du2_c48_d1p_{cap_s}",    "TL_URMA_DispURMA_E2_C48_D1P"),
            ("E2_C52_D1P",    f"urma_du2_c52_d1p_{cap_s}",    "TL_URMA_DispURMA_E2_C52_D1P"),
            ("E2_C55_B2_D1P", f"urma_du2_c55_b2_d1p_{cap_s}", "TL_URMA_DispURMA_E2_C55_B2_D1P"),
        ]
        g_extras = {}
        for st, kn_e, jt in extra_list:
            yg_e, det_e, nan_e, wqe_e, prof_e, _ = run_tl(
                kn_e, T_g, xg, xgsf, idxg, wg, is_urma=True, use_sentinel=True, det_runs=3 if T_g in (4, 192) else 2
            )
            neq_e = int(sum_all(float((yg_tl.view(torch.int16) != yg_e.view(torch.int16)).sum().item()), group))
            g_extras[st] = (jt, det_e, nan_e, wqe_e, neq_e, prof_e)
        yg_ac, prof_g_ac = run_ac(sb_g, T_g, xg, xgsf, idxg, wg)
        neq_g = int(sum_all(float((yg_tl.view(torch.int16) != yg_ac.view(torch.int16)).sum().item()), group)) if yg_ac is not None else -1
        results["cases"][f"T{T_g}_uniform"] = {
            "TL_URMA_Sentinel": {**prof_g_tl, "det_neq": det_g, "nan": nan_g, "urma_rows": urma_g},
            **{
                g_extras[st][0]: {**g_extras[st][5], "det_neq": g_extras[st][1], "nan": g_extras[st][2], "urma_rows": g_extras[st][3], "neq_vs_base": g_extras[st][4]}
                for st, _, _ in extra_list
            },
            "AscendC_DeepGEMM": {**prof_g_ac, "neq_vs_tl_urma": neq_g},
        }
        if rank == 0:
            ac_g_str = f"AC={prof_g_ac['max_us']:.2f} (mean {prof_g_ac['mean_us']:.2f}) | TL/AC={prof_g_tl['max_us']/prof_g_ac['max_us']:.4f}x | neq={neq_g}" if (run_ascendc and prof_g_ac["max_us"] > 0) else "AC=SKIPPED"
            e2_g_us = g_extras["E2"][5]["max_us"]
            ex_str = " | ".join(
                f"{st}={g_extras[st][5]['max_us']:.2f} (vsE2={g_extras[st][5]['max_us']-e2_g_us:+.2f}, neq={g_extras[st][4]})"
                for st, _, _ in extra_list
            )
            print(f"  T={T_g:<3d} uniform          : E0={prof_g_tl['max_us']:.2f} | {ex_str} | {ac_g_str}", flush=True)

    # ==================================================================
    # PART 3: Real 64-Card 5-Stage Hardware Breakdown (Modeling Calibration!)
    # ==================================================================
    trace_specs = [
        ("T96_uniform_E0",            "tr_urma_96",             96, x96, x96_sf, idx96_u, w96_u, True,  True,  trace_off96,    prof_urma["r0_us"]),
        ("T96_uniform_E2",            "tr_urma_du2_96",         96, x96, x96_sf, idx96_u, w96_u, True,  True,  trace_off96_du, p0_res_96["E2"][5]["r0_us"]),
        ("T96_uniform_E2_Int_D1",     "tr_urma_du2_int_d1_96",  96, x96, x96_sf, idx96_u, w96_u, True,  True,  trace_off96_du, p0_res_96["E2_Int_D1"][5]["r0_us"]),
        ("T96_uniform_E2_C48_D1P",    "tr_urma_du2_c48_d1p_96", 96, x96, x96_sf, idx96_u, w96_u, True,  True,  trace_off96_du, p0_res_96["E2_C48_D1P"][5]["r0_us"]),
        ("T96_uniform_E2_C52_D1P",    "tr_urma_du2_c52_d1p_96", 96, x96, x96_sf, idx96_u, w96_u, True,  True,  trace_off96_du, p0_res_96["E2_C52_D1P"][5]["r0_us"]),
        ("T96_uniform_E2_C55_B2_D1P", "tr_urma_du2_c55_b2_96",  96, x96, x96_sf, idx96_u, w96_u, True,  True,  trace_off96_du, p0_res_96["E2_C55_B2_D1P"][5]["r0_us"]),
        ("T96_skew_E0",               "tr_urma_96",             96, x96, x96_sf, idx96_s, w96_s, True,  True,  trace_off96,    prof_sk_u["r0_us"]),
        ("T96_skew_E2",               "tr_urma_du2_96",         96, x96, x96_sf, idx96_s, w96_s, True,  True,  trace_off96_du, sk_res["E2"][5]["r0_us"]),
        ("T96_skew_E2_Int_D1",        "tr_urma_du2_int_d1_96",  96, x96, x96_sf, idx96_s, w96_s, True,  True,  trace_off96_du, sk_res["E2_Int_D1"][5]["r0_us"]),
        ("T96_skew_E2_C48_D1P",       "tr_urma_du2_c48_d1p_96", 96, x96, x96_sf, idx96_s, w96_s, True,  True,  trace_off96_du, sk_res["E2_C48_D1P"][5]["r0_us"]),
        ("T96_skew_E2_C52_D1P",       "tr_urma_du2_c52_d1p_96", 96, x96, x96_sf, idx96_s, w96_s, True,  True,  trace_off96_du, sk_res["E2_C52_D1P"][5]["r0_us"]),
        ("T96_skew_E2_C55_B2_D1P",    "tr_urma_du2_c55_b2_96",  96, x96, x96_sf, idx96_s, w96_s, True,  True,  trace_off96_du, sk_res["E2_C55_B2_D1P"][5]["r0_us"]),
    ]

    if rank == 0:
        print("\n=== [PART 3] Real 64-Card 5-Stage Hardware Trace Breakdown (Modeling Calibration) ===", flush=True)

    # Ascend 950 asc_get_system_cycle() ticks at 50.0 MHz (verify on first trace against msprof r0_us!)
    sys_freq_mhz = 50.0
    for idx_t, (tlabel, tkname, T_t, xt, xtsf, idxt, wt, is_u, use_s, tr_off, ref_r0_us) in enumerate(trace_specs):
        _, _, _, _, _, tr_raw = run_tl(
            tkname, T_t, xt, xtsf, idxt, wt,
            is_urma=is_u, use_sentinel=use_s, det_runs=0, do_bench=False, trace_off=tr_off
        )
        if idx_t == 0:
            # Verify system counter frequency using raw total cycles vs msprof r0_us
            t0_v = tr_raw[:, 0].cpu().to(torch.int64)
            t8_v = tr_raw[:, 8].cpu().to(torch.int64)
            raw_cyc = float((t8_v[t8_v > 0].max() - t0_v[t0_v > 0].min()).item())
            est_mhz = raw_cyc / max(ref_r0_us, 1.0)
            # Snap to 50.0 or 1000.0 MHz if within 12%, else keep empirical est_mhz
            if 44.0 <= est_mhz <= 56.0:
                sys_freq_mhz = 50.0
            elif 880.0 <= est_mhz <= 1120.0:
                sys_freq_mhz = 1000.0
            else:
                # Broadcast rank 0's empirical MHz across all ranks
                ft = torch.tensor([est_mhz], dtype=torch.float64, device="npu")
                dist.broadcast(ft, src=0, group=group)
                sys_freq_mhz = float(ft.item())
            results["meta"]["sys_counter_freq_mhz"] = round(sys_freq_mhz, 2)
            if rank == 0:
                print(f"  [Trace Clock] raw_cyc={raw_cyc:.0f}, msprof_r0={ref_r0_us:.2f} us -> est={est_mhz:.2f} MHz (using {sys_freq_mhz:.2f} MHz)", flush=True)

        st_local = decode_trace_stages(tr_raw, sys_freq_mhz)
        st_agg = {}
        for k_s, v_s in st_local.items():
            mx, mn, mi = gather_stats(v_s, group, num_ranks)
            st_agg[k_s] = {"max": round(mx, 2), "mean": round(mn, 2), "min": round(mi, 2)}
        results["traces"][tlabel] = st_agg
        if rank == 0:
            print(
                f"  {tlabel:<25s} | e0={st_agg['T_e0_meta_us']['max']:4.1f} meta={st_agg['T_meta_us']['max']:5.1f} (avg {st_agg['T_meta_us']['mean']:4.1f}) "
                f"| aiv1_i={st_agg['T_aiv1_init_us']['max']:4.1f} "
                f"| fw_wait={st_agg['T_first_wave_wait_us']['max']:5.1f} (avg {st_agg['T_first_wave_wait_us']['mean']:4.1f}) "
                f"| cmp={st_agg['T_compute_main_us']['max']:5.1f} | aiv0_w={st_agg['T_aiv0_weights_us']['max']:5.1f} "
                f"| tail_comm={st_agg['T_tail_comm_us']['max']:5.1f} (avg {st_agg['T_tail_comm_us']['mean']:4.1f}) "
                f"| reduce={st_agg['T_final_reduce_us']['max']:5.1f} (avg {st_agg['T_final_reduce_us']['mean']:4.1f}) "
                f"| clean={st_agg['T_cleanup_us']['max']:4.1f} | tot={st_agg['T_total_cyc_us']['max']:5.1f} us",
                flush=True,
            )

    if rank == 0 and args.output_json:
        out_p = Path(args.output_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"\n[EP64] Saved full 64-card results JSON -> {out_p}", flush=True)

    urma_mgr.destroy()
    sb96.destroy()
    if sb192 is not None:
        sb192.destroy()
    dist.barrier(group)
    dist.destroy_process_group()


def _precompile_one_spec(name: str, kw: dict, num_ranks: int, E: int, SH: int, K: int, H: int, I: int):
    from tvm.target import Target

    ts = time.time()
    cap_v = kw["cap"]
    bkw = {k: v for k, v in kw.items() if k != "cap"}
    with Target("ascend"):
        _, lay = build_mega_moe_stage4(
            num_ranks=num_ranks,
            num_experts=E,
            num_shared_experts=SH,
            num_max_tokens_per_rank=cap_v,
            num_topk=K,
            hidden=H,
            intermediate_hidden=I,
            **bkw,
        )
    return name, time.time() - ts, lay.num_aligned_bytes


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--node-rank", type=int, default=int(os.environ.get("NODE_RANK", os.environ.get("RANK", "0"))))
    p.add_argument("--num-nodes", type=int, default=int(os.environ.get("NNODES", os.environ.get("WORLD_SIZE", "8"))))
    p.add_argument("--local-world-size", type=int, default=8)
    p.add_argument("--master-addr", type=str, default=os.environ.get("MASTER_ADDR", "172.27.9.101"))
    p.add_argument("--master-port", type=int, default=int(os.environ.get("MASTER_PORT", "29861")))
    p.add_argument("--init-file", type=str, default=os.environ.get("INIT_FILE", ""))
    p.add_argument("--warmups", type=int, default=3)
    p.add_argument("--tests", type=int, default=8)
    p.add_argument("--experts", type=int, default=576, help="Total routed experts (default: 576 for EP64).")
    p.add_argument("--include-t192", action="store_true", default=True)
    p.add_argument("--no-t192", dest="include_t192", action="store_false")
    p.add_argument("--skip-ascendc", action="store_true", default=False,
                   help="Skip DeepGEMM AscendC comparison (only run TileLang variants + 5-stage trace).")
    p.add_argument("--full-spec", action="store_true", default=False,
                   help="Run dedicated 15-shape full-spec matrix: fused RMSNorm, BS={1,2,4,8,16} x tokens={4,6,8}.")
    p.add_argument("--spec-variants", type=str, default="auto",
                   help="Comma-separated presets for --full-spec (default: auto -> e2_int_d1/e2/e0; valid: auto, e0, e2, e2_int, e2_int_d1, e2_c48_d1p, e2_c52_d1p, e2_c55_b2_d1p).")
    p.add_argument("--spec-routing", type=str, default="uniform", choices=("uniform", "skew"),
                   help="Routing distribution for --full-spec (default: uniform).")
    p.add_argument("--per-shape-cap", action="store_true", default=False,
                   help="In --full-spec, compile cap=T per shape instead of 2 production buckets (96, 128).")
    p.add_argument("--no-dedup-t", action="store_true", default=False,
                   help="In --full-spec, run all 15 (BS,tokens) pairs separately instead of reusing identical T.")
    p.add_argument("--imbalance-sweep", action="store_true", default=False,
                   help="Run 8-tier extreme expert imbalance sweep (no-EPLB stress test: uniform -> 2x -> 3x -> single_hot -> zipf0.85 -> 6x -> ring52).")
    p.add_argument("--imb-variants", type=str, default="auto",
                   help="Comma-separated presets for --imbalance-sweep (default: auto -> e0,e2_int_d1).")
    p.add_argument("--imb-cases", type=str, default="",
                   help="Comma-separated subset of imbalance cases (default: all 8 tiers).")
    p.add_argument("--imb-tokens", type=int, default=96,
                   help="Tokens per rank for --imbalance-sweep (default: 96).")
    p.add_argument("--imb-sglang", action="store_true", default=False,
                   help="Run --imbalance-sweep in SGLang+GLM mode (has_rms_norm=False, soft_clamp=True, post_scale=2.5).")
    p.add_argument("--precompile-only", action="store_true", default=False,
                   help="Offline compile all EP64 TileLang variants with Target('ascend') without touching any NPU.")
    p.add_argument("--jobs", type=int, default=min(8, max(1, (os.cpu_count() or 4) // 4)),
                   help="Parallel CPU worker processes for --precompile-only (default: min(8, nproc//4)).")
    p.add_argument("--output-json", type=str, default="")
    args = p.parse_args()
    if not args.output_json:
        default_name = (
            "ep64_full_spec_results.json" if args.full_spec
            else ("ep64_imbalance_results.json" if args.imbalance_sweep else "ep64_results.json")
        )
        args.output_json = str(_THIS_DIR / default_name)
    if args.precompile_only:
        from tvm.target import Target
        num_ranks = args.num_nodes * args.local_world_size
        E, H, I, K, SH = int(args.experts), 7168, 3072, 8, 1
        if args.full_spec:
            fs_variants = resolve_full_spec_variants(args.spec_variants)
            fs_caps = full_spec_caps(args.per_shape_cap)
            specs = build_full_spec_kernel_specs(fs_variants, fs_caps, use_urma=(args.num_nodes >= 2))
            mode_tag = f"FULL-SPEC ({args.spec_variants})"
        elif args.imbalance_sweep:
            use_u = (args.num_nodes >= 2)
            imb_variants = resolve_imbalance_variants(args.imb_variants)
            imb_cap = max(96, int(args.imb_tokens))
            any_du = use_u and any(SPEC_PRESETS[v].get("dispatch_urma", False) for v in imb_variants)
            lay0 = Stage4WorkspaceLayout(num_ranks, E, SH, imb_cap, K, H, I, dispatch_urma=False)
            lay1 = Stage4WorkspaceLayout(num_ranks, E, SH, imb_cap, K, H, I, dispatch_urma=any_du)
            specs = build_imbalance_kernel_specs(
                imb_variants, imb_cap, {False: lay0.num_aligned_bytes, True: lay1.num_aligned_bytes},
                use_urma=use_u, sglang_mode=args.imb_sglang,
            )
            mode_tag = f"IMBALANCE-SWEEP ({','.join(imb_variants)})"
        else:
            lay96 = Stage4WorkspaceLayout(num_ranks, E, SH, 96, K, H, I, dispatch_urma=False)
            lay96_du = Stage4WorkspaceLayout(num_ranks, E, SH, 96, K, H, I, dispatch_urma=True)
            specs = build_default_kernel_specs(lay96.num_aligned_bytes, lay96_du.num_aligned_bytes, args.include_t192)
            mode_tag = "EP64"
        t0 = time.time()
        ensure_urma_lib()
        jobs = max(1, int(args.jobs))
        print(f"[PRECOMPILE] Compiling {len(specs)} {mode_tag} variants (jobs={jobs}, zero NPU) -> {os.environ.get('TILELANG_CACHE_DIR')}", flush=True)
        if jobs == 1:
            with Target("ascend"):
                for name, kw in specs:
                    ts = time.time()
                    cap_v = kw["cap"]
                    bkw = {k: v for k, v in kw.items() if k != "cap"}
                    _, lay = build_mega_moe_stage4(
                        num_ranks=num_ranks, num_experts=E, num_shared_experts=SH,
                        num_max_tokens_per_rank=cap_v, num_topk=K, hidden=H, intermediate_hidden=I,
                        **bkw,
                    )
                    print(f"[PRECOMPILE] {name:<24s} OK in {time.time()-ts:5.2f}s (ws={lay.num_aligned_bytes:,} B)", flush=True)
        else:
            from concurrent.futures import ProcessPoolExecutor, as_completed

            with ProcessPoolExecutor(max_workers=jobs) as ex:
                futs = {
                    ex.submit(_precompile_one_spec, name, kw, num_ranks, E, SH, K, H, I): name
                    for name, kw in specs
                }
                for fut in as_completed(futs):
                    name, dt, ws_bytes = fut.result()
                    print(f"[PRECOMPILE] {name:<24s} OK in {dt:5.2f}s (ws={ws_bytes:,} B)", flush=True)
        print(f"[PRECOMPILE] All {len(specs)} {mode_tag} variants cached in {time.time()-t0:.2f}s -> {os.environ.get('TILELANG_CACHE_DIR')}", flush=True)
        return
    mp.spawn(worker, args=(args,), nprocs=args.local_world_size, join=True)


if __name__ == "__main__":
    main()
