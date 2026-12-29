"""Generic Single-Node / Multi-Node Verification & Benchmark Suite for TileLang Stage 4 Mega-MoE.

100% self-contained (zero hardcoded IPs, paths, or cluster assumptions). Supports:
  - Single-node 8-card (EP8) and multi-node EP16 / EP32 / EP64 (any NNODES x LOCAL_WORLD_SIZE)
  - Auto-configures URMA: disabled on single-node (HCOMM UBC_CTP requires >= 2 hosts),
    enabled by default on multi-node (combine_urma=True, dispatch_urma=True, E<2)
  - Runtime-adaptive B3 gating (default: --b3-mode auto), plus off (B0) and force (unconditional B3)
  - RMSNorm (GLM Decode default), SGLang+GLM (soft_clamp + post_scale=2.5), and Prefill modes
  - Bit-exact determinism (det_neq=0, nan=0), FP32 golden reference verification (cos / rel_l2),
    optional B3 vs B0 bit-exact parity (--check-b0-parity), and optional AscendC comparison (--compare-ascendc)
  - Hardware msprof timing (with graceful torch.npu.Event fallback) + Ascend 950DT 32-AIC Roofline MFU% / BWU%
  - Offline CPU-only precompile (--precompile-only)

Quick examples (prefer launching via run_test.sh):
  # Single-node 8-card quick verification + bench (T=96, E=72)
  python3 test_mega_moe_stage4.py --num-nodes 1 --local-world-size 8 --shapes 96

  # Multi-node 8x8 (EP64) 10-shape matrix (run identically on all nodes with NODE_RANK=0..7)
  python3 test_mega_moe_stage4.py --num-nodes 8 --local-world-size 8 \
      --node-rank <0..7> --master-addr <NODE0_IP> --master-port 29863 \
      --shapes 4,8,12,16,24,32,48,64,96,128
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

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

DEFAULT_EP64_SHAPES = [4, 8, 12, 16, 24, 32, 48, 64, 96, 128]
SHAPE_BS_LABEL = {
    4: "B1xS4",
    8: "B1xS8/B2xS4",
    12: "B2xS6",
    16: "B2xS8/B4xS4",
    24: "B4xS6",
    32: "B4xS8/B8xS4",
    48: "B8xS6",
    64: "B8xS8/B16xS4",
    96: "B16xS6",
    128: "B16xS8",
}

# Ascend 950DT 32-AIC Roofline hardware specs (tilelang-harness ascend950dt-32)
ASCEND950DT_32_PEAK_MXFP8_GFLOPS = 865_000.0
ASCEND950DT_32_HBM_BW_GBPS = 4_000.0


def parse_shapes(raw: str) -> list[int]:
    tokens = [s.strip() for s in raw.replace(" ", ",").split(",") if s.strip()]
    vals = sorted({int(s) for s in tokens})
    if not vals or any(v <= 0 for v in vals):
        raise ValueError(f"Invalid --shapes specification: {raw!r}")
    return vals


def resolve_cap_buckets(shapes: list[int], per_shape_cap: bool, low_latency: bool) -> dict[int, int]:
    """Map runtime T -> compiled capacity cap (minimizes compile count across shape sweeps)."""
    if per_shape_cap or (not low_latency):
        return {t: t for t in shapes}
    max_t = max(shapes)
    return {t: (96 if t <= 96 else max_t) for t in shapes}


def compute_megamoe_roofline(
    T: int,
    E_local: int,
    K: int,
    SH: int,
    H: int,
    I: int,
    duration_us: float,
    has_rms_norm: bool = True,
    peak_gflops: float = ASCEND950DT_32_PEAK_MXFP8_GFLOPS,
    hbm_bw_gbps: float = ASCEND950DT_32_HBM_BW_GBPS,
) -> dict:
    """Compute per-rank Mega-MoE Roofline MFU% and BWU% (Ascend 950DT 32-AIC)."""
    ops = 6 * T * (K + SH) * H * I
    routed_w_bytes = (E_local * 3 * H * I * 17) // 32
    shared_w_bytes = (SH * 3 * H * I * 33) // 32
    io_bytes = (T * H * 33) // 32 + T * H * 2 + (2 * H if has_rms_norm else 0)
    bytes_moved = int(routed_w_bytes + shared_w_bytes + io_bytes)

    ai = (ops / bytes_moved) if bytes_moved > 0 else 0.0
    ridge = peak_gflops / hbm_bw_gbps
    bottleneck = "compute" if ai >= ridge else "memory"
    theo_floor_us = max(ops / (peak_gflops * 1e3), bytes_moved / (hbm_bw_gbps * 1e3))

    if duration_us is None or duration_us <= 0.0:
        return {
            "ops": ops,
            "bytes_moved": bytes_moved,
            "arithmetic_intensity": round(ai, 2),
            "bottleneck": bottleneck,
            "theoretical_floor_us": round(theo_floor_us, 2),
            "achieved_tflops": 0.0,
            "achieved_gbps": 0.0,
            "mfu_pct": 0.0,
            "bwu_pct": 0.0,
        }

    duration_ms = duration_us / 1000.0
    achieved_gflops = ops / (duration_ms * 1e6)
    achieved_gbps = bytes_moved / (duration_ms * 1e6)
    return {
        "ops": ops,
        "bytes_moved": bytes_moved,
        "arithmetic_intensity": round(ai, 2),
        "bottleneck": bottleneck,
        "theoretical_floor_us": round(theo_floor_us, 2),
        "achieved_tflops": round(achieved_gflops / 1000.0, 2),
        "achieved_gbps": round(achieved_gbps, 2),
        "mfu_pct": round(100.0 * achieved_gflops / peak_gflops, 2),
        "bwu_pct": round(100.0 * achieved_gbps / hbm_bw_gbps, 2),
    }


def resolve_comm_flags(args, num_ranks: int) -> tuple[bool, bool, int, bool]:
    """Resolve (combine_urma, dispatch_urma, dispatch_urma_experts, use_sentinel) safely."""
    low_latency = not args.prefill
    can_urma = low_latency and (args.num_nodes >= 2) and (num_ranks in (8, 16, 32, 64))
    if args.combine_urma == "auto":
        combine_urma = can_urma
    else:
        combine_urma = args.combine_urma == "on"

    if args.dispatch_urma == "auto":
        dispatch_urma = combine_urma and (num_ranks <= 64)
    else:
        dispatch_urma = args.dispatch_urma == "on"

    if not combine_urma:
        dispatch_urma = False
    disp_exp = int(args.dispatch_urma_experts) if dispatch_urma else 0
    use_sentinel = bool(combine_urma or (low_latency and num_ranks > 8))
    return combine_urma, dispatch_urma, disp_exp, use_sentinel


def resolve_b3_kwargs(b3_mode: str, low_latency: bool) -> dict:
    """Map --b3-mode into build_mega_moe_stage4() compile kwargs."""
    if not low_latency or b3_mode == "off":
        return dict(opt_b3_head_coop=False)
    if b3_mode == "auto":
        return dict(opt_b3_head_coop=True, opt_coop_disp_min_tokens=-1, opt_coop_disp_max_tokens=-1)
    if b3_mode == "force":
        return dict(opt_b3_head_coop=True, opt_coop_disp_min_tokens=0, opt_coop_disp_max_tokens=0)
    raise ValueError(f"Unsupported --b3-mode: {b3_mode}")


def resolve_mode_cfg(args, num_ranks: int) -> dict:
    low_latency = not args.prefill
    combine_urma, dispatch_urma, disp_exp, use_sentinel = resolve_comm_flags(args, num_ranks)
    if args.mode == "rmsnorm":
        return dict(
            label="RMSNorm",
            has_rms_norm=True,
            soft_clamp=False,
            shared_routed_post_scale=None,
            low_latency=low_latency,
            combine_urma=combine_urma,
            dispatch_urma=dispatch_urma,
            dispatch_urma_experts=disp_exp,
            use_sentinel_combine=use_sentinel,
        )
    if args.mode == "sglang":
        return dict(
            label="SGLang_GLM",
            has_rms_norm=False,
            soft_clamp=True,
            shared_routed_post_scale=float(args.post_scale),
            low_latency=low_latency,
            combine_urma=combine_urma,
            dispatch_urma=dispatch_urma,
            dispatch_urma_experts=disp_exp,
            use_sentinel_combine=use_sentinel,
        )
    raise ValueError(f"Unsupported --mode: {args.mode}")


def _dequant_mxfp8(data_fp8, sf_i16):
    import torch

    sf_u8 = sf_i16.view(torch.uint8)
    scale = torch.pow(2.0, sf_u8.to(torch.float32) - 127.0)
    x = data_fp8.to(torch.float32).view(*data_fp8.shape[:-1], data_fp8.shape[-1] // 32, 32)
    return (x * scale.unsqueeze(-1)).reshape(data_fp8.shape)


def _dequant_mxfp4(data_i8, sf_i16):
    import torch

    lut = torch.tensor(
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
        dtype=torch.float32,
        device=data_i8.device,
    )
    u8 = data_i8.view(torch.uint8)
    lo = lut[(u8 & 0x0F).to(torch.long)]
    hi = lut[((u8 >> 4) & 0x0F).to(torch.long)]
    vals = torch.stack([lo, hi], dim=-1).reshape(*data_i8.shape[:-1], data_i8.shape[-1] * 2)
    sf_u8 = sf_i16.view(torch.uint8)
    scale = torch.pow(2.0, sf_u8.to(torch.float32) - 127.0)
    vals = vals.view(*vals.shape[:-1], vals.shape[-1] // 32, 32)
    return (vals * scale.unsqueeze(-1)).reshape(*data_i8.shape[:-1], data_i8.shape[-1] * 2)


def _quant_dequant_mxfp8_ref(v_f32, sglang_quant: bool):
    import torch

    x = v_f32.to(torch.bfloat16).float() if sglang_quant else v_f32.float()
    orig_shape = x.shape
    blk = x.reshape(-1, 32)
    amax = blk.abs().amax(dim=-1, keepdim=True).clamp_min(1e-4)
    bits = amax.view(torch.int32)
    if not sglang_quant:
        bits = bits + 0x001FFFFF
    exp_bits = ((bits & 0x7F800000) - 0x04000000).clamp_max(0x7F000000)
    inv_scale = (0x7F000000 - exp_bits).to(torch.int32).view(torch.float32)
    scale = exp_bits.to(torch.int32).view(torch.float32)
    scaled = blk * inv_scale
    if sglang_quant:
        scaled = scaled.clamp(-448.0, 448.0)
    q = scaled.to(torch.float8_e4m3fn).float() * scale
    return q.reshape(orig_shape)


def _apply_swiglu_ref(l1_bf16, I: int, clamp_val: float, soft_clamp: bool, route_w, sglang_quant: bool):
    import torch

    g = l1_bf16[:, :I].float()
    u = l1_bf16[:, I:].float()
    if soft_clamp:
        g = clamp_val * torch.tanh(g / clamp_val)
        u = clamp_val * torch.tanh(u / clamp_val)
    else:
        g = g.clamp(max=clamp_val)
        u = u.clamp(min=-clamp_val, max=clamp_val)
    v = (g * torch.sigmoid(g)) * u
    if route_w is not None:
        v = v * route_w.unsqueeze(-1)
    return _quant_dequant_mxfp8_ref(v, sglang_quant=sglang_quant)


def verify_sampled_fp32_ref(
    rank: int,
    group,
    x_fp8,
    x_sf,
    topk_idx,
    topk_w,
    l1_w,
    l2_w,
    sh_l1_w,
    sh_l2_w,
    rms_w,
    rms_eps: float,
    clamp_val: float,
    y_actual,
    *,
    has_rms_norm: bool,
    soft_clamp: bool,
    shared_routed_post_scale: float | None,
    has_shared: bool = True,
    sample_tokens: int = 16,
) -> tuple[float, float, float]:
    """Distributed FP32/BF16 golden reference for rank 0's first `sample_tokens` tokens."""
    import torch
    import torch.distributed as dist

    T, H = x_fp8.shape
    E_local = l1_w[0].shape[0]
    I = l2_w[0].shape[2] * 2
    n_samp = min(sample_tokens, T)
    sglang_shared = shared_routed_post_scale is not None

    sx = x_fp8.view(torch.uint8)[:n_samp].contiguous().view(torch.float8_e4m3fn) if rank == 0 else torch.empty((n_samp, H), dtype=torch.float8_e4m3fn, device="npu")
    sxf = x_sf[:n_samp].contiguous() if rank == 0 else torch.empty((n_samp, x_sf.shape[1]), dtype=torch.int16, device="npu")
    st_idx = topk_idx[:n_samp].contiguous() if rank == 0 else torch.empty((n_samp, topk_idx.shape[1]), dtype=torch.int64, device="npu")
    st_w = topk_w[:n_samp].contiguous() if rank == 0 else torch.empty((n_samp, topk_w.shape[1]), dtype=torch.float32, device="npu")
    dist.broadcast(sx.view(torch.uint8), src=0, group=group)
    dist.broadcast(sxf, src=0, group=group)
    dist.broadcast(st_idx, src=0, group=group)
    dist.broadcast(st_w, src=0, group=group)

    sx_f32 = _dequant_mxfp8(sx, sxf)
    partial = torch.zeros((n_samp, H), dtype=torch.float32, device="npu")
    e_start = rank * E_local
    for le in range(E_local):
        ge = e_start + le
        tok_pos, k_pos = torch.where(st_idx == ge)
        if tok_pos.numel() == 0:
            continue
        w1 = _dequant_mxfp4(l1_w[0][le], l1_w[1][le])
        w2 = _dequant_mxfp4(l2_w[0][le], l2_w[1][le])
        l1_out = (sx_f32[tok_pos] @ w1.t()).to(torch.bfloat16)
        rw = None if sglang_shared else st_w[tok_pos, k_pos]
        l2_in = _apply_swiglu_ref(l1_out, I, clamp_val, soft_clamp=soft_clamp, route_w=rw, sglang_quant=False)
        l2_out = (l2_in @ w2.t()).to(torch.bfloat16).float()
        if sglang_shared:
            l2_out = l2_out * st_w[tok_pos, k_pos].unsqueeze(-1)
        partial.index_add_(0, tok_pos, l2_out)

    dist.reduce(partial, dst=0, op=dist.ReduceOp.SUM, group=group)
    if rank == 0:
        if has_shared:
            sw1 = _dequant_mxfp8(sh_l1_w[0], sh_l1_w[1])
            sw2 = _dequant_mxfp8(sh_l2_w[0], sh_l2_w[1])
            sh_l1 = (sx_f32 @ sw1.t()).to(torch.bfloat16)
            sh_l2_in = _apply_swiglu_ref(sh_l1, I, clamp_val, soft_clamp=soft_clamp, route_w=None, sglang_quant=False)
            sh_out = (sh_l2_in @ sw2.t()).to(torch.bfloat16).float()
        else:
            sh_out = torch.zeros_like(partial)

        if sglang_shared:
            ref = (partial * float(shared_routed_post_scale) + sh_out).to(torch.bfloat16).float()
        else:
            comb = partial + sh_out
            if has_rms_norm:
                ref = (comb * torch.rsqrt(comb.square().mean(dim=-1, keepdim=True) + rms_eps) * rms_w.float()).to(torch.bfloat16).float()
            else:
                ref = comb.to(torch.bfloat16).float()
        act = y_actual[:n_samp].float()
        cos = torch.nn.functional.cosine_similarity(act.flatten(), ref.flatten(), dim=0).item()
        rel_l2 = (torch.norm(act - ref) / torch.norm(ref).clamp_min(1e-12)).item()
        max_abs = (act - ref).abs().max().item()
        return cos, rel_l2, max_abs
    return 0.0, 0.0, 0.0


def make_npu_fp8(shape: tuple[int, ...], seed: int):
    import torch

    torch.npu.manual_seed(seed)
    data = (torch.randn(shape, dtype=torch.bfloat16, device="npu") * 32).to(torch.float8_e4m3fn)
    sf_exp = torch.randint(123, 131, (*shape[:-1], shape[-1] // 32), dtype=torch.uint8, device="npu")
    return data, sf_exp.view(torch.int16)


def make_npu_fp4(shape: tuple[int, int, int], seed: int):
    import torch

    torch.npu.manual_seed(seed)
    data = torch.randint(-128, 128, (*shape[:-1], shape[-1] // 2), dtype=torch.int8, device="npu")
    sf_exp = torch.randint(123, 131, (*shape[:-1], shape[-1] // 32), dtype=torch.uint8, device="npu")
    return data, sf_exp.view(torch.int16)


def make_routing_topk(T: int, K: int, E: int, rank: int, num_ranks: int, routing: str, seed_offset: int = 0):
    import torch

    gen = torch.Generator(device="cpu").manual_seed(50000 + seed_offset * 1000 + rank * 17)
    if routing == "uniform":
        probs = torch.full((E,), 1.0 / E, dtype=torch.float64, device="cpu")
    elif routing == "skew":
        e_local = E // num_ranks
        u = (torch.arange(E, dtype=torch.float32, device="cpu") + 0.5) / E
        base_w = (-u.log()).pow(0.80)
        shared_gen = torch.Generator(device="cpu").manual_seed(26000 + seed_offset)
        grid = base_w.view(e_local, num_ranks).clone()
        grid[1::2] = grid[1::2].flip(1)
        rank_perm = torch.randn((num_ranks,), dtype=torch.float32, device="cpu", generator=shared_gen).argsort()
        rank_drift = torch.randn((num_ranks, 1), dtype=torch.float32, device="cpu", generator=shared_gen).mul(0.15).exp()
        probs = (grid.t()[rank_perm] * rank_drift).reshape(E).to(torch.float64)
        probs = probs / probs.sum()
    else:
        raise ValueError(f"Unknown --routing mode: {routing}")

    idx_rows = [torch.multinomial(probs, K, replacement=False, generator=gen) for _ in range(T)]
    topk_idx = torch.stack(idx_rows, dim=0).to(dtype=torch.int64, device="npu").contiguous()
    w = torch.rand((T, K), generator=gen, dtype=torch.float32, device="cpu") + 0.1
    topk_w = (w / w.sum(dim=-1, keepdim=True)).to(device="npu", dtype=torch.float32).contiguous()
    return topk_idx, topk_w


def bench_kernel_timing(fn, *, kernel_names: str, num_warmups: int, num_tests: int, group):
    import torch
    import torch.distributed as dist

    dg_bench = None
    try:
        from deep_gemm.testing import bench_msprof as dg_bench
    except ImportError:
        dg_bench = None

    if dg_bench is not None:
        return dg_bench(
            fn,
            kernel_names=kernel_names,
            num_warmups=num_warmups,
            num_tests=num_tests,
            barrier_comm_profiling=True,
            backend="fast",
        )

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
        aiv_vec=0.0,
        aiv_mte3=0.0,
    )


def gather_stats(val: float, group, num_ranks: int) -> tuple[float, float, float]:
    import torch
    import torch.distributed as dist

    t = torch.tensor([val], dtype=torch.float64, device="npu")
    g = [torch.empty_like(t) for _ in range(num_ranks)]
    dist.all_gather(g, t, group=group)
    arr = torch.stack(g).view(-1).cpu()
    return float(arr.max().item()), float(arr.mean().item()), float(arr.min().item())


def sum_all(val: float, group) -> float:
    import torch
    import torch.distributed as dist

    t = torch.tensor([val], dtype=torch.float64, device="npu")
    dist.all_reduce(t, op=dist.ReduceOp.SUM, group=group)
    return float(t.item())


def write_outputs(results: dict, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "test_results.json"
    csv_path = out_dir / "test_results.csv"
    md_path = out_dir / "test_summary.md"

    json_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    fieldnames = [
        "T", "batch_seq", "cap", "routing", "mode", "variant",
        "max_us", "mean_us", "min_us", "spread_us",
        "r0_aic_mad_pct", "r0_aiv_vec_pct",
        "mfu_pct", "bwu_pct", "achieved_tflops", "achieved_gbps",
        "arithmetic_intensity", "bottleneck", "theoretical_floor_us",
        "det_neq", "nan", "cos_fp32", "rel_l2_fp32", "neq_vs_b0", "neq_vs_ac",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for row in results["rows"]:
            w.writerow({k: row.get(k, "") for k in fieldnames})

    m = results["meta"]
    lines = [
        f"# TileLang Stage 4 Mega-MoE Test Summary (EP{m['num_ranks']}, {m['mode_label']}, B3={m['b3_mode']})",
        "",
        f"- **Topology**: `{m['num_nodes']} node(s) x {m['local_world_size']} NPUs = {m['num_ranks']} ranks` (`EP{m['num_ranks']}`)",
        f"- **Model Spec**: `E={m['E']} (E_local={m['E_local']}), K={m['K']}, SH={m['SH']}, H={m['H']}, I={m['I']}`",
        f"- **Config**: `low_latency={m['low_latency']}, has_rms_norm={m['has_rms_norm']}, combine_urma={m['combine_urma']}, dispatch_urma={m['dispatch_urma']} (E<{m['dispatch_urma_experts']}), b3_mode={m['b3_mode']}, routing={m['routing']}`",
        f"- **Bench**: `skip_bench={m['skip_bench']}, warmups={m['warmups']}, tests={m['tests']}`",
        "",
        "| T | (B,s) | Variant | Max (us) | Mean (us) | Min (us) | MAD% | MFU% | BWU% | Accuracy / Det |",
        "|---:|:---|:---|---:|---:|---:|---:|---:|---:|:---|",
    ]
    for r in results["rows"]:
        max_s = f"{r['max_us']:.2f}" if r["max_us"] > 0 else "skip"
        mean_s = f"{r['mean_us']:.2f}" if r["mean_us"] > 0 else "skip"
        min_s = f"{r['min_us']:.2f}" if r["min_us"] > 0 else "skip"
        mad_s = f"{r['r0_aic_mad_pct']:.1f}%" if r["r0_aic_mad_pct"] > 0 else "-"
        mfu_s = f"{r['mfu_pct']:.2f}%" if r["max_us"] > 0 else "-"
        bwu_s = f"{r['bwu_pct']:.2f}%" if r["max_us"] > 0 else "-"
        status_parts = [f"det={r['det_neq']}", f"nan={r['nan']}"]
        if r.get("cos_fp32") is not None and r["cos_fp32"] != "":
            status_parts.append(f"cos={r['cos_fp32']:.6f}")
        if r.get("neq_vs_b0") is not None and r["neq_vs_b0"] != "":
            status_parts.append(f"neqB0={r['neq_vs_b0']}")
        if r.get("neq_vs_ac") is not None and r["neq_vs_ac"] != "":
            status_parts.append(f"neqAC={r['neq_vs_ac']}")
        lines.append(
            f"| {r['T']} | {r['batch_seq']} | `{r['variant']}` | {max_s} | {mean_s} | {min_s} "
            f"| {mad_s} | {mfu_s} | {bwu_s} | {' '.join(status_parts)} |"
        )
    lines.append("")
    md_path.write_text("\n".join(lines), encoding="utf-8")
    return json_path, csv_path, md_path


def run_precompile(args):
    os.environ["TL_S4_OFFLINE_PRECOMPILE"] = "1"
    from tilelang_mega_moe_stage4 import build_mega_moe_stage4, ensure_urma_lib

    num_ranks = args.num_nodes * args.local_world_size
    E = args.num_experts if args.num_experts > 0 else 9 * num_ranks
    shapes = parse_shapes(args.shapes)
    mode_cfg = resolve_mode_cfg(args, num_ranks)
    b3_kw = resolve_b3_kwargs(args.b3_mode, mode_cfg["low_latency"])
    caps = sorted(set(resolve_cap_buckets(shapes, args.per_shape_cap, mode_cfg["low_latency"]).values()))

    if mode_cfg["combine_urma"]:
        ensure_urma_lib()

    t0 = time.time()
    n_built = 0
    for cap_v in caps:
        print(
            f"[PRECOMPILE] EP{num_ranks} E={E} cap={cap_v} cores={args.num_ai_cores} mode={args.mode} "
            f"b3={args.b3_mode} combine_urma={mode_cfg['combine_urma']} dispatch_urma={mode_cfg['dispatch_urma']}",
            flush=True,
        )
        build_mega_moe_stage4(
            num_ranks=num_ranks,
            num_experts=E,
            num_shared_experts=args.shared,
            num_max_tokens_per_rank=cap_v,
            num_topk=args.topk,
            hidden=args.hidden,
            intermediate_hidden=args.intermediate,
            num_ai_cores=args.num_ai_cores,
            **mode_cfg_for_build(mode_cfg),
            **b3_kw,
        )
        n_built += 1
        if args.check_b0_parity and args.b3_mode != "off":
            build_mega_moe_stage4(
                num_ranks=num_ranks,
                num_experts=E,
                num_shared_experts=args.shared,
                num_max_tokens_per_rank=cap_v,
                num_topk=args.topk,
                hidden=args.hidden,
                intermediate_hidden=args.intermediate,
                num_ai_cores=args.num_ai_cores,
                **mode_cfg_for_build(mode_cfg),
                opt_b3_head_coop=False,
            )
            n_built += 1
    print(f"[PRECOMPILE] Done: {n_built} kernel(s) compiled/cached in {time.time() - t0:.2f}s", flush=True)


def mode_cfg_for_build(mode_cfg: dict) -> dict:
    return {k: v for k, v in mode_cfg.items() if k != "label"}


def worker(local_rank: int, args):
    import torch
    import torch.distributed as dist
    import torch_npu  # noqa: F401
    try:
        import deep_gemm
    except ImportError as exc:
        raise RuntimeError(
            "deep_gemm is required for HCCL SymmBuffer allocation on Ascend 950DT. "
            "Ensure deep_gemm is installed or set DEEP_GEMM_PATH."
        ) from exc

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

    H, I, K, SH = args.hidden, args.intermediate, args.topk, args.shared
    E = args.num_experts if args.num_experts > 0 else 9 * num_ranks
    assert E % num_ranks == 0, f"num_experts={E} must be divisible by world_size={num_ranks}"
    e_loc = E // num_ranks
    CLAMP = float(torch.tensor(7.0, dtype=torch.bfloat16).item())
    EPS = 1e-6

    shapes = parse_shapes(args.shapes)
    mode_cfg = resolve_mode_cfg(args, num_ranks)
    b3_kw = resolve_b3_kwargs(args.b3_mode, mode_cfg["low_latency"])
    cap_map = resolve_cap_buckets(shapes, args.per_shape_cap, mode_cfg["low_latency"])
    unique_caps = sorted(set(cap_map.values()))
    max_cap = max(unique_caps)
    combine_urma = mode_cfg["combine_urma"]
    use_sentinel = mode_cfg["use_sentinel_combine"]

    if rank == 0:
        print(
            f"[MEGA-MOE TEST] EP{num_ranks} ({args.num_nodes}x{args.local_world_size}) | "
            f"E={E} (E_local={e_loc}), K={K}, SH={SH}, H={H}, I={I}, num_ai_cores={args.num_ai_cores}\n"
            f"                shapes={shapes} | caps={unique_caps} | mode={args.mode} "
            f"(ll={mode_cfg['low_latency']}, rms={mode_cfg['has_rms_norm']}) | routing={args.routing}\n"
            f"                comm: combine_urma={combine_urma}, dispatch_urma={mode_cfg['dispatch_urma']} "
            f"(E<{mode_cfg['dispatch_urma_experts']}) | b3_mode={args.b3_mode}",
            flush=True,
        )

    # Two-stage NFS-safe URMA helper build when combine_urma=True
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

    # Weights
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
    sh_dim = max(SH, 1)
    sh1_raw = make_npu_fp8((2 * sh_dim * I, H), 34000)
    sh2_raw = make_npu_fp8((H, sh_dim * I), 35000)
    sh1_t, sh2_t = transform_weights_stage4(sh1_raw, sh2_raw)
    rms_w = (
        torch.randn((H,), dtype=torch.bfloat16, device="npu", generator=torch.Generator(device="npu").manual_seed(36000))
        * 0.25
        + 1.0
    ).contiguous()

    run_ascendc = (
        args.compare_ascendc
        and hasattr(deep_gemm, "fp8_fp4_mega_moe")
        and hasattr(deep_gemm, "transform_weights_for_mega_moe")
    )
    w1_ac = w2_ac = sh1_ac = sh2_ac = None
    if run_ascendc:
        w1_ac, w2_ac = deep_gemm.transform_weights_for_mega_moe(w1_raw, w2_raw)
        if SH > 0:
            sh1_ac, sh2_ac = deep_gemm.transform_weights_for_mega_moe(sh1_raw, sh2_raw)

    # Compile TileLang kernels (local_rank 0 first per node)
    tl_kernels = {}
    tl_b0_kernels = {}
    t_c0 = time.time()

    def _compile():
        for cap_v in unique_caps:
            tl_kernels[cap_v] = build_mega_moe_stage4(
                num_ranks=num_ranks,
                num_experts=E,
                num_shared_experts=SH,
                num_max_tokens_per_rank=cap_v,
                num_topk=K,
                hidden=H,
                intermediate_hidden=I,
                num_ai_cores=args.num_ai_cores,
                **mode_cfg_for_build(mode_cfg),
                **b3_kw,
            )
            if args.check_b0_parity and args.b3_mode != "off":
                tl_b0_kernels[cap_v] = build_mega_moe_stage4(
                    num_ranks=num_ranks,
                    num_experts=E,
                    num_shared_experts=SH,
                    num_max_tokens_per_rank=cap_v,
                    num_topk=K,
                    hidden=H,
                    intermediate_hidden=I,
                    num_ai_cores=args.num_ai_cores,
                    **mode_cfg_for_build(mode_cfg),
                    opt_b3_head_coop=False,
                )

    if local_rank == 0:
        _compile()
    dist.barrier(group)
    if local_rank != 0:
        _compile()
    dist.barrier(group)
    if rank == 0:
        n_k = len(tl_kernels) + len(tl_b0_kernels)
        print(f"[MEGA-MOE TEST] Compiled/loaded {n_k} TileLang kernel(s) in {time.time() - t_c0:.2f}s", flush=True)

    # Allocate symmetric HCCL buffer
    tl_max_layout = tl_kernels[max_cap][1]
    ac_bytes_max = (
        deep_gemm._C.get_symm_buffer_size_for_mega_moe(num_ranks, E, max_cap, K, H, I, "fp8xfp4", "swiglu", SH)[0]
        if run_ascendc
        else 0
    )
    req_bytes = max(ac_bytes_max, tl_max_layout.num_aligned_bytes + tl_max_layout.trace_bytes)
    rank_hosts = [r // args.local_world_size for r in range(num_ranks)]
    comm_name = group._get_backend(torch.device("npu")).get_hccl_comm_name(rank)
    try:
        raw_handle = deep_gemm._C.SymmBuffer(rank, num_ranks, comm_name, req_bytes, rank_hosts)
    except TypeError:
        raw_handle = deep_gemm._C.SymmBuffer(rank, num_ranks, comm_name, req_bytes)

    ac_urma_kwargs: dict = {}
    ac_extra_kwargs: dict = {}
    ac_sb_kwargs: dict = {}
    ac_label = "AscendC"
    if run_ascendc:
        try:
            sig_mm = inspect.signature(deep_gemm.fp8_fp4_mega_moe).parameters
            if mode_cfg["soft_clamp"] and "soft_clamp" in sig_mm:
                ac_extra_kwargs["soft_clamp"] = True
            if mode_cfg["shared_routed_post_scale"] is not None and "shared_routed_post_scale" in sig_mm:
                ac_extra_kwargs["shared_routed_post_scale"] = mode_cfg["shared_routed_post_scale"]
            if combine_urma:
                for k_u in ("combine_urma", "urma_combine", "use_urma", "enable_urma", "urma"):
                    if k_u in sig_mm:
                        ac_urma_kwargs[k_u] = True
                        break
        except Exception:
            pass
        if combine_urma and hasattr(raw_handle, "init_urma"):
            try:
                raw_handle.init_urma(32, rank_hosts)
            except TypeError:
                raw_handle.init_urma(32)
            except Exception:
                pass
        dg_c_file = getattr(getattr(deep_gemm, "_C", None), "__file__", "") or ""
        dg_urma_hpp = Path(deep_gemm.__file__).resolve().parent / "include" / "deep_gemm" / "comm" / "urma.hpp"
        has_cpp_urma = dg_urma_hpp.is_file() and bool(dg_c_file) and Path(dg_c_file).is_file() and (
            b"UrmaChannels" in Path(dg_c_file).read_bytes()
        )
        ac_label = "AscendC_URMA" if (combine_urma and (ac_urma_kwargs or has_cpp_urma or hasattr(raw_handle, "init_urma"))) else "AscendC_MTE"

    sb_by_cap = {}
    if run_ascendc:
        sb_base = SimpleNamespace(group=group, handle=raw_handle, buffer=raw_handle.buffer)
        for cap_v in reversed(unique_caps):
            sb_by_cap[cap_v] = deep_gemm.SymmBuffer(
                group, E, cap_v, K, H, I, num_shared_experts=SH, base=sb_base, **ac_sb_kwargs
            )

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
            buffer_name="tl_mega_moe_generic_test",
            num_jetties=args.num_ai_cores,
        )
    torch.npu.synchronize()
    dist.barrier(group)

    def run_tl(kern_dict, cap_v: int, T: int, x_fp8, x_sf, t_idx, t_w):
        kern, layout = kern_dict[cap_v]
        ws_slice = buf_u8[: layout.num_aligned_bytes]
        torch.npu.synchronize()
        dist.barrier(group)
        layout.init_workspace(ws_slice, use_sentinel=use_sentinel)
        torch.npu.synchronize()
        dist.barrier(group)

        views = layout.slice_views(buf_u8)
        views["in_x"][:T].copy_(x_fp8)
        views["in_x_sf"][:T].copy_(x_sf.view(torch.uint16))
        views["topk_idx"][:T].copy_(t_idx)
        views["topk_weights"][:T].copy_(t_w)
        torch.npu.synchronize()
        dist.barrier(group)

        y_out = torch.full((cap_v, H), float("nan"), dtype=torch.bfloat16, device="npu")
        cum_out = torch.zeros((e_loc,), dtype=torch.int32, device="npu")

        def launch():
            common_args = (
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
                kern(*common_args, urma_mgr.device_channels_addr, urma_mgr.urma_rows)
            else:
                kern(*common_args)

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

        p_max = p_mean = p_min = r0_mad = r0_vec = 0.0
        if not args.skip_bench:
            p = bench_kernel_timing(
                launch,
                kernel_names="kernel",
                num_warmups=args.warmups,
                num_tests=args.tests,
                group=group,
            )
            p_max, p_mean, p_min = gather_stats(p.dur_us, group, num_ranks)
            r0_mad = round(float(getattr(p, "aic_mad", 0.0)) * 100.0, 2)
            r0_vec = round(float(getattr(p, "aiv_vec", 0.0)) * 100.0, 2)
        peak_scaled = ASCEND950DT_32_PEAK_MXFP8_GFLOPS * (args.num_ai_cores / 32.0)
        rf = compute_megamoe_roofline(
            T, e_loc, K, SH, H, I, p_max, has_rms_norm=mode_cfg["has_rms_norm"], peak_gflops=peak_scaled
        )
        return y1, dict(
            max_us=round(p_max, 2),
            mean_us=round(p_mean, 2),
            min_us=round(p_min, 2),
            spread_us=round(p_max - p_min, 2),
            r0_aic_mad_pct=r0_mad,
            r0_aiv_vec_pct=r0_vec,
            det_neq=det_neq,
            nan=nan_tot,
            **rf,
        )

    def run_ac(cap_v: int, T: int, x_fp8, x_sf, t_idx, t_w):
        sb_use = sb_by_cap[cap_v]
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
        ac_rms_w = rms_w if mode_cfg["has_rms_norm"] else None

        def launch_ac():
            deep_gemm.fp8_fp4_mega_moe(
                y_ac, w1_ac, w2_ac, sb_use,
                shared_l1_weights=sh1_ac if SH > 0 else None,
                shared_l2_weights=sh2_ac if SH > 0 else None,
                cumulative_local_expert_recv_stats=cum_ac,
                activation_clamp=CLAMP,
                rms_weight=ac_rms_w,
                rms_eps=EPS,
                low_latency=mode_cfg["low_latency"],
                **ac_urma_kwargs,
                **ac_extra_kwargs,
            )

        launch_ac()
        torch.npu.synchronize()
        dist.barrier(group)
        y_ref = y_ac.clone()
        nan_tot = int(sum_all(float((torch.isnan(y_ref.float()).sum() + torch.isinf(y_ref.float()).sum()).item()), group))

        p_max = p_mean = p_min = r0_mad = r0_vec = 0.0
        if not args.skip_bench:
            p = bench_kernel_timing(
                launch_ac,
                kernel_names="mega_moe_impl",
                num_warmups=args.warmups,
                num_tests=args.tests,
                group=group,
            )
            p_max, p_mean, p_min = gather_stats(p.dur_us, group, num_ranks)
            r0_mad = round(float(getattr(p, "aic_mad", 0.0)) * 100.0, 2)
            r0_vec = round(float(getattr(p, "aiv_vec", 0.0)) * 100.0, 2)
        rf = compute_megamoe_roofline(T, e_loc, K, SH, H, I, p_max, has_rms_norm=(ac_rms_w is not None))
        return y_ref, dict(
            max_us=round(p_max, 2),
            mean_us=round(p_mean, 2),
            min_us=round(p_min, 2),
            spread_us=round(p_max - p_min, 2),
            r0_aic_mad_pct=r0_mad,
            r0_aiv_vec_pct=r0_vec,
            det_neq=0,
            nan=nan_tot,
            **rf,
        )

    rows = []
    any_fail = False
    tl_label = f"TileLang_B3_{args.b3_mode}" if args.b3_mode != "off" else "TileLang_B0"

    for s_idx, T in enumerate(shapes):
        cap_v = cap_map[T]
        x_fp8, x_sf = make_npu_fp8((T, H), 80000 + s_idx * 100 + rank)
        t_idx, t_w = make_routing_topk(T, K, E, rank, num_ranks, args.routing, seed_offset=s_idx + 1)

        y_ac = None
        if run_ascendc:
            y_ac, ac_info = run_ac(cap_v, T, x_fp8, x_sf, t_idx, t_w)
            rows.append(dict(
                T=T, batch_seq=SHAPE_BS_LABEL.get(T, f"T={T}"), cap=cap_v,
                routing=args.routing, mode=args.mode, variant=ac_label, **ac_info,
            ))

        y_b0 = None
        if tl_b0_kernels:
            y_b0, b0_info = run_tl(tl_b0_kernels, cap_v, T, x_fp8, x_sf, t_idx, t_w)
            if y_ac is not None:
                b0_info["neq_vs_ac"] = int(sum_all(float((y_b0.view(torch.int16) != y_ac.view(torch.int16)).sum().item()), group))
            rows.append(dict(
                T=T, batch_seq=SHAPE_BS_LABEL.get(T, f"T={T}"), cap=cap_v,
                routing=args.routing, mode=args.mode, variant="TileLang_B0", **b0_info,
            ))

        y_tl, tl_info = run_tl(tl_kernels, cap_v, T, x_fp8, x_sf, t_idx, t_w)
        if y_b0 is not None:
            tl_info["neq_vs_b0"] = int(sum_all(float((y_tl.view(torch.int16) != y_b0.view(torch.int16)).sum().item()), group))
        if y_ac is not None:
            tl_info["neq_vs_ac"] = int(sum_all(float((y_tl.view(torch.int16) != y_ac.view(torch.int16)).sum().item()), group))

        do_fp32 = args.verify_fp32_all or (args.verify_fp32 and (s_idx == 0 or s_idx == len(shapes) - 1))
        if do_fp32:
            cos, rel_l2, _ = verify_sampled_fp32_ref(
                rank, group, x_fp8, x_sf, t_idx, t_w,
                w1_raw, w2_raw, sh1_raw, sh2_raw, rms_w, EPS, CLAMP, y_tl,
                has_rms_norm=mode_cfg["has_rms_norm"],
                soft_clamp=mode_cfg["soft_clamp"],
                shared_routed_post_scale=mode_cfg["shared_routed_post_scale"],
                has_shared=(SH > 0),
                sample_tokens=min(16, T),
            )
            if rank == 0:
                tl_info["cos_fp32"] = round(cos, 6)
                tl_info["rel_l2_fp32"] = round(rel_l2, 6)
                if cos < 0.999:
                    any_fail = True

        if tl_info["det_neq"] != 0 or tl_info["nan"] != 0 or tl_info.get("neq_vs_b0", 0) != 0:
            any_fail = True

        rows.append(dict(
            T=T, batch_seq=SHAPE_BS_LABEL.get(T, f"T={T}"), cap=cap_v,
            routing=args.routing, mode=args.mode, variant=tl_label, **tl_info,
        ))

        if rank == 0:
            cos_s = f" cos={tl_info['cos_fp32']:.6f}" if "cos_fp32" in tl_info else ""
            b0_s = f" neqB0={tl_info['neq_vs_b0']}" if "neq_vs_b0" in tl_info else ""
            ac_s = f" neqAC={tl_info['neq_vs_ac']}" if "neq_vs_ac" in tl_info else ""
            lat_s = (
                f"max={tl_info['max_us']:7.2f}us mean={tl_info['mean_us']:7.2f}us "
                f"MAD={tl_info['r0_aic_mad_pct']:5.1f}% MFU={tl_info['mfu_pct']:5.2f}% BWU={tl_info['bwu_pct']:5.2f}%"
                if not args.skip_bench
                else "(bench skipped)"
            )
            print(
                f"  [T={T:>3d} cap={cap_v:>3d}] {tl_label:<16s} | {lat_s} | "
                f"det={tl_info['det_neq']} nan={tl_info['nan']}{cos_s}{b0_s}{ac_s}",
                flush=True,
            )
        dist.barrier(group)

    if rank == 0:
        results = dict(
            meta=dict(
                num_nodes=args.num_nodes,
                local_world_size=args.local_world_size,
                num_ranks=num_ranks,
                E=E,
                E_local=e_loc,
                K=K,
                SH=SH,
                H=H,
                I=I,
                mode=args.mode,
                mode_label=mode_cfg["label"],
                low_latency=mode_cfg["low_latency"],
                has_rms_norm=mode_cfg["has_rms_norm"],
                combine_urma=combine_urma,
                dispatch_urma=mode_cfg["dispatch_urma"],
                dispatch_urma_experts=mode_cfg["dispatch_urma_experts"],
                b3_mode=args.b3_mode,
                routing=args.routing,
                warmups=args.warmups,
                tests=args.tests,
                skip_bench=args.skip_bench,
                passed=(not any_fail),
            ),
            rows=rows,
        )
        jp, cp, mp_path = write_outputs(results, Path(args.out_dir))
        print(f"\n[MEGA-MOE TEST] Saved -> {mp_path} | {cp} | {jp}", flush=True)
        print(f"[MEGA-MOE TEST] OVERALL STATUS: {'PASS' if not any_fail else 'FAIL'}", flush=True)

    if urma_mgr is not None:
        urma_mgr.destroy()
    dist.barrier(group)
    dist.destroy_process_group()
    if any_fail and rank == 0:
        sys.exit(1)


def main():
    p = argparse.ArgumentParser(description="Generic TileLang Stage 4 Mega-MoE Test & Benchmark Suite")
    p.add_argument("--num-nodes", type=int, default=int(os.environ.get("NNODES", "1")))
    p.add_argument("--node-rank", type=int, default=int(os.environ.get("NODE_RANK", os.environ.get("RANK", "0"))))
    p.add_argument("--local-world-size", type=int, default=int(os.environ.get("LOCAL_WORLD_SIZE", "8")))
    p.add_argument("--master-addr", type=str, default=os.environ.get("MASTER_ADDR", "127.0.0.1"))
    p.add_argument("--master-port", type=int, default=int(os.environ.get("MASTER_PORT", "29863")))

    p.add_argument("--shapes", type=str, default="96", help="Comma-separated T values, e.g. '96' or '4,8,12,16,24,32,48,64,96,128'")
    p.add_argument("--per-shape-cap", action="store_true", help="Compile dedicated cap=T per shape instead of cap buckets")
    p.add_argument("--num-experts", type=int, default=0, help="Global routed experts E (0 = auto 9 * world_size)")
    p.add_argument("--num-ai-cores", type=int, default=32, help="Number of AI Cores (multiple of 4, e.g. 20,24,28,32,36)")
    p.add_argument("--topk", type=int, default=8)
    p.add_argument("--shared", type=int, default=1)
    p.add_argument("--hidden", type=int, default=7168)
    p.add_argument("--intermediate", type=int, default=3072)

    p.add_argument("--mode", choices=["rmsnorm", "sglang"], default="rmsnorm")
    p.add_argument("--post-scale", type=float, default=2.5, help="SGLang shared_routed_post_scale (--mode sglang)")
    p.add_argument("--prefill", action="store_true", help="Test Prefill path (low_latency=False)")
    p.add_argument("--routing", choices=["uniform", "skew"], default="uniform")
    p.add_argument("--b3-mode", choices=["auto", "off", "force"], default="auto",
                   help="B3 head-coop policy: auto (runtime-gated), off (pure B0), force (unconditional)")

    p.add_argument("--combine-urma", choices=["auto", "on", "off"], default="auto")
    p.add_argument("--dispatch-urma", choices=["auto", "on", "off"], default="auto")
    p.add_argument("--dispatch-urma-experts", type=int, default=2)

    p.add_argument("--verify-fp32", action="store_true", default=True, help="Verify first/last shape against FP32 golden ref")
    p.add_argument("--no-verify-fp32", dest="verify_fp32", action="store_false")
    p.add_argument("--verify-fp32-all", action="store_true", help="Verify every shape against FP32 golden ref")
    p.add_argument("--check-b0-parity", action="store_true", help="Also run B0 and check bit-exact neqB0=0")
    p.add_argument("--compare-ascendc", action="store_true", help="Also benchmark & compare vs deep_gemm AscendC")
    p.add_argument("--skip-bench", action="store_true", help="Accuracy/determinism check only (skip timing)")

    p.add_argument("--warmups", type=int, default=3)
    p.add_argument("--tests", type=int, default=8)
    p.add_argument("--out-dir", type=str, default=str(_THIS_DIR / "test_out"))
    p.add_argument("--precompile-only", action="store_true", help="CPU-only offline TileLang compilation")
    args = p.parse_args()

    if args.precompile_only:
        run_precompile(args)
        return

    import torch.multiprocessing as mp

    mp.spawn(worker, args=(args,), nprocs=args.local_world_size, join=True)


if __name__ == "__main__":
    main()
