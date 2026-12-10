"""8-Card UBMEM Verification & TileLang-Only Benchmark for Stage 4 Mega-MoE.

Runs genuine single-launch TileLang Stage 4 Mega-MoE (`tilelang_mega_moe_stage4.py`)
across 8x Ascend950DT using `mp.spawn` + `deep_gemm._C.SymmBuffer` (HCCL UBMEM) and
measures exact hardware PMU duration via `deep_gemm.testing.bench_msprof`.

Default shape matrix (matching AscendC DeepGEMM-Ascend):
  H=7168, I=3072, SI=3072, E=384 (48/rank), K=6, Shared=1, RMSNorm=1,
  T in [2048, 4096, 8192] per rank (Global 16384, 32768, 65536).

Usage:
  python3 stage4_8card_smoke_and_bench.py --shapes 2048 4096 8192
  python3 stage4_8card_smoke_and_bench.py --shapes 2048 --routing uniform --verify-fp32
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch_npu

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))
if len(THIS_DIR.parents) >= 3:
    _REPO_ROOT = THIS_DIR.parents[2]
    if (_REPO_ROOT / "tilelang").is_dir() and str(_REPO_ROOT) not in sys.path:
        sys.path.append(str(_REPO_ROOT))

import deep_gemm
from deep_gemm.testing import bench_msprof
from tilelang_mega_moe_stage4 import (
    Stage4WorkspaceLayout,
    build_mega_moe_stage4,
    transform_weights_stage4,
)

# AscendC DeepGEMM-Ascend reference baselines on 8x Ascend950DT (H=7168, I=3072, E=384, K=6, Shared=1, RMSNorm=1)
ASCENDC_BASELINE_US = {
    2048: 2379.33,
    4096: 4574.12,
    8192: 8979.43,
}
PEAK_FP8_TFLOPS = 865.0
PEAK_FP4_TFLOPS = 1730.0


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


def make_topk(num_tokens: int, num_topk: int, num_experts: int, rank: int, routing: str, seed_offset: int = 0):
    if routing == "balanced_exact":
        idx = torch.arange(num_tokens, device="npu", dtype=torch.int64).unsqueeze(1)
        k_off = torch.arange(num_topk, device="npu", dtype=torch.int64).unsqueeze(0)
        topk_idx = ((idx * num_topk + k_off + rank * 7 + seed_offset * 13) % num_experts).to(torch.int64)
        topk_weights = torch.full((num_tokens, num_topk), 1.0 / num_topk, dtype=torch.float32, device="npu")
        return topk_idx, topk_weights

    # Exact AscendC test_mega_moe.py uniform routing
    gen = torch.Generator(device="npu").manual_seed(23000 + seed_offset + rank)
    scores = torch.randn((num_tokens, num_experts), dtype=torch.float32, device="npu", generator=gen)
    topk_scores, topk_idx = torch.topk(scores, num_topk, dim=-1, sorted=False)
    return topk_idx, torch.softmax(topk_scores, dim=-1)


def _dequant_mxfp8(data_fp8: torch.Tensor, sf_i16: torch.Tensor) -> torch.Tensor:
    sf_u8 = sf_i16.view(torch.uint8)
    scale = torch.pow(2.0, sf_u8.to(torch.float32) - 127.0)
    x = data_fp8.to(torch.float32).view(*data_fp8.shape[:-1], data_fp8.shape[-1] // 32, 32)
    return (x * scale.unsqueeze(-1)).reshape(data_fp8.shape)


def _dequant_mxfp4(data_i8: torch.Tensor, sf_i16: torch.Tensor) -> torch.Tensor:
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


def _verify_sampled_fp32_ref(
    rank: int,
    world_size: int,
    group,
    x_fp8: torch.Tensor,
    x_sf: torch.Tensor,
    topk_idx: torch.Tensor,
    topk_w: torch.Tensor,
    l1_w: tuple[torch.Tensor, torch.Tensor],
    l2_w: tuple[torch.Tensor, torch.Tensor],
    sh_l1_w: tuple[torch.Tensor, torch.Tensor],
    sh_l2_w: tuple[torch.Tensor, torch.Tensor],
    rms_w: torch.Tensor,
    rms_eps: float,
    clamp_val: float,
    y_actual: torch.Tensor,
    sample_tokens: int = 16,
):
    """Exact cross-rank FP32 reference check on the first `sample_tokens` tokens of rank 0."""
    E_local = l1_w[0].shape[0]
    H = x_fp8.shape[1]
    I = l2_w[0].shape[2] * 2

    # Broadcast rank-0 sample tokens (x, topk_idx, topk_w) to all ranks so each rank evaluates its local experts
    if rank == 0:
        sx_f32 = _dequant_mxfp8(x_fp8[:sample_tokens], x_sf[:sample_tokens]).contiguous()
        st_idx = topk_idx[:sample_tokens].contiguous()
        st_w = topk_w[:sample_tokens].contiguous()
    else:
        sx_f32 = torch.empty((sample_tokens, H), dtype=torch.float32, device="npu")
        st_idx = torch.empty((sample_tokens, topk_idx.shape[1]), dtype=torch.int64, device="npu")
        st_w = torch.empty((sample_tokens, topk_w.shape[1]), dtype=torch.float32, device="npu")
    dist.broadcast(sx_f32, src=0, group=group)
    dist.broadcast(st_idx, src=0, group=group)
    dist.broadcast(st_w, src=0, group=group)

    partial = torch.zeros((sample_tokens, H), dtype=torch.float32, device="npu")
    e_start = rank * E_local
    e_end = e_start + E_local
    touched = set(st_idx[(st_idx >= e_start) & (st_idx < e_end)].cpu().tolist())
    for ge in touched:
        le = ge - e_start
        w1 = _dequant_mxfp4(l1_w[0][le], l1_w[1][le])  # (2I, H)
        w2 = _dequant_mxfp4(l2_w[0][le], l2_w[1][le])  # (H, I)
        mask = st_idx == ge
        tok_ids, slot_ids = torch.where(mask)
        inp = sx_f32[tok_ids]
        h1 = inp @ w1.t()
        g = h1[:, :I].clamp(max=clamp_val)
        u = h1[:, I:].clamp(min=-clamp_val, max=clamp_val)
        sw = (g * torch.sigmoid(g) * u) * st_w[tok_ids, slot_ids].unsqueeze(-1)
        out_e = sw @ w2.t()
        partial.index_add_(0, tok_ids, out_e)

    dist.reduce(partial, dst=0, op=dist.ReduceOp.SUM, group=group)
    if rank == 0:
        sw1 = _dequant_mxfp8(sh_l1_w[0], sh_l1_w[1])
        sw2 = _dequant_mxfp8(sh_l2_w[0], sh_l2_w[1])
        sh1 = sx_f32 @ sw1.t()
        sg = sh1[:, :I].clamp(max=clamp_val)
        su = sh1[:, I:].clamp(min=-clamp_val, max=clamp_val)
        sh_out = (sg * torch.sigmoid(sg) * su) @ sw2.t()
        comb = partial + sh_out
        ref = comb * torch.rsqrt(comb.square().mean(dim=-1, keepdim=True) + rms_eps) * rms_w.float()
        act = y_actual[:sample_tokens].float()
        cos = torch.nn.functional.cosine_similarity(act.flatten(), ref.flatten(), dim=0).item()
        rel_l2 = (torch.norm(act - ref) / torch.norm(ref).clamp_min(1e-12)).item()
        return cos, rel_l2, act.std().item(), ref.std().item()
    return 0.0, 0.0, 0.0, 0.0


def worker(rank: int, args):
    torch.npu.set_device(rank)
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(args.port)
    dist.init_process_group(backend="hccl", rank=rank, world_size=args.world_size)
    group = dist.group.WORLD

    H = args.hidden
    I = args.intermediate
    E_total = args.experts
    E_local = E_total // args.world_size
    K = args.topk
    SH = args.shared
    rms_eps = args.rms_eps
    clamp_val = torch.tensor(args.clamp, dtype=torch.bfloat16, device="cpu").item()
    shapes = args.shapes
    max_T = max(shapes)

    # Compile Stage 4 kernels per shape (cached by TileLang)
    t_c0 = time.time()
    if rank == 0:
        for T in shapes:
            build_mega_moe_stage4(
                args.world_size, E_total, SH, T, K, H, I, has_rms_norm=True, low_latency=args.low_latency
            )
            if args.check_ll_parity:
                build_mega_moe_stage4(
                    args.world_size, E_total, SH, T, K, H, I, has_rms_norm=True, low_latency=(not args.low_latency)
                )
    dist.barrier(group)
    kernels = {}
    alt_kernels = {}
    layouts = {}
    for T in shapes:
        kernels[T], layouts[T] = build_mega_moe_stage4(
            args.world_size, E_total, SH, T, K, H, I, has_rms_norm=True, low_latency=args.low_latency
        )
        if args.check_ll_parity:
            alt_kernels[T], _ = build_mega_moe_stage4(
                args.world_size, E_total, SH, T, K, H, I, has_rms_norm=True, low_latency=(not args.low_latency)
            )
    dist.barrier(group)
    if rank == 0:
        print(
            f"[STAGE4] Compiled/loaded {len(shapes)} shapes ({shapes}, low_latency={args.low_latency}) in {time.time() - t_c0:.2f}s",
            flush=True,
        )

    # Prepare weights (exact AscendC seeds)
    l1_w = make_npu_fp4((E_local, 2 * I, H), 20000 + rank)
    l2_w = make_npu_fp4((E_local, H, I), 21000 + rank)
    sh_l1_w = make_npu_fp8((2 * SH * I, H), 24000)
    sh_l2_w = make_npu_fp8((H, SH * I), 25000)
    gen_rms = torch.Generator(device="npu").manual_seed(26000)
    rms_w = torch.randn((H,), dtype=torch.bfloat16, device="npu", generator=gen_rms)
    (w1_nz, w1_sf), (w2_nz, w2_sf) = transform_weights_stage4(l1_w, l2_w)
    (sh_w1_nz, sh_w1_sf), (sh_w2_nz, sh_w2_sf) = transform_weights_stage4(sh_l1_w, sh_l2_w)
    w1_nz = w1_nz.reshape(-1, w1_nz.shape[-2], w1_nz.shape[-1]).contiguous()
    w1_sf = w1_sf.reshape(-1, w1_sf.shape[-2], w1_sf.shape[-1]).contiguous()
    w2_nz = w2_nz.reshape(-1, w2_nz.shape[-2], w2_nz.shape[-1]).contiguous()
    w2_sf = w2_sf.reshape(-1, w2_sf.shape[-2], w2_sf.shape[-1]).contiguous()

    ac_l1_w = ac_l2_w = ac_sh_l1_w = ac_sh_l2_w = None
    if args.compare_ascendc:
        ac_l1_w, ac_l2_w = deep_gemm.transform_weights_for_mega_moe(l1_w, l2_w)
        ac_sh_l1_w, ac_sh_l2_w = deep_gemm.transform_weights_for_mega_moe(sh_l1_w, sh_l2_w)

    # Allocate single max-capacity HCCL UBMEM SymmBuffer base (1:1 AscendC test_mega_moe.py)
    base = deep_gemm.SymmBuffer(group, E_total, max_T, K, H, I, num_shared_experts=SH)

    for T in shapes:
        layout = layouts[T]
        sb = deep_gemm.SymmBuffer(group, E_total, T, K, H, I, num_shared_experts=SH, base=base)
        ws_u8 = sb.buffer[: layout.num_aligned_bytes].view(torch.uint8)
        peer_ptrs = sb.handle.buffer_ptrs
        peer_offsets = (torch.tensor(peer_ptrs, dtype=torch.int64) - peer_ptrs[rank]).to("npu")

        # Zero workspace across all ranks with barriers before refilling inputs
        torch.npu.synchronize()
        dist.barrier(group)
        ws_u8.zero_()
        torch.npu.synchronize()
        dist.barrier(group)

        x_fp8, x_sf = make_npu_fp8((T, H), 22000 + rank)
        topk_idx, topk_w = make_topk(T, K, E_total, rank, args.routing, seed_offset=0)
        views = layout.slice_views(ws_u8)
        views["in_x"][:T].copy_(x_fp8)
        views["in_x_sf"][:T].copy_(x_sf.view(torch.uint16))
        views["topk_idx"][:T].copy_(topk_idx)
        views["topk_weights"][:T].copy_(topk_w)
        torch.npu.synchronize()
        dist.barrier(group)

        y1 = torch.full((T, H), float("nan"), dtype=torch.bfloat16, device="npu")
        y2 = torch.full((T, H), float("nan"), dtype=torch.bfloat16, device="npu")
        cum_stats = torch.zeros((E_local,), dtype=torch.int32, device="npu")
        kern = kernels[T]

        def launch_once(out_tensor, stats_tensor, k_override=None):
            (k_override or kern)(
                ws_u8,
                peer_offsets,
                views["in_x"],
                views["in_x_sf"],
                views["r_l1_x"],
                views["r_l1_sf"],
                views["r_l2_x"],
                views["r_l2_sf"],
                views["r_out"],
                views["sh_l2_x"],
                views["sh_l2_sf"],
                views["sh_out"],
                w1_nz,
                w1_sf,
                w2_nz,
                w2_sf,
                sh_w1_nz,
                sh_w1_sf,
                sh_w2_nz,
                sh_w2_sf,
                rms_w,
                out_tensor,
                stats_tensor,
                T,
                rank,
                clamp_val,
                rms_eps,
            )

        # 1. Two-run 8-card bit-exact determinism & recv-stats check
        launch_once(y1, cum_stats)
        torch.npu.synchronize()
        dist.barrier(group)

        # Check local routing statistics & M-block count
        rc = torch.bincount(topk_idx.flatten(), minlength=E_total).to(dtype=torch.int32, device="npu")
        dist.all_reduce(rc, group=group)
        expected_local_rc = rc[rank * E_local : (rank + 1) * E_local]
        stats_exact = int(torch.equal(cum_stats, expected_local_rc))
        m_blks = int(((expected_local_rc + 255) // 256).sum().item())

        launch_once(y2, cum_stats)
        torch.npu.synchronize()
        dist.barrier(group)
        stats_exact2 = int(torch.equal(cum_stats, expected_local_rc * 2))

        neq = int((y1.view(torch.int16) != y2.view(torch.int16)).sum().item())
        nan_cnt = int(torch.isnan(y1).sum().item())
        inf_cnt = int(torch.isinf(y1).sum().item())

        ll_parity_neq = 0
        if args.check_ll_parity:
            y_alt = torch.full((T, H), float("nan"), dtype=torch.bfloat16, device="npu")
            alt_stats = torch.zeros((E_local,), dtype=torch.int32, device="npu")
            launch_once(y_alt, alt_stats, k_override=alt_kernels[T])
            torch.npu.synchronize()
            dist.barrier(group)
            ll_parity_neq = int((y1.view(torch.int16) != y_alt.view(torch.int16)).sum().item())

        chk = torch.tensor(
            [neq, nan_cnt, inf_cnt, stats_exact & stats_exact2, m_blks, ll_parity_neq],
            dtype=torch.int64,
            device="npu",
        )
        all_chk = [torch.empty_like(chk) for _ in range(args.world_size)]
        dist.all_gather(all_chk, chk, group=group)
        all_chk = torch.stack(all_chk).cpu()

        # Optional cross-rank FP32 numerical accuracy check on rank 0 sample tokens
        fp32_str = ""
        if args.verify_fp32:
            cos, rel_l2, std_tl, std_ref = _verify_sampled_fp32_ref(
                rank, args.world_size, group, x_fp8, x_sf, topk_idx, topk_w,
                l1_w, l2_w, sh_l1_w, sh_l2_w, rms_w, rms_eps, clamp_val, y1, sample_tokens=min(16, T),
            )
            if rank == 0:
                fp32_str = f" | FP32_ref({min(16, T)}tok): cos={cos:.6f} rel_l2={rel_l2:.3e} std={std_tl:.4f}/{std_ref:.4f}"

        # 2. Hardware PMU benchmark (exact AscendC bench_msprof harness: L2 flush + barrier)
        def _g(p_obj, attr):
            v = getattr(p_obj, attr, 0.0)
            return float(v) if v is not None else 0.0

        prof = None
        all_perf = None
        if not args.skip_bench:
            def fn():
                launch_once(y1, cum_stats)

            prof = bench_msprof(
                fn,
                kernel_names="kernel",
                num_warmups=args.warmups,
                num_tests=args.iters,
                barrier_comm_profiling=True,
                backend="fast",
            )
            loc_perf = torch.tensor(
                [
                    _g(prof, "dur_us"),
                    _g(prof, "aic_mac_ratio") or _g(prof, "mac_ratio"),
                    _g(prof, "aic_mte2_ratio"),
                    _g(prof, "aic_mte1_ratio"),
                    _g(prof, "aiv_vec_ratio"),
                ],
                dtype=torch.float32,
                device="npu",
            )
            all_perf = [torch.empty_like(loc_perf) for _ in range(args.world_size)]
            dist.all_gather(all_perf, loc_perf, group=group)
            all_perf = torch.stack(all_perf).cpu()

        # Optional AscendC low_latency comparison on identical inputs/weights
        ac_cmp_str = ""
        ac_measured_us = 0.0
        if args.compare_ascendc:
            torch.npu.synchronize()
            dist.barrier(group)
            sb.buffer[: sb.buffer.numel()].zero_()
            torch.npu.synchronize()
            dist.barrier(group)
            sb.x[:T].copy_(x_fp8)
            sb.x_sf[:T].copy_(x_sf)
            sb.topk_idx[:T].copy_(topk_idx)
            sb.topk_weights[:T].copy_(topk_w)
            torch.npu.synchronize()
            dist.barrier(group)

            y_ac = torch.full((T, H), float("nan"), dtype=torch.bfloat16, device="npu")
            def run_ac():
                deep_gemm.fp8_fp4_mega_moe(
                    y_ac, ac_l1_w, ac_l2_w, sb,
                    shared_l1_weights=ac_sh_l1_w,
                    shared_l2_weights=ac_sh_l2_w,
                    activation_clamp=clamp_val,
                    rms_weight=rms_w,
                    rms_eps=rms_eps,
                    low_latency=args.low_latency,
                )

            run_ac()
            torch.npu.synchronize()
            dist.barrier(group)
            ac_neq = int((y1.view(torch.int16) != y_ac.view(torch.int16)).sum().item())
            a_f, b_f = y1.float(), y_ac.float()
            ac_cos = torch.nn.functional.cosine_similarity(a_f.flatten(), b_f.flatten(), dim=0).item()
            ac_rel = (torch.norm(a_f - b_f) / torch.norm(b_f).clamp_min(1e-12)).item()

            ac_prof = None
            if not args.skip_bench:
                ac_prof = bench_msprof(
                    run_ac,
                    kernel_names="mega_moe_impl",
                    num_warmups=args.warmups,
                    num_tests=args.iters,
                    barrier_comm_profiling=True,
                    backend="fast",
                )
            ac_loc = torch.tensor(
                [_g(ac_prof, "dur_us") if ac_prof else 0.0, float(ac_neq), ac_cos, ac_rel],
                dtype=torch.float32,
                device="npu",
            )
            ac_all = [torch.empty_like(ac_loc) for _ in range(args.world_size)]
            dist.all_gather(ac_all, ac_loc, group=group)
            ac_all = torch.stack(ac_all).cpu()
            if rank == 0:
                ac_measured_us = ac_all[:, 0].max().item()
                ac_cmp_str = (
                    f" | vs_AC(ll={args.low_latency}): neq={int(ac_all[:, 1].sum().item())} "
                    f"cos={ac_all[:, 2].min().item():.6f} rel_l2={ac_all[:, 3].max().item():.3e}"
                )
                if ac_prof is not None:
                    ac_cmp_str += f" AC_max={ac_measured_us:.2f} us (mean={ac_all[:, 0].mean().item():.2f})"

        if rank == 0:
            neq_tot = int(all_chk[:, 0].sum().item())
            nan_tot = int(all_chk[:, 1].sum().item())
            inf_tot = int(all_chk[:, 2].sum().item())
            st_ok = int(all_chk[:, 3].min().item()) == 1
            blks_list = all_chk[:, 4].tolist()
            ll_neq_tot = int(all_chk[:, 5].sum().item())
            ll_str = f" ll_parity_neq={ll_neq_tot}" if args.check_ll_parity else ""

            if all_perf is not None:
                dur_max = all_perf[:, 0].max().item()
                dur_mean = all_perf[:, 0].mean().item()
                dur_min = all_perf[:, 0].min().item()
                flops_card = 6.0 * H * I * (T * K + T * SH)
                tflops_card = flops_card / dur_max / 1e6
                tflops_8c = tflops_card * args.world_size
                mfu_fp8 = 100.0 * tflops_card / PEAK_FP8_TFLOPS
                mfu_fp4 = 100.0 * tflops_card / PEAK_FP4_TFLOPS
                ac_us = ac_measured_us if ac_measured_us > 0 else (ASCENDC_BASELINE_US.get(T, 0.0) if (E_total == 384 and K == 6 and not args.low_latency) else 0.0)
                ratio_str = f"{dur_max / ac_us:.4f}x (AC {ac_us:.2f} us)" if ac_us > 0 else "N/A"
                bs = T / args.verify_tokens
                eff_tok_s = (bs * args.accept_tokens) / (dur_max * 1e-6)
                touched_e = int((expected_local_rc > 0).sum().item())
                hbm_bytes = (
                    1.5 * H * I * touched_e
                    + (T * K) * (3 * H + 2 * I)
                    + (3 * H * I * SH + T * (3 * H + 2 * I * SH) if SH else 0)
                )
                hbm_gbs = hbm_bytes / dur_max / 1e3
                print(
                    f"[RESULT T={T:4d} ll={args.low_latency} E={E_total} K={K} routing={args.routing}] "
                    f"max={dur_max:7.2f} us (mean={dur_mean:7.2f}, min={dur_min:7.2f}) | "
                    f"TL/AC={ratio_str} | "
                    f"{tflops_card:5.1f} TFLOPS/card ({tflops_8c:6.1f} 8c) | "
                    f"MFU_FP8={mfu_fp8:5.2f}% | HBM={hbm_gbs:6.1f} GB/s | "
                    f"Decode(bs={bs:g},acc={args.accept_tokens})={eff_tok_s:7.0f} tok/s/card | "
                    f"det_neq={neq_tot} nan={nan_tot} inf={inf_tot} stats_ok={st_ok}{ll_str} m_blks={blks_list}"
                    f"{fp32_str}{ac_cmp_str}",
                    flush=True,
                )
                print(f"    per-rank dur_us: {[round(x, 2) for x in all_perf[:, 0].tolist()]}", flush=True)
                print(f"    rank0 prof: {prof}", flush=True)
            else:
                print(
                    f"[SMOKE T={T:4d} ll={args.low_latency} E={E_total} K={K}] "
                    f"det_neq={neq_tot} nan={nan_tot} inf={inf_tot} stats_ok={st_ok}{ll_str} m_blks={blks_list}"
                    f"{fp32_str}{ac_cmp_str}",
                    flush=True,
                )

        sb.destroy()
        torch.npu.synchronize()
        dist.barrier(group)

    base.destroy()
    dist.destroy_process_group()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--world-size", type=int, default=8)
    p.add_argument("--hidden", type=int, default=7168)
    p.add_argument("--intermediate", type=int, default=3072)
    p.add_argument("--experts", type=int, default=384)
    p.add_argument("--topk", type=int, default=6)
    p.add_argument("--shared", type=int, default=1)
    p.add_argument("--clamp", type=float, default=7.0)
    p.add_argument("--rms-eps", type=float, default=1e-6)
    p.add_argument("--shapes", type=int, nargs="+", default=[2048, 4096, 8192])
    p.add_argument("--routing", type=str, default="uniform", choices=["uniform", "balanced_exact"])
    p.add_argument("--warmups", type=int, default=5)
    p.add_argument("--iters", type=int, default=20)
    p.add_argument("--verify-fp32", action="store_true")
    p.add_argument("--low-latency", action="store_true")
    p.add_argument("--check-ll-parity", action="store_true")
    p.add_argument("--compare-ascendc", action="store_true")
    p.add_argument("--skip-bench", action="store_true")
    p.add_argument("--verify-tokens", type=float, default=6.0)
    p.add_argument("--accept-tokens", type=float, default=3.5)
    p.add_argument("--port", type=int, default=29660)
    args = p.parse_args()
    mp.spawn(worker, args=(args,), nprocs=args.world_size, join=True)


if __name__ == "__main__":
    main()
