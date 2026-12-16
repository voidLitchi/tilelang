"""8-Card Functional Parity & Regression Verification for GLM-CSA soft_clamp + SGLang shared_routed_post_scale.

Verifies on 8x Ascend 950DT:
  1. Default mode regression (soft_clamp=False, shared_routed_post_scale=None, has_rms_norm=True, ll=True):
     - Bit-exact zero-error parity (neq=0) vs DeepGEMM-Ascend + msprof latency check on E=72, T=96 (P1).
  2. GLM-CSA soft_clamp=True + has_rms_norm=True (ll=True):
     - Determinism, zero NaN/Inf, exact FP32 tanh-soft-clamp reference match, and distinctness from hard-clamp.
  3. SGLang shared_routed_post_scale=2.5 + soft_clamp=True + has_rms_norm=False:
     - All-valid routes: ll=True (preload path) vs ll=False (chunked path) bit-exact parity + exact SGLang ref match
       + msprof 8-card latency baseline for the GLM+SGLang Decode mode.
     - Masked/invalid routes (-1 slots, exercising with_sglang_route_weights<false>):
       ll=True vs ll=False bit-exact parity + exact SGLang ref match.
"""

from __future__ import annotations

import argparse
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

from tilelang_mega_moe_stage4 import build_mega_moe_stage4, transform_weights_stage4
from stage4_ep64_proxy_bench import make_ep64_proxy_topk, make_npu_fp4, make_npu_fp8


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


def _quant_dequant_mxfp8_ref(v_f32: torch.Tensor, sglang_quant: bool) -> torch.Tensor:
    """Reference 1x32 MXFP8 quantize+dequantize matching DeepGEMM or SGLang mode."""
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


def _apply_swiglu_ref(
    l1_bf16: torch.Tensor,
    I: int,
    clamp_val: float,
    soft_clamp: bool,
    route_w: torch.Tensor | None,
    sglang_quant: bool,
) -> torch.Tensor:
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


def verify_sampled_reference(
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
    *,
    has_rms_norm: bool,
    soft_clamp: bool,
    shared_routed_post_scale: float | None,
    sample_tokens: int = 16,
) -> tuple[float, float, float]:
    """Distributed exact FP32/BF16 reference for rank 0's first `sample_tokens` tokens."""
    T, H = x_fp8.shape
    E_local = l1_w[0].shape[0]
    I = l2_w[0].shape[2] * 2
    sample_tokens = min(sample_tokens, T)
    sglang_shared = shared_routed_post_scale is not None

    sx = x_fp8[:sample_tokens].contiguous() if rank == 0 else torch.empty((sample_tokens, H), dtype=torch.float8_e4m3fn, device="npu")
    sxf = x_sf[:sample_tokens].contiguous() if rank == 0 else torch.empty((sample_tokens, x_sf.shape[1]), dtype=torch.int16, device="npu")
    st_idx = topk_idx[:sample_tokens].contiguous() if rank == 0 else torch.empty((sample_tokens, topk_idx.shape[1]), dtype=torch.int64, device="npu")
    st_w = topk_w[:sample_tokens].contiguous() if rank == 0 else torch.empty((sample_tokens, topk_w.shape[1]), dtype=torch.float32, device="npu")
    dist.broadcast(sx, src=0, group=group)
    dist.broadcast(sxf, src=0, group=group)
    dist.broadcast(st_idx, src=0, group=group)
    dist.broadcast(st_w, src=0, group=group)

    sx_f32 = _dequant_mxfp8(sx, sxf)
    partial = torch.zeros((sample_tokens, H), dtype=torch.float32, device="npu")
    e_start = rank * E_local
    e_end = e_start + E_local
    for le in range(E_local):
        ge = e_start + le
        tok_pos, k_pos = torch.where(st_idx == ge)
        if tok_pos.numel() == 0:
            continue
        w1 = _dequant_mxfp4(l1_w[0][le], l1_w[1][le])
        w2 = _dequant_mxfp4(l2_w[0][le], l2_w[1][le])
        l1_out = (sx_f32[tok_pos] @ w1.t()).to(torch.bfloat16)
        rw = None if sglang_shared else st_w[tok_pos, k_pos]
        l2_in = _apply_swiglu_ref(l1_out, I, clamp_val, soft_clamp=soft_clamp, route_w=rw, sglang_quant=sglang_shared)
        l2_out = (l2_in @ w2.t()).to(torch.bfloat16).float()
        if sglang_shared:
            l2_out = l2_out * st_w[tok_pos, k_pos].unsqueeze(-1)
        partial.index_add_(0, tok_pos, l2_out)

    dist.reduce(partial, dst=0, op=dist.ReduceOp.SUM, group=group)
    if rank == 0:
        sw1 = _dequant_mxfp8(sh_l1_w[0], sh_l1_w[1])
        sw2 = _dequant_mxfp8(sh_l2_w[0], sh_l2_w[1])
        sh_l1 = (sx_f32 @ sw1.t()).to(torch.bfloat16)
        sh_l2_in = _apply_swiglu_ref(sh_l1, I, clamp_val, soft_clamp=soft_clamp, route_w=None, sglang_quant=sglang_shared)
        sh_out = (sh_l2_in @ sw2.t()).to(torch.bfloat16).float()
        if sglang_shared:
            routed_bf16 = partial.to(torch.bfloat16).float()
            ref = (routed_bf16 * float(shared_routed_post_scale) + sh_out).to(torch.bfloat16).float()
        else:
            comb = partial + sh_out
            if has_rms_norm:
                ref = (comb * torch.rsqrt(comb.square().mean(dim=-1, keepdim=True) + rms_eps) * rms_w.float()).to(torch.bfloat16).float()
            else:
                ref = comb.to(torch.bfloat16).float()
        act = y_actual[:sample_tokens].float()
        cos = torch.nn.functional.cosine_similarity(act.flatten(), ref.flatten(), dim=0).item()
        rel_l2 = (torch.norm(act - ref) / torch.norm(ref).clamp_min(1e-12)).item()
        max_abs = (act - ref).abs().max().item()
        return cos, rel_l2, max_abs
    return 0.0, 0.0, 0.0


def worker(local_rank: int, args):
    torch.npu.set_device(local_rank)
    rank, num_ranks, group = init_dist(local_rank, args.world_size)
    _warm = torch.ones(4, dtype=torch.float32, device=f"npu:{local_rank}")
    dist.all_reduce(_warm, group=group)
    torch.npu.synchronize()

    H, I, K, SH = 7168, 3072, 8, 1
    E, T, cap = args.num_experts, 96, 96
    e_loc = E // num_ranks
    CLAMP = float(torch.tensor(7.0, dtype=torch.bfloat16).item())
    EPS = 1e-6
    POST_SCALE = 2.5

    # Prepare weights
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
    rms_w = torch.randn((H,), dtype=torch.bfloat16, device="npu", generator=torch.Generator(device="npu").manual_seed(26000))

    # Build 5 TileLang variants on rank 0 first, then load on all ranks
    variants = [
        ("default_ll1",   dict(has_rms_norm=True,  low_latency=True,  soft_clamp=False, shared_routed_post_scale=None, use_sentinel_combine=False)),
        ("sentinel_ll1",  dict(has_rms_norm=True,  low_latency=True,  soft_clamp=False, shared_routed_post_scale=None, use_sentinel_combine=True)),
        ("softclamp_ll1", dict(has_rms_norm=True,  low_latency=True,  soft_clamp=True,  shared_routed_post_scale=None, use_sentinel_combine=False)),
        ("sglang_ll1",    dict(has_rms_norm=False, low_latency=True,  soft_clamp=True,  shared_routed_post_scale=POST_SCALE, use_sentinel_combine=False)),
        ("sglang_ll0",    dict(has_rms_norm=False, low_latency=False, soft_clamp=True,  shared_routed_post_scale=POST_SCALE, use_sentinel_combine=False)),
    ]
    kernels = {}
    t0 = time.time()
    if rank == 0:
        for name, kw in variants:
            kernels[name] = build_mega_moe_stage4(
                num_ranks=num_ranks, num_experts=E, num_shared_experts=SH,
                num_max_tokens_per_rank=cap, num_topk=K, hidden=H, intermediate_hidden=I, **kw
            )
    dist.barrier(group)
    if rank != 0:
        for name, kw in variants:
            kernels[name] = build_mega_moe_stage4(
                num_ranks=num_ranks, num_experts=E, num_shared_experts=SH,
                num_max_tokens_per_rank=cap, num_topk=K, hidden=H, intermediate_hidden=I, **kw
            )
    dist.barrier(group)
    if rank == 0:
        print(f"[PARITY] Compiled/loaded {len(variants)} TileLang variants in {time.time() - t0:.2f}s", flush=True)

    # Also assert invalid config guardrails on rank 0
    if rank == 0:
        try:
            build_mega_moe_stage4(
                num_ranks=num_ranks, num_experts=E, num_shared_experts=SH,
                num_max_tokens_per_rank=cap, num_topk=K, hidden=H, intermediate_hidden=I,
                has_rms_norm=True, low_latency=True, shared_routed_post_scale=POST_SCALE,
            )
            raise RuntimeError("Expected AssertionError for shared_routed_post_scale with has_rms_norm=True")
        except AssertionError:
            print("[PARITY] Guardrail check OK: shared_routed_post_scale rejects has_rms_norm=True", flush=True)

    from types import SimpleNamespace
    ac_bytes = deep_gemm._C.get_symm_buffer_size_for_mega_moe(
        num_ranks, E, cap, K, H, I, "fp8xfp4", "swiglu", SH
    )[0]
    tl_bytes = max(lay.num_aligned_bytes for _, lay in kernels.values())
    req_bytes = max(ac_bytes, tl_bytes)
    comm_name = group._get_backend(torch.device("npu")).get_hccl_comm_name(rank)
    raw_handle = deep_gemm._C.SymmBuffer(rank, num_ranks, comm_name, req_bytes)
    torch.npu.synchronize()
    dist.barrier(group)
    sb_base = SimpleNamespace(group=group, handle=raw_handle, buffer=raw_handle.buffer)
    sb = deep_gemm.SymmBuffer(group, E, cap, K, H, I, num_shared_experts=SH, base=sb_base)
    buf_u8 = sb.buffer.view(torch.uint8)
    assert buf_u8.numel() >= tl_bytes, f"SymmBuffer {buf_u8.numel()} < TileLang workspace {tl_bytes}"
    peer_offsets = torch.tensor(
        [p - sb.handle.buffer_ptrs[rank] for p in sb.handle.buffer_ptrs], dtype=torch.int64, device="npu"
    )
    x_fp8, x_sf = make_npu_fp8((T, H), 22000 + rank)
    topk_idx, topk_w = make_ep64_proxy_topk(T, K, E, rank, num_ranks, "uniform_r98", seed_offset=0)

    def run_variant(vname: str, t_idx: torch.Tensor, t_w: torch.Tensor, bench: bool = False, use_sentinel: bool = False, extra_det_runs: int = 1):
        kern, layout = kernels[vname]
        torch.npu.synchronize()
        dist.barrier(group)
        layout.init_workspace(buf_u8[: layout.num_aligned_bytes], use_sentinel=use_sentinel)
        torch.npu.synchronize()
        dist.barrier(group)
        views = layout.slice_views(buf_u8)
        views["in_x"][:T].copy_(x_fp8)
        views["in_x_sf"][:T].copy_(x_sf.view(torch.uint16))
        views["topk_idx"][:T].copy_(t_idx)
        views["topk_weights"][:T].copy_(t_w)
        torch.npu.synchronize()
        dist.barrier(group)

        y1 = torch.full((cap, H), float("nan"), dtype=torch.bfloat16, device="npu")
        y2 = torch.full((cap, H), float("nan"), dtype=torch.bfloat16, device="npu")
        cum = torch.zeros((e_loc,), dtype=torch.int32, device="npu")

        def launch(out_t):
            kern(
                buf_u8[: layout.num_aligned_bytes], peer_offsets,
                views["in_x"], views["in_x_sf"],
                views["r_l1_x"], views["r_l1_sf"],
                views["r_l2_x"], views["r_l2_sf"], views["r_out"],
                views["sh_l2_x"], views["sh_l2_sf"], views["sh_out"],
                w1_t[0], w1_t[1], w2_t[0], w2_t[1],
                sh1_t[0], sh1_t[1], sh2_t[0], sh2_t[1],
                rms_w, out_t, cum, T, rank, CLAMP, EPS,
            )

        launch(y1)
        torch.npu.synchronize()
        dist.barrier(group)
        det_neq = 0
        for _ in range(extra_det_runs):
            y2.fill_(float("nan"))
            launch(y2)
            torch.npu.synchronize()
            dist.barrier(group)
            det_neq += int((y1[:T].view(torch.int16) != y2[:T].view(torch.int16)).sum().item())
        nan_inf = int((torch.isnan(y1[:T].float()).sum() + torch.isinf(y1[:T].float()).sum()).item())

        prof_max = 0.0
        prof_r0 = ""
        if bench:
            p = bench_msprof(lambda: launch(y1), kernel_names="kernel", barrier_comm_profiling=True, backend="fast")
            pv = torch.tensor([p.dur_us], dtype=torch.float64, device="npu")
            pg = [torch.empty_like(pv) for _ in range(num_ranks)]
            dist.all_gather(pg, pv, group=group)
            prof_max = float(torch.stack(pg).max().item())
            prof_r0 = str(p)
        return y1[:T].clone(), det_neq, nan_inf, prof_max, prof_r0

    # ------------------------------------------------------------------
    # TEST 1: Default mode bit-exact regression vs DeepGEMM-Ascend + perf
    # ------------------------------------------------------------------
    y_def, det1, nan1, tl_def_us, tl_def_r0 = run_variant("default_ll1", topk_idx, topk_w, bench=True)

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
    y_ac = torch.full((T, H), float("nan"), dtype=torch.bfloat16, device="npu")
    cum_ac = torch.zeros((e_loc,), dtype=torch.int32, device="npu")

    def run_ac():
        deep_gemm.fp8_fp4_mega_moe(
            y_ac, w1_ac, w2_ac, sb,
            shared_l1_weights=sh1_ac, shared_l2_weights=sh2_ac,
            cumulative_local_expert_recv_stats=cum_ac,
            activation_clamp=CLAMP, rms_weight=rms_w, rms_eps=EPS, low_latency=True,
        )

    for _ in range(3):
        run_ac()
    torch.npu.synchronize()
    dist.barrier(group)
    y_ac_ref = y_ac.clone()
    p_ac = bench_msprof(run_ac, kernel_names="mega_moe_impl", barrier_comm_profiling=True, backend="fast")
    ac_vec = torch.tensor(
        [p_ac.dur_us, float((y_def.view(torch.int16) != y_ac_ref.view(torch.int16)).sum().item()), float(det1), float(nan1)],
        dtype=torch.float64, device="npu",
    )
    ac_g = [torch.empty_like(ac_vec) for _ in range(num_ranks)]
    dist.all_gather(ac_g, ac_vec, group=group)
    ac_mat = torch.stack(ac_g).cpu()
    if rank == 0:
        ac_max = float(ac_mat[:, 0].max())
        neq_tot = int(ac_mat[:, 1].sum())
        det_tot = int(ac_mat[:, 2].sum())
        nan_tot = int(ac_mat[:, 3].sum())
        print(
            f"[TEST 1: default_ll1 vs AscendC] TL={tl_def_us:.2f} us | AC={ac_max:.2f} us | "
            f"TL/AC={tl_def_us/ac_max:.4f}x | neq={neq_tot} | det_neq={det_tot} | nan={nan_tot}",
            flush=True,
        )
        assert neq_tot == 0 and det_tot == 0 and nan_tot == 0, f"Default regression failed: neq={neq_tot} det={det_tot} nan={nan_tot}"

    # ------------------------------------------------------------------
    # TEST 2: GLM-CSA soft_clamp=True + has_rms_norm=True (ll=True)
    # ------------------------------------------------------------------
    y_sc, det2, nan2, sc_us, sc_r0 = run_variant("softclamp_ll1", topk_idx, topk_w, bench=True)
    cos2, rel2, max2 = verify_sampled_reference(
        rank, num_ranks, group, x_fp8, x_sf, topk_idx, topk_w,
        w1_raw, w2_raw, sh1_raw, sh2_raw, rms_w, EPS, CLAMP, y_sc,
        has_rms_norm=True, soft_clamp=True, shared_routed_post_scale=None, sample_tokens=16,
    )
    diff_vs_hard = int((y_sc.view(torch.int16) != y_def.view(torch.int16)).sum().item())
    t2 = torch.tensor([float(det2), float(nan2), float(diff_vs_hard)], dtype=torch.float64, device="npu")
    dist.all_reduce(t2, group=group)
    if rank == 0:
        print(
            f"[TEST 2: soft_clamp=True, RMSNorm=True, ll=True] max={sc_us:.2f} us | "
            f"det_neq={int(t2[0])} | nan={int(t2[1])} | diff_vs_hard={int(t2[2])} | "
            f"ref: cos={cos2:.6f} rel_l2={rel2:.3e} max_abs={max2:.4f} | r0={sc_r0}",
            flush=True,
        )
        assert int(t2[0]) == 0 and int(t2[1]) == 0 and int(t2[2]) > 0
        assert cos2 > 0.9999 and rel2 < 5e-3, f"soft_clamp ref mismatch: cos={cos2} rel_l2={rel2}"

    # ------------------------------------------------------------------
    # TEST 3: SGLang post_scale=2.5 + soft_clamp=True + RMSNorm=False (all valid routes)
    # ------------------------------------------------------------------
    y_sg1, det3a, nan3a, sg1_us, sg1_r0 = run_variant("sglang_ll1", topk_idx, topk_w, bench=True)
    y_sg0, det3b, nan3b, sg0_us, _ = run_variant("sglang_ll0", topk_idx, topk_w, bench=True)
    ll_neq3 = int((y_sg1.view(torch.int16) != y_sg0.view(torch.int16)).sum().item())
    cos3, rel3, max3 = verify_sampled_reference(
        rank, num_ranks, group, x_fp8, x_sf, topk_idx, topk_w,
        w1_raw, w2_raw, sh1_raw, sh2_raw, rms_w, EPS, CLAMP, y_sg1,
        has_rms_norm=False, soft_clamp=True, shared_routed_post_scale=POST_SCALE, sample_tokens=16,
    )
    t3 = torch.tensor([float(det3a + det3b), float(nan3a + nan3b), float(ll_neq3)], dtype=torch.float64, device="npu")
    dist.all_reduce(t3, group=group)
    if rank == 0:
        print(
            f"[TEST 3: SGLang post_scale={POST_SCALE} + soft_clamp=True (all valid)] "
            f"ll1={sg1_us:.2f} us | ll0={sg0_us:.2f} us | ll_parity_neq={int(t3[2])} | "
            f"det_neq={int(t3[0])} | nan={int(t3[1])} | ref: cos={cos3:.6f} rel_l2={rel3:.3e} max_abs={max3:.4f} | r0={sg1_r0}",
            flush=True,
        )
        assert int(t3[0]) == 0 and int(t3[1]) == 0 and int(t3[2]) == 0
        assert cos3 > 0.9999 and rel3 < 5e-3, f"sglang all-valid ref mismatch: cos={cos3} rel_l2={rel3}"

    # ------------------------------------------------------------------
    # TEST 4: SGLang post_scale=2.5 + soft_clamp=True with masked/invalid (-1) routes
    # ------------------------------------------------------------------
    topk_idx_masked = topk_idx.clone()
    gen_m = torch.Generator(device="cpu").manual_seed(9900 + rank)
    drop_mask = (torch.rand((T, K), generator=gen_m, device="cpu") < 0.25).to(device="npu")
    # Ensure at least one token has 0 valid routes and many have partial valid routes
    drop_mask[0, :] = True
    drop_mask[1, :4] = True
    topk_idx_masked[drop_mask] = -1

    y_mg1, det4a, nan4a, _, _ = run_variant("sglang_ll1", topk_idx_masked, topk_w, bench=False)
    y_mg0, det4b, nan4b, _, _ = run_variant("sglang_ll0", topk_idx_masked, topk_w, bench=False)
    ll_neq4 = int((y_mg1.view(torch.int16) != y_mg0.view(torch.int16)).sum().item())
    cos4, rel4, max4 = verify_sampled_reference(
        rank, num_ranks, group, x_fp8, x_sf, topk_idx_masked, topk_w,
        w1_raw, w2_raw, sh1_raw, sh2_raw, rms_w, EPS, CLAMP, y_mg1,
        has_rms_norm=False, soft_clamp=True, shared_routed_post_scale=POST_SCALE, sample_tokens=16,
    )
    t4 = torch.tensor([float(det4a + det4b), float(nan4a + nan4b), float(ll_neq4)], dtype=torch.float64, device="npu")
    dist.all_reduce(t4, group=group)
    if rank == 0:
        print(
            f"[TEST 4: SGLang post_scale={POST_SCALE} + soft_clamp=True (masked -1 routes)] "
            f"ll_parity_neq={int(t4[2])} | det_neq={int(t4[0])} | nan={int(t4[1])} | "
            f"ref: cos={cos4:.6f} rel_l2={rel4:.3e} max_abs={max4:.4f}",
            flush=True,
        )
        assert int(t4[0]) == 0 and int(t4[1]) == 0 and int(t4[2]) == 0
        assert cos4 > 0.9999 and rel4 < 5e-3, f"sglang masked ref mismatch: cos={cos4} rel_l2={rel4}"

    # ------------------------------------------------------------------
    # TEST 5: Dual-bank Sentinel MTE (kCanFastRMSNormSentinel) vs default_ll1
    # ------------------------------------------------------------------
    y_sent, det5, nan5, sent_us, sent_r0 = run_variant(
        "sentinel_ll1", topk_idx, topk_w, bench=True, use_sentinel=True, extra_det_runs=3
    )
    sent_neq = int((y_sent.view(torch.int16) != y_def.view(torch.int16)).sum().item())
    t5 = torch.tensor([float(det5), float(nan5), float(sent_neq)], dtype=torch.float64, device="npu")
    dist.all_reduce(t5, group=group)
    if rank == 0:
        print(
            f"[TEST 5: sentinel_ll1 (dual-bank 0xFF + FastRMSNormSentinel) vs default_ll1] "
            f"max={sent_us:.2f} us | neq_vs_default={int(t5[2])} | det_neq_4runs={int(t5[0])} | nan={int(t5[1])} | r0={sent_r0}",
            flush=True,
        )
        assert int(t5[0]) == 0 and int(t5[1]) == 0 and int(t5[2]) == 0, f"Sentinel parity failed: {t5.tolist()}"
        print("[PARITY] ALL 5 TESTS PASSED 100%!", flush=True)

    sb.destroy()
    dist.destroy_process_group()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--world-size", type=int, default=8)
    p.add_argument("--num-experts", type=int, default=72)
    p.add_argument("--port", type=int, default=29741)
    args = p.parse_args()
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ["MASTER_PORT"] = str(args.port)
    mp.spawn(worker, args=(args,), nprocs=args.world_size, join=True)


if __name__ == "__main__":
    main()
