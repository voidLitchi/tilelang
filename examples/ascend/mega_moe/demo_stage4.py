#!/usr/bin/env python3
"""Minimal end-to-end demo for TileLang Stage 4 Mega-MoE (FP8 x FP4).

Intended as a reference for framework integration (e.g. SGLang / vLLM-Ascend).
Supports:
  1. Single-card (EP1, no deep_gemm or HCCL required) — default when launched with `python3`.
  2. Multi-card (EP8 / EP64 via `torchrun`, with optional URMA Combine & Selective Dispatch URMA).
  3. Offline compilation check (`--precompile-only`, no NPU needed).

Examples:
  # Single-card EP1 smoke test (SGLang semantics + masked -1 routes)
  python3 demo_stage4.py --sglang --mask-ratio 0.25

  # Single-node EP8 with MTE dispatch + URMA combine
  torchrun --nproc_per_node=8 demo_stage4.py --combine-urma

  # 8-node EP64 recommended Decode config (URMA combine + selective Early Dispatch URMA E2, +1 redundant expert E=640)
  torchrun --nnodes=8 --nproc_per_node=8 --node_rank=$NODE_RANK \\
      --master_addr=$MASTER_ADDR --master_port=29861 \\
      demo_stage4.py --num-experts 640 --cap 96 --num-tokens 96 \\
      --combine-urma --dispatch-urma --dispatch-urma-experts 2

  # Offline compile check for EP64 36-AIC with +1 redundant expert (no NPU required)
  python3 demo_stage4.py --precompile-only --world-size 64 --num-experts 640 \\
      --num-ai-cores 36 --cap 96 --combine-urma --dispatch-urma --dispatch-urma-experts 2
"""

from __future__ import annotations

import argparse
import os
import time

# IMPORTANT: `import tilelang` must precede `from tvm.target import Target`.
import tilelang  # noqa: F401
import torch
import torch.distributed as dist

try:
    import torch_npu  # noqa: F401
except ImportError:
    torch_npu = None

from tilelang_mega_moe_stage4 import (
    Stage4WorkspaceLayout,
    UrmaChannelManager,
    build_mega_moe_stage4,
    ensure_urma_lib,
    transform_weights_stage4,
)


def make_fp8_input(num_tokens: int, hidden: int, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Create MXFP8 activation tensor [T, H] and packed UE8M0 scale [T, H // 64] (int16)."""
    gen = torch.Generator(device="npu").manual_seed(seed)
    x = (torch.randn((num_tokens, hidden), dtype=torch.bfloat16, device="npu", generator=gen) * 16.0).to(
        torch.float8_e4m3fn
    )
    sf_u8 = torch.randint(123, 131, (num_tokens, hidden // 32), dtype=torch.uint8, device="npu", generator=gen)
    return x.contiguous(), sf_u8.view(torch.int16).contiguous()


def make_fp4_weight(e_local: int, out_dim: int, in_dim: int, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Create packed FP4 weight [E_local, N, K // 2] (int8) and MX scale [E_local, N, K // 64] (int16)."""
    gen = torch.Generator(device="npu").manual_seed(seed)
    w = torch.randint(-128, 128, (e_local, out_dim, in_dim // 2), dtype=torch.int8, device="npu", generator=gen)
    sf_u8 = torch.randint(123, 131, (e_local, out_dim, in_dim // 32), dtype=torch.uint8, device="npu", generator=gen)
    return w.contiguous(), sf_u8.view(torch.int16).contiguous()


def make_fp8_weight(out_dim: int, in_dim: int, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Create FP8 shared-expert weight [N, K] and packed UE8M0 scale [N, K // 64] (int16)."""
    gen = torch.Generator(device="npu").manual_seed(seed)
    w = (torch.randn((out_dim, in_dim), dtype=torch.bfloat16, device="npu", generator=gen) * 16.0).to(
        torch.float8_e4m3fn
    )
    sf_u8 = torch.randint(123, 131, (out_dim, in_dim // 32), dtype=torch.uint8, device="npu", generator=gen)
    return w.contiguous(), sf_u8.view(torch.int16).contiguous()


def make_routing(
    num_tokens: int, num_topk: int, num_experts: int, seed: int, mask_ratio: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """Create unique top-k routing indices (int64, -1 for masked) and softmax weights (float32)."""
    gen = torch.Generator(device="npu").manual_seed(seed)
    scores = torch.randn((num_tokens, num_experts), dtype=torch.float32, device="npu", generator=gen)
    top_scores, top_idx = torch.topk(scores, num_topk, dim=-1, sorted=False)
    top_idx = top_idx.to(torch.int64)
    top_w = torch.softmax(top_scores, dim=-1)
    if mask_ratio > 0.0:
        drop = torch.rand((num_tokens, num_topk), device="npu", generator=gen) < mask_ratio
        if num_tokens >= 1:
            drop[0, :] = True  # Exercise an all-masked token.
        top_idx = top_idx.masked_fill(drop, -1)
    return top_idx.contiguous(), top_w.contiguous()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Minimal TileLang Stage 4 Mega-MoE demo.")
    p.add_argument("--world-size", type=int, default=0, help="Used only with --precompile-only (default: env/1).")
    p.add_argument("--num-experts", type=int, default=0, help="Total physical experts E (default: 9 * world_size; e.g. 640/704 for EP64 +1/+2 EPLB).")
    p.add_argument("--num-ai-cores", type=int, default=32, help="Number of AI Cores (multiple of 4: 32 on 32-AIC, 36 on 36-AIC).")
    p.add_argument("--num-shared-experts", type=int, default=1)
    p.add_argument("--hidden", type=int, default=7168)
    p.add_argument("--intermediate", type=int, default=3072)
    p.add_argument("--topk", type=int, default=8)
    p.add_argument("--cap", type=int, default=96, help="Compile-time max tokens per rank.")
    p.add_argument("--num-tokens", type=int, default=16, help="Runtime tokens T on this rank (T <= cap).")
    p.add_argument("--prefill", action="store_true", help="Run Prefill mode (low_latency=False) instead of Decode.")
    p.add_argument("--combine-urma", action="store_true", help="Enable 2-lane URMA Combine (EP8/16/32/64 Decode).")
    p.add_argument("--dispatch-urma", action="store_true", help="Enable Early Dispatch URMA (requires --combine-urma).")
    p.add_argument(
        "--dispatch-urma-experts",
        type=int,
        default=0,
        help="0 = push all experts; k > 0 = push only local_expert_idx < k (recommended: 2 on EP64).",
    )
    p.add_argument(
        "--sglang",
        action="store_true",
        help="Enable SGLang semantics (has_rms_norm=False, soft_clamp=True, shared_routed_post_scale=2.5).",
    )
    p.add_argument("--post-scale", type=float, default=2.5, help="Routed output post-scale when --sglang is set.")
    p.add_argument("--mask-ratio", type=float, default=0.0, help="Fraction of topk_idx entries set to -1.")
    p.add_argument("--check-ascendc", action="store_true", help="Compare bit-exact against deep_gemm.fp8_fp4_mega_moe.")
    p.add_argument("--precompile-only", action="store_true", help="Offline compile without allocating NPU buffers.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    assert 0 < args.num_tokens <= args.cap, f"num_tokens ({args.num_tokens}) must be in (0, cap={args.cap}]"

    low_latency = not args.prefill
    has_rms_norm = not args.sglang
    soft_clamp = args.sglang
    post_scale = args.post_scale if args.sglang else None
    clamp_val = 7.0  # Must be finite and > 0 whenever soft_clamp=True.
    rms_eps = 1e-6

    if args.precompile_only:
        os.environ["TL_S4_OFFLINE_PRECOMPILE"] = "1"
        from tvm.target import Target

        world_size = args.world_size or int(os.environ.get("WORLD_SIZE", "1"))
        num_experts = args.num_experts or (9 * world_size)
        use_sentinel = bool(args.combine_urma or (low_latency and world_size > 8))
        t0 = time.time()
        with Target("ascend"):
            _, layout = build_mega_moe_stage4(
                num_ranks=world_size,
                num_experts=num_experts,
                num_shared_experts=args.num_shared_experts,
                num_max_tokens_per_rank=args.cap,
                num_topk=args.topk,
                hidden=args.hidden,
                intermediate_hidden=args.intermediate,
                has_rms_norm=has_rms_norm,
                low_latency=low_latency,
                soft_clamp=soft_clamp,
                shared_routed_post_scale=post_scale,
                combine_urma=args.combine_urma,
                dispatch_urma=args.dispatch_urma,
                dispatch_urma_experts=args.dispatch_urma_experts,
                use_sentinel_combine=use_sentinel,
                num_ai_cores=args.num_ai_cores,
            )
        print(
            f"[DEMO] Precompiled OK in {time.time() - t0:.2f}s "
            f"(EP{world_size}, E={num_experts}, cores={args.num_ai_cores}, cap={args.cap}, ws={layout.num_aligned_bytes:,} B)"
        )
        return

    # ------------------------------------------------------------------
    # 1. Process group & device setup
    # ------------------------------------------------------------------
    is_dist = int(os.environ.get("WORLD_SIZE", "1")) > 1
    if is_dist:
        local_rank = int(os.environ["LOCAL_RANK"])
        torch.npu.set_device(local_rank)
        dist.init_process_group(backend="hccl")
        rank = dist.get_rank()
        world_size = dist.get_world_size()
        local_world_size = int(os.environ.get("LOCAL_WORLD_SIZE", "8"))
        group = dist.distributed_c10d._get_default_group()
        # Warm up HCCL communicator before creating SymmBuffer / URMA channels.
        dist.all_reduce(torch.ones(4, dtype=torch.float32, device="npu"), group=group)
        torch.npu.synchronize()
    else:
        rank, local_rank, world_size, local_world_size, group = 0, 0, 1, 1, None
        torch.npu.set_device(0)

    num_experts = args.num_experts or (9 * world_size)
    assert num_experts % world_size == 0, f"E={num_experts} must be divisible by world_size={world_size}"
    e_local = num_experts // world_size
    assert num_experts >= args.topk, f"E={num_experts} must be >= topk={args.topk}"
    use_sentinel = bool(args.combine_urma or (low_latency and world_size > 8))

    # ------------------------------------------------------------------
    # 2. Compile helper & kernel (local_rank == 0 first to avoid races)
    # ------------------------------------------------------------------
    build_kw = dict(
        num_ranks=world_size,
        num_experts=num_experts,
        num_shared_experts=args.num_shared_experts,
        num_max_tokens_per_rank=args.cap,
        num_topk=args.topk,
        hidden=args.hidden,
        intermediate_hidden=args.intermediate,
        has_rms_norm=has_rms_norm,
        low_latency=low_latency,
        soft_clamp=soft_clamp,
        shared_routed_post_scale=post_scale,
        combine_urma=args.combine_urma,
        dispatch_urma=args.dispatch_urma,
        dispatch_urma_experts=args.dispatch_urma_experts,
        use_sentinel_combine=use_sentinel,
        num_ai_cores=args.num_ai_cores,
    )
    t_c0 = time.time()
    if local_rank == 0:
        if args.combine_urma:
            ensure_urma_lib()
        kernel, layout = build_mega_moe_stage4(**build_kw)
    if is_dist:
        dist.barrier(group)
    if local_rank != 0:
        if args.combine_urma:
            ensure_urma_lib()
        kernel, layout = build_mega_moe_stage4(**build_kw)
    if is_dist:
        dist.barrier(group)
    if rank == 0:
        print(
            f"[DEMO] Ready in {time.time() - t_c0:.2f}s | EP{world_size} E={num_experts} (E_local={e_local}) "
            f"cores={args.num_ai_cores} cap={args.cap} T={args.num_tokens} ws={layout.num_aligned_bytes:,} B "
            f"urma={args.combine_urma} disp_urma={args.dispatch_urma}(E<{args.dispatch_urma_experts}) "
            f"sglang={args.sglang}",
            flush=True,
        )

    # ------------------------------------------------------------------
    # 3. Allocate symmetric workspace ONCE & initialize sentinels ONCE
    # ------------------------------------------------------------------
    raw_sb = None
    urma_mgr = None
    if is_dist:
        import deep_gemm

        comm_name = group._get_backend(torch.device("npu")).get_hccl_comm_name(rank)
        raw_sb = deep_gemm._C.SymmBuffer(rank, world_size, comm_name, layout.num_aligned_bytes)
        buf_u8 = raw_sb.buffer.view(torch.uint8)
        peer_offsets = torch.tensor(
            [p - raw_sb.buffer_ptrs[rank] for p in raw_sb.buffer_ptrs], dtype=torch.int64, device="npu"
        )
        if args.combine_urma:
            rank_hosts = [r // local_world_size for r in range(world_size)]
            urma_mgr = UrmaChannelManager(
                hccl_group_name=comm_name,
                buf_u8=buf_u8,
                rank_idx=rank,
                num_ranks=world_size,
                rank_hosts=rank_hosts,
                buffer_name="tl_mega_moe_demo",
                num_jetties=args.num_ai_cores,
            )
    else:
        buf_u8 = torch.empty((layout.num_aligned_bytes,), dtype=torch.uint8, device="npu")
        peer_offsets = torch.zeros((1,), dtype=torch.int64, device="npu")

    # Call init_workspace ONCE at startup (NOT per forward step).
    layout.init_workspace(buf_u8[: layout.num_aligned_bytes], use_sentinel=use_sentinel)
    views = layout.slice_views(buf_u8)
    torch.npu.synchronize()
    if is_dist:
        dist.barrier(group)

    # ------------------------------------------------------------------
    # 4. Prepare & offline-transform weights
    # ------------------------------------------------------------------
    w1_raw = make_fp4_weight(e_local, 2 * args.intermediate, args.hidden, seed=1000 + rank)
    w2_raw = make_fp4_weight(e_local, args.hidden, args.intermediate, seed=2000 + rank)
    w1_t, w2_t = transform_weights_stage4(w1_raw, w2_raw)
    # Routed weights must be flattened to 3D: [-1, shape[-2], shape[-1]].
    w1_t = tuple(t.reshape(-1, t.shape[-2], t.shape[-1]).contiguous() for t in w1_t)
    w2_t = tuple(t.reshape(-1, t.shape[-2], t.shape[-1]).contiguous() for t in w2_t)

    sh_i = max(args.num_shared_experts, 1) * args.intermediate
    sh1_raw = make_fp8_weight(2 * sh_i, args.hidden, seed=3000)
    sh2_raw = make_fp8_weight(args.hidden, sh_i, seed=4000)
    sh1_t, sh2_t = transform_weights_stage4(sh1_raw, sh2_raw)

    rms_w = (torch.ones((args.hidden,), dtype=torch.bfloat16, device="npu") * 1.0).contiguous()

    # ------------------------------------------------------------------
    # 5. Stage per-step inputs into symmetric views & launch kernel
    # ------------------------------------------------------------------
    x, x_sf = make_fp8_input(args.num_tokens, args.hidden, seed=5000 + rank)
    topk_idx, topk_w = make_routing(args.num_tokens, args.topk, num_experts, seed=6000 + rank, mask_ratio=args.mask_ratio)

    views["in_x"][: args.num_tokens].copy_(x)
    views["in_x_sf"][: args.num_tokens].copy_(x_sf.view(torch.uint16))
    views["topk_idx"][: args.num_tokens].copy_(topk_idx)
    views["topk_weights"][: args.num_tokens].copy_(topk_w)

    ws_slice = buf_u8[: layout.num_aligned_bytes]
    out1 = torch.empty((args.cap, args.hidden), dtype=torch.bfloat16, device="npu")
    out2 = torch.empty((args.cap, args.hidden), dtype=torch.bfloat16, device="npu")
    cum_stats = torch.zeros((e_local,), dtype=torch.int32, device="npu")

    def run_once(out: torch.Tensor) -> None:
        base_args = (
            ws_slice,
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
            w1_t[0],
            w1_t[1],
            w2_t[0],
            w2_t[1],
            sh1_t[0],
            sh1_t[1],
            sh2_t[0],
            sh2_t[1],
            rms_w,
            out,
            cum_stats,
            args.num_tokens,
            rank,
            clamp_val,
            rms_eps,
        )
        if args.combine_urma:
            kernel(*base_args, urma_mgr.device_channels_addr, urma_mgr.urma_rows)
        else:
            kernel(*base_args)

    run_once(out1)
    run_once(out2)
    torch.npu.synchronize()

    y1 = out1[: args.num_tokens]
    y2 = out2[: args.num_tokens]
    num_nonfinite = int((~torch.isfinite(y1)).sum().item())
    det_neq = int((y1.view(torch.int16) != y2.view(torch.int16)).sum().item())
    local_valid_routes = int((topk_idx >= 0).sum().item())
    total_recv = int(cum_stats.sum().item())  # Accumulated over 2 launches.

    if is_dist:
        stats = torch.tensor([num_nonfinite, det_neq, local_valid_routes, total_recv], dtype=torch.int64, device="npu")
        dist.all_reduce(stats, group=group)
        num_nonfinite, det_neq, local_valid_routes, total_recv = [int(v) for v in stats.tolist()]

    if rank == 0:
        print(
            f"[DEMO] 2 runs OK | nonfinite={num_nonfinite} det_neq={det_neq} "
            f"recv_routes={total_recv} (expected={2 * local_valid_routes}) "
            f"out_sample={y1[0, :4].float().tolist()}",
            flush=True,
        )
    assert num_nonfinite == 0, f"Found {num_nonfinite} NaN/Inf entries!"
    assert det_neq == 0, f"Non-deterministic output across 2 runs: {det_neq} mismatched elements!"
    assert total_recv == 2 * local_valid_routes, f"Route count mismatch: {total_recv} vs {2 * local_valid_routes}"

    if args.check_ascendc:
        import deep_gemm

        if not hasattr(deep_gemm, "fp8_fp4_mega_moe") or not is_dist:
            if rank == 0:
                print("[DEMO] Skipping --check-ascendc (requires multi-card + deep_gemm.fp8_fp4_mega_moe).")
        else:
            from types import SimpleNamespace

            w1_ac, w2_ac = deep_gemm.transform_weights_for_mega_moe(w1_raw, w2_raw)
            sh1_ac, sh2_ac = deep_gemm.transform_weights_for_mega_moe(sh1_raw, sh2_raw)
            sb = deep_gemm.SymmBuffer(
                group, num_experts, args.cap, args.topk, args.hidden, args.intermediate,
                num_shared_experts=args.num_shared_experts,
                base=SimpleNamespace(group=group, handle=raw_sb, buffer=raw_sb.buffer),
            )
            ac_kw = {}
            if soft_clamp:
                ac_kw["soft_clamp"] = True
            if post_scale is not None:
                ac_kw["shared_routed_post_scale"] = post_scale
            y_ac = deep_gemm.fp8_fp4_mega_moe(
                sb, (x, x_sf), topk_idx, topk_w, w1_ac, w2_ac,
                shared_l1_weights=sh1_ac, shared_l2_weights=sh2_ac,
                rms_weight=rms_w if has_rms_norm else None,
                rms_eps=rms_eps, activation_clamp=clamp_val, low_latency=low_latency, **ac_kw,
            )
            neq_ac = int((y1.view(torch.int16) != y_ac[: args.num_tokens].view(torch.int16)).sum().item())
            t_neq = torch.tensor([neq_ac], dtype=torch.int64, device="npu")
            dist.all_reduce(t_neq, group=group)
            if rank == 0:
                print(f"[DEMO] vs deep_gemm.fp8_fp4_mega_moe: neq={int(t_neq.item())}", flush=True)

    # ------------------------------------------------------------------
    # 6. Teardown (destroy URMA / SymmBuffer BEFORE destroy_process_group)
    # ------------------------------------------------------------------
    if urma_mgr is not None:
        urma_mgr.destroy()
    if raw_sb is not None and hasattr(raw_sb, "destroy"):
        raw_sb.destroy()
    if is_dist:
        dist.barrier(group)
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
