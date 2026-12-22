"""Instruction-Unit-Level get_sys_cnt() Cycle Profiler (v4) for TileLang Stage 4 Mega-MoE.

Supports EP1 (single-card, no HCCL/deep_gemm), EP8, and EP64 (8x8 multi-node).
Upgrades over v3:
  - Compile-time opt-in `enable_inst_prof=True` (zero overhead when disabled).
  - Supports `--dispatch-urma`, `--dispatch-urma-experts`, `--sglang`, `--mask-ratio`.
  - Coalesced edge-triggered AIV1 wait-state attribution (`aiv1_idle[meta|disp|epi_l1|epi_l2|comb_l2]`)
    plus V4 (`opt_meta`/`opt_disp`/`opt_aiv0_prereduce`) and Selective Dispatch URMA events.
  - Optional `--compare-unprof` to measure exact instrumentation distortion (% and us).
  - Automatic P2P gather of `rank_*_prof.bin` to Rank 0 (`--gather-to-rank0`, default ON)
    so analysis runs automatically even on clusters without shared NFS (e.g. 141.61.141.14).
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import sys
import time

# IMPORTANT: `import tilelang` must precede `from tvm.target import Target`.
import tilelang  # noqa: F401
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch_npu  # noqa: F401

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from stage4_ep64_proxy_bench import make_npu_fp4, make_npu_fp8
from tilelang_mega_moe_stage4 import (
    UrmaChannelManager,
    build_mega_moe_stage4,
    ensure_urma_lib,
    transform_weights_stage4,
)


def _time_events(fn, warmups: int, tests: int) -> float:
    for _ in range(max(warmups, 1)):
        fn()
    torch.npu.synchronize()
    samples = []
    for _ in range(max(tests, 1)):
        s_ev = torch.npu.Event(enable_timing=True)
        e_ev = torch.npu.Event(enable_timing=True)
        s_ev.record()
        fn()
        e_ev.record()
        torch.npu.synchronize()
        samples.append(float(s_ev.elapsed_time(e_ev)) * 1000.0)
    samples.sort()
    return samples[len(samples) // 2]


def _make_local_topk(T: int, K: int, E: int, rank: int, mode: str, mask_ratio: float):
    if mode == "skew":
        gen = torch.Generator(device="cpu").manual_seed(23001 + rank)
        probs = 1.0 / (torch.arange(1, E + 1, dtype=torch.float32) ** 1.1)
        probs = probs / probs.sum()
        rows = [torch.multinomial(probs, K, replacement=False, generator=gen) for _ in range(T)]
        idx = torch.stack(rows, dim=0).to(device="npu", dtype=torch.int64)
        w = torch.full((T, K), 1.0 / K, dtype=torch.float32, device="npu")
    else:
        gen = torch.Generator(device="npu").manual_seed(23000 + rank)
        scores = torch.randn((T, E), dtype=torch.float32, device="npu", generator=gen)
        top_s, idx = torch.topk(scores, K, dim=-1, sorted=False)
        idx = idx.to(torch.int64)
        w = torch.softmax(top_s, dim=-1)
    if mask_ratio > 0.0:
        gen_m = torch.Generator(device="npu").manual_seed(9900 + rank)
        drop = torch.rand((T, K), device="npu", generator=gen_m) < mask_ratio
        if T >= 1:
            drop[0, :] = True
        idx = idx.masked_fill(drop, -1)
    return idx.contiguous(), w.contiguous()


def _bench_kernel(fn, warmups: int, tests: int, group, is_dist: bool, use_msprof: bool):
    if is_dist and use_msprof:
        try:
            from bench_ep64_stage4 import bench_kernel_timing, gather_stats

            p = bench_kernel_timing(fn, kernel_names="kernel", num_warmups=warmups, num_tests=tests, group=group)
            mx, mn, mi = gather_stats(p.dur_us, group, dist.get_world_size(group))
            return mx, mn, mi, p.aic_mad * 100.0, p.aiv_vec * 100.0
        except Exception:
            pass
    if is_dist:
        from bench_ep64_stage4 import gather_stats

        for _ in range(max(warmups, 1)):
            fn()
        torch.npu.synchronize()
        samples = []
        for _ in range(max(tests, 1)):
            dist.barrier(group)
            s_ev = torch.npu.Event(enable_timing=True)
            e_ev = torch.npu.Event(enable_timing=True)
            s_ev.record()
            fn()
            e_ev.record()
            torch.npu.synchronize()
            samples.append(float(s_ev.elapsed_time(e_ev)) * 1000.0)
        samples.sort()
        dur = samples[len(samples) // 2]
        mx, mn, mi = gather_stats(dur, group, dist.get_world_size(group))
        return mx, mn, mi, 0.0, 0.0
    dur = _time_events(fn, warmups, tests)
    return dur, dur, dur, 0.0, 0.0


def _run_worker(local_rank: int, args):
    is_dist = (args.num_nodes * args.local_world_size) > 1
    if is_dist:
        from bench_ep64_stage4 import init_dist, make_ep64_topk, sum_all

        torch.npu.set_device(local_rank)
        os.environ["RANK"] = str(args.node_rank)
        os.environ["WORLD_SIZE"] = str(args.num_nodes)
        os.environ["MASTER_ADDR"] = args.master_addr
        os.environ["MASTER_PORT"] = str(args.master_port)
        rank, num_ranks, group = init_dist(local_rank, args.local_world_size, seed=42)
        dist.all_reduce(torch.ones(4, dtype=torch.float32, device=f"npu:{local_rank}"), group=group)
        torch.npu.synchronize()
    else:
        rank, num_ranks, group = 0, 1, None
        torch.npu.set_device(0)
        make_ep64_topk = None
        sum_all = lambda v, _g: v

    H, I, K, SH, T = 7168, 3072, 8, 1, args.tokens
    E = args.num_experts if args.num_experts > 0 else (576 if num_ranks == 64 else 9 * num_ranks)
    e_loc = E // num_ranks
    assert E % num_ranks == 0, f"E={E} not divisible by num_ranks={num_ranks}"
    CLAMP = float(torch.tensor(7.0, dtype=torch.bfloat16).item())
    EPS = 1e-6
    sync_mode = int(args.sync_mode)
    combine_urma = bool(args.combine_urma and num_ranks in (8, 16, 32, 64))
    dispatch_urma = bool(args.dispatch_urma and combine_urma)
    disp_experts = int(args.dispatch_urma_experts) if dispatch_urma else 0
    has_rms_norm = not args.sglang
    soft_clamp = bool(args.sglang)
    post_scale = float(args.post_scale) if args.sglang else None
    use_sentinel = bool(combine_urma or num_ranks > 8)
    cap = max(96, T)

    if rank == 0:
        mode_tag = "pipe_sync(1)" if sync_mode else "overlap(0)"
        print(
            f"[INST-PROF v4] EP{num_ranks} ({args.num_nodes}x{args.local_world_size}) T={T} ({args.mode}) "
            f"E={E} (E_local={e_loc}) cap={cap} sync={mode_tag} k_sample={args.k_sample_tasks} "
            f"urma={combine_urma} disp_urma={dispatch_urma}(E<{disp_experts}) sglang={args.sglang}",
            flush=True,
        )

    if combine_urma:
        if local_rank == 0:
            ensure_urma_lib()
        if is_dist:
            dist.barrier(group)
        if local_rank != 0:
            ensure_urma_lib()
        if is_dist:
            dist.barrier(group)

    w1_raw = make_npu_fp4((e_loc, 2 * I, H), 30000 + rank)
    w2_raw = make_npu_fp4((e_loc, H, I), 31000 + rank)
    w1_t, w2_t = transform_weights_stage4(w1_raw, w2_raw)
    w1_t = tuple(t.reshape(-1, t.shape[-2], t.shape[-1]).contiguous() for t in w1_t)
    w2_t = tuple(t.reshape(-1, t.shape[-2], t.shape[-1]).contiguous() for t in w2_t)
    sh1_raw = make_npu_fp8((2 * SH * I, H), 34000)
    sh2_raw = make_npu_fp8((H, SH * I), 35000)
    sh1_t, sh2_t = transform_weights_stage4(sh1_raw, sh2_raw)
    rms_w = (
        torch.randn((H,), dtype=torch.bfloat16, device="npu", generator=torch.Generator(device="npu").manual_seed(36000))
        * 0.25
        + 1.0
    ).contiguous()

    common_kw = dict(
        num_ranks=num_ranks,
        num_experts=E,
        num_shared_experts=SH,
        num_max_tokens_per_rank=cap,
        num_topk=K,
        hidden=H,
        intermediate_hidden=I,
        has_rms_norm=has_rms_norm,
        low_latency=True,
        soft_clamp=soft_clamp,
        shared_routed_post_scale=post_scale,
        combine_urma=combine_urma,
        dispatch_urma=dispatch_urma,
        dispatch_urma_experts=disp_experts,
        opt_tail_comb=bool(args.opt_tail_comb),
        opt_reduce_steal=bool(args.opt_reduce_steal),
        opt_hybrid_sharded_reduce=bool(args.opt_hybrid_sharded_reduce),
        opt_scalar_disp_pub=bool(args.opt_scalar_disp_pub),
        opt_coop_disp_aiv0=int(args.opt_coop_disp_aiv0),
        opt_coop_disp_blks=int(args.opt_coop_disp_blks),
        opt_coop_w1_preload=bool(args.opt_coop_w1_preload),
        opt_stream_e0=bool(args.opt_stream_e0),
        opt_early_e0=bool(args.opt_early_e0),
        opt_disp_prio=bool(args.opt_disp_prio),
        opt_disp_pipe=bool(args.opt_disp_pipe),
        opt_w1_preload=bool(args.opt_w1_preload),
        opt_meta_urma=bool(args.opt_meta_urma),
        use_sentinel_combine=use_sentinel,
    )

    t_c0 = time.time()
    kern_base = lay_base = None
    if local_rank == 0:
        if args.compare_unprof:
            kern_base, lay_base = build_mega_moe_stage4(enable_inst_prof=False, **common_kw)
        kern, layout = build_mega_moe_stage4(
            enable_inst_prof=True,
            prof_sync_mode=sync_mode,
            prof_k_sample_tasks=args.k_sample_tasks,
            **common_kw,
        )
    if is_dist:
        dist.barrier(group)
    if local_rank != 0:
        if args.compare_unprof:
            kern_base, lay_base = build_mega_moe_stage4(enable_inst_prof=False, **common_kw)
        kern, layout = build_mega_moe_stage4(
            enable_inst_prof=True,
            prof_sync_mode=sync_mode,
            prof_k_sample_tasks=args.k_sample_tasks,
            **common_kw,
        )
    if is_dist:
        dist.barrier(group)
    if rank == 0:
        print(
            f"[INST-PROF v4] Compiled/loaded in {time.time() - t_c0:.2f}s | "
            f"ws={layout.num_aligned_bytes:,} B + prof={layout.prof_bytes:,} B -> total={layout.ws_total_bytes:,} B",
            flush=True,
        )

    raw_handle = None
    urma_mgr = None
    if is_dist:
        import deep_gemm

        ac_bytes = deep_gemm._C.get_symm_buffer_size_for_mega_moe(
            num_ranks, E, cap, K, H, I, "fp8xfp4", "swiglu", SH
        )[0]
        req_bytes = max(ac_bytes, layout.ws_total_bytes)
        comm_name = group._get_backend(torch.device("npu")).get_hccl_comm_name(rank)
        raw_handle = deep_gemm._C.SymmBuffer(rank, num_ranks, comm_name, req_bytes)
        torch.npu.synchronize()
        dist.barrier(group)
        buf_u8 = raw_handle.buffer.view(torch.uint8)
        peer_offsets = torch.tensor(
            [p - raw_handle.buffer_ptrs[rank] for p in raw_handle.buffer_ptrs], dtype=torch.int64, device="npu"
        )
        if combine_urma:
            rank_hosts = [r // args.local_world_size for r in range(num_ranks)]
            urma_mgr = UrmaChannelManager(
                hccl_group_name=comm_name,
                buf_u8=buf_u8,
                rank_idx=rank,
                num_ranks=num_ranks,
                rank_hosts=rank_hosts,
                buffer_name=f"tl_ep{num_ranks}_inst_prof_v4_s{sync_mode}",
            )
            torch.npu.synchronize()
            dist.barrier(group)
    else:
        buf_u8 = torch.empty((layout.ws_total_bytes,), dtype=torch.uint8, device="npu")
        peer_offsets = torch.zeros((1,), dtype=torch.int64, device="npu")

    ws_prof = buf_u8[: layout.ws_total_bytes]
    ws_base = buf_u8[: lay_base.num_aligned_bytes] if lay_base is not None else None

    x_fp8, x_sf = make_npu_fp8((T, H), 42000 + rank)
    if is_dist and make_ep64_topk is not None and args.mask_ratio == 0.0:
        t_idx, t_w = make_ep64_topk(T, K, E, rank, args.mode, seed_offset=0 if args.mode == "uniform" else 1)
    else:
        t_idx, t_w = _make_local_topk(T, K, E, rank, args.mode, args.mask_ratio)

    def _stage_inputs(lay_obj):
        lay_obj.init_workspace(buf_u8[: lay_obj.ws_total_bytes], use_sentinel=use_sentinel)
        torch.npu.synchronize()
        if is_dist:
            dist.barrier(group)
        views = lay_obj.slice_views(buf_u8)
        views["in_x"][:T].copy_(x_fp8)
        views["in_x_sf"][:T].copy_(x_sf.view(torch.uint16))
        views["topk_idx"][:T].copy_(t_idx)
        views["topk_weights"][:T].copy_(t_w)
        torch.npu.synchronize()
        if is_dist:
            dist.barrier(group)
        return views

    def _make_launcher(k_obj, ws_obj, views, cum_t):
        def _launch(out_t):
            base_args = (
                ws_obj, peer_offsets,
                views["in_x"], views["in_x_sf"],
                views["r_l1_x"], views["r_l1_sf"],
                views["r_l2_x"], views["r_l2_sf"], views["r_out"],
                views["sh_l2_x"], views["sh_l2_sf"], views["sh_out"],
                w1_t[0], w1_t[1], w2_t[0], w2_t[1],
                sh1_t[0], sh1_t[1], sh2_t[0], sh2_t[1],
                rms_w, out_t, cum_t, T, rank, CLAMP, EPS,
            )
            if combine_urma:
                k_obj(*base_args, urma_mgr.device_channels_addr, urma_mgr.urma_rows)
            else:
                k_obj(*base_args)
        return _launch

    y_base = None
    base_max = None
    if args.compare_unprof and kern_base is not None:
        views_b = _stage_inputs(lay_base)
        cum_b = torch.zeros((e_loc,), dtype=torch.int32, device="npu")
        y_base = torch.full((cap, H), float("nan"), dtype=torch.bfloat16, device="npu")
        launch_b = _make_launcher(kern_base, ws_base, views_b, cum_b)
        launch_b(y_base)
        torch.npu.synchronize()
        base_max, base_mean, base_min, b_mad, b_vec = _bench_kernel(
            lambda: launch_b(y_base), args.warmups, args.tests, group, is_dist, args.use_msprof
        )
        if rank == 0:
            print(
                f"[INST-PROF v4] Unprof baseline : max={base_max:.2f} mean={base_mean:.2f} min={base_min:.2f} us "
                f"| mad={b_mad:.2f}% vec={b_vec:.2f}%",
                flush=True,
            )

    views = _stage_inputs(layout)
    y_out = torch.full((cap, H), float("nan"), dtype=torch.bfloat16, device="npu")
    y_chk = torch.full((cap, H), float("nan"), dtype=torch.bfloat16, device="npu")
    cum = torch.zeros((e_loc,), dtype=torch.int32, device="npu")
    launch = _make_launcher(kern, ws_prof, views, cum)

    # 1. Determinism + parity vs unprof
    launch(y_out)
    torch.npu.synchronize()
    if is_dist:
        dist.barrier(group)
    launch(y_chk)
    torch.npu.synchronize()
    if is_dist:
        dist.barrier(group)
    det_neq = int(sum_all(float((y_out[:T].view(torch.int16) != y_chk[:T].view(torch.int16)).sum().item()), group))
    nan_tot = int(sum_all(float((~torch.isfinite(y_out[:T].float())).sum().item()), group))
    neq_base = (
        int(sum_all(float((y_out[:T].view(torch.int16) != y_base[:T].view(torch.int16)).sum().item()), group))
        if y_base is not None
        else -1
    )

    cos_str = ""
    if is_dist and not args.skip_verify:
        from test_stage4_glm_sglang_parity import verify_sampled_reference

        cos_u, rel_u, _ = verify_sampled_reference(
            rank, num_ranks, group, x_fp8, x_sf, t_idx, t_w,
            w1_raw, w2_raw, sh1_raw, sh2_raw, rms_w, EPS, CLAMP, y_out[:T],
            has_rms_norm=has_rms_norm, soft_clamp=soft_clamp, shared_routed_post_scale=post_scale, sample_tokens=16,
        )
        cos_str = f" | fp32 cos={cos_u:.6f} rel_l2={rel_u:.4e}"

    # 2. Instrumented timing
    p_max, p_mean, p_min, p_mad, p_vec = _bench_kernel(
        lambda: launch(y_out), args.warmups, args.tests, group, is_dist, args.use_msprof
    )
    if rank == 0:
        dist_str = ""
        if base_max is not None and base_max > 0:
            pct = 100.0 * (p_max - base_max) / base_max
            dist_str = f" | overhead={p_max - base_max:+.2f} us ({pct:+.2f}%)"
        base_neq_str = f" neq_vs_unprof={neq_base}" if neq_base >= 0 else ""
        print(
            f"[INST-PROF v4] Prof (sync={sync_mode}) : max={p_max:.2f} mean={p_mean:.2f} min={p_min:.2f} us "
            f"| det={det_neq} nan={nan_tot}{base_neq_str}{cos_str} | mad={p_mad:.2f}% vec={p_vec:.2f}%{dist_str}",
            flush=True,
        )

    # 3. 3 back-to-back hardware-aligned launches; zero prof buffer on-stream right before iter 3
    torch.npu.synchronize()
    if is_dist:
        dist.barrier(group)
    launch(y_chk)
    launch(y_chk)
    layout.prof_view(buf_u8).zero_()
    launch(y_chk)
    torch.npu.synchronize()
    if is_dist:
        dist.barrier(group)

    # 4. Dump profile buffers (P2P gather to rank 0 when enabled so non-NFS clusters work out of the box)
    dump_dir = Path(args.out_dir) / "prof_dumps"
    if rank == 0:
        dump_dir.mkdir(parents=True, exist_ok=True)
        layout.save_profile(buf_u8, str(dump_dir / "rank_0_prof.bin"))
    if is_dist:
        dist.barrier(group)
        if args.gather_to_rank0:
            local_prof = layout.prof_view(buf_u8).contiguous()
            if rank == 0:
                recv_buf = torch.empty_like(local_prof)
                for src_r in range(1, num_ranks):
                    dist.recv(recv_buf, src=src_r, group=group)
                    (dump_dir / f"rank_{src_r}_prof.bin").write_bytes(recv_buf.cpu().numpy().tobytes())
            else:
                dist.send(local_prof, dst=0, group=group)
        elif rank != 0:
            dump_dir.mkdir(parents=True, exist_ok=True)
            layout.save_profile(buf_u8, str(dump_dir / f"rank_{rank}_prof.bin"))
        dist.barrier(group)

    if rank == 0:
        n_files = len(list(dump_dir.glob("rank_*_prof.bin")))
        out_prof = Path(args.out_dir) / "analysis"
        print(f"\n[INST-PROF v4] Collected {n_files}/{num_ranks} rank dumps -> {dump_dir}", flush=True)
        cmd = [
            sys.executable,
            str(_THIS_DIR / "analyze_mega_moe_inst_profile.py"),
            "--in-dir", str(dump_dir),
            "--out-dir", str(out_prof),
            "--trace-ranks", str(args.trace_ranks),
        ]
        if args.events_csv:
            cmd.append("--events-csv")
        subprocess.run(cmd, check=True)

    if is_dist:
        dist.barrier(group)
    if urma_mgr is not None:
        urma_mgr.destroy()
    if raw_handle is not None and hasattr(raw_handle, "destroy"):
        raw_handle.destroy()
    if is_dist:
        dist.barrier(group)
        dist.destroy_process_group()


def main():
    p = argparse.ArgumentParser(description="Stage 4 Mega-MoE v4 instruction-level cycle profiler.")
    p.add_argument("--node-rank", type=int, default=int(os.environ.get("NODE_RANK", os.environ.get("RANK", "0"))))
    p.add_argument("--num-nodes", type=int, default=int(os.environ.get("NNODES", os.environ.get("WORLD_SIZE", "8"))))
    p.add_argument("--local-world-size", type=int, default=8)
    p.add_argument("--master-addr", type=str, default=os.environ.get("MASTER_ADDR", "172.27.9.101"))
    p.add_argument("--master-port", type=int, default=int(os.environ.get("MASTER_PORT", "29881")))
    p.add_argument("--num-experts", type=int, default=0, help="0 -> 576 for EP64, else 9 * world_size.")
    p.add_argument("--tokens", type=int, default=96)
    p.add_argument("--mode", type=str, default="uniform", choices=("uniform", "skew"))
    p.add_argument("--mask-ratio", type=float, default=0.0)
    p.add_argument("--combine-urma", action="store_true", default=True)
    p.add_argument("--no-combine-urma", dest="combine_urma", action="store_false")
    p.add_argument("--dispatch-urma", action="store_true", default=False)
    p.add_argument("--dispatch-urma-experts", type=int, default=0, help="0=all, 2=recommended EP64 E2.")
    p.add_argument("--opt-tail-comb", action="store_true", default=False, help="Enable P0-1 Combine URMA burst + immediate block-end submit.")
    p.add_argument("--opt-reduce-steal", action="store_true", default=False, help="Enable P0-2 64-AIV dynamic token work-stealing in combine_reduce_final.")
    p.add_argument("--opt-hybrid-sharded-reduce", action="store_true", default=False, help="Enable 8-shard atomic dynamic tail reduce for RMSNorm (T>64).")
    p.add_argument("--opt-scalar-disp-pub", action="store_true", default=False, help="Enable B1 scalar kDispatched publication.")
    p.add_argument("--opt-coop-disp-aiv0", type=int, default=0, help="Number of idle AIV0 cores joining first-wave Coop Dispatch (e.g. 16 or 23).")
    p.add_argument("--opt-coop-disp-blks", type=int, default=0, help="Number of first-wave blocks for Coop Dispatch (0=all first-wave blks, 1=Blk 0 only).")
    p.add_argument("--opt-coop-w1-preload", action="store_true", default=False, help="Enable FP4-only W1 UB preload on idle Coop AIV0 cores during prefix wait.")
    p.add_argument("--opt-stream-e0", action="store_true", default=False, help="Enable H1 streaming atomic gather for e=0.")
    p.add_argument("--opt-early-e0", action="store_true", default=False, help="Enable H2 early e=0 AIV0/AIC release + W1 UB preload (requires --opt-stream-e0).")
    p.add_argument("--opt-disp-prio", action="store_true", default=False, help="Enable H3 credit-aware Dispatch Pull prioritization over L2 wait.")
    p.add_argument("--opt-disp-pipe", action="store_true", default=False, help="Enable D1 3-stage software-pipelined Dispatch Pull + batched Dispatch URMA doorbell.")
    p.add_argument("--opt-w1-preload", action="store_true", default=False, help="Enable D2 decoupled speculative W1 UB preload on 24 e=0 Wave-1 AIV0 cores.")
    p.add_argument("--opt-meta-urma", action="store_true", default=False, help="Enable D3A URMA RDMA Write metadata replacing cross-node SIMT UBMEM scalar stores.")
    p.add_argument("--sglang", action="store_true", default=False)
    p.add_argument("--post-scale", type=float, default=2.5)
    p.add_argument("--compare-unprof", action="store_true", default=False, help="Measure unprof baseline for overhead %.")
    p.add_argument("--use-msprof", action="store_true", default=True)
    p.add_argument("--no-msprof", dest="use_msprof", action="store_false")
    p.add_argument("--skip-verify", action="store_true", default=False)
    p.add_argument("--gather-to-rank0", action="store_true", default=True)
    p.add_argument("--no-gather", dest="gather_to_rank0", action="store_false")
    p.add_argument("--warmups", type=int, default=3)
    p.add_argument("--tests", type=int, default=6)
    p.add_argument("--sync-mode", type=int, default=0, choices=(0, 1))
    p.add_argument("--k-sample-tasks", type=int, default=2)
    p.add_argument("--trace-ranks", type=str, default="auto")
    p.add_argument("--events-csv", action="store_true", default=False)
    p.add_argument("--out-dir", type=str, default="")
    p.add_argument("--precompile-only", action="store_true", default=False)
    args = p.parse_args()

    if not args.out_dir:
        suffix = "pipesync" if args.sync_mode else "overlap"
        du_tag = f"_du{args.dispatch_urma_experts}" if args.dispatch_urma else ""
        h_tag = (
            "_h123" if (args.opt_stream_e0 and args.opt_early_e0 and args.opt_disp_prio)
            else ("_h12" if (args.opt_stream_e0 and args.opt_early_e0)
                  else ("_h1" if args.opt_stream_e0 else ("_h3" if args.opt_disp_prio else "")))
        )
        d_tag = ""
        if args.opt_disp_pipe:
            d_tag += "_d1"
        if args.opt_w1_preload:
            d_tag += "_d2"
        if args.opt_meta_urma:
            d_tag += "_d3"
        args.out_dir = str(_THIS_DIR / f"inst_prof_v4_{suffix}{du_tag}{h_tag}{d_tag}")

    if args.precompile_only:
        from tvm.target import Target

        num_ranks = args.num_nodes * args.local_world_size
        E = args.num_experts if args.num_experts > 0 else (576 if num_ranks == 64 else 9 * num_ranks)
        cap = max(96, args.tokens)
        combine_urma = bool(args.combine_urma and num_ranks in (8, 16, 32, 64))
        dispatch_urma = bool(args.dispatch_urma and combine_urma)
        if combine_urma:
            ensure_urma_lib()
        t0 = time.time()
        with Target("ascend"):
            _, lay = build_mega_moe_stage4(
                num_ranks=num_ranks,
                num_experts=E,
                num_shared_experts=1,
                num_max_tokens_per_rank=cap,
                num_topk=8,
                hidden=7168,
                intermediate_hidden=3072,
                has_rms_norm=not args.sglang,
                low_latency=True,
                soft_clamp=args.sglang,
                shared_routed_post_scale=args.post_scale if args.sglang else None,
                combine_urma=combine_urma,
                dispatch_urma=dispatch_urma,
                dispatch_urma_experts=args.dispatch_urma_experts if dispatch_urma else 0,
                opt_tail_comb=bool(args.opt_tail_comb),
                opt_reduce_steal=bool(args.opt_reduce_steal),
                opt_hybrid_sharded_reduce=bool(args.opt_hybrid_sharded_reduce),
                opt_scalar_disp_pub=bool(args.opt_scalar_disp_pub),
                opt_coop_disp_aiv0=int(args.opt_coop_disp_aiv0),
                opt_coop_disp_blks=int(args.opt_coop_disp_blks),
                opt_coop_w1_preload=bool(args.opt_coop_w1_preload),
                opt_stream_e0=bool(args.opt_stream_e0),
                opt_early_e0=bool(args.opt_early_e0),
                opt_disp_prio=bool(args.opt_disp_prio),
                opt_disp_pipe=bool(args.opt_disp_pipe),
                opt_w1_preload=bool(args.opt_w1_preload),
                opt_meta_urma=bool(args.opt_meta_urma),
                use_sentinel_combine=bool(combine_urma or num_ranks > 8),
                enable_inst_prof=True,
                prof_sync_mode=args.sync_mode,
                prof_k_sample_tasks=args.k_sample_tasks,
            )
        print(
            f"[PRECOMPILE-INST-PROF v4] EP{num_ranks} sync={args.sync_mode} OK in {time.time() - t0:.2f}s | "
            f"ws={lay.num_aligned_bytes:,} B + prof={lay.prof_bytes:,} B -> total={lay.ws_total_bytes:,} B",
            flush=True,
        )
        return

    if args.num_nodes == 1 and args.local_world_size == 1:
        _run_worker(0, args)
    else:
        mp.spawn(_run_worker, args=(args,), nprocs=args.local_world_size, join=True)


if __name__ == "__main__":
    main()
