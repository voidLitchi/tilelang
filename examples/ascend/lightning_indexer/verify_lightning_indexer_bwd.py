"""Verification & NPU accuracy/benchmark suite for Lightning Indexer Sparse Backward.

All NPU inputs and NaN output sentinels are constructed on CPU and transferred
via ``.to("npu")`` (pure H2D ``aclrtMemcpy``) so the script works cleanly even
on toolkit-only CANN 9.3.0-beta.1 installs that omit selected ``aclnn`` OPP ops.

Usage examples
--------------
1. CPU reference & FP64 gradcheck (no NPU required):
   ``python examples/ascend/lightning_indexer/verify_lightning_indexer_bwd.py --mode cpu-ref``

2. Local/remote offline CANN compilation & CCE audit (no NPU lock needed with TORCH_DEVICE_BACKEND_AUTOLOAD=0):
   ``python examples/ascend/lightning_indexer/verify_lightning_indexer_bwd.py --mode compile --num-cores 32``
   ``python examples/ascend/lightning_indexer/verify_lightning_indexer_bwd.py --mode compile --num-cores 28``

3. Full end-to-end Ascend 950DT NPU accuracy verification (wrap in ``npu-guard run``):
   ``python examples/ascend/lightning_indexer/verify_lightning_indexer_bwd.py --mode npu --num-cores 32 --bk 64``
   ``python examples/ascend/lightning_indexer/verify_lightning_indexer_bwd.py --mode npu --num-cores 28 --bk 128``

4. NPU accuracy + AB/BA paired benchmark (comparing BK=64/128 and staged vs unstaged):
   ``python examples/ascend/lightning_indexer/verify_lightning_indexer_bwd.py --mode npu --num-cores 32 --bench``

5. Single-operator run-only mode without accuracy verification (for ``msprof op`` hardware pipeline capture):
   ``msprof op --output=./msprof_li_bwd -- python examples/ascend/lightning_indexer/verify_lightning_indexer_bwd.py --mode profile --num-cores 28 --bk 128 --only-main-kernel``

6. Generalization & bottleneck profiling suite (built-in baseline + boundary shapes, or custom ``--case``):
   ``python examples/ascend/lightning_indexer/verify_lightning_indexer_bwd.py --mode generalize --num-cores 28 --bk 128``
   ``python examples/ascend/lightning_indexer/verify_lightning_indexer_bwd.py --mode generalize --num-cores 28 --case 2,8192,16384,window,4 --case my_spill:1,16384,196608,window,4``
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
import math
import statistics
from pathlib import Path

import torch

from examples.ascend.lightning_indexer.reference import (
    SPEC_THRESHOLDS,
    compute_accuracy_metrics,
    ref_lightning_indexer_sparse_bwd,
    ref_lightning_indexer_sparse_bwd_analytical,
    ref_lightning_indexer_sparse_fwd,
)


def make_unique_topk_indices(
    B: int,
    S_q: int,
    S_k: int,
    K: int,
    *,
    valid_counts: torch.Tensor | None = None,
    sink_tokens: int = 0,
    seed: int = 42,
    shuffle_invalid: bool = False,
) -> torch.Tensor:
    """Generate unique per-query Top-K indices in ``[0, S_k)`` padded with ``-1`` on CPU."""
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)

    indices = torch.full((B, S_q, K), -1, dtype=torch.int32)
    if valid_counts is None:
        v_counts = torch.full((B, S_q), min(K, S_k), dtype=torch.int32)
    else:
        v_counts = valid_counts.to("cpu", dtype=torch.int32)

    if S_k <= 0:
        return indices

    for b in range(B):
        for t in range(S_q):
            cnt = min(int(v_counts[b, t].item()), K, S_k)
            if cnt <= 0:
                continue
            if sink_tokens > 0 and S_k >= sink_tokens:
                n_sink = min(sink_tokens, cnt)
                row_vals = list(range(n_sink))
                rem = cnt - n_sink
                if rem > 0 and S_k > n_sink:
                    pool = torch.randperm(S_k - n_sink, generator=gen)[:rem] + n_sink
                    row_vals.extend(pool.tolist())
                chosen = torch.tensor(row_vals, dtype=torch.int32)
            else:
                chosen = torch.randperm(S_k, generator=gen)[:cnt].to(torch.int32)
            indices[b, t, :cnt] = chosen
            if shuffle_invalid and cnt < K:
                perm = torch.randperm(K, generator=gen)
                indices[b, t] = indices[b, t, perm]

    return indices


def make_fast_large_indices(
    B: int,
    S_q: int,
    S_k: int,
    K: int,
    *,
    sink_tokens: int = 0,
    seed: int = 42,
) -> torch.Tensor:
    """Vectorized CPU generator for large shapes (e.g., S_q=32768, S_k=16384, K=512)."""
    del seed  # deterministic pattern with high adjacent-query overlap
    valid_k = min(K, S_k)
    indices = torch.full((B, S_q, K), -1, dtype=torch.int32)
    if valid_k == 0:
        return indices

    q_pos = torch.arange(S_q, dtype=torch.int64).view(1, S_q, 1)
    k_pos = torch.arange(valid_k, dtype=torch.int64).view(1, 1, valid_k)
    b_off = (torch.arange(B, dtype=torch.int64) * 131).view(B, 1, 1)

    if sink_tokens > 0 and S_k > sink_tokens and valid_k > sink_tokens:
        non_sink_sk = S_k - sink_tokens
        rem_k = valid_k - sink_tokens
        rem_pos = torch.arange(rem_k, dtype=torch.int64).view(1, 1, rem_k)
        base = (q_pos // 2) + b_off
        tail = sink_tokens + ((base + rem_pos) % non_sink_sk)
        indices[:, :, :sink_tokens] = torch.arange(sink_tokens, dtype=torch.int32).view(1, 1, sink_tokens)
        indices[:, :, sink_tokens:valid_k] = tail.to(torch.int32)
    else:
        base = (q_pos // 2) + b_off
        vals = (base + k_pos) % S_k
        indices[:, :, :valid_k] = vals.to(torch.int32)

    return indices


def make_scattered_large_indices(
    B: int,
    S_q: int,
    S_k: int,
    K: int,
    *,
    sink_tokens: int = 4,
    stride: int = 29,
) -> torch.Tensor:
    """Vectorized CPU generator for worst-case NON-contiguous scattered Top-K indices.

    Uses a prime stride coprime to power-of-two ``S_k`` (or ``S_k - sink_tokens``)
    so every row has strictly unique indices with ZERO contiguous runs of length >= 2.
    """
    valid_k = min(K, S_k)
    indices = torch.full((B, S_q, K), -1, dtype=torch.int32)
    if valid_k == 0:
        return indices

    q_pos = torch.arange(S_q, dtype=torch.int64).view(1, S_q, 1)
    b_off = (torch.arange(B, dtype=torch.int64) * 131).view(B, 1, 1)

    if sink_tokens > 0 and S_k > sink_tokens and valid_k > sink_tokens:
        non_sink_sk = S_k - sink_tokens
        st = stride
        while math.gcd(st, non_sink_sk) != 1:
            st += 2
        rem_k = valid_k - sink_tokens
        rem_pos = torch.arange(rem_k, dtype=torch.int64).view(1, 1, rem_k)
        tail = sink_tokens + (((q_pos * 7 + b_off) + rem_pos * st) % non_sink_sk)
        indices[:, :, :sink_tokens] = torch.arange(sink_tokens, dtype=torch.int32).view(1, 1, sink_tokens)
        indices[:, :, sink_tokens:valid_k] = tail.to(torch.int32)
    else:
        st = stride
        while math.gcd(st, S_k) != 1:
            st += 2
        k_pos = torch.arange(valid_k, dtype=torch.int64).view(1, 1, valid_k)
        vals = ((q_pos * 7 + b_off) + k_pos * st) % S_k
        indices[:, :, :valid_k] = vals.to(torch.int32)

    return indices


def run_cpu_reference_checks() -> None:
    """Validate PyTorch Autograd reference, analytical reference, and FP64 gradcheck on CPU."""
    print("=== [1/2] FP64 torch.autograd.gradcheck on ref_lightning_indexer_sparse_fwd ===")
    torch.manual_seed(1234)
    B, S_q, S_k, H, D, K = 2, 4, 6, 3, 5, 8
    q64 = torch.randn(B, S_q, H, D, dtype=torch.float64, requires_grad=True)
    k64 = torch.randn(B, S_k, D, dtype=torch.float64, requires_grad=True)
    w64 = torch.randn(B, S_q, H, dtype=torch.float64, requires_grad=True)
    indices = torch.tensor(
        [
            [
                [0, 1, 2, 3, -1, -1, -1, -1],
                [-1, -1, -1, -1, -1, -1, -1, -1],
                [0, 1, 5, -1, 2, 99, -1, 4],
                [0, 1, 2, 3, 4, 5, -1, -1],
            ],
            [
                [0, 1, 2, -1, -1, -1, -1, -1],
                [5, 4, 3, 2, 1, 0, -1, -1],
                [0, 1, -1, -1, -1, -1, -1, -1],
                [3, 1, 4, 0, -1, -1, -1, -1],
            ],
        ],
        dtype=torch.int32,
    )
    scale = 1.0 / math.sqrt(D)
    passed = torch.autograd.gradcheck(
        lambda q_, k_, w_: ref_lightning_indexer_sparse_fwd(q_, k_, w_, indices, scale=scale),
        (q64, k64, w64),
        eps=1e-6,
        atol=1e-5,
        rtol=1e-4,
    )
    assert passed, "FP64 gradcheck failed!"
    print("  PASS: FP64 gradcheck passed across valid, all-(-1), scattered -1, OOB, and sink-overlap rows.")

    print("=== [2/2] Cross-check Autograd FP32 ref vs Analytical FP32 ref across edge cases ===")
    cases = [
        ("basic_v41_small", dict(B=2, S_q=16, S_k=640, H=32, D=128, K=512, scale=1.0 / math.sqrt(128))),
        ("short_sk_lt_k", dict(B=1, S_q=12, S_k=128, H=32, D=128, K=512, scale=1.0)),
        ("all_invalid_and_partial_73", dict(B=1, S_q=8, S_k=300, H=32, D=128, K=512, scale=0.125)),
        ("sink_tokens", dict(B=1, S_q=16, S_k=600, H=32, D=128, K=512, scale=1.0)),
        ("all_negative_dot", dict(B=1, S_q=8, S_k=600, H=32, D=128, K=512, scale=1.0)),
    ]
    for name, cfg in cases:
        torch.manual_seed(100)
        B, S_q, S_k, H, D, K, scale = cfg["B"], cfg["S_q"], cfg["S_k"], cfg["H"], cfg["D"], cfg["K"], cfg["scale"]
        q = torch.randn(B, S_q, H, D, dtype=torch.bfloat16)
        k = torch.randn(B, S_k, D, dtype=torch.bfloat16)
        w = torch.randn(B, S_q, H, dtype=torch.float32)
        dI = torch.randn(B, S_q, K, dtype=torch.float32)

        if name == "all_invalid_and_partial_73":
            vc = torch.tensor([[0, 73, 1, 64, 65, 128, 129, 0]], dtype=torch.int32)
            idx = make_unique_topk_indices(B, S_q, S_k, K, valid_counts=vc, seed=7)
            dI = torch.where(idx < 0, torch.full_like(dI, float("nan")), dI)
        elif name == "sink_tokens":
            idx = make_unique_topk_indices(B, S_q, S_k, K, sink_tokens=4, seed=9)
        elif name == "all_negative_dot":
            q = torch.abs(q) + 0.5
            k = -(torch.abs(k) + 0.5)
            idx = make_unique_topk_indices(B, S_q, S_k, K, seed=11)
        else:
            idx = make_unique_topk_indices(B, S_q, S_k, K, seed=42)

        dI_clean = torch.where((idx >= 0) & (idx < S_k), dI, torch.zeros_like(dI))
        dq_auto, dk_auto, dw_auto = ref_lightning_indexer_sparse_bwd(q, k, w, idx, dI_clean, scale=scale, q_chunk_size=4)
        dq_ana, dk_ana, dw_ana = ref_lightning_indexer_sparse_bwd_analytical(q, k, w, idx, dI_clean, scale=scale, q_chunk_size=4)

        for tname, a, b in (("dq", dq_auto, dq_ana), ("dk", dk_auto, dk_ana), ("dw", dw_auto, dw_ana)):
            m = compute_accuracy_metrics(tname, a, b)
            assert not m.has_nan and not m.has_inf, f"{name}/{tname} has NaN/Inf!"
            assert m.max_abs_error < 1e-4 and m.rel_l2_error < 1e-5, (
                f"{name}/{tname} mismatch: max_abs={m.max_abs_error}, rel_l2={m.rel_l2_error}"
            )
            if name == "all_negative_dot":
                assert a.abs().max().item() == 0.0 and b.abs().max().item() == 0.0

        if name == "all_invalid_and_partial_73":
            assert dq_auto[0, 0].abs().max().item() == 0.0 and dw_auto[0, 0].abs().max().item() == 0.0
            assert dq_auto[0, 7].abs().max().item() == 0.0 and dw_auto[0, 7].abs().max().item() == 0.0
        print(f"  PASS: {name} (autograd vs analytical exact match)")


def run_compile_checks(
    *,
    num_cores_list: tuple[int, ...] = (28, 32, 36),
    staged_pipeline: bool = True,
    interleaved_pipeline: bool = True,
    aic_gather: bool = False,
    dump_source_dir: str | None = None,
) -> None:
    """Compile TileLang Ascend kernels to .o and audit generated CCE source (no NPU needed)."""
    import tilelang
    from examples.ascend.lightning_indexer.kernel import (
        build_cast_fp32_to_bf16_kernel,
        build_lightning_indexer_sparse_bwd_kernel,
        build_zero_fp32_kernel,
    )

    out_dir = Path(dump_source_dir) if dump_source_dir else None
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)

    # Compile auxiliary zero & cast SIMD kernels once per core count.
    for nc in num_cores_list:
        for aux_name, aux_prim in (
            (f"zero_fp32_c{nc}", build_zero_fp32_kernel(D=128, num_cores=nc)),
            (f"cast_fp32_to_bf16_c{nc}", build_cast_fp32_to_bf16_kernel(D=128, num_cores=nc)),
        ):
            k_aux = tilelang.compile(aux_prim, target="ascend", out_idx=[])
            aux_src = k_aux.get_kernel_source()
            assert "__simt__" not in aux_src and "asc_syncthreads" not in aux_src
            print(f"  PASS aux {aux_name}: compiled cleanly ({len(aux_src)} chars, pure SIMD)")

    mode_tag = (
        "v3_aic_gather"
        if (staged_pipeline and interleaved_pipeline and aic_gather)
        else (
            "v2_interleaved"
            if (staged_pipeline and interleaved_pipeline)
            else ("v1_staged" if staged_pipeline else "flat")
        )
    )
    configs = []
    for nc in num_cores_list:
        for bk in (64, 128):
            configs.append(
                (
                    f"c{nc}_bk{bk}_{mode_tag}_early_exit",
                    dict(
                        BK=bk,
                        num_cores=nc,
                        sorted_invalid_tail=True,
                        staged_pipeline=staged_pipeline,
                        interleaved_pipeline=interleaved_pipeline,
                        aic_gather=aic_gather,
                    ),
                )
            )
    # Also verify unsorted path on acceptance standard (32 AIC)
    if 32 in num_cores_list and not staged_pipeline:
        for bk in (64, 128):
            configs.append(
                (
                    f"c32_bk{bk}_{mode_tag}_unsorted",
                    dict(
                        BK=bk,
                        num_cores=32,
                        sorted_invalid_tail=False,
                        staged_pipeline=staged_pipeline,
                        interleaved_pipeline=interleaved_pipeline,
                    ),
                )
            )

    for label, cfg in configs:
        print(f"=== Compiling Ascend kernel: {label} ({cfg}) ===")
        prim = build_lightning_indexer_sparse_bwd_kernel(H=32, D=128, K=512, **cfg)
        kernel = tilelang.compile(prim, target="ascend", out_idx=[])
        src = kernel.get_kernel_source()
        assert src and len(src) > 100, f"{label}: empty kernel source!"

        has_simt = ("__simt__" in src) or ("asc_syncthreads" in src)
        assert not has_simt, f"{label}: unexpected SIMT codegen detected!"
        assert "asc_set_atomic_add_float" in src, f"{label}: missing hardware FP32 atomic add!"
        assert "asc_set_atomic_none" in src, f"{label}: missing asc_set_atomic_none restore!"
        assert "vcadd" in src, f"{label}: missing SIMD vcadd reduction!"
        assert "vcvt" in src, f"{label}: missing SIMD vcvt cast!"
        if cfg["BK"] == 128:
            assert "vsstb" in src, f"{label}: missing compact-NZ SIMD vsstb packing!"

        if out_dir is not None:
            path = out_dir / f"lightning_indexer_sparse_bwd_{label}.cpp"
            path.write_text(src, encoding="utf-8")
            print(f"  Dumped source -> {path} ({len(src)} bytes)")
        print(
            f"  PASS: {label} compiled cleanly ({len(src)} chars, zero SIMT, SIMD + Cube + MTE3 atomic verified)"
        )


def _check_case_npu(
    case_name: str,
    q_cpu: torch.Tensor,
    k_cpu: torch.Tensor,
    w_cpu: torch.Tensor,
    idx_cpu: torch.Tensor,
    dI_cpu: torch.Tensor,
    *,
    scale: float = 1.0,
    sorted_invalid_tail: bool = True,
    bk: int = 128,
    num_cores: int = 32,
    staged_pipeline: bool = True,
    interleaved_pipeline: bool = True,
    dk_l2_policy: str = "NORMAL_FV",
    k_l2_policy: str = "NORMAL_FV",
    aic_gather: bool = False,
    use_analytical_ref: bool = False,
    expect_all_zero: bool = False,
    zero_query_rows: list[tuple[int, int]] | None = None,
) -> None:
    """Run one NPU accuracy case using CPU-built inputs & NaN sentinels (toolkit-only CANN safe)."""
    from examples.ascend.lightning_indexer.kernel import lightning_indexer_sparse_bwd

    q = q_cpu.to("npu")
    k = k_cpu.to("npu")
    w = w_cpu.to("npu")
    indices = idx_cpu.to("npu")
    dI = dI_cpu.to("npu")

    # Eval Invariant #1: pre-fill ALL output buffers with NaN sentinels on CPU -> H2D.
    dq_out = torch.full(q_cpu.shape, float("nan"), dtype=torch.bfloat16).to("npu")
    dk_out = torch.full(k_cpu.shape, float("nan"), dtype=torch.bfloat16).to("npu")
    dw_out = torch.full(w_cpu.shape, float("nan"), dtype=torch.float32).to("npu")
    dk_ws = torch.full(k_cpu.shape, float("nan"), dtype=torch.float32).to("npu")

    dq, dk, dw = lightning_indexer_sparse_bwd(
        q,
        k,
        w,
        indices,
        dI,
        scale=scale,
        dk_workspace=dk_ws,
        sorted_invalid_tail=sorted_invalid_tail,
        bk=bk,
        num_cores=num_cores,
        staged_pipeline=staged_pipeline,
        interleaved_pipeline=interleaved_pipeline,
        dk_l2_policy=dk_l2_policy,
        k_l2_policy=k_l2_policy,
        aic_gather=aic_gather,
        dq_out=dq_out,
        dk_out=dk_out,
        dw_out=dw_out,
    )
    torch.npu.synchronize()

    dq_res_cpu = dq.to("cpu")
    dk_res_cpu = dk.to("cpu")
    dw_res_cpu = dw.to("cpu")

    # Compute independent FP32 reference on CPU (always exact, zero OPP op risk).
    valid = (idx_cpu >= 0) & (idx_cpu < k_cpu.shape[1])
    dI_ref = torch.where(valid, dI_cpu, torch.zeros_like(dI_cpu))
    if use_analytical_ref:
        dq_ref, dk_ref, dw_ref = ref_lightning_indexer_sparse_bwd_analytical(
            q_cpu, k_cpu, w_cpu, idx_cpu, dI_ref, scale=scale, q_chunk_size=128
        )
    else:
        dq_ref, dk_ref, dw_ref = ref_lightning_indexer_sparse_bwd(
            q_cpu, k_cpu, w_cpu, idx_cpu, dI_ref, scale=scale, q_chunk_size=128
        )

    print(
        f"\n[Case: {case_name}] B={q_cpu.shape[0]} S_q={q_cpu.shape[1]} S_k={k_cpu.shape[1]} "
        f"H={q_cpu.shape[2]} D={q_cpu.shape[3]} K={idx_cpu.shape[2]} "
        f"cores={num_cores} bk={bk} staged={staged_pipeline} scale={scale:.4g}"
    )
    for name, act, ref in (("dq", dq_res_cpu, dq_ref), ("dk", dk_res_cpu, dk_ref), ("dw", dw_res_cpu, dw_ref)):
        m = compute_accuracy_metrics(name, act, ref)
        th = SPEC_THRESHOLDS[name]
        ok = m.passes(min_cos=th["min_cos"], max_rel_l2=th["max_rel_l2"])
        status = "PASS" if ok else "FAIL"
        print(
            f"  {status} {name:2s} ({m.dtype:14s}): "
            f"cos={m.cosine_similarity:.6f} (>={th['min_cos']}), "
            f"rel_l2={m.rel_l2_error:.6e} (<={th['max_rel_l2']:.1e}), "
            f"p99.9={m.p999_abs_error:.4e}, max_abs={m.max_abs_error:.4e}, "
            f"nan={m.has_nan}, inf={m.has_inf}"
        )
        assert ok, f"Accuracy check FAILED for {case_name}/{name}: {m}"
        if expect_all_zero:
            assert m.max_abs_error == 0.0, f"{case_name}/{name}: expected strict zeros, got max_abs={m.max_abs_error}"

    if zero_query_rows:
        for b_i, t_i in zero_query_rows:
            assert dq_res_cpu[b_i, t_i].float().abs().max().item() == 0.0, (
                f"{case_name}: all-(-1) row ({b_i},{t_i}) dq non-zero!"
            )
            assert dw_res_cpu[b_i, t_i].float().abs().max().item() == 0.0, (
                f"{case_name}: all-(-1) row ({b_i},{t_i}) dw non-zero!"
            )


def run_npu_verification(
    *,
    bk: int = 128,
    num_cores: int = 32,
    staged_pipeline: bool = True,
    interleaved_pipeline: bool = True,
    dk_l2_policy: str = "NORMAL_FV",
    k_l2_policy: str = "NORMAL_FV",
    aic_gather: bool = False,
    include_large: bool = True,
    bench: bool = False,
) -> None:
    """Run all Spec Section 6.2 & Eval-Invariant checks on Ascend 950DT NPU."""
    import torch_npu  # noqa: F401
    from examples.ascend.lightning_indexer.kernel import (
        get_compile_count,
        lightning_indexer_sparse_bwd,
        reset_compile_cache,
    )

    H, D, K = 32, 128, 512
    print(
        f"=== Running NPU Accuracy Suite (num_cores={num_cores} AIC / {num_cores*2} AIV, "
        f"BK={bk}, staged={staged_pipeline}, interleaved={interleaved_pipeline}, "
        f"aic_gather={aic_gather}, k_l2={k_l2_policy}, dk_l2={dk_l2_policy}) ==="
    )
    reset_compile_cache()

    common_kw = dict(
        bk=bk,
        num_cores=num_cores,
        staged_pipeline=staged_pipeline,
        interleaved_pipeline=interleaved_pipeline,
        dk_l2_policy=dk_l2_policy,
        k_l2_policy=k_l2_policy,
        aic_gather=aic_gather,
    )

    # 1. Basic multi-batch + non-unit scale (gold-standard autograd ref)
    torch.manual_seed(42)
    B, S_q, S_k = 2, 64, 1024
    q = torch.randn(B, S_q, H, D, dtype=torch.bfloat16)
    k = torch.randn(B, S_k, D, dtype=torch.bfloat16)
    w = torch.randn(B, S_q, H, dtype=torch.float32)
    dI = torch.randn(B, S_q, K, dtype=torch.float32)
    idx = make_unique_topk_indices(B, S_q, S_k, K, seed=42)
    _check_case_npu("basic_batched_scaled", q, k, w, idx, dI, scale=1.0 / math.sqrt(D), **common_kw)

    # 2. Short sequence S_k = 128 < K = 512 (heavy -1 padding)
    B, S_q, S_k = 1, 64, 128
    q = torch.randn(B, S_q, H, D, dtype=torch.bfloat16)
    k = torch.randn(B, S_k, D, dtype=torch.bfloat16)
    w = torch.randn(B, S_q, H, dtype=torch.float32)
    dI = torch.randn(B, S_q, K, dtype=torch.float32)
    idx = make_unique_topk_indices(B, S_q, S_k, K, seed=43)
    _check_case_npu("short_seq_sk128_lt_k512", q, k, w, idx, dI, scale=1.0, **common_kw)

    # 3. All-(-1) rows + mixed partial non-BK-aligned valid prefix (73 valid, 439 -1) + NaN in invalid dI
    #    Note: S_q=16 < num_cores (28/32/36) also exercises q_count==0 & q_count==1 cores!
    B, S_q, S_k = 1, 16, 600
    q = torch.randn(B, S_q, H, D, dtype=torch.bfloat16)
    k = torch.randn(B, S_k, D, dtype=torch.bfloat16)
    w = torch.randn(B, S_q, H, dtype=torch.float32)
    dI = torch.randn(B, S_q, K, dtype=torch.float32)
    vc = torch.tensor([[0, 73, 1, 63, 64, 65, 127, 128, 129, 0, 512, 255, 256, 333, 511, 0]], dtype=torch.int32)
    idx = make_unique_topk_indices(B, S_q, S_k, K, valid_counts=vc, seed=44)
    dI_nan = torch.where(idx < 0, torch.full_like(dI, float("nan")), dI)
    _check_case_npu(
        "all_neg1_and_partial_73", q, k, w, idx, dI_nan,
        scale=1.0, sorted_invalid_tail=True, zero_query_rows=[(0, 0), (0, 9), (0, 15)], **common_kw,
    )

    # 4. Unsorted invalid (-1 and OOB >= S_k) with sorted_invalid_tail=False
    idx_unsorted = make_unique_topk_indices(B, S_q, S_k, K, valid_counts=vc, seed=45, shuffle_invalid=True)
    idx_unsorted[0, 1, 0] = S_k + 17
    _check_case_npu(
        "unsorted_invalid_and_oob", q, k, w, idx_unsorted, dI,
        scale=0.5, sorted_invalid_tail=False, zero_query_rows=[(0, 0), (0, 9), (0, 15)], **common_kw,
    )

    # 5. High-contention Sink Token Stress Test (indices[..., 0:4] = [0, 1, 2, 3])
    B, S_q, S_k = 1, 1024, 2048
    q = torch.randn(B, S_q, H, D, dtype=torch.bfloat16)
    k = torch.randn(B, S_k, D, dtype=torch.bfloat16)
    w = torch.randn(B, S_q, H, dtype=torch.float32)
    dI = torch.randn(B, S_q, K, dtype=torch.float32)
    idx = make_fast_large_indices(B, S_q, S_k, K, sink_tokens=4, seed=46)
    _check_case_npu(
        "sink_token_stress", q, k, w, idx, dI,
        scale=1.0 / math.sqrt(D), use_analytical_ref=True, **common_kw,
    )

    # 6. All-negative dot products (q > 0, k < 0 -> strict all-zero outputs)
    B, S_q, S_k = 1, 64, 1024
    q_pos = torch.abs(torch.randn(B, S_q, H, D, dtype=torch.bfloat16)) + 0.5
    k_neg = -(torch.abs(torch.randn(B, S_k, D, dtype=torch.bfloat16)) + 0.5)
    w = torch.randn(B, S_q, H, dtype=torch.float32)
    dI = torch.randn(B, S_q, K, dtype=torch.float32)
    idx = make_unique_topk_indices(B, S_q, S_k, K, seed=47)
    _check_case_npu(
        "all_negative_dot", q_pos, k_neg, w, idx, dI,
        scale=1.0, expect_all_zero=True, **common_kw,
    )

    # 7. Dynamic shape NO-RECOMPILE verification (Spec Section 6.2 #5)
    print("\n=== [Case: dynamic_shape_no_recompile] ===")
    reset_compile_cache()
    for s_q, s_k in ((1024, 512), (4096, 2048), (8193, 4097), (16384, 8192)):
        q_d = torch.randn(1, s_q, H, D, dtype=torch.bfloat16).to("npu")
        k_d = torch.randn(1, s_k, D, dtype=torch.bfloat16).to("npu")
        w_d = torch.randn(1, s_q, H, dtype=torch.float32).to("npu")
        dI_d = torch.randn(1, s_q, K, dtype=torch.float32).to("npu")
        idx_d = make_fast_large_indices(1, s_q, s_k, K, seed=s_q + s_k).to("npu")
        dq_d, dk_d, dw_d = lightning_indexer_sparse_bwd(
            q_d, k_d, w_d, idx_d, dI_d, scale=1.0, **common_kw,
        )
        torch.npu.synchronize()
        assert get_compile_count() == 1, f"Unexpected recompile! compile_count={get_compile_count()} at ({s_q}, {s_k})"
        assert not torch.isnan(dq_d.to("cpu")).any()
        assert not torch.isnan(dk_d.to("cpu")).any()
        assert not torch.isnan(dw_d.to("cpu")).any()
        print(f"  PASS dynamic shape (S_q={s_q}, S_k={s_k}) | compile_count={get_compile_count()}")

    # 8. In-place mutation of indices/dI at same device pointer (Eval Invariant #3) & accumulate_dk
    print("\n=== [Case: inplace_mutation_and_accumulate_dk] ===")
    B, S_q, S_k = 1, 32, 600
    q_m_cpu = torch.randn(B, S_q, H, D, dtype=torch.bfloat16)
    k_m_cpu = torch.randn(B, S_k, D, dtype=torch.bfloat16)
    w_m_cpu = torch.randn(B, S_q, H, dtype=torch.float32)
    dI_m_cpu = torch.randn(B, S_q, K, dtype=torch.float32)
    idx_m_cpu = make_unique_topk_indices(B, S_q, S_k, K, seed=80)

    q_m = q_m_cpu.to("npu")
    k_m = k_m_cpu.to("npu")
    w_m = w_m_cpu.to("npu")
    dI_m = dI_m_cpu.to("npu")
    idx_m = idx_m_cpu.to("npu")
    ws = torch.zeros(B, S_k, D, dtype=torch.float32).to("npu")

    dq1, dk1, dw1 = lightning_indexer_sparse_bwd(q_m, k_m, w_m, idx_m, dI_m, dk_workspace=ws, **common_kw)
    torch.npu.synchronize()
    dk1_cpu = dk1.to("cpu")

    # Mutate indices & dI in-place via CPU -> NPU H2D copy into the SAME device buffers
    idx_m2_cpu = make_unique_topk_indices(B, S_q, S_k, K, seed=81)
    dI_m2_cpu = dI_m_cpu * (-1.5)
    idx_m.copy_(idx_m2_cpu)
    dI_m.copy_(dI_m2_cpu)

    dq2, dk_acc, dw2 = lightning_indexer_sparse_bwd(
        q_m, k_m, w_m, idx_m, dI_m, dk_workspace=ws, accumulate_dk=True, **common_kw,
    )
    torch.npu.synchronize()
    _, dk2_ref, _ = ref_lightning_indexer_sparse_bwd(q_m_cpu, k_m_cpu, w_m_cpu, idx_m2_cpu, dI_m2_cpu, scale=1.0)
    m_acc = compute_accuracy_metrics("dk_accumulated", dk_acc.to("cpu"), dk1_cpu.float() + dk2_ref)
    assert m_acc.passes(min_cos=SPEC_THRESHOLDS["dk"]["min_cos"], max_rel_l2=SPEC_THRESHOLDS["dk"]["max_rel_l2"])
    print(f"  PASS in-place mutation + accumulate_dk: cos={m_acc.cosine_similarity:.6f}, rel_l2={m_acc.rel_l2_error:.6e}")

    # 9. Typical V4.1-Flash long-context / CP shape (Spec Section 6.2 #1)
    if include_large:
        B, S_q, S_k = 1, 32768, 16384
        q_l = torch.randn(B, S_q, H, D, dtype=torch.bfloat16)
        k_l = torch.randn(B, S_k, D, dtype=torch.bfloat16)
        w_l = torch.randn(B, S_q, H, dtype=torch.float32)
        dI_l = torch.randn(B, S_q, K, dtype=torch.float32)
        idx_l = make_fast_large_indices(B, S_q, S_k, K, sink_tokens=4, seed=99)
        _check_case_npu(
            "v41_flash_long_context_32k_16k", q_l, k_l, w_l, idx_l, dI_l,
            scale=1.0 / math.sqrt(D), use_analytical_ref=True, **common_kw,
        )

    print(
        f"\nALL NPU ACCURACY CHECKS PASSED (cores={num_cores}, BK={bk}, "
        f"staged={staged_pipeline}, interleaved={interleaved_pipeline})!"
    )

    if bench:
        from tilelang.profiler import do_bench

        B, S_q, S_k = 1, 32768, 16384
        q_b = torch.randn(B, S_q, H, D, dtype=torch.bfloat16).to("npu")
        k_b = torch.randn(B, S_k, D, dtype=torch.bfloat16).to("npu")
        w_b = torch.randn(B, S_q, H, dtype=torch.float32).to("npu")
        dI_b = torch.randn(B, S_q, K, dtype=torch.float32).to("npu")
        dq_b = torch.empty((B, S_q, H, D), dtype=torch.bfloat16, device="npu")
        dk_b = torch.empty((B, S_k, D), dtype=torch.bfloat16, device="npu")
        dw_b = torch.empty((B, S_q, H), dtype=torch.float32, device="npu")
        dk_ws_b = torch.empty((B, S_k, D), dtype=torch.float32, device="npu")

        total_flops = 6.0 * B * S_q * H * D * K
        peak_tflops = {28: 378.0, 32: 432.0, 36: 486.0}.get(num_cores, 432.0 * num_cores / 32.0)

        candidates = [
            ("bk128_v1_staged", dict(bk=128, staged_pipeline=True, interleaved_pipeline=False, dk_l2_policy="NORMAL_FV", k_l2_policy="NORMAL_LV")),
            ("bk128_v5_5stage", dict(bk=128, staged_pipeline=True, interleaved_pipeline=True, dk_l2_policy="NORMAL_FV", k_l2_policy="NORMAL_FV")),
            ("bk64_v5_5stage", dict(bk=64, staged_pipeline=True, interleaved_pipeline=True, dk_l2_policy="NORMAL_FV", k_l2_policy="NORMAL_FV")),
        ]

        patterns = [
            ("window_sink4", make_fast_large_indices(B, S_q, S_k, K, sink_tokens=4, seed=99).to("npu")),
            ("scattered_sink4", make_scattered_large_indices(B, S_q, S_k, K, sink_tokens=4).to("npu")),
        ]

        for pat_name, idx_b in patterns:
            print(
                f"\n=== NPU AB/BA Paired Benchmark [{pat_name}] "
                f"(cores={num_cores} AIC, B=1, S_q=32768, S_k=16384, H=32, D=128, K=512) ==="
            )
            fns = {}
            for cname, ccfg in candidates:
                def _make(c=ccfg, idx_t=idx_b):
                    return lambda: lightning_indexer_sparse_bwd(
                        q_b, k_b, w_b, idx_t, dI_b,
                        scale=1.0 / math.sqrt(D),
                        dk_workspace=dk_ws_b,
                        num_cores=num_cores,
                        dq_out=dq_b,
                        dk_out=dk_b,
                        dw_out=dw_b,
                        **c,
                    )
                fns[cname] = _make()
                fns[cname]()
            torch.npu.synchronize()

            samples = {cname: [] for cname, _ in candidates}
            for rnd in range(3):
                order = candidates if (rnd % 2 == 0) else list(reversed(candidates))
                for cname, _ in order:
                    prof = do_bench(
                        fns[cname],
                        backend="msprof_detail",
                        _n_warmup=5,
                        _n_repeat=15,
                        early_stop_baseline=None,
                    )
                    samples[cname].append(prof)

            for cname, _ in candidates:
                durs_ms = [p.dur_ns / 1e6 for p in samples[cname]]
                med_ms = statistics.median(durs_ms)
                tflops = total_flops / (med_ms * 1e9)
                mfu = 100.0 * tflops / peak_tflops
                p0 = samples[cname][-1]
                print(
                    f"  {cname:22s}: median={med_ms:.3f} ms (rounds={[round(x, 3) for x in durs_ms]}) | "
                    f"{tflops:.2f} TFLOPS | Cube MFU={mfu:.2f}% | "
                    f"AIC(MAD={p0.aic_mad:.1%}, FIX={p0.aic_fixpipe:.1%}) "
                    f"AIV(VEC={p0.aiv_vec:.1%}, MTE2={p0.aiv_mte2:.1%}, MTE3={p0.aiv_mte3:.1%})"
                )


def run_npu_profile_only(
    *,
    bk: int = 128,
    num_cores: int = 32,
    staged_pipeline: bool = True,
    interleaved_pipeline: bool = True,
    dk_l2_policy: str = "NORMAL_FV",
    k_l2_policy: str = "NORMAL_FV",
    pair_strided_dma: bool = True,
    aic_gather: bool = False,
    coop_aic_rows: int = 32,
    sorted_invalid_tail: bool = True,
    batch_size: int = 1,
    seq_q: int = 32768,
    seq_k: int = 16384,
    sink_tokens: int = 4,
    index_pattern: str = "window",
    warmup: int = 0,
    repeat: int = 1,
    only_main_kernel: bool = False,
) -> None:
    """Launch a single operator configuration on NPU with zero accuracy verification.

    Designed for direct wrapping under ``msprof op`` so hardware pipe timelines
    and counters can be captured without CPU reference or multi-case overhead.
    """
    import torch_npu  # noqa: F401
    from examples.ascend.lightning_indexer.kernel import (
        _get_compiled_kernel,
        lightning_indexer_sparse_bwd,
    )

    assert torch.npu.is_available(), "torch.npu is not available in this environment."
    H, D, K = 32, 128, 512
    B, S_q, S_k = batch_size, seq_q, seq_k
    N_q, N_k = B * S_q, B * S_k
    scale = 1.0 / math.sqrt(D)

    # Build all tensors on CPU and copy via H2D so toolkit-only CANN installs work cleanly.
    torch.manual_seed(99)
    q = torch.randn(B, S_q, H, D, dtype=torch.bfloat16).to("npu")
    k = torch.randn(B, S_k, D, dtype=torch.bfloat16).to("npu")
    w = torch.randn(B, S_q, H, dtype=torch.float32).to("npu")
    dI = torch.randn(B, S_q, K, dtype=torch.float32).to("npu")
    if index_pattern == "scattered":
        idx = make_scattered_large_indices(B, S_q, S_k, K, sink_tokens=sink_tokens).to("npu")
    elif index_pattern == "random":
        idx = make_random_large_indices(B, S_q, S_k, K, sorted_rows=False, seed=99).to("npu")
    elif index_pattern == "random_sorted":
        idx = make_random_large_indices(B, S_q, S_k, K, sorted_rows=True, seed=99).to("npu")
    elif index_pattern == "mixed_spans":
        idx = make_mixed_spans_indices(B, S_q, S_k, K, sink_tokens=sink_tokens, seed=99).to("npu")
    else:
        idx = make_fast_large_indices(B, S_q, S_k, K, sink_tokens=sink_tokens, seed=99).to("npu")

    dq = torch.empty((B, S_q, H, D), dtype=torch.bfloat16, device="npu")
    dk = torch.empty((B, S_k, D), dtype=torch.bfloat16, device="npu")
    dw = torch.empty((B, S_q, H), dtype=torch.float32, device="npu")
    dk_ws = torch.zeros((B, S_k, D), dtype=torch.float32).to("npu")

    scope_desc = "main-kernel-only" if only_main_kernel else "full-op (zero+main+cast)"
    print(
        f"=== NPU Profile-Only Launch ({scope_desc}) ===\n"
        f"  shape : B={B}, S_q={S_q}, S_k={S_k}, H={H}, D={D}, K={K}, "
        f"pattern={index_pattern}, sink_tokens={sink_tokens}\n"
        f"  config: num_cores={num_cores} AIC ({num_cores * 2} AIV), BK={bk}, "
        f"staged={staged_pipeline}, interleaved={interleaved_pipeline}, aic_gather={aic_gather}, "
        f"k_l2={k_l2_policy}, dk_l2={dk_l2_policy}, sorted_tail={sorted_invalid_tail}\n"
        f"  iters : warmup={warmup}, repeat={repeat}"
    )

    if only_main_kernel:
        kernel = _get_compiled_kernel(
            H, D, K, bk, num_cores, sorted_invalid_tail, 2,
            staged_pipeline, interleaved_pipeline, dk_l2_policy, k_l2_policy,
            pair_strided_dma, aic_gather, coop_aic_rows,
        )
        q_flat = q.view(N_q, H, D)
        k_flat = k.view(N_k, D)
        w_flat = w.view(N_q, H)
        idx_flat = idx.view(N_q, K)
        dI_flat = dI.view(N_q, K)
        dq_flat = dq.view(N_q, H, D)
        dk_ws_flat = dk_ws.view(N_k, D)
        dw_flat = dw.view(N_q, H)

        def _launch() -> None:
            kernel(q_flat, k_flat, w_flat, idx_flat, dI_flat, dq_flat, dk_ws_flat, dw_flat, int(S_q), int(S_k), float(scale))
    else:
        def _launch() -> None:
            lightning_indexer_sparse_bwd(
                q, k, w, idx, dI,
                scale=scale,
                dk_workspace=dk_ws,
                sorted_invalid_tail=sorted_invalid_tail,
                bk=bk,
                num_cores=num_cores,
                staged_pipeline=staged_pipeline,
                interleaved_pipeline=interleaved_pipeline,
                dk_l2_policy=dk_l2_policy,
                k_l2_policy=k_l2_policy,
                pair_strided_dma=pair_strided_dma,
                aic_gather=aic_gather,
                coop_aic_rows=coop_aic_rows,
                dq_out=dq,
                dk_out=dk,
                dw_out=dw,
            )

    torch.npu.synchronize()
    for _ in range(warmup):
        _launch()
    if warmup > 0:
        torch.npu.synchronize()

    for _ in range(repeat):
        _launch()
    torch.npu.synchronize()
    print("  DONE: profile-only launch completed cleanly.")


VALID_GEN_PATTERNS = (
    "window",
    "mixed_spans",
    "random_sorted",
    "random",
    "scattered",
    "causal_prefix",
    "partial",
    "unsorted",
    "all_neg1",
)


@dataclass(frozen=True)
class GeneralizeCase:
    """Single generalization test & bottleneck profiling case."""

    name: str
    B: int
    S_q: int
    S_k: int
    pattern: str = "window"
    sink_tokens: int = 4
    scale: float = 1.0 / math.sqrt(128.0)
    valid_ratio: float = 1.0


DEFAULT_GENERALIZE_CASES: tuple[GeneralizeCase, ...] = (
    # Baseline shapes (V4.1-Flash 32K/16K across full index distribution spectrum)
    GeneralizeCase("baseline_win4_32k_16k", 1, 32768, 16384, "window", 4),
    GeneralizeCase("baseline_mixed_32k_16k", 1, 32768, 16384, "mixed_spans", 4),
    GeneralizeCase("baseline_randsrt_32k_16k", 1, 32768, 16384, "random_sorted", 0),
    GeneralizeCase("baseline_rand_32k_16k", 1, 32768, 16384, "random", 0),
    GeneralizeCase("baseline_scat4_32k_16k", 1, 32768, 16384, "scattered", 4),
    GeneralizeCase("baseline_win0_32k_16k", 1, 32768, 16384, "window", 0),
    # Realistic causal prefill + long context + L2 working-set spill (>128 MB)
    GeneralizeCase("causal_prefill_16k", 1, 16384, 16384, "causal_prefix", 4),
    GeneralizeCase("long_ctx_64k_32k_win4", 1, 65536, 32768, "window", 4),
    GeneralizeCase("l2_spill_16k_192k_win4", 1, 16384, 196608, "window", 4),
    # Multi-batch, CP asymmetric S_q != S_k, non-power-of-2 dynamic dims
    GeneralizeCase("batched_b4_4k_8k_win4", 4, 4096, 8192, "window", 4),
    GeneralizeCase("cp_asym_8k_64k_win4", 1, 8192, 65536, "window", 4),
    GeneralizeCase("non_aligned_8193_4097", 1, 8193, 4097, "window", 4),
    # Spec boundary cases: partial -1 tail, S_k < K, underfull grid + unsorted/OOB, all -1
    GeneralizeCase("partial_50pct_8k_8k", 1, 8192, 8192, "partial", 4, valid_ratio=0.5),
    GeneralizeCase("short_seq_sk128_lt_k512", 1, 4096, 128, "window", 0),
    GeneralizeCase("tiny_underfull_16_600", 1, 16, 600, "unsorted", 0, scale=0.5, valid_ratio=0.6),
    GeneralizeCase("all_neg1_skip_4k_4k", 1, 4096, 4096, "all_neg1", 0, valid_ratio=0.0),
)

QUICK_GENERALIZE_NAMES = {
    "baseline_win4_32k_16k",
    "baseline_mixed_32k_16k",
    "baseline_randsrt_32k_16k",
    "baseline_rand_32k_16k",
    "baseline_scat4_32k_16k",
    "l2_spill_16k_192k_win4",
    "non_aligned_8193_4097",
    "tiny_underfull_16_600",
}


def parse_custom_case(spec: str) -> GeneralizeCase:
    """Parse ``[name:]B,S_q,S_k[,pattern[,sink[,scale[,valid_ratio]]]]`` into a GeneralizeCase."""
    raw = spec.strip()
    explicit_name = None
    if ":" in raw:
        explicit_name, raw = raw.split(":", 1)
        explicit_name = explicit_name.strip()
    parts = [p.strip() for p in raw.split(",") if p.strip() != ""]
    if len(parts) < 3 or len(parts) > 7:
        raise ValueError(
            f"Invalid --case {spec!r}. Expected '[name:]B,S_q,S_k[,pattern[,sink[,scale[,valid_ratio]]]]'."
        )
    B = int(parts[0])
    S_q = int(parts[1])
    S_k = int(parts[2])
    pattern = parts[3] if len(parts) >= 4 else "window"
    sink = int(parts[4]) if len(parts) >= 5 else (4 if pattern in ("window", "mixed_spans", "scattered", "causal_prefix", "partial") else 0)
    scale = float(parts[5]) if len(parts) >= 6 else (1.0 / math.sqrt(128.0))
    valid_ratio = float(parts[6]) if len(parts) >= 7 else (0.0 if pattern == "all_neg1" else 1.0)

    if B <= 0 or S_q <= 0 or S_k <= 0:
        raise ValueError(f"Case {spec!r}: B, S_q, S_k must all be positive, got {(B, S_q, S_k)}")
    if pattern not in VALID_GEN_PATTERNS:
        raise ValueError(f"Case {spec!r}: pattern {pattern!r} must be one of {VALID_GEN_PATTERNS}")
    if sink < 0:
        raise ValueError(f"Case {spec!r}: sink_tokens must be >= 0, got {sink}")
    if not (0.0 <= valid_ratio <= 1.0):
        raise ValueError(f"Case {spec!r}: valid_ratio must be in [0, 1], got {valid_ratio}")

    name = explicit_name or f"custom_b{B}_q{S_q}_k{S_k}_{pattern}_s{sink}"
    return GeneralizeCase(name, B, S_q, S_k, pattern, sink, scale, valid_ratio)


def make_causal_prefix_indices(
    B: int,
    S_q: int,
    S_k: int,
    K: int,
    *,
    sink_tokens: int = 4,
) -> torch.Tensor:
    """Vectorized causal autoregressive indices: query t attends within [0, min(t+1, S_k))."""
    indices = torch.full((B, S_q, K), -1, dtype=torch.int32)
    t_pos = torch.arange(S_q, dtype=torch.int64).view(S_q, 1)
    k_pos = torch.arange(K, dtype=torch.int64).view(1, K)
    end = torch.clamp(t_pos + 1, max=S_k)  # [S_q, 1]
    cnt = torch.clamp(end, max=K)          # [S_q, 1]
    valid = k_pos < cnt                    # [S_q, K]

    if sink_tokens > 0:
        # For slots < sink_tokens: index = k_pos (0..sink-1);
        # For slots in [sink_tokens, cnt): trailing contiguous window ending at `end`.
        win_len = torch.clamp(cnt - sink_tokens, min=0)
        win_start = end - win_len
        vals = torch.where(k_pos < sink_tokens, k_pos, win_start + (k_pos - sink_tokens))
    else:
        win_start = end - cnt
        vals = win_start + k_pos

    row_idx = torch.where(valid, vals, torch.full_like(vals, -1)).to(torch.int32)
    indices[:] = row_idx.unsqueeze(0).expand(B, S_q, K)
    return indices


def make_random_large_indices(
    B: int,
    S_q: int,
    S_k: int,
    K: int,
    *,
    sorted_rows: bool = False,
    seed: int = 99,
) -> torch.Tensor:
    """Flash-MLA-style uniform random unique Top-K indices per query (sorted or unsorted)."""
    valid_k = min(K, S_k)
    N_q = B * S_q
    indices = torch.full((N_q, K), -1, dtype=torch.int32)
    if valid_k == 0:
        return indices.view(B, S_q, K)

    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)

    if S_k <= 65536:
        # Exact uniform sampling without replacement in bounded-RAM chunks
        chunk = max(1, min(N_q, 8_000_000 // max(S_k, 1)))
        for s0 in range(0, N_q, chunk):
            s1 = min(N_q, s0 + chunk)
            r = torch.rand((s1 - s0, S_k), generator=gen, dtype=torch.float32)
            picked = torch.topk(r, valid_k, dim=-1, largest=False, sorted=False).indices.to(torch.int32)
            if sorted_rows:
                picked = torch.sort(picked, dim=-1).values
            indices[s0:s1, :valid_k] = picked
    else:
        # Stratified uniform sampling across [0, S_k) for huge S_k (e.g. 192K): O(N_q * K), 100% unique
        bucket_w = S_k // valid_k
        starts = (torch.arange(valid_k, dtype=torch.int64) * bucket_w).view(1, valid_k)
        offsets = torch.randint(0, bucket_w, (N_q, valid_k), generator=gen, dtype=torch.int64)
        picked = (starts + offsets).to(torch.int32)
        if not sorted_rows:
            perm = torch.rand((N_q, valid_k), generator=gen, dtype=torch.float32).argsort(dim=-1)
            picked = torch.gather(picked, 1, perm)
        indices[:, :valid_k] = picked

    return indices.view(B, S_q, K)


def make_mixed_spans_indices(
    B: int,
    S_q: int,
    S_k: int,
    K: int,
    *,
    sink_tokens: int = 4,
    local_win: int = 256,
    span_len: int = 16,
    num_spans: int = 12,
    seed: int = 99,
) -> torch.Tensor:
    """Realistic V4.1-Flash intermediate pattern: sink + local window + random remote spans + isolated tokens.

    For K=512 (default): 4 sink + 256 local window + 12*16 remote contiguous spans + 60 random isolated
    tokens, strictly unique per row via disjoint interval bijection, sorted ascending.
    """
    isolated_total = K - sink_tokens - local_win - num_spans * span_len
    if S_k < K or isolated_total < 0 or (isolated_total % num_spans) != 0:
        return make_random_large_indices(B, S_q, S_k, K, sorted_rows=True, seed=seed)

    iso_per_seg = isolated_total // num_spans
    rem_space = S_k - sink_tokens - local_win
    seg_w = rem_space // num_spans
    if seg_w < span_len + iso_per_seg * 2:
        return make_random_large_indices(B, S_q, S_k, K, sorted_rows=True, seed=seed)

    N_q = B * S_q
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)

    # Local window start per query (sliding smoothly with q for realistic inter-query L2 locality)
    max_loc_start = max(1, S_k - local_win - sink_tokens)
    q_pos = torch.arange(N_q, dtype=torch.int64)
    loc_start = (sink_tokens + ((q_pos // 2) % max_loc_start)).view(N_q, 1)  # [N_q, 1]

    # Within each of `num_spans` disjoint macro-segments of width `seg_w`:
    #   - reserve first `span_zone` for one random contiguous `span_len`-token span
    #   - reserve remaining `iso_zone` divided into `iso_per_seg` disjoint buckets for isolated tokens
    iso_bucket = max(2, (seg_w - span_len) // (iso_per_seg * 2))
    iso_zone = iso_bucket * iso_per_seg
    span_zone = seg_w - iso_zone  # >= span_len
    seg_base = (torch.arange(num_spans, dtype=torch.int64) * seg_w).view(1, num_spans)

    span_off = torch.randint(0, span_zone - span_len + 1, (N_q, num_spans), generator=gen, dtype=torch.int64)
    span_starts = (seg_base + span_off).unsqueeze(-1)  # [N_q, num_spans, 1]
    span_idx = (span_starts + torch.arange(span_len, dtype=torch.int64).view(1, 1, span_len)).reshape(N_q, -1)

    iso_base = (seg_base + span_zone).unsqueeze(-1) + (
        torch.arange(iso_per_seg, dtype=torch.int64) * iso_bucket
    ).view(1, 1, iso_per_seg)
    iso_off = torch.randint(0, iso_bucket, (N_q, num_spans, iso_per_seg), generator=gen, dtype=torch.int64)
    iso_idx = (iso_base + iso_off).reshape(N_q, -1)

    # Bijectively map remote [0, S_k - sink - local_win) around [loc_start, loc_start + local_win)
    remote = torch.cat([span_idx, iso_idx], dim=-1) + sink_tokens
    remote = torch.where(remote >= loc_start, remote + local_win, remote)

    sink_idx = torch.arange(sink_tokens, dtype=torch.int64).view(1, sink_tokens).expand(N_q, sink_tokens)
    local_idx = loc_start + torch.arange(local_win, dtype=torch.int64).view(1, local_win)
    combined = torch.cat([sink_idx, local_idx, remote], dim=-1)
    combined = torch.sort(combined, dim=-1).values.to(torch.int32)
    return combined.view(B, S_q, K)


def build_indices_for_case(case: GeneralizeCase, K: int = 512, seed: int = 99) -> torch.Tensor:
    """Construct deterministic CPU ``[B, S_q, K]`` int32 indices for a GeneralizeCase."""
    B, S_q, S_k = case.B, case.S_q, case.S_k
    pat = case.pattern
    if pat == "all_neg1":
        return torch.full((B, S_q, K), -1, dtype=torch.int32)
    if pat == "window":
        return make_fast_large_indices(B, S_q, S_k, K, sink_tokens=case.sink_tokens, seed=seed)
    if pat == "mixed_spans":
        return make_mixed_spans_indices(B, S_q, S_k, K, sink_tokens=case.sink_tokens, seed=seed)
    if pat == "random_sorted":
        return make_random_large_indices(B, S_q, S_k, K, sorted_rows=True, seed=seed)
    if pat == "random":
        return make_random_large_indices(B, S_q, S_k, K, sorted_rows=False, seed=seed)
    if pat == "scattered":
        return make_scattered_large_indices(B, S_q, S_k, K, sink_tokens=case.sink_tokens)
    if pat == "causal_prefix":
        return make_causal_prefix_indices(B, S_q, S_k, K, sink_tokens=case.sink_tokens)
    if pat == "partial":
        idx = make_fast_large_indices(B, S_q, S_k, K, sink_tokens=case.sink_tokens, seed=seed)
        base_cnt = int(round(min(K, S_k) * case.valid_ratio))
        t_pos = torch.arange(S_q, dtype=torch.int64).view(1, S_q, 1)
        # Mild non-BK-aligned per-query length variation while honoring target valid_ratio.
        var_cnt = torch.clamp(base_cnt - (t_pos % 17) + 8, min=0, max=min(K, S_k))
        k_pos = torch.arange(K, dtype=torch.int64).view(1, 1, K)
        return torch.where(k_pos < var_cnt, idx, torch.full_like(idx, -1))
    if pat == "unsorted":
        base_cnt = max(0, min(K, S_k, int(round(min(K, S_k) * case.valid_ratio))))
        if B * S_q <= 2048:
            vc = torch.full((B, S_q), base_cnt, dtype=torch.int32)
            if S_q >= 4:
                vc[0, 0] = 0
                vc[0, 1] = min(73, S_k, K)
            idx = make_unique_topk_indices(
                B, S_q, S_k, K, valid_counts=vc, sink_tokens=case.sink_tokens, seed=seed, shuffle_invalid=True
            )
        else:
            idx = make_scattered_large_indices(B, S_q, S_k, K, sink_tokens=case.sink_tokens)
            k_pos = torch.arange(K, dtype=torch.int64).view(1, 1, K)
            idx = torch.where(k_pos < base_cnt, idx, torch.full_like(idx, -1))
            gen = torch.Generator(device="cpu")
            gen.manual_seed(seed)
            perm = torch.randperm(K, generator=gen)
            idx = idx[:, :, perm].contiguous()
        # Inject OOB sentinel on one invalid slot when present to verify upper-bound guard.
        neg_mask = idx < 0
        if neg_mask.any():
            first_neg = neg_mask.view(-1).nonzero(as_tuple=False)[0].item()
            idx.view(-1)[first_neg] = S_k + 17
        return idx
    raise ValueError(f"Unsupported pattern: {pat}")


def compute_case_roofline_metrics(
    case: GeneralizeCase,
    *,
    num_cores: int,
    bk: int,
    eff_valid_ratio: float,
    main_ms: float,
    full_ms: float,
    freq_ghz: float = 1.65,
    aic_gather: bool = False,
    coop_aic_rows: int = 32,
    aic_mad: float | None = None,
    aiv_mte2: float | None = None,
    aiv_mte3: float | None = None,
) -> dict[str, float | str]:
    """Compute unified total-time Roofline attainment, aggregate BW, MFU, and bottleneck tag."""
    H, D, K = 32, 128, 512
    N_q = case.B * case.S_q
    N_k = case.B * case.S_k
    num_k_tiles = K // bk
    half_bk = bk // 2
    rows_per_aiv = H // 2

    # Useful FLOPs (nominal 6*N_q*H*D*K across the 3 GEMMs, matching all prior benchmarks)
    total_flops = 6.0 * N_q * H * D * K
    peak_tflops = 432.0 * (num_cores / 32.0) * (freq_ghz / 1.65)
    tflops_main = total_flops / (main_ms * 1e9)
    tflops_full = total_flops / (full_ms * 1e9)
    mfu_main = 100.0 * tflops_main / peak_tflops
    mfu_full = 100.0 * tflops_full / peak_tflops

    # Working set K (bf16) + dK_fp32 (fp32) vs 128 MB L2 cache
    ws_mb = (N_k * D * (2 + 4)) / 1e6
    l2_state = "IN" if ws_mb <= 112.0 else ("EDGE" if ws_mb <= 128.0 else "SPILL")

    # Logical L2+GM R+W data traffic (bytes) reflecting actual valid indices
    rd_bytes = (
        N_q * H * D * 2
        + N_q * K * eff_valid_ratio * D * 2
        + N_q * (H * 4 + K * 4 + K * 4)
    )
    wr_bytes = (
        N_q * H * D * 2
        + N_q * K * eff_valid_ratio * D * 4
        + N_q * H * 4
    )
    agg_bw_main_gbs = (rd_bytes + wr_bytes) / (main_ms * 1e6)
    agg_bw_full_gbs = (rd_bytes + wr_bytes) / (full_ms * 1e6)

    # CANN INI PIPE_MTE3 configuration model floor on the busiest core (ub_to_l2=42, ub_to_l1=128 B/cyc)
    q_max = math.ceil(N_q / num_cores)
    tiles_max = q_max * num_k_tiles
    dk_bytes_aiv = tiles_max * half_bk * eff_valid_ratio * D * 4
    dw_bytes_aiv = q_max * rows_per_aiv * 4
    r_aiv_k = ((bk - min(coop_aic_rows, bk)) // 2) if (aic_gather and bk == 128) else (0 if aic_gather else half_bk)
    k_l1_bytes_aiv = tiles_max * r_aiv_k * D * 2
    da_l1_bytes_aiv = tiles_max * rows_per_aiv * bk * 2
    mte3_floor_ms = (
        (dk_bytes_aiv + dw_bytes_aiv) / (42.0 * freq_ghz * 1e6)
        + (k_l1_bytes_aiv + da_l1_bytes_aiv) / (128.0 * freq_ghz * 1e6)
    )

    # Unified total-time attainment (floor / total runtime)
    attain_main_pct = 100.0 * mte3_floor_ms / main_ms if main_ms > 0 else 0.0
    attain_full_pct = 100.0 * mte3_floor_ms / full_ms if full_ms > 0 else 0.0

    # Bottleneck diagnosis
    if N_q < num_cores * 4 or main_ms < 0.15:
        bottleneck = "Small-Grid/Launch"
    elif ws_mb > 128.0:
        bottleneck = "L2-Spill/HBM"
    elif eff_valid_ratio == 0.0:
        bottleneck = "Zero-Skip/Cube"
    elif aiv_mte3 is not None and aiv_mte3 >= 0.85:
        bottleneck = "L2-MTE3-bound"
    elif aiv_mte2 is not None and aiv_mte2 >= 0.85:
        bottleneck = "L2-MTE2-bound"
    elif aic_mad is not None and aic_mad >= 0.70:
        bottleneck = "Cube-bound"
    elif case.pattern in ("scattered", "random", "random_sorted") or (
        aiv_mte3 is not None and aiv_mte2 is not None and aiv_mte3 < 0.65 and aiv_mte2 < 0.65
    ):
        bottleneck = "Scalar/Scatter-DMA"
    elif attain_main_pct >= 80.0:
        bottleneck = "L2-MTE3-bound"
    else:
        bottleneck = "Mixed/Pipeline"

    return {
        "ws_mb": ws_mb,
        "l2_state": l2_state,
        "tflops_main": tflops_main,
        "tflops_full": tflops_full,
        "mfu_main": mfu_main,
        "mfu_full": mfu_full,
        "agg_bw_main_gbs": agg_bw_main_gbs,
        "agg_bw_full_gbs": agg_bw_full_gbs,
        "mte3_floor_ms": mte3_floor_ms,
        "attain_main_pct": attain_main_pct,
        "attain_full_pct": attain_full_pct,
        "bottleneck": bottleneck,
    }


def run_npu_generalization_suite(
    cases: list[GeneralizeCase],
    *,
    bk: int = 128,
    num_cores: int = 28,
    staged_pipeline: bool = True,
    interleaved_pipeline: bool = True,
    dk_l2_policy: str = "NORMAL_FV",
    k_l2_policy: str = "NORMAL_FV",
    pair_strided_dma: bool = True,
    aic_gather: bool = False,
    coop_aic_rows: int = 32,
    sorted_invalid_tail: bool = True,
    check_accuracy: bool = True,
    acc_max_nq: int = 65536,
    timing_backend: str = "auto",
    warmup: int = 3,
    repeat: int = 10,
    freq_ghz: float = 1.65,
    csv_out: str | None = None,
) -> None:
    """Run generalization accuracy + bottleneck profiling across built-in or custom cases."""
    import torch_npu  # noqa: F401
    from examples.ascend.lightning_indexer.kernel import (
        _get_compiled_kernel,
        _get_compiled_zero_kernel,
        get_compile_count,
        lightning_indexer_sparse_bwd,
        reset_compile_cache,
    )

    assert torch.npu.is_available(), "torch.npu is not available in this environment."
    H, D, K = 32, 128, 512
    reset_compile_cache()

    print(
        f"=== Lightning Indexer Sparse Backward: Generalization & Bottleneck Suite ===\n"
        f"  config : num_cores={num_cores} AIC ({num_cores * 2} AIV), BK={bk}, "
        f"staged={staged_pipeline}, interleaved={interleaved_pipeline}, aic_gather={aic_gather}, "
        f"k_l2={k_l2_policy}, dk_l2={dk_l2_policy}, freq={freq_ghz:.2f} GHz\n"
        f"  timing : backend={timing_backend} (warmup={warmup}, repeat={repeat}) | "
        f"accuracy={'ON (N_q<=' + str(acc_max_nq) + ')' if check_accuracy else 'OFF'} | cases={len(cases)}\n"
        f"  note   : Attain% = PIPE_MTE3 CANN-INI model floor (42/128 B/cyc) / TOTAL runtime (main or full)."
    )

    # Pre-allocate 192 MB L2 scrub buffer for event-mode cold-start full-op timing
    scrub_buf = torch.empty((393216, 128), dtype=torch.float32, device="npu")
    zero_scrub = _get_compiled_zero_kernel(D, num_cores)

    active_backend = timing_backend
    do_bench_fn = None
    if active_backend in ("auto", "msprof_detail"):
        try:
            from tilelang.profiler import do_bench as _do_bench

            do_bench_fn = _do_bench
        except Exception as exc:
            if active_backend == "msprof_detail":
                raise
            print(f"  [INFO] tilelang.profiler.do_bench unavailable ({exc}); falling back to event timing.")
            active_backend = "event"

    def _measure_event(fn, *, scrub_l2: bool) -> tuple[float, float, float]:
        for _ in range(warmup):
            fn()
        torch.npu.synchronize()
        times = []
        for _ in range(repeat):
            if scrub_l2:
                zero_scrub(scrub_buf)
            s = torch.npu.Event(enable_timing=True)
            e = torch.npu.Event(enable_timing=True)
            s.record()
            fn()
            e.record()
            torch.npu.synchronize()
            times.append(s.elapsed_time(e))
        return statistics.median(times), min(times), max(times)

    results: list[dict[str, object]] = []

    for idx_i, case in enumerate(cases, 1):
        B, S_q, S_k = case.B, case.S_q, case.S_k
        N_q, N_k = B * S_q, B * S_k
        torch.manual_seed(99 + idx_i)

        q_cpu = torch.randn(B, S_q, H, D, dtype=torch.bfloat16)
        k_cpu = torch.randn(B, S_k, D, dtype=torch.bfloat16)
        w_cpu = torch.randn(B, S_q, H, dtype=torch.float32)
        dI_cpu = torch.randn(B, S_q, K, dtype=torch.float32)
        idx_cpu = build_indices_for_case(case, K=K, seed=99 + idx_i)
        valid_mask = (idx_cpu >= 0) & (idx_cpu < S_k)
        eff_valid_ratio = valid_mask.float().mean().item()
        # Inject NaNs on invalid dI slots when partial/unsorted/all_neg1 to verify NaN immunity
        if eff_valid_ratio < 1.0:
            dI_cpu = torch.where(valid_mask, dI_cpu, torch.full_like(dI_cpu, float("nan")))

        q = q_cpu.to("npu")
        k = k_cpu.to("npu")
        w = w_cpu.to("npu")
        indices = idx_cpu.to("npu")
        dI = dI_cpu.to("npu")

        # 1. Accuracy check (NaN sentinel outputs + CPU FP32 analytical reference)
        acc_str = "SKIP"
        if check_accuracy and N_q <= acc_max_nq:
            dq_out = torch.full((B, S_q, H, D), float("nan"), dtype=torch.bfloat16).to("npu")
            dk_out = torch.full((B, S_k, D), float("nan"), dtype=torch.bfloat16).to("npu")
            dw_out = torch.full((B, S_q, H), float("nan"), dtype=torch.float32).to("npu")
            dk_ws = torch.full((B, S_k, D), float("nan"), dtype=torch.float32).to("npu")

            dq_res, dk_res, dw_res = lightning_indexer_sparse_bwd(
                q, k, w, indices, dI,
                scale=case.scale,
                dk_workspace=dk_ws,
                sorted_invalid_tail=sorted_invalid_tail,
                bk=bk,
                num_cores=num_cores,
                staged_pipeline=staged_pipeline,
                interleaved_pipeline=interleaved_pipeline,
                dk_l2_policy=dk_l2_policy,
                k_l2_policy=k_l2_policy,
                pair_strided_dma=pair_strided_dma,
                aic_gather=aic_gather,
                coop_aic_rows=coop_aic_rows,
                dq_out=dq_out,
                dk_out=dk_out,
                dw_out=dw_out,
            )
            torch.npu.synchronize()
            dI_ref = torch.where(valid_mask, dI_cpu, torch.zeros_like(dI_cpu))
            dq_ref, dk_ref, dw_ref = ref_lightning_indexer_sparse_bwd_analytical(
                q_cpu, k_cpu, w_cpu, idx_cpu, dI_ref, scale=case.scale, q_chunk_size=128
            )
            m_dq = compute_accuracy_metrics("dq", dq_res.to("cpu"), dq_ref)
            m_dk = compute_accuracy_metrics("dk", dk_res.to("cpu"), dk_ref)
            m_dw = compute_accuracy_metrics("dw", dw_res.to("cpu"), dw_ref)
            ok = all(
                m.passes(min_cos=SPEC_THRESHOLDS[n]["min_cos"], max_rel_l2=SPEC_THRESHOLDS[n]["max_rel_l2"])
                for n, m in (("dq", m_dq), ("dk", m_dk), ("dw", m_dw))
            )
            if eff_valid_ratio == 0.0:
                ok = ok and m_dq.max_abs_error == 0.0 and m_dk.max_abs_error == 0.0 and m_dw.max_abs_error == 0.0
            acc_str = "PASS" if ok else "FAIL"
            if not ok:
                print(
                    f"  [FAIL ACCURACY] {case.name}: "
                    f"dq(cos={m_dq.cosine_similarity:.6f}, rel={m_dq.rel_l2_error:.2e}) "
                    f"dk(cos={m_dk.cosine_similarity:.6f}, rel={m_dk.rel_l2_error:.2e}) "
                    f"dw(cos={m_dw.cosine_similarity:.6f}, rel={m_dw.rel_l2_error:.2e})"
                )
        else:
            dq_out = torch.empty((B, S_q, H, D), dtype=torch.bfloat16, device="npu")
            dk_out = torch.empty((B, S_k, D), dtype=torch.bfloat16, device="npu")
            dw_out = torch.empty((B, S_q, H), dtype=torch.float32, device="npu")
            dk_ws = torch.zeros((B, S_k, D), dtype=torch.float32).to("npu")

        # 2. Timing & Hardware Pipe Profiling (Main Kernel + Full Op)
        kern = _get_compiled_kernel(
            H, D, K, bk, num_cores, sorted_invalid_tail, 2,
            staged_pipeline, interleaved_pipeline, dk_l2_policy, k_l2_policy,
            pair_strided_dma, aic_gather, coop_aic_rows,
        )
        qf, kf, wf, ixf, dif = q.view(N_q, H, D), k.view(N_k, D), w.view(N_q, H), indices.view(N_q, K), dI.view(N_q, K)
        dqf, dkwsf, dwf = dq_out.view(N_q, H, D), dk_ws.view(N_k, D), dw_out.view(N_q, H)

        def _run_main() -> None:
            kern(qf, kf, wf, ixf, dif, dqf, dkwsf, dwf, int(S_q), int(S_k), float(case.scale))

        def _run_full() -> None:
            lightning_indexer_sparse_bwd(
                q, k, w, indices, dI,
                scale=case.scale,
                dk_workspace=dk_ws,
                sorted_invalid_tail=sorted_invalid_tail,
                bk=bk,
                num_cores=num_cores,
                staged_pipeline=staged_pipeline,
                interleaved_pipeline=interleaved_pipeline,
                dk_l2_policy=dk_l2_policy,
                k_l2_policy=k_l2_policy,
                pair_strided_dma=pair_strided_dma,
                aic_gather=aic_gather,
                coop_aic_rows=coop_aic_rows,
                dq_out=dq_out,
                dk_out=dk_out,
                dw_out=dw_out,
            )

        # Ensure compiled once and verify zero dynamic-shape recompile!
        _run_full()
        torch.npu.synchronize()
        compile_cnt = get_compile_count()
        assert compile_cnt == 1, f"Unexpected recompile at {case.name}: compile_count={compile_cnt}"

        aic_mad = aic_fix = aiv_vec = aiv_mte2 = aiv_mte3 = None
        if active_backend in ("auto", "msprof_detail") and do_bench_fn is not None:
            try:
                p_main = do_bench_fn(
                    _run_main,
                    backend="msprof_detail",
                    _n_warmup=warmup,
                    _n_repeat=repeat,
                    early_stop_baseline=None,
                )
                p_full = do_bench_fn(
                    _run_full,
                    backend="msprof_detail",
                    _n_warmup=warmup,
                    _n_repeat=repeat,
                    early_stop_baseline=None,
                )
                main_ms = p_main.dur_ns / 1e6
                full_ms = p_full.dur_ns / 1e6
                aic_mad = p_main.aic_mad
                aic_fix = p_main.aic_fixpipe
                aiv_vec = p_main.aiv_vec
                aiv_mte2 = p_main.aiv_mte2
                aiv_mte3 = p_main.aiv_mte3
            except RuntimeError as exc:
                if active_backend == "msprof_detail":
                    raise
                print(f"  [INFO] msprof_detail failed ({exc}); switching remaining cases to L2-scrubbed event timing.")
                active_backend = "event"
                main_ms, _, _ = _measure_event(_run_main, scrub_l2=False)
                full_ms, _, _ = _measure_event(_run_full, scrub_l2=True)
        else:
            main_ms, _, _ = _measure_event(_run_main, scrub_l2=False)
            full_ms, _, _ = _measure_event(_run_full, scrub_l2=True)

        rf = compute_case_roofline_metrics(
            case,
            num_cores=num_cores,
            bk=bk,
            eff_valid_ratio=eff_valid_ratio,
            main_ms=main_ms,
            full_ms=full_ms,
            freq_ghz=freq_ghz,
            aic_gather=aic_gather,
            coop_aic_rows=coop_aic_rows,
            aic_mad=aic_mad,
            aiv_mte2=aiv_mte2,
            aiv_mte3=aiv_mte3,
        )

        row = {
            "name": case.name,
            "B": B,
            "S_q": S_q,
            "S_k": S_k,
            "pattern": case.pattern,
            "sink": case.sink_tokens,
            "valid_pct": 100.0 * eff_valid_ratio,
            "acc": acc_str,
            "main_ms": main_ms,
            "full_ms": full_ms,
            "mte3_floor_ms": rf["mte3_floor_ms"],
            "attain_main_pct": rf["attain_main_pct"],
            "attain_full_pct": rf["attain_full_pct"],
            "tflops_main": rf["tflops_main"],
            "mfu_main": rf["mfu_main"],
            "mfu_full": rf["mfu_full"],
            "ws_mb": rf["ws_mb"],
            "l2_state": rf["l2_state"],
            "agg_bw_main_gbs": rf["agg_bw_main_gbs"],
            "aic_mad": aic_mad,
            "aic_fix": aic_fix,
            "aiv_vec": aiv_vec,
            "aiv_mte2": aiv_mte2,
            "aiv_mte3": aiv_mte3,
            "bottleneck": rf["bottleneck"],
        }
        results.append(row)

        pipe_str = (
            f"AIC(MAD={aic_mad:4.1%},FIX={aic_fix:4.1%}) AIV(VEC={aiv_vec:4.1%},M2={aiv_mte2:4.1%},M3={aiv_mte3:4.1%})"
            if aiv_mte3 is not None
            else "pipes=n/a(event)"
        )
        print(
            f"[{idx_i:2d}/{len(cases)}] {case.name:24s} ({B}x{S_q}x{S_k} {case.pattern:13s} val={100*eff_valid_ratio:5.1f}%) "
            f"| acc={acc_str:4s} | main={main_ms:6.3f}ms full={full_ms:6.3f}ms "
            f"| MFU={rf['mfu_main']:5.1f}%/{rf['mfu_full']:5.1f}% "
            f"| Attain={rf['attain_main_pct']:5.1f}%/{rf['attain_full_pct']:5.1f}% (flr={rf['mte3_floor_ms']:.3f}ms) "
            f"| BW={rf['agg_bw_main_gbs']/1000:4.2f}TB/s WS={rf['ws_mb']:5.1f}MB({rf['l2_state']}) "
            f"| {pipe_str} | {rf['bottleneck']}",
            flush=True,
        )

        # Free NPU tensors promptly so large S_k cases (e.g. 192K) do not accumulate memory
        del q, k, w, indices, dI, dq_out, dk_out, dw_out, dk_ws
        torch.npu.empty_cache()

    # Print compact aligned summary table
    print("\n" + "=" * 146)
    print(
        f"{'Case':24s} {'Shape(B,Sq,Sk)':17s} {'Acc':4s} {'Main(ms)':>8s} {'Full(ms)':>8s} "
        f"{'Flr(ms)':>7s} {'Att(M/F)':>11s} {'MFU(M/F)':>11s} {'BW(TB/s)':>8s} {'WS(MB)':>9s} "
        f"{'M2/M3/VEC':>14s} {'Bottleneck':18s}"
    )
    print("-" * 146)
    n_fail = 0
    for r in results:
        if r["acc"] == "FAIL":
            n_fail += 1
        shp = f"{r['B']},{r['S_q']},{r['S_k']}"
        att = f"{r['attain_main_pct']:4.1f}/{r['attain_full_pct']:4.1f}%"
        mfu = f"{r['mfu_main']:4.1f}/{r['mfu_full']:4.1f}%"
        ws = f"{r['ws_mb']:5.1f}({r['l2_state'][0]})"
        pipes = (
            f"{100*r['aiv_mte2']:4.1f}/{100*r['aiv_mte3']:4.1f}/{100*r['aiv_vec']:4.1f}"
            if r["aiv_mte3"] is not None
            else "      n/a     "
        )
        print(
            f"{str(r['name']):24s} {shp:17s} {str(r['acc']):4s} {r['main_ms']:8.3f} {r['full_ms']:8.3f} "
            f"{r['mte3_floor_ms']:7.3f} {att:>11s} {mfu:>11s} {r['agg_bw_main_gbs']/1000:8.2f} {ws:>9s} "
            f"{pipes:>14s} {str(r['bottleneck']):18s}"
        )
    print("=" * 146)
    print(f"Summary: total={len(results)}, compile_count={get_compile_count()} (zero dynamic recompile), accuracy_failures={n_fail}")

    if csv_out:
        out_p = Path(csv_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        with out_p.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
            writer.writeheader()
            writer.writerows(results)
        print(f"Saved CSV report to: {out_p}")

    assert n_fail == 0, f"{n_fail} generalization case(s) failed accuracy checks!"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode",
        choices=("cpu-ref", "compile", "npu", "profile", "generalize"),
        default="cpu-ref",
        help=(
            "Execution mode: cpu-ref (no NPU), compile (CANN .o + CCE audit), "
            "npu (full Ascend 950 accuracy), profile (single-config NPU launch only for msprof op), "
            "generalize (built-in or custom --case accuracy + bottleneck profiling suite)"
        ),
    )
    parser.add_argument("--bk", type=int, choices=(64, 128), default=128, help="K-tile size for NPU/profile/generalize mode")
    parser.add_argument(
        "--num-cores",
        type=int,
        default=32,
        help="AI Core count (32=acceptance standard, 28=28-AIC SKU, 36=full 950DT)",
    )
    parser.add_argument(
        "--compile-cores",
        type=int,
        nargs="+",
        default=[28, 32, 36],
        help="Core counts to compile and audit in --mode compile",
    )
    parser.add_argument(
        "--staged-pipeline",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable cross-iteration pipeline overlap",
    )
    parser.add_argument(
        "--interleaved-pipeline",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable V5 5-stage cross-query flattened pipeline with SIMD contiguity analyzer",
    )
    parser.add_argument("--dk-l2-policy", type=str, default="NORMAL_FV", help="L2 store policy for dK_fp32 atomic scatter")
    parser.add_argument("--k-l2-policy", type=str, default="NORMAL_FV", help="L2 load policy for K gather")
    parser.add_argument(
        "--pair-strided-dma",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable V6 pair-sorted 2-row strided DMA (halves MTE2/MTE3 commands on random/scattered indices)",
    )
    parser.add_argument(
        "--aic-gather",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Enable V9 3-way cooperative AIC+AIV K-gather pipeline (with AIC DCache preload)",
    )
    parser.add_argument(
        "--coop-aic-rows",
        type=int,
        choices=(32, 64, 128),
        default=32,
        help="Rows per BK=128 tile gathered directly by AIC when --aic-gather is enabled (32=32+48+48, 64=64+32+32, 128=AIC-only)",
    )
    parser.add_argument(
        "--sorted-invalid-tail",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable sorted invalid-tail early exit (effective in --no-staged-pipeline mode)",
    )
    parser.add_argument("--skip-large", action="store_true", help="Skip 32K/16K case in NPU mode")
    parser.add_argument("--bench", action="store_true", help="Run AB/BA latency + msprof benchmark after NPU accuracy")
    parser.add_argument("--dump-source", type=str, default=None, help="Directory to save generated CCE sources in compile mode")
    # Profile-only options (for msprof op capture)
    parser.add_argument("--batch-size", type=int, default=1, help="Batch size B for --mode profile")
    parser.add_argument("--seq-q", type=int, default=32768, help="Query length S_q for --mode profile")
    parser.add_argument("--seq-k", type=int, default=16384, help="Key length S_k for --mode profile")
    parser.add_argument("--sink-tokens", type=int, default=4, help="Shared sink tokens per query for --mode profile")
    parser.add_argument(
        "--index-pattern",
        choices=("window", "mixed_spans", "random_sorted", "random", "scattered"),
        default="window",
        help="Index distribution for --mode profile: window, mixed_spans, random_sorted, random, or scattered",
    )
    parser.add_argument("--warmup", type=int, default=None, help="Warmup launches (default: 0 in profile, 3 in generalize)")
    parser.add_argument("--repeat", type=int, default=None, help="Measured launches (default: 1 in profile, 10 in generalize)")
    parser.add_argument(
        "--only-main-kernel",
        action="store_true",
        help="In --mode profile, launch ONLY the core Cube+Vector kernel (skip zero_fp32 and cast_fp32_to_bf16)",
    )
    # Generalization suite options (--mode generalize)
    parser.add_argument(
        "--suite",
        choices=("all", "quick"),
        default="all",
        help="Built-in case set for --mode generalize when no --case is given (default: all 13 cases)",
    )
    parser.add_argument(
        "--case",
        action="append",
        default=None,
        metavar="[NAME:]B,Sq,Sk[,pat[,sink[,scale[,val_ratio]]]]",
        help=(
            "Repeatable custom case for --mode generalize. Patterns: "
            + "/".join(VALID_GEN_PATTERNS)
            + ". Example: --case 2,8192,16384,window,4 --case spill:1,16384,196608,window,4"
        ),
    )
    parser.add_argument(
        "--include-builtin",
        action="store_true",
        help="Also run the built-in --suite cases when custom --case entries are specified",
    )
    parser.add_argument(
        "--check-accuracy",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Verify dq/dk/dw accuracy against CPU FP32 reference in --mode generalize (default: True)",
    )
    parser.add_argument(
        "--acc-max-nq",
        type=int,
        default=65536,
        help="Skip CPU reference accuracy check for cases with B*S_q > acc_max_nq (default: 65536)",
    )
    parser.add_argument(
        "--timing-backend",
        choices=("auto", "msprof_detail", "event"),
        default="auto",
        help="Timing backend for --mode generalize: auto (msprof_detail with event fallback), msprof_detail, or event",
    )
    parser.add_argument(
        "--freq-ghz",
        type=float,
        default=1.65,
        help="AIC/AIV clock frequency in GHz for Roofline/MFU model calculation (default: 1.65; use 1.80 for 36-AIC 1.8GHz SKU)",
    )
    parser.add_argument(
        "--csv-out",
        type=str,
        default=None,
        help="Optional output CSV path to save per-case generalization metrics",
    )
    args = parser.parse_args()

    if args.mode == "cpu-ref":
        run_cpu_reference_checks()
    elif args.mode == "compile":
        run_compile_checks(
            num_cores_list=tuple(args.compile_cores),
            staged_pipeline=args.staged_pipeline,
            interleaved_pipeline=args.interleaved_pipeline,
            aic_gather=args.aic_gather,
            dump_source_dir=args.dump_source,
        )
    elif args.mode == "npu":
        run_npu_verification(
            bk=args.bk,
            num_cores=args.num_cores,
            staged_pipeline=args.staged_pipeline,
            interleaved_pipeline=args.interleaved_pipeline,
            dk_l2_policy=args.dk_l2_policy,
            k_l2_policy=args.k_l2_policy,
            aic_gather=args.aic_gather,
            include_large=not args.skip_large,
            bench=args.bench,
        )
    elif args.mode == "profile":
        run_npu_profile_only(
            bk=args.bk,
            num_cores=args.num_cores,
            staged_pipeline=args.staged_pipeline,
            interleaved_pipeline=args.interleaved_pipeline,
            dk_l2_policy=args.dk_l2_policy,
            k_l2_policy=args.k_l2_policy,
            pair_strided_dma=args.pair_strided_dma,
            aic_gather=args.aic_gather,
            coop_aic_rows=args.coop_aic_rows,
            sorted_invalid_tail=args.sorted_invalid_tail,
            batch_size=args.batch_size,
            seq_q=args.seq_q,
            seq_k=args.seq_k,
            sink_tokens=args.sink_tokens,
            index_pattern=args.index_pattern,
            warmup=0 if args.warmup is None else args.warmup,
            repeat=1 if args.repeat is None else args.repeat,
            only_main_kernel=args.only_main_kernel,
        )
    elif args.mode == "generalize":
        cases_to_run: list[GeneralizeCase] = []
        if not args.case or args.include_builtin:
            if args.suite == "quick":
                cases_to_run.extend(c for c in DEFAULT_GENERALIZE_CASES if c.name in QUICK_GENERALIZE_NAMES)
            else:
                cases_to_run.extend(DEFAULT_GENERALIZE_CASES)
        if args.case:
            cases_to_run.extend(parse_custom_case(spec) for spec in args.case)
        run_npu_generalization_suite(
            cases_to_run,
            bk=args.bk,
            num_cores=args.num_cores,
            staged_pipeline=args.staged_pipeline,
            interleaved_pipeline=args.interleaved_pipeline,
            dk_l2_policy=args.dk_l2_policy,
            k_l2_policy=args.k_l2_policy,
            pair_strided_dma=args.pair_strided_dma,
            aic_gather=args.aic_gather,
            coop_aic_rows=args.coop_aic_rows,
            sorted_invalid_tail=args.sorted_invalid_tail,
            check_accuracy=args.check_accuracy,
            acc_max_nq=args.acc_max_nq,
            timing_backend=args.timing_backend,
            warmup=3 if args.warmup is None else args.warmup,
            repeat=10 if args.repeat is None else args.repeat,
            freq_ghz=args.freq_ghz,
            csv_out=args.csv_out,
        )


if __name__ == "__main__":
    main()
