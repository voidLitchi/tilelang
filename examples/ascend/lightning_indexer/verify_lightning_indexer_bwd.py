"""Acceptance self-test, arbitrary-shape generalization, and informational perf suite
for DeepSeek-V4.1-Flash Lightning Indexer Sparse Backward on Ascend 950.

This standalone validation script builds on top of the PR package and cleanly separates:
  1. Correctness & boundary self-tests (``--mode cpu-ref``, ``--mode compile``,
     ``--mode self-test``): strict numerical & contract checks with zero timing noise.
  2. Realistic Top-K generalization & informational performance showcase
     (``--mode generalize``): built-in DeepSeek-V4.1-Flash Top-K workloads plus
     repeatable ``--case`` CLI for arbitrary ``(B, S_q, S_k, pattern, ...)`` sweeps.
     Use ``--check-only`` to run fast pure-accuracy generalization sweeps without timing.

All NPU inputs and NaN output sentinels are constructed on CPU and transferred via
``.to("npu")`` (pure H2D ``aclrtMemcpy``) so the script works cleanly even on
toolkit-only CANN installs without optional ``aclnn`` OPP kernels.

Usage examples
--------------
1. CPU reference & FP64 gradcheck (no NPU required):
   ``python3 examples/ascend/lightning_indexer/verify_lightning_indexer_bwd.py --mode cpu-ref``

2. Offline multi-SKU CANN compilation & CCE audit (no NPU required):
   ``TORCH_DEVICE_BACKEND_AUTOLOAD=0 python3 examples/ascend/lightning_indexer/verify_lightning_indexer_bwd.py --mode compile --compile-cores 28 32 36``

3. Built-in correctness & boundary self-test on Ascend NPU (accuracy only, no timing):
   ``python3 examples/ascend/lightning_indexer/verify_lightning_indexer_bwd.py --mode self-test --num-cores 32``

4. Built-in realistic Top-K generalization & informational performance showcase:
   ``python3 examples/ascend/lightning_indexer/verify_lightning_indexer_bwd.py --mode generalize --num-cores 32 --suite default --csv-out li_bwd_gen.csv``

5. Arbitrary custom shape generalization accuracy sweep (zero timing overhead):
   ``python3 examples/ascend/lightning_indexer/verify_lightning_indexer_bwd.py --mode generalize --num-cores 32 --check-only --case b8_asym:8,2048,8192,random_sorted --case causal_nonaligned:1,8193,8193,causal_random_sorted --case l2_spill_256k:1,16384,262144,random_sorted --case edge_short:2,256,64,causal_random_sorted``
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
import math
from pathlib import Path
import statistics

import torch

from examples.ascend.lightning_indexer.kernel import (
    STATIC_D,
    STATIC_H,
    STATIC_K,
    SUPPORTED_NUM_CORES,
    build_cast_fp32_to_bf16_kernel,
    build_lightning_indexer_sparse_bwd_kernel,
    build_zero_fp32_kernel,
)
from examples.ascend.lightning_indexer.reference import (
    SPEC_THRESHOLDS,
    compute_accuracy_metrics,
    make_causal_random_indices,
    make_random_indices,
    make_topk_realistic_indices,
    make_unique_topk_indices,
    ref_lightning_indexer_sparse_bwd,
    ref_lightning_indexer_sparse_bwd_analytical,
    ref_lightning_indexer_sparse_fwd,
)

# ---------------------------------------------------------------------------
# Additional Diagnostic Index Patterns (Custom CLI Support)
# ---------------------------------------------------------------------------

VALID_GEN_PATTERNS = (
    "random_sorted",
    "causal_random_sorted",
    "random",
    "topk_realistic",
    "partial",
    "unsorted",
    "all_neg1",
    "window",
)


def _make_window_indices(B: int, S_q: int, S_k: int, K: int, *, sink_tokens: int = 4) -> torch.Tensor:
    """Contiguous sliding-window indices (diagnostic roofline reference only)."""
    valid_k = min(K, S_k)
    indices = torch.full((B, S_q, K), -1, dtype=torch.int32)
    if valid_k == 0:
        return indices
    q_pos = torch.arange(S_q, dtype=torch.int64).view(1, S_q, 1)
    b_off = (torch.arange(B, dtype=torch.int64) * 131).view(B, 1, 1)
    if sink_tokens > 0 and S_k > sink_tokens and valid_k > sink_tokens:
        non_sink_sk = S_k - sink_tokens
        rem_k = valid_k - sink_tokens
        rem_pos = torch.arange(rem_k, dtype=torch.int64).view(1, 1, rem_k)
        tail = sink_tokens + (((q_pos // 2) + b_off + rem_pos) % non_sink_sk)
        indices[:, :, :sink_tokens] = torch.arange(sink_tokens, dtype=torch.int32).view(1, 1, sink_tokens)
        indices[:, :, sink_tokens:valid_k] = tail.to(torch.int32)
    else:
        k_pos = torch.arange(valid_k, dtype=torch.int64).view(1, 1, valid_k)
        indices[:, :, :valid_k] = (((q_pos // 2) + b_off + k_pos) % S_k).to(torch.int32)
    return indices


@dataclass(frozen=True)
class GeneralizeCase:
    """Single generalization accuracy & optional informational timing case."""

    name: str
    B: int
    S_q: int
    S_k: int
    pattern: str = "random_sorted"
    sink_tokens: int = 0
    scale: float = 1.0 / math.sqrt(STATIC_D)
    valid_ratio: float = 1.0


# Built-in realistic DeepSeek-V4.1-Flash Top-K showcase cases (no noisy boundary traps)
DEFAULT_GENERALIZE_CASES: tuple[GeneralizeCase, ...] = (
    GeneralizeCase("cp_32k_16k_random_sorted", 1, 32768, 16384, "random_sorted", 0),
    GeneralizeCase("cp_32k_16k_random", 1, 32768, 16384, "random", 0),
    GeneralizeCase("cp_32k_16k_topk_realistic", 1, 32768, 16384, "topk_realistic", 4),
    GeneralizeCase("causal_prefill_16k", 1, 16384, 16384, "causal_random_sorted", 0),
    GeneralizeCase("long_ctx_64k_32k", 1, 65536, 32768, "random_sorted", 0),
    GeneralizeCase("l2_spill_16k_192k", 1, 16384, 196608, "random_sorted", 0),
    GeneralizeCase("batched_b4_4k_8k", 4, 4096, 8192, "random_sorted", 0),
)

QUICK_GENERALIZE_NAMES = {
    "cp_32k_16k_random_sorted",
    "cp_32k_16k_topk_realistic",
    "causal_prefill_16k",
    "l2_spill_16k_192k",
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
    B, S_q, S_k = int(parts[0]), int(parts[1]), int(parts[2])
    pattern = parts[3] if len(parts) >= 4 else "random_sorted"
    default_sink = 4 if pattern in ("topk_realistic", "window") else 0
    sink = int(parts[4]) if len(parts) >= 5 else default_sink
    scale = float(parts[5]) if len(parts) >= 6 else (1.0 / math.sqrt(STATIC_D))
    valid_ratio = float(parts[6]) if len(parts) >= 7 else (0.0 if pattern == "all_neg1" else 1.0)

    if B <= 0 or S_q <= 0 or S_k <= 0:
        raise ValueError(f"Case {spec!r}: B, S_q, S_k must all be positive, got {(B, S_q, S_k)}")
    if pattern not in VALID_GEN_PATTERNS:
        raise ValueError(f"Case {spec!r}: pattern {pattern!r} must be one of {VALID_GEN_PATTERNS}")
    if sink < 0:
        raise ValueError(f"Case {spec!r}: sink_tokens must be >= 0, got {sink}")
    if not (0.0 <= valid_ratio <= 1.0):
        raise ValueError(f"Case {spec!r}: valid_ratio must be in [0, 1], got {valid_ratio}")

    name = explicit_name or f"custom_b{B}_q{S_q}_k{S_k}_{pattern}"
    return GeneralizeCase(name, B, S_q, S_k, pattern, sink, scale, valid_ratio)


def build_indices_for_case(case: GeneralizeCase, K: int = STATIC_K, seed: int = 99) -> torch.Tensor:
    """Construct deterministic CPU ``[B, S_q, K]`` int32 indices for a GeneralizeCase."""
    B, S_q, S_k = case.B, case.S_q, case.S_k
    pat = case.pattern
    if pat == "random_sorted":
        return make_random_indices(B, S_q, S_k, K, sorted_rows=True, sink_tokens=case.sink_tokens, seed=seed)
    if pat == "causal_random_sorted":
        return make_causal_random_indices(B, S_q, S_k, K, sorted_rows=True, sink_tokens=case.sink_tokens, seed=seed)
    if pat == "random":
        return make_random_indices(B, S_q, S_k, K, sorted_rows=False, sink_tokens=case.sink_tokens, seed=seed)
    if pat == "topk_realistic":
        return make_topk_realistic_indices(B, S_q, S_k, K, sink_tokens=case.sink_tokens, seed=seed)
    if pat == "window":
        return _make_window_indices(B, S_q, S_k, K, sink_tokens=case.sink_tokens)
    if pat == "all_neg1":
        return torch.full((B, S_q, K), -1, dtype=torch.int32)
    if pat == "partial":
        idx = make_random_indices(B, S_q, S_k, K, sorted_rows=True, sink_tokens=case.sink_tokens, seed=seed)
        base_cnt = int(round(min(K, S_k) * case.valid_ratio))
        t_pos = torch.arange(S_q, dtype=torch.int64).view(1, S_q, 1)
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
            idx = make_random_indices(B, S_q, S_k, K, sorted_rows=False, sink_tokens=case.sink_tokens, seed=seed)
            k_pos = torch.arange(K, dtype=torch.int64).view(1, 1, K)
            idx = torch.where(k_pos < base_cnt, idx, torch.full_like(idx, -1))
            gen = torch.Generator(device="cpu")
            gen.manual_seed(seed)
            perm = torch.randperm(K, generator=gen)
            idx = idx[:, :, perm].contiguous()
        neg_mask = idx < 0
        if neg_mask.any():
            first_neg = neg_mask.view(-1).nonzero(as_tuple=False)[0].item()
            idx.view(-1)[first_neg] = S_k + 17
        return idx
    raise ValueError(f"Unsupported pattern: {pat}")


# ---------------------------------------------------------------------------
# Mode 1: CPU Reference & FP64 Gradcheck
# ---------------------------------------------------------------------------

def run_cpu_reference_checks() -> None:
    """Validate PyTorch Autograd reference, analytical reference, and FP64 gradcheck on CPU."""
    print("=== [1/2] FP64 torch.autograd.gradcheck on ref_lightning_indexer_sparse_fwd ===")
    torch.manual_seed(1234)
    B, S_q, S_k, H, D = 2, 4, 6, 3, 5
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
    assert torch.autograd.gradcheck(
        lambda q_, k_, w_: ref_lightning_indexer_sparse_fwd(q_, k_, w_, indices, scale=scale),
        (q64, k64, w64),
        eps=1e-6,
        atol=1e-5,
        rtol=1e-4,
    )
    print("  PASS: FP64 gradcheck passed across valid, all-(-1), scattered -1, OOB, and sink-overlap rows.")

    print("=== [2/2] Cross-check Autograd FP32 ref vs Analytical FP32 ref across edge cases ===")
    cases = [
        ("causal_random_sorted", dict(B=2, S_q=16, S_k=640, scale=1.0 / math.sqrt(STATIC_D))),
        ("short_sk_lt_k", dict(B=1, S_q=12, S_k=128, scale=1.0)),
        ("all_invalid_and_partial_73", dict(B=1, S_q=8, S_k=300, scale=0.125)),
        ("sink_tokens", dict(B=1, S_q=16, S_k=600, scale=1.0)),
        ("all_negative_dot", dict(B=1, S_q=8, S_k=600, scale=1.0)),
    ]
    for name, cfg in cases:
        torch.manual_seed(100)
        B, S_q, S_k, scale = cfg["B"], cfg["S_q"], cfg["S_k"], cfg["scale"]
        q = torch.randn(B, S_q, STATIC_H, STATIC_D, dtype=torch.bfloat16)
        k = torch.randn(B, S_k, STATIC_D, dtype=torch.bfloat16)
        w = torch.randn(B, S_q, STATIC_H, dtype=torch.float32)
        dI = torch.randn(B, S_q, STATIC_K, dtype=torch.float32)

        if name == "all_invalid_and_partial_73":
            vc = torch.tensor([[0, 73, 1, 64, 65, 128, 129, 0]], dtype=torch.int32)
            idx = make_unique_topk_indices(B, S_q, S_k, STATIC_K, valid_counts=vc, seed=7)
            dI = torch.where(idx < 0, torch.full_like(dI, float("nan")), dI)
        elif name == "sink_tokens":
            idx = make_causal_random_indices(B, S_q, S_k, STATIC_K, sink_tokens=4, seed=9)
        elif name == "all_negative_dot":
            q = torch.abs(q) + 0.5
            k = -(torch.abs(k) + 0.5)
            idx = make_random_indices(B, S_q, S_k, STATIC_K, seed=11)
        elif name == "causal_random_sorted":
            idx = make_causal_random_indices(B, S_q, S_k, STATIC_K, seed=42)
        else:
            idx = make_random_indices(B, S_q, S_k, STATIC_K, seed=42)

        dI_clean = torch.where((idx >= 0) & (idx < S_k), dI, torch.zeros_like(dI))
        dq_auto, dk_auto, dw_auto = ref_lightning_indexer_sparse_bwd(q, k, w, idx, dI_clean, scale=scale, q_chunk_size=4)
        dq_ana, dk_ana, dw_ana = ref_lightning_indexer_sparse_bwd_analytical(q, k, w, idx, dI_clean, scale=scale, q_chunk_size=4)
        for tname, a, b in (("dq", dq_auto, dq_ana), ("dk", dk_auto, dk_ana), ("dw", dw_auto, dw_ana)):
            m = compute_accuracy_metrics(tname, a, b)
            assert not m.has_nan and not m.has_inf and m.max_abs_error < 1e-4 and m.rel_l2_error < 1e-5, (
                f"Reference mismatch on {name}/{tname}: {m}"
            )
        print(f"  PASS {name:28s}: Autograd FP32 == Analytical FP32")


# ---------------------------------------------------------------------------
# Mode 2: Offline Ascend Compilation & CCE Hygiene Audit
# ---------------------------------------------------------------------------

def run_compile_checks(
    *,
    num_cores_list: tuple[int, ...] = SUPPORTED_NUM_CORES,
    dump_dir: str | None = None,
) -> None:
    """Compile the cooperative-gather kernel and auxiliary SIMD kernels across SKU core counts."""
    import tilelang

    out_dir = Path(dump_dir) if dump_dir else None
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)

    for nc in num_cores_list:
        for aux_name, aux_prim in (
            (f"zero_fp32_c{nc}", build_zero_fp32_kernel(D=STATIC_D, num_cores=nc)),
            (f"cast_fp32_to_bf16_c{nc}", build_cast_fp32_to_bf16_kernel(D=STATIC_D, num_cores=nc)),
        ):
            aux_src = tilelang.compile(aux_prim, target="ascend", out_idx=[]).get_kernel_source()
            assert aux_src and "__simt__" not in aux_src and "asc_syncthreads" not in aux_src
            print(f"  PASS aux {aux_name}: compiled cleanly ({len(aux_src)} chars, pure SIMD)")

        label = f"c{nc}_v9_coop"
        print(f"=== Compiling Ascend kernel: {label} (num_cores={nc}) ===")
        prim = build_lightning_indexer_sparse_bwd_kernel(STATIC_H, STATIC_D, STATIC_K, num_cores=nc)
        src = tilelang.compile(prim, target="ascend", out_idx=[]).get_kernel_source()
        assert src and len(src) > 100
        assert "__simt__" not in src and "asc_syncthreads" not in src, f"{label}: unexpected SIMT codegen!"
        assert "asc_lock" not in src, f"{label}: unexpected asc_lock flag spill!"
        mte3_syncs = src.count("asc_sync_pipe(PIPE_MTE3)")
        assert mte3_syncs <= 2, f"{label}: unexpected serialized PIPE_MTE3 barriers ({mte3_syncs} > 2)!"
        assert "asc_set_atomic_add_float" in src and "asc_set_atomic_none" in src
        assert "vcadd" in src and "vcvt" in src and "vsstb" in src and "asc_datacache_preload" in src
        assert "(0 <= a0) && (a0 < S_k_val)" in src and "(0 <= a1) && (a1 < S_k_val)" in src

        if out_dir is not None:
            path = out_dir / f"lightning_indexer_sparse_bwd_{label}.cpp"
            path.write_text(src, encoding="utf-8")
            print(f"  Dumped source -> {path} ({len(src)} bytes)")
        print(
            f"  PASS: {label} compiled cleanly ({len(src)} chars, zero SIMT, asc_lock=0, mte3_sync={mte3_syncs})"
        )


# ---------------------------------------------------------------------------
# Mode 3: Tier 1 Built-in Correctness & Boundary Self-Test (Accuracy Only)
# ---------------------------------------------------------------------------

def _check_case_npu(
    case_name: str,
    q_cpu: torch.Tensor,
    k_cpu: torch.Tensor,
    w_cpu: torch.Tensor,
    idx_cpu: torch.Tensor,
    dI_cpu: torch.Tensor,
    *,
    scale: float = 1.0,
    num_cores: int = 32,
    use_analytical_ref: bool = False,
    expect_all_zero: bool = False,
    zero_query_rows: list[tuple[int, int]] | None = None,
) -> dict[str, tuple[float, float, float]]:
    from examples.ascend.lightning_indexer.kernel import lightning_indexer_sparse_bwd

    B, S_q, H, D = q_cpu.shape
    S_k = k_cpu.shape[1]
    print(f"\n=== [Self-Test: {case_name}] B={B}, S_q={S_q}, S_k={S_k}, scale={scale:.4g} ===")

    q_npu = q_cpu.to("npu")
    k_npu = k_cpu.to("npu")
    w_npu = w_cpu.to("npu")
    idx_npu = idx_cpu.to("npu")
    dI_npu = dI_cpu.to("npu")

    dq_out = torch.full((B, S_q, H, D), float("nan"), dtype=torch.bfloat16).to("npu")
    dk_out = torch.full((B, S_k, D), float("nan"), dtype=torch.bfloat16).to("npu")
    dw_out = torch.full((B, S_q, H), float("nan"), dtype=torch.float32).to("npu")

    dq_npu, dk_npu, dw_npu = lightning_indexer_sparse_bwd(
        q_npu, k_npu, w_npu, idx_npu, dI_npu,
        scale=scale,
        num_cores=num_cores,
        dq_out=dq_out,
        dk_out=dk_out,
        dw_out=dw_out,
    )
    torch.npu.synchronize()

    assert torch.equal(idx_npu.to("cpu"), idx_cpu), f"{case_name}: kernel mutated input indices!"
    assert torch.equal(torch.isnan(dI_npu.to("cpu")), torch.isnan(dI_cpu)), f"{case_name}: kernel mutated input dI!"

    dq_act, dk_act, dw_act = dq_npu.to("cpu"), dk_npu.to("cpu"), dw_npu.to("cpu")

    valid_mask = (idx_cpu >= 0) & (idx_cpu < S_k)
    dI_ref_in = torch.where(valid_mask, dI_cpu, torch.zeros_like(dI_cpu))
    ref_fn = ref_lightning_indexer_sparse_bwd_analytical if use_analytical_ref else ref_lightning_indexer_sparse_bwd
    dq_ref, dk_ref, dw_ref = ref_fn(q_cpu, k_cpu, w_cpu, idx_cpu, dI_ref_in, scale=scale)

    summary = {}
    for name, act, ref in (("dq", dq_act, dq_ref), ("dk", dk_act, dk_ref), ("dw", dw_act, dw_ref)):
        m = compute_accuracy_metrics(name, act, ref)
        thr = SPEC_THRESHOLDS[name]
        ok = m.passes(min_cos=thr["min_cos"], max_rel_l2=thr["max_rel_l2"])
        print(
            f"  {name:3s} ({m.dtype:14s}): cos={m.cosine_similarity:.6f} "
            f"rel_l2={m.rel_l2_error:.4e} p999={m.p999_abs_error:.4e} "
            f"max_abs={m.max_abs_error:.4e} -> {'PASS' if ok else 'FAIL'}"
        )
        assert ok, f"{case_name}/{name} failed accuracy threshold: {m}"
        if expect_all_zero:
            assert m.max_abs_error == 0.0, f"{case_name}/{name} expected strict all-zero, got {m.max_abs_error}"
        summary[name] = (m.cosine_similarity, m.rel_l2_error, m.max_abs_error)

    if zero_query_rows:
        for b, t in zero_query_rows:
            assert dq_act[b, t].float().abs().max().item() == 0.0, f"{case_name}: non-zero dq at all-(-1) row ({b},{t})"
            assert dw_act[b, t].float().abs().max().item() == 0.0, f"{case_name}: non-zero dw at all-(-1) row ({b},{t})"
        print(f"  All-(-1) rows {zero_query_rows}: strictly zeroed (PASS)")

    return summary


def run_npu_self_test(*, num_cores: int = 32) -> None:
    """Run all 8 built-in correctness & boundary self-tests on Ascend 950 (accuracy only, zero timing)."""
    import torch_npu  # noqa: F401
    from examples.ascend.lightning_indexer.kernel import (
        get_compile_count,
        lightning_indexer_sparse_bwd,
        reset_compile_cache,
    )

    assert torch.npu.is_available(), "torch.npu is not available in this environment."
    print(f"=== Lightning Indexer Sparse Backward: Built-in Self-Test Suite (num_cores={num_cores} AIC) ===")
    reset_compile_cache()

    # 1. Batched random_sorted + non-unit scale (gold autograd ref)
    torch.manual_seed(42)
    B, S_q, S_k = 2, 64, 1024
    q = torch.randn(B, S_q, STATIC_H, STATIC_D, dtype=torch.bfloat16)
    k = torch.randn(B, S_k, STATIC_D, dtype=torch.bfloat16)
    w = torch.randn(B, S_q, STATIC_H, dtype=torch.float32)
    dI = torch.randn(B, S_q, STATIC_K, dtype=torch.float32)
    idx = make_random_indices(B, S_q, S_k, STATIC_K, sorted_rows=True, seed=42)
    _check_case_npu("basic_batched_scaled", q, k, w, idx, dI, scale=1.0 / math.sqrt(STATIC_D), num_cores=num_cores)

    # 2. Realistic causal prefill ramp (t=0..510 trailing -1, t=511..1023 full causal Top-K)
    B, S_q, S_k = 1, 1024, 1024
    q = torch.randn(B, S_q, STATIC_H, STATIC_D, dtype=torch.bfloat16)
    k = torch.randn(B, S_k, STATIC_D, dtype=torch.bfloat16)
    w = torch.randn(B, S_q, STATIC_H, dtype=torch.float32)
    dI = torch.randn(B, S_q, STATIC_K, dtype=torch.float32)
    idx = make_causal_random_indices(B, S_q, S_k, STATIC_K, sorted_rows=True, seed=43)
    _check_case_npu(
        "causal_prefill_ramp", q, k, w, idx, dI,
        scale=1.0 / math.sqrt(STATIC_D), num_cores=num_cores, use_analytical_ref=True,
    )

    # 3. Short sequence S_k = 128 < K = 512 (heavy trailing -1 padding)
    B, S_q, S_k = 1, 64, 128
    q = torch.randn(B, S_q, STATIC_H, STATIC_D, dtype=torch.bfloat16)
    k = torch.randn(B, S_k, STATIC_D, dtype=torch.bfloat16)
    w = torch.randn(B, S_q, STATIC_H, dtype=torch.float32)
    dI = torch.randn(B, S_q, STATIC_K, dtype=torch.float32)
    idx = make_random_indices(B, S_q, S_k, STATIC_K, sorted_rows=True, seed=44)
    _check_case_npu("short_seq_sk128_lt_k512", q, k, w, idx, dI, scale=1.0, num_cores=num_cores)

    # 4. Underfull grid (S_q=16 < num_cores), all-(-1) rows, non-BK-aligned valid counts, invalid-slot NaN guard
    B, S_q, S_k = 1, 16, 600
    q = torch.randn(B, S_q, STATIC_H, STATIC_D, dtype=torch.bfloat16)
    k = torch.randn(B, S_k, STATIC_D, dtype=torch.bfloat16)
    w = torch.randn(B, S_q, STATIC_H, dtype=torch.float32)
    dI = torch.randn(B, S_q, STATIC_K, dtype=torch.float32)
    vc = torch.tensor([[0, 73, 1, 63, 64, 65, 127, 128, 129, 0, 512, 255, 256, 333, 511, 0]], dtype=torch.int32)
    idx = make_unique_topk_indices(B, S_q, S_k, STATIC_K, valid_counts=vc, seed=45)
    dI_nan = torch.where(idx < 0, torch.full_like(dI, float("nan")), dI)
    _check_case_npu(
        "underfull_grid_and_nan_guard", q, k, w, idx, dI_nan,
        scale=1.0, num_cores=num_cores, zero_query_rows=[(0, 0), (0, 9), (0, 15)],
    )

    # 5. Defensive contract: shuffled -1 slots + OOB sentinel (>= S_k)
    idx_oob = make_unique_topk_indices(B, S_q, S_k, STATIC_K, valid_counts=vc, seed=46, shuffle_invalid=True)
    idx_oob[0, 1, 0] = S_k + 17
    _check_case_npu(
        "defensive_scattered_invalid_oob", q, k, w, idx_oob, dI,
        scale=0.5, num_cores=num_cores, zero_query_rows=[(0, 0), (0, 9), (0, 15)],
    )

    # 6. High-contention sink tokens (indices[..., 0:4] = [0, 1, 2, 3]) with causal Top-K
    B, S_q, S_k = 1, 1024, 2048
    q = torch.randn(B, S_q, STATIC_H, STATIC_D, dtype=torch.bfloat16)
    k = torch.randn(B, S_k, STATIC_D, dtype=torch.bfloat16)
    w = torch.randn(B, S_q, STATIC_H, dtype=torch.float32)
    dI = torch.randn(B, S_q, STATIC_K, dtype=torch.float32)
    idx = make_causal_random_indices(B, S_q, S_k, STATIC_K, sorted_rows=True, sink_tokens=4, seed=47)
    _check_case_npu(
        "sink_atomic_contention", q, k, w, idx, dI,
        scale=1.0 / math.sqrt(STATIC_D), num_cores=num_cores, use_analytical_ref=True,
    )

    # 7. All-negative dot products (strict all-zero output)
    B, S_q, S_k = 1, 64, 1024
    q_pos = torch.abs(torch.randn(B, S_q, STATIC_H, STATIC_D, dtype=torch.bfloat16)) + 0.5
    k_neg = -(torch.abs(torch.randn(B, S_k, STATIC_D, dtype=torch.bfloat16)) + 0.5)
    w = torch.randn(B, S_q, STATIC_H, dtype=torch.float32)
    dI = torch.randn(B, S_q, STATIC_K, dtype=torch.float32)
    idx = make_random_indices(B, S_q, S_k, STATIC_K, sorted_rows=True, seed=48)
    _check_case_npu("all_negative_dot", q_pos, k_neg, w, idx, dI, scale=1.0, num_cores=num_cores, expect_all_zero=True)

    # 8. Dynamic shape NO-RECOMPILE + in-place buffer mutation + accumulate_dk=True
    print("\n=== [Self-Test: dynamic_shape_and_accumulate_dk] ===")
    for s_q, s_k in ((1024, 512), (4096, 2048), (8193, 4097), (16384, 8192)):
        q_d = torch.randn(1, s_q, STATIC_H, STATIC_D, dtype=torch.bfloat16).to("npu")
        k_d = torch.randn(1, s_k, STATIC_D, dtype=torch.bfloat16).to("npu")
        w_d = torch.randn(1, s_q, STATIC_H, dtype=torch.float32).to("npu")
        dI_d = torch.randn(1, s_q, STATIC_K, dtype=torch.float32).to("npu")
        idx_d = make_random_indices(1, s_q, s_k, STATIC_K, sorted_rows=True, seed=s_q + s_k).to("npu")
        dq_d, dk_d, dw_d = lightning_indexer_sparse_bwd(q_d, k_d, w_d, idx_d, dI_d, scale=1.0, num_cores=num_cores)
        torch.npu.synchronize()
        assert get_compile_count() == 1, f"Unexpected recompile! compile_count={get_compile_count()}"
        assert not torch.isnan(dq_d.to("cpu")).any()
        assert not torch.isnan(dk_d.to("cpu")).any()
        assert not torch.isnan(dw_d.to("cpu")).any()
        print(f"  PASS dynamic shape (S_q={s_q}, S_k={s_k}) | compile_count={get_compile_count()}")

    B, S_q, S_k = 1, 32, 600
    q_m_cpu = torch.randn(B, S_q, STATIC_H, STATIC_D, dtype=torch.bfloat16)
    k_m_cpu = torch.randn(B, S_k, STATIC_D, dtype=torch.bfloat16)
    w_m_cpu = torch.randn(B, S_q, STATIC_H, dtype=torch.float32)
    dI1_cpu = torch.randn(B, S_q, STATIC_K, dtype=torch.float32)
    idx1_cpu = make_random_indices(B, S_q, S_k, STATIC_K, sorted_rows=True, seed=80)

    q_m, k_m, w_m, idx_m, dI_m = (t.to("npu") for t in (q_m_cpu, k_m_cpu, w_m_cpu, idx1_cpu, dI1_cpu))
    ws = torch.zeros(B, S_k, STATIC_D, dtype=torch.float32).to("npu")
    _, dk1, _ = lightning_indexer_sparse_bwd(q_m, k_m, w_m, idx_m, dI_m, dk_workspace=ws, num_cores=num_cores)
    torch.npu.synchronize()
    dk1_cpu = dk1.to("cpu")

    idx2_cpu = make_random_indices(B, S_q, S_k, STATIC_K, sorted_rows=True, seed=81)
    dI2_cpu = dI1_cpu * (-1.5)
    idx_m.copy_(idx2_cpu)
    dI_m.copy_(dI2_cpu)
    _, dk_acc, _ = lightning_indexer_sparse_bwd(
        q_m, k_m, w_m, idx_m, dI_m, dk_workspace=ws, accumulate_dk=True, num_cores=num_cores
    )
    torch.npu.synchronize()
    _, dk2_ref, _ = ref_lightning_indexer_sparse_bwd(q_m_cpu, k_m_cpu, w_m_cpu, idx2_cpu, dI2_cpu, scale=1.0)
    m_acc = compute_accuracy_metrics("dk_accumulated", dk_acc.to("cpu"), dk1_cpu.float() + dk2_ref)
    assert m_acc.passes(min_cos=SPEC_THRESHOLDS["dk"]["min_cos"], max_rel_l2=SPEC_THRESHOLDS["dk"]["max_rel_l2"])
    assert get_compile_count() == 1
    print(f"  PASS in-place mutation + accumulate_dk: cos={m_acc.cosine_similarity:.6f}, rel_l2={m_acc.rel_l2_error:.4e}")
    print(f"\nALL 8 BUILT-IN SELF-TESTS PASSED (num_cores={num_cores}, compile_count={get_compile_count()})!")


# ---------------------------------------------------------------------------
# Mode 4: Tier 2 Generalization Accuracy & Informational Performance Showcase
# ---------------------------------------------------------------------------

def run_npu_generalization_suite(
    cases: list[GeneralizeCase],
    *,
    num_cores: int = 32,
    check_accuracy: bool = True,
    acc_max_nq: int = 65536,
    check_only: bool = False,
    timing_backend: str = "event",
    warmup: int = 2,
    repeat: int = 5,
    freq_ghz: float = 1.65,
    csv_out: str | None = None,
) -> None:
    """Run generalization accuracy verification (and optional informational timing) across cases."""
    import torch_npu  # noqa: F401
    from examples.ascend.lightning_indexer.kernel import (
        _get_compiled_kernel,
        _get_compiled_zero_kernel,
        get_compile_count,
        lightning_indexer_sparse_bwd,
        reset_compile_cache,
    )

    assert torch.npu.is_available(), "torch.npu is not available in this environment."
    reset_compile_cache()

    active_backend = "none" if check_only else timing_backend
    do_bench_fn = None
    if not check_only and active_backend in ("auto", "msprof_detail"):
        try:
            from tilelang.profiler import do_bench as _do_bench

            do_bench_fn = _do_bench
        except Exception as exc:
            if active_backend == "msprof_detail":
                raise
            print(f"  [INFO] tilelang.profiler.do_bench unavailable ({exc}); falling back to event timing.")
            active_backend = "event"

    print(
        f"=== Lightning Indexer Sparse Backward: Generalization Suite ===\n"
        f"  config  : num_cores={num_cores} AIC ({num_cores * 2} AIV), BK=128, freq={freq_ghz:.2f} GHz\n"
        f"  accuracy: {'ON (N_q<=' + str(acc_max_nq) + ')' if check_accuracy else 'OFF'} | cases={len(cases)}\n"
        f"  timing  : {'OFF (--check-only)' if check_only else f'{active_backend} (warmup={warmup}, repeat={repeat}; informational only)'}"
    )

    scrub_buf = None
    zero_scrub = None
    if not check_only:
        scrub_buf = torch.empty((393216, STATIC_D), dtype=torch.float32, device="npu")
        zero_scrub = _get_compiled_zero_kernel(STATIC_D, num_cores)

    def _measure_event(fn, *, scrub_l2: bool) -> float:
        for _ in range(warmup):
            fn()
        torch.npu.synchronize()
        times_ms = []
        for _ in range(repeat):
            if scrub_l2 and zero_scrub is not None and scrub_buf is not None:
                zero_scrub(scrub_buf)
                torch.npu.synchronize()
            ev0 = torch.npu.Event(enable_timing=True)
            ev1 = torch.npu.Event(enable_timing=True)
            ev0.record()
            fn()
            ev1.record()
            torch.npu.synchronize()
            times_ms.append(ev0.elapsed_time(ev1))
        return statistics.median(times_ms)

    rows = []
    acc_failures = 0
    peak_tflops = 432.0 * (num_cores / 32.0) * (freq_ghz / 1.65)

    for idx_i, case in enumerate(cases, 1):
        B, S_q, S_k = case.B, case.S_q, case.S_k
        N_q, N_k = B * S_q, B * S_k

        torch.manual_seed(100 + idx_i)
        q_cpu = torch.randn(B, S_q, STATIC_H, STATIC_D, dtype=torch.bfloat16)
        k_cpu = torch.randn(B, S_k, STATIC_D, dtype=torch.bfloat16)
        w_cpu = torch.randn(B, S_q, STATIC_H, dtype=torch.float32)
        dI_cpu = torch.randn(B, S_q, STATIC_K, dtype=torch.float32)
        idx_cpu = build_indices_for_case(case, STATIC_K, seed=100 + idx_i)

        valid_mask = (idx_cpu >= 0) & (idx_cpu < S_k)
        eff_valid_ratio = float(valid_mask.float().mean().item())

        q_npu, k_npu, w_npu, idx_npu, dI_npu = (t.to("npu") for t in (q_cpu, k_cpu, w_cpu, idx_cpu, dI_cpu))
        dq_npu = torch.empty((B, S_q, STATIC_H, STATIC_D), dtype=torch.bfloat16, device="npu")
        dk_npu = torch.empty((B, S_k, STATIC_D), dtype=torch.bfloat16, device="npu")
        dw_npu = torch.empty((B, S_q, STATIC_H), dtype=torch.float32, device="npu")
        dk_ws = torch.empty((B, S_k, STATIC_D), dtype=torch.float32, device="npu")

        lightning_indexer_sparse_bwd(
            q_npu, k_npu, w_npu, idx_npu, dI_npu,
            scale=case.scale,
            dk_workspace=dk_ws,
            num_cores=num_cores,
            dq_out=dq_npu,
            dk_out=dk_npu,
            dw_out=dw_npu,
        )
        torch.npu.synchronize()

        compile_cnt = get_compile_count()
        assert compile_cnt == 1, f"Unexpected dynamic recompile at {case.name}! compile_count={compile_cnt}"

        acc_status = "SKIP"
        dq_cos = dk_cos = dw_cos = float("nan")
        dq_l2 = dk_l2 = dw_l2 = float("nan")
        if check_accuracy and N_q <= acc_max_nq:
            dq_act, dk_act, dw_act = dq_npu.to("cpu"), dk_npu.to("cpu"), dw_npu.to("cpu")
            dI_ref_in = torch.where(valid_mask, dI_cpu, torch.zeros_like(dI_cpu))
            dq_ref, dk_ref, dw_ref = ref_lightning_indexer_sparse_bwd_analytical(
                q_cpu, k_cpu, w_cpu, idx_cpu, dI_ref_in, scale=case.scale
            )
            m_dq = compute_accuracy_metrics("dq", dq_act, dq_ref)
            m_dk = compute_accuracy_metrics("dk", dk_act, dk_ref)
            m_dw = compute_accuracy_metrics("dw", dw_act, dw_ref)
            ok = (
                m_dq.passes(min_cos=SPEC_THRESHOLDS["dq"]["min_cos"], max_rel_l2=SPEC_THRESHOLDS["dq"]["max_rel_l2"])
                and m_dk.passes(min_cos=SPEC_THRESHOLDS["dk"]["min_cos"], max_rel_l2=SPEC_THRESHOLDS["dk"]["max_rel_l2"])
                and m_dw.passes(min_cos=SPEC_THRESHOLDS["dw"]["min_cos"], max_rel_l2=SPEC_THRESHOLDS["dw"]["max_rel_l2"])
            )
            dq_cos, dk_cos, dw_cos = m_dq.cosine_similarity, m_dk.cosine_similarity, m_dw.cosine_similarity
            dq_l2, dk_l2, dw_l2 = m_dq.rel_l2_error, m_dk.rel_l2_error, m_dw.rel_l2_error
            acc_status = "PASS" if ok else "FAIL"
            if not ok:
                acc_failures += 1

        main_ms = full_ms = bw_tbs = mfu_pct = float("nan")
        ws_mb = (N_k * STATIC_D * 6) / 1e6

        if not check_only:
            kernel = _get_compiled_kernel(STATIC_H, STATIC_D, STATIC_K, num_cores)
            q_f, k_f, w_f = q_npu.view(N_q, STATIC_H, STATIC_D), k_npu.view(N_k, STATIC_D), w_npu.view(N_q, STATIC_H)
            idx_f, dI_f = idx_npu.view(N_q, STATIC_K), dI_npu.view(N_q, STATIC_K)
            dq_f, dk_ws_f, dw_f = dq_npu.view(N_q, STATIC_H, STATIC_D), dk_ws.view(N_k, STATIC_D), dw_npu.view(N_q, STATIC_H)

            def _run_main() -> None:
                kernel(q_f, k_f, w_f, idx_f, dI_f, dq_f, dk_ws_f, dw_f, int(S_q), int(S_k), float(case.scale))

            def _run_full() -> None:
                lightning_indexer_sparse_bwd(
                    q_npu, k_npu, w_npu, idx_npu, dI_npu,
                    scale=case.scale,
                    dk_workspace=dk_ws,
                    num_cores=num_cores,
                    dq_out=dq_npu,
                    dk_out=dk_npu,
                    dw_out=dw_npu,
                )

            if active_backend in ("auto", "msprof_detail") and do_bench_fn is not None:
                try:
                    prof_main = do_bench_fn(_run_main, backend="msprof_detail", _n_warmup=warmup, _n_repeat=repeat, early_stop_baseline=None)
                    prof_full = do_bench_fn(_run_full, backend="msprof_detail", _n_warmup=warmup, _n_repeat=repeat, early_stop_baseline=None)
                    main_ms = prof_main.dur_ns / 1e6
                    full_ms = prof_full.dur_ns / 1e6
                except Exception as exc:
                    if active_backend == "msprof_detail":
                        raise
                    print(f"  [INFO] msprof_detail failed ({exc}); switching to event timing for remaining cases.")
                    active_backend = "event"
                    main_ms = _measure_event(_run_main, scrub_l2=False)
                    full_ms = _measure_event(_run_full, scrub_l2=True)
            else:
                main_ms = _measure_event(_run_main, scrub_l2=False)
                full_ms = _measure_event(_run_full, scrub_l2=True)

            total_flops = 6.0 * N_q * STATIC_H * STATIC_D * STATIC_K
            mfu_pct = 100.0 * (total_flops / (main_ms * 1e9)) / peak_tflops
            total_bytes = (
                N_q * STATIC_H * STATIC_D * 4
                + N_q * STATIC_K * eff_valid_ratio * STATIC_D * 6
                + N_q * (STATIC_H * 8 + STATIC_K * 8)
            )
            bw_tbs = total_bytes / (main_ms * 1e9)

        if check_only:
            print(
                f"[{idx_i:2d}/{len(cases)}] {case.name:28s} ({B},{S_q},{S_k} {case.pattern:20s}) | "
                f"acc={acc_status} | dq_cos={dq_cos:.6f} dk_cos={dk_cos:.6f} dw_cos={dw_cos:.6f}"
            )
        else:
            print(
                f"[{idx_i:2d}/{len(cases)}] {case.name:28s} ({B},{S_q},{S_k} {case.pattern:20s}) | "
                f"acc={acc_status} | main={main_ms:6.3f}ms full={full_ms:6.3f}ms | "
                f"BW={bw_tbs:4.2f}TB/s MFU={mfu_pct:4.1f}% WS={ws_mb:5.1f}MB"
            )

        rows.append(
            dict(
                case=case.name,
                B=B,
                S_q=S_q,
                S_k=S_k,
                pattern=case.pattern,
                valid_pct=round(eff_valid_ratio * 100.0, 2),
                acc=acc_status,
                dq_cos=round(dq_cos, 6) if not math.isnan(dq_cos) else "",
                dk_cos=round(dk_cos, 6) if not math.isnan(dk_cos) else "",
                dw_cos=round(dw_cos, 6) if not math.isnan(dw_cos) else "",
                dq_rel_l2=f"{dq_l2:.3e}" if not math.isnan(dq_l2) else "",
                dk_rel_l2=f"{dk_l2:.3e}" if not math.isnan(dk_l2) else "",
                dw_rel_l2=f"{dw_l2:.3e}" if not math.isnan(dw_l2) else "",
                main_ms=round(main_ms, 3) if not math.isnan(main_ms) else "",
                full_ms=round(full_ms, 3) if not math.isnan(full_ms) else "",
                bw_tbs=round(bw_tbs, 2) if not math.isnan(bw_tbs) else "",
                mfu_pct=round(mfu_pct, 1) if not math.isnan(mfu_pct) else "",
                ws_mb=round(ws_mb, 1),
            )
        )

        del q_npu, k_npu, w_npu, idx_npu, dI_npu, dq_npu, dk_npu, dw_npu, dk_ws
        torch.npu.empty_cache()

    print("\n" + "=" * 124)
    if check_only:
        print(f"{'Case':28s} {'Shape(B,Sq,Sk)':17s} {'Pattern':20s} {'Acc':5s} {'dq_cos':>10s} {'dk_cos':>10s} {'dw_cos':>10s}")
        print("-" * 124)
        for r in rows:
            shp = f"{r['B']},{r['S_q']},{r['S_k']}"
            print(
                f"{r['case']:28s} {shp:17s} {r['pattern']:20s} {r['acc']:5s} "
                f"{str(r['dq_cos']):>10s} {str(r['dk_cos']):>10s} {str(r['dw_cos']):>10s}"
            )
    else:
        print(
            f"{'Case':28s} {'Shape(B,Sq,Sk)':17s} {'Pattern':20s} {'Acc':5s} "
            f"{'Main(ms)':>9s} {'Full(ms)':>9s} {'BW(TB/s)':>9s} {'MFU(%)':>7s} {'WS(MB)':>8s}"
        )
        print("-" * 124)
        for r in rows:
            shp = f"{r['B']},{r['S_q']},{r['S_k']}"
            print(
                f"{r['case']:28s} {shp:17s} {r['pattern']:20s} {r['acc']:5s} "
                f"{r['main_ms']:9.3f} {r['full_ms']:9.3f} {r['bw_tbs']:9.2f} {r['mfu_pct']:7.1f} {r['ws_mb']:8.1f}"
            )
    print("=" * 124)
    print(f"Summary: total={len(rows)}, compile_count={get_compile_count()} (zero dynamic recompile), accuracy_failures={acc_failures}")
    if not check_only:
        print("Note: Performance metrics are informational only (not an acceptance gate).")

    if csv_out:
        out_path = Path(csv_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        print(f"Saved CSV report -> {out_path}")

    assert acc_failures == 0, f"Generalization suite had {acc_failures} accuracy failure(s)!"


# ---------------------------------------------------------------------------
# Mode 5: Single-Case Profile-Only Launcher (msprof op)
# ---------------------------------------------------------------------------

def run_npu_profile_only(
    *,
    num_cores: int = 32,
    batch_size: int = 1,
    seq_q: int = 32768,
    seq_k: int = 16384,
    index_pattern: str = "random_sorted",
    sink_tokens: int = 0,
    warmup: int = 0,
    repeat: int = 1,
    only_main_kernel: bool = False,
) -> None:
    """Launch a single case on NPU without accuracy verification (for ``msprof op`` capture)."""
    import torch_npu  # noqa: F401
    from examples.ascend.lightning_indexer.kernel import _get_compiled_kernel, lightning_indexer_sparse_bwd

    assert torch.npu.is_available(), "torch.npu is not available in this environment."
    B, S_q, S_k = batch_size, seq_q, seq_k
    N_q, N_k = B * S_q, B * S_k
    scale = 1.0 / math.sqrt(STATIC_D)

    case = GeneralizeCase("profile", B, S_q, S_k, index_pattern, sink_tokens, scale)
    torch.manual_seed(99)
    q = torch.randn(B, S_q, STATIC_H, STATIC_D, dtype=torch.bfloat16).to("npu")
    k = torch.randn(B, S_k, STATIC_D, dtype=torch.bfloat16).to("npu")
    w = torch.randn(B, S_q, STATIC_H, dtype=torch.float32).to("npu")
    dI = torch.randn(B, S_q, STATIC_K, dtype=torch.float32).to("npu")
    idx = build_indices_for_case(case, STATIC_K, seed=99).to("npu")

    dq = torch.empty((B, S_q, STATIC_H, STATIC_D), dtype=torch.bfloat16, device="npu")
    dk = torch.empty((B, S_k, STATIC_D), dtype=torch.bfloat16, device="npu")
    dw = torch.empty((B, S_q, STATIC_H), dtype=torch.float32, device="npu")
    dk_ws = torch.zeros((B, S_k, STATIC_D), dtype=torch.float32).to("npu")

    if only_main_kernel:
        kernel = _get_compiled_kernel(STATIC_H, STATIC_D, STATIC_K, num_cores)

        def _launch() -> None:
            kernel(
                q.view(N_q, STATIC_H, STATIC_D), k.view(N_k, STATIC_D), w.view(N_q, STATIC_H),
                idx.view(N_q, STATIC_K), dI.view(N_q, STATIC_K),
                dq.view(N_q, STATIC_H, STATIC_D), dk_ws.view(N_k, STATIC_D), dw.view(N_q, STATIC_H),
                int(S_q), int(S_k), float(scale),
            )
    else:
        def _launch() -> None:
            lightning_indexer_sparse_bwd(
                q, k, w, idx, dI, scale=scale, dk_workspace=dk_ws, num_cores=num_cores,
                dq_out=dq, dk_out=dk, dw_out=dw,
            )

    torch.npu.synchronize()
    for _ in range(warmup):
        _launch()
    if warmup > 0:
        torch.npu.synchronize()
    for _ in range(repeat):
        _launch()
    torch.npu.synchronize()
    print(f"DONE: profile-only launch ({'main' if only_main_kernel else 'full'}, B={B}, S_q={S_q}, S_k={S_k}, pattern={index_pattern}).")


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Lightning Indexer Sparse Backward Validation & Generalization Suite")
    parser.add_argument(
        "--mode",
        choices=("cpu-ref", "compile", "self-test", "npu", "generalize", "profile"),
        default="self-test",
    )
    parser.add_argument("--num-cores", type=int, choices=SUPPORTED_NUM_CORES, default=32)
    parser.add_argument("--compile-cores", type=int, nargs="+", default=list(SUPPORTED_NUM_CORES))
    parser.add_argument("--dump-dir", type=str, default=None)

    # Generalize options
    parser.add_argument("--suite", choices=("default", "quick"), default="default")
    parser.add_argument(
        "--case",
        action="append",
        default=None,
        help="Repeatable custom case '[name:]B,S_q,S_k[,pattern[,sink[,scale[,valid_ratio]]]]' (overrides --suite).",
    )
    parser.add_argument("--check-only", action="store_true", help="Accuracy-only generalization sweep (skip timing).")
    parser.add_argument("--skip-accuracy", action="store_true", help="Skip CPU reference accuracy checks in generalize mode.")
    parser.add_argument("--acc-max-nq", type=int, default=65536, help="Max N_q=B*S_q for CPU reference accuracy checks.")
    parser.add_argument("--timing-backend", choices=("event", "auto", "msprof_detail"), default="event")
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--repeat", type=int, default=5)
    parser.add_argument("--freq-ghz", type=float, default=1.65)
    parser.add_argument("--csv-out", type=str, default=None)

    # Profile-only options
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--seq-q", type=int, default=32768)
    parser.add_argument("--seq-k", type=int, default=16384)
    parser.add_argument("--sink-tokens", type=int, default=0)
    parser.add_argument("--index-pattern", choices=VALID_GEN_PATTERNS, default="random_sorted")
    parser.add_argument("--only-main-kernel", action="store_true")

    args = parser.parse_args()

    if args.mode == "cpu-ref":
        run_cpu_reference_checks()
    elif args.mode == "compile":
        run_compile_checks(num_cores_list=tuple(args.compile_cores), dump_dir=args.dump_dir)
    elif args.mode in ("self-test", "npu"):
        run_npu_self_test(num_cores=args.num_cores)
    elif args.mode == "generalize":
        if args.case:
            cases = [parse_custom_case(c) for c in args.case]
        elif args.suite == "quick":
            cases = [c for c in DEFAULT_GENERALIZE_CASES if c.name in QUICK_GENERALIZE_NAMES]
        else:
            cases = list(DEFAULT_GENERALIZE_CASES)
        run_npu_generalization_suite(
            cases,
            num_cores=args.num_cores,
            check_accuracy=not args.skip_accuracy,
            acc_max_nq=args.acc_max_nq,
            check_only=args.check_only,
            timing_backend=args.timing_backend,
            warmup=args.warmup,
            repeat=args.repeat,
            freq_ghz=args.freq_ghz,
            csv_out=args.csv_out,
        )
    elif args.mode == "profile":
        run_npu_profile_only(
            num_cores=args.num_cores,
            batch_size=args.batch_size,
            seq_q=args.seq_q,
            seq_k=args.seq_k,
            index_pattern=args.index_pattern,
            sink_tokens=args.sink_tokens,
            warmup=args.warmup,
            repeat=args.repeat,
            only_main_kernel=args.only_main_kernel,
        )


if __name__ == "__main__":
    main()
