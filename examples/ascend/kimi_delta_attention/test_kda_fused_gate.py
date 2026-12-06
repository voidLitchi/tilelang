"""Dynamic zero-recompile + FP64 reference + two-stage NPU verification for fused kda_gate and beta sigmoid."""
import argparse
from unittest.mock import patch

import tilelang
import torch
import torch_npu  # noqa: F401

try:
    from kimi_delta_attention import kimi_delta_attention, precompile
except ImportError:
    from examples.ascend.kimi_delta_attention import kimi_delta_attention, precompile


def predict_path(b, t, h, d, dv, dtype, use_qk_l2norm, use_gate_in_kernel, lower_bound):
    dtype_str = str(dtype).split(".")[-1]
    if d in (64, 128) and dv in (64, 128) and dtype_str in ("float16", "bfloat16"):
        if t == 1:
            return "kda_decode"
        if t >= 32 and use_qk_l2norm and (not use_gate_in_kernel or float(lower_bound) >= -5.0):
            if d == 128:
                return "kda_ring(P=1)" if (dv == 128 and b * h > 16) else "kda_ring(P=2)"
            return "kda_chunk"
    return "kda_packed"


def reference_fp64(
    q,
    k,
    v,
    g,
    beta,
    state,
    *,
    use_qk_l2norm=True,
    scaleValue=-1.0,
    A_log=None,
    dt_bias=None,
    use_gate_in_kernel=False,
    lower_bound=-5.0,
    beta_is_logit=False,
):
    _, t_len, h, d = q.shape
    q, k, v, g, beta, state = (x.double() for x in (q, k, v, g, beta, state))
    scale = d**-0.5 if scaleValue <= 0 else float(scaleValue)
    if use_qk_l2norm:
        q = q / (q.square().sum(-1, keepdim=True) + 1e-6).sqrt()
        k = k / (k.square().sum(-1, keepdim=True) + 1e-6).sqrt()
    q = q * scale

    if use_gate_in_kernel:
        g_in = g
        if dt_bias is not None:
            g_in = g_in + dt_bias.double().reshape(1, 1, h, d)
        if A_log is not None:
            g_in = g_in * torch.exp(A_log.double().reshape(1, 1, h, 1))
        g_log = float(lower_bound) * torch.sigmoid(g_in)
    else:
        g_log = g

    beta_eff = torch.sigmoid(beta) if beta_is_logit else beta

    outputs = []
    for t in range(t_len):
        key = k[:, t, :, :, None]
        state = state * g_log[:, t, :, :, None].exp()
        pred = (key * state).sum(-2)
        delta = (v[:, t] - pred) * beta_eff[:, t, :, None]
        state = state + key * delta.unsqueeze(-2)
        outputs.append((q[:, t, :, :, None] * state).sum(-2))
    return torch.stack(outputs, dim=1), state


def two_stage_npu(
    q,
    k,
    v,
    g,
    beta,
    state,
    *,
    use_qk_l2norm=True,
    scaleValue=-1.0,
    A_log=None,
    dt_bias=None,
    use_gate_in_kernel=False,
    lower_bound=-5.0,
    beta_is_logit=False,
):
    _, _, h, d = q.shape
    if use_gate_in_kernel:
        g_eff = g
        if dt_bias is not None:
            g_eff = g_eff + dt_bias.reshape(1, 1, h, d)
        if A_log is not None:
            g_eff = g_eff * torch.exp(A_log.reshape(1, 1, h, 1))
        g_eff = (float(lower_bound) * torch.sigmoid(g_eff)).contiguous()
    else:
        g_eff = g
    beta_eff = torch.sigmoid(beta).contiguous() if beta_is_logit else beta
    return kimi_delta_attention(
        q,
        k,
        v,
        g_eff,
        beta_eff,
        state,
        use_qk_l2norm=use_qk_l2norm,
        scaleValue=scaleValue,
        use_gate_in_kernel=False,
        beta_is_logit=False,
    )


def max_abs_diff(actual, target):
    return (actual - target).abs().max().item()


def run_case(
    device,
    name,
    b,
    t,
    h,
    d,
    dv=None,
    *,
    dtype=torch.bfloat16,
    use_qk_l2norm=True,
    scaleValue=-1.0,
    use_gate_in_kernel=True,
    lower_bound=-5.0,
    with_a_log=True,
    with_dt_bias=True,
    flat_dt_bias=False,
    beta_is_logit=True,
    extreme=False,
    check_two_stage=True,
    seed=20261206,
):
    dv = dv or d
    gen = torch.Generator().manual_seed(seed)
    q = torch.empty((b, t, h, d)).uniform_(-0.2, 0.2, generator=gen).to(dtype)
    k = torch.empty((b, t, h, d)).uniform_(-0.2, 0.2, generator=gen).to(dtype)
    v = torch.empty((b, t, h, dv)).uniform_(-0.2, 0.2, generator=gen).to(dtype)
    state = torch.empty((b, h, d, dv)).uniform_(-0.1, 0.1, generator=gen)

    if use_gate_in_kernel:
        if extreme:
            g = torch.empty((b, t, h, d)).uniform_(-12.0, 12.0, generator=gen)
            flat = g.view(-1)
            for idx, val in enumerate([0.0, -10.0, 10.0, -100.0, 100.0, -1e4, 1e4, -50.0, 50.0]):
                if idx < flat.numel():
                    flat[idx] = val
        else:
            g = torch.empty((b, t, h, d)).uniform_(-2.5, 2.5, generator=gen)
    else:
        g = torch.empty((b, t, h, d)).uniform_(-0.1, -0.001, generator=gen)

    if beta_is_logit:
        if extreme:
            beta = torch.empty((b, t, h)).uniform_(-12.0, 12.0, generator=gen)
            flat_b = beta.view(-1)
            for idx, val in enumerate([0.0, -100.0, 100.0, -1e4, 1e4]):
                if idx < flat_b.numel():
                    flat_b[idx] = val
        else:
            beta = torch.empty((b, t, h)).uniform_(-2.0, 2.0, generator=gen)
    else:
        beta = torch.empty((b, t, h)).uniform_(0.1, 0.9, generator=gen)

    A_log = None
    if use_gate_in_kernel and with_a_log:
        lo, hi = (-3.0, 1.5) if extreme else (-1.5, 0.8)
        A_log = torch.empty((h,)).uniform_(lo, hi, generator=gen)

    dt_bias = None
    if use_gate_in_kernel and with_dt_bias:
        dt_bias = torch.empty((h, d)).uniform_(-1.0, 1.0, generator=gen)
        if flat_dt_bias:
            dt_bias = dt_bias.reshape(h * d)

    ref_y, ref_state = reference_fp64(
        q,
        k,
        v,
        g,
        beta,
        state,
        use_qk_l2norm=use_qk_l2norm,
        scaleValue=scaleValue,
        A_log=A_log,
        dt_bias=dt_bias,
        use_gate_in_kernel=use_gate_in_kernel,
        lower_bound=lower_bound,
        beta_is_logit=beta_is_logit,
    )

    q_d, k_d, v_d, g_d, beta_d, state_d = (x.to(device) for x in (q, k, v, g, beta, state))
    a_log_d = A_log.to(device) if A_log is not None else None
    dt_bias_d = dt_bias.to(device) if dt_bias is not None else None

    path = predict_path(b, t, h, d, dv, dtype, use_qk_l2norm, use_gate_in_kernel, lower_bound)
    y, final = kimi_delta_attention(
        q_d,
        k_d,
        v_d,
        g_d,
        beta_d,
        state_d,
        use_qk_l2norm=use_qk_l2norm,
        scaleValue=scaleValue,
        A_log=a_log_d,
        dt_bias=dt_bias_d,
        use_gate_in_kernel=use_gate_in_kernel,
        lower_bound=lower_bound,
        beta_is_logit=beta_is_logit,
    )
    torch.npu.synchronize()

    assert y.dtype == q.dtype and y.device == device
    assert final.dtype == torch.float32 and final.device == device
    assert torch.isfinite(y.float()).all(), f"{name}: non-finite y"
    assert torch.isfinite(final).all(), f"{name}: non-finite final_state"

    y_rtol = {torch.bfloat16: 0.01, torch.float16: 0.004, torch.float32: 1e-4}[dtype]
    y_atol = {torch.bfloat16: 1e-4, torch.float16: 5e-5, torch.float32: 1e-5}[dtype]
    s_rtol = 1e-4 if t > 1 else 3e-5
    s_atol = 1e-5

    torch.testing.assert_close(y.cpu().double(), ref_y, atol=y_atol, rtol=y_rtol)
    torch.testing.assert_close(final.cpu().double(), ref_state, atol=s_atol, rtol=s_rtol)

    y2_abs = s2_abs = 0.0
    if check_two_stage and (use_gate_in_kernel or beta_is_logit) and (not use_gate_in_kernel or lower_bound >= -5.0):
        y2, final2 = two_stage_npu(
            q_d,
            k_d,
            v_d,
            g_d,
            beta_d,
            state_d,
            use_qk_l2norm=use_qk_l2norm,
            scaleValue=scaleValue,
            A_log=a_log_d,
            dt_bias=dt_bias_d,
            use_gate_in_kernel=use_gate_in_kernel,
            lower_bound=lower_bound,
            beta_is_logit=beta_is_logit,
        )
        torch.npu.synchronize()
        y2_abs = max_abs_diff(y.cpu().double(), y2.cpu().double())
        s2_abs = max_abs_diff(final.cpu().double(), final2.cpu().double())
        torch.testing.assert_close(y.cpu().float(), y2.cpu().float(), atol=y_atol, rtol=y_rtol)
        torch.testing.assert_close(final.cpu(), final2.cpu(), atol=1e-5, rtol=5e-5)

    y_abs = max_abs_diff(y.cpu().double(), ref_y)
    s_abs = max_abs_diff(final.cpu().double(), ref_state)
    print(
        f"PASS {name:34s} | {path:10s} | shape=({b},{t},{h},{d},{dv}) {str(dtype).split('.')[-1]:8s} "
        f"| y_abs={y_abs:.2e} s_abs={s_abs:.2e} | vs2stage y={y2_abs:.2e} s={s2_abs:.2e}",
        flush=True,
    )


def run_dynamic_zero_recompile(device):
    """Verify precompile() + 0 recompilations across dynamic (B, T, H) for D=64 and D=128 with full fusion."""
    shapes = (
        (1, 1, 1),
        (1, 1, 4),
        (3, 1, 16),
        (65, 1, 16),
        (1, 2, 8),
        (2, 31, 16),
        (1, 32, 32),
        (1, 33, 33),
        (1, 45, 4),
        (1, 64, 8),
        (2, 95, 4),
        (1, 129, 16),
        (5, 64, 8),
        (2, 77, 24),
    )
    with patch.object(tilelang, "compile", wraps=tilelang.compile) as compile_kernel:
        for d in (64, 128):
            before = compile_kernel.call_count
            expected_kernels = 4 if d == 128 else 3
            precompile(
                d,
                d,
                torch.bfloat16,
                device=device,
                use_gate_in_kernel=True,
                lower_bound=-5.0,
                has_a_log=True,
                has_dt_bias=True,
                beta_is_logit=True,
            )
            assert compile_kernel.call_count == before + expected_kernels, (
                f"Expected {expected_kernels} compilations for D={d}, got {compile_kernel.call_count - before}"
            )
            prepared = compile_kernel.call_count
            for b, t, h in shapes:
                run_case(
                    device,
                    f"dyn_d{d}_b{b}_t{t}_h{h}",
                    b,
                    t,
                    h,
                    d,
                    dtype=torch.bfloat16,
                    use_gate_in_kernel=True,
                    lower_bound=-5.0,
                    with_a_log=True,
                    with_dt_bias=True,
                    beta_is_logit=True,
                    check_two_stage=False,
                )
                assert compile_kernel.call_count == prepared, f"Unexpected recompile at {(b, t, h, d)}"
            print(
                f"PASS dynamic_zero_recompile D={d}: {expected_kernels} precompiled kernels, 0 additional compilations",
                flush=True,
            )


def run_validation_errors(device):
    q = torch.zeros((1, 4, 4, 64), dtype=torch.bfloat16, device=device)
    k = torch.zeros_like(q)
    v = torch.zeros_like(q)
    g = torch.zeros((1, 4, 4, 64), dtype=torch.float32, device=device)
    beta = torch.zeros((1, 4, 4), dtype=torch.float32, device=device)
    st = torch.zeros((1, 4, 64, 64), dtype=torch.float32, device=device)

    for desc, kwargs in (
        ("lower_bound=0.0", dict(use_gate_in_kernel=True, lower_bound=0.0)),
        ("lower_bound=+1.0", dict(use_gate_in_kernel=True, lower_bound=1.0)),
        ("g bf16", dict(g=g.bfloat16())),
        ("beta bf16", dict(beta=beta.bfloat16())),
        ("A_log bf16", dict(use_gate_in_kernel=True, A_log=torch.zeros(4, dtype=torch.bfloat16, device=device))),
        ("A_log bad shape", dict(use_gate_in_kernel=True, A_log=torch.zeros(3, dtype=torch.float32, device=device))),
        (
            "dt_bias bad shape",
            dict(use_gate_in_kernel=True, dt_bias=torch.zeros((4, 32), dtype=torch.float32, device=device)),
        ),
    ):
        call_g = kwargs.pop("g", g)
        call_beta = kwargs.pop("beta", beta)
        try:
            kimi_delta_attention(q, k, v, call_g, call_beta, st, **kwargs)
        except ValueError:
            continue
        raise AssertionError(f"Expected ValueError for {desc}")
    print("PASS validation_error_checks (7 negative cases)", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", type=int, default=0)
    idx = parser.parse_args().device
    torch.npu.set_device(idx)
    torch.set_num_threads(1)
    device = torch.device(f"npu:{idx}")

    # 1. Dynamic zero-recompilation verification with full fusion (D=64 & D=128)
    run_dynamic_zero_recompile(device)

    # 2. Switch matrix + optional A_log / dt_bias + two-stage cross-checks
    run_case(device, "sw_off_off", 1, 64, 8, 128, use_gate_in_kernel=False, beta_is_logit=False)
    run_case(device, "sw_gate_only", 1, 64, 8, 128, use_gate_in_kernel=True, beta_is_logit=False)
    run_case(device, "sw_beta_only", 1, 64, 8, 128, use_gate_in_kernel=False, beta_is_logit=True)
    run_case(device, "sw_both_full", 1, 64, 8, 128, use_gate_in_kernel=True, beta_is_logit=True)
    run_case(
        device,
        "sw_both_no_alog_no_bias",
        1,
        64,
        8,
        128,
        with_a_log=False,
        with_dt_bias=False,
    )
    run_case(device, "sw_both_alog_only", 1, 64, 8, 128, with_a_log=True, with_dt_bias=False)
    run_case(
        device,
        "sw_both_flat_dtbias_only",
        1,
        64,
        8,
        128,
        with_a_log=False,
        with_dt_bias=True,
        flat_dt_bias=True,
    )

    # 3. Additional dtype, nonorm, odd-D, large-batch, and lb<-5 fallback coverage
    run_case(device, "decode_d128_fp16", 4, 1, 16, 128, dtype=torch.float16)
    run_case(device, "decode_d64_compact_no_alog_bias", 65, 1, 16, 64, with_a_log=False, with_dt_bias=False)
    run_case(device, "decode_d128_nonorm", 4, 1, 16, 128, use_qk_l2norm=False)
    run_case(device, "ring_d128_fp16", 1, 77, 8, 128, dtype=torch.float16)
    run_case(device, "chunk_d64_no_alog_bias", 1, 50, 8, 64, with_a_log=False, with_dt_bias=False)
    run_case(device, "packed_odd_d48", 1, 16, 4, 48)
    run_case(device, "packed_fp32_d64", 1, 16, 4, 64, dtype=torch.float32)
    run_case(device, "packed_nonorm_prefill", 1, 40, 4, 64, use_qk_l2norm=False)
    run_case(device, "packed_lb_minus8_fallback", 1, 64, 4, 128, lower_bound=-8.0)

    # 4. Extreme logits numerical stability across all 4 kernel paths
    run_case(device, "extreme_decode_d128", 4, 1, 16, 128, extreme=True, lower_bound=-5.0)
    run_case(device, "extreme_ring_d128_pad", 1, 77, 8, 128, extreme=True, lower_bound=-2.0)
    run_case(device, "extreme_chunk_d64_pad", 1, 50, 8, 64, extreme=True, lower_bound=-0.5)
    run_case(device, "extreme_packed_d48", 1, 13, 4, 48, extreme=True, lower_bound=-3.5)

    # 5. Negative input validation
    run_validation_errors(device)
    print("ALL VERIFICATION CASES PASSED!", flush=True)


if __name__ == "__main__":
    main()
