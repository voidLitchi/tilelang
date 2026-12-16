"""Four-suite accuracy and smoke test for low-precision WY KDA (kda_wy_ring)."""

import math
import os
import sys
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kimi_delta_attention as kda


def rel_metrics(actual: torch.Tensor, ref: torch.Tensor):
    a = actual.to(torch.float64)
    r = ref.to(torch.float64)
    diff = a - r
    ref_rms = torch.sqrt(torch.mean(r * r)).item()
    diff_rms = torch.sqrt(torch.mean(diff * diff)).item()
    rel_rms = diff_rms / max(ref_rms, 1e-12)
    ref_max = r.abs().max().item()
    diff_max = diff.abs().max().item()
    rel_max = diff_max / max(ref_max, 1e-12)
    return rel_rms, rel_max, diff_max


def kda_ref_fp64(
    q,
    k,
    v,
    g,
    beta,
    initial_state,
    *,
    use_qk_l2norm=True,
    scaleValue=-1.0,
    A_log=None,
    dt_bias=None,
    use_gate_in_kernel=False,
    lower_bound=-5.0,
    beta_is_logit=False,
):
    """Exact sequential FP64 reference."""
    B, T, H, D = q.shape
    V = v.shape[-1]
    scale = D**-0.5 if scaleValue <= 0 else float(scaleValue)
    qf = q.to(torch.float64)
    kf = k.to(torch.float64)
    vf = v.to(torch.float64)
    gf = g.to(torch.float64)
    bf = beta.to(torch.float64)
    if use_qk_l2norm:
        qf = qf / torch.sqrt((qf * qf).sum(dim=-1, keepdim=True) + 1e-6)
        kf = kf / torch.sqrt((kf * kf).sum(dim=-1, keepdim=True) + 1e-6)
    if use_gate_in_kernel:
        if dt_bias is not None:
            gf = gf + dt_bias.to(torch.float64).view(1, 1, H, D)
        if A_log is not None:
            gf = gf * torch.exp(A_log.to(torch.float64)).view(1, 1, H, 1)
        gf = float(lower_bound) * torch.sigmoid(gf)
    if beta_is_logit:
        bf = torch.sigmoid(bf)

    S = initial_state.to(torch.float64).clone()  # [B, H, D, V]
    out = torch.empty((B, T, H, V), dtype=torch.float64, device=q.device)
    for t in range(T):
        decay = torch.exp(gf[:, t, :, :])  # [B, H, D]
        S = S * decay.unsqueeze(-1)
        kt = kf[:, t, :, :]  # [B, H, D]
        qt = qf[:, t, :, :]  # [B, H, D]
        vt = vf[:, t, :, :]  # [B, H, V]
        bt = bf[:, t, :].unsqueeze(-1)  # [B, H, 1]
        pred = torch.einsum("bhd,bhdv->bhv", kt, S)
        delta = (vt - pred) * bt
        S = S + torch.einsum("bhd,bhv->bhdv", kt, delta)
        out[:, t, :, :] = torch.einsum("bhd,bhdv->bhv", qt, S) * scale
    return out, S


def kda_ref_sgl_mixed(
    q,
    k,
    v,
    g,
    beta,
    initial_state,
    *,
    use_qk_l2norm=True,
    scaleValue=-1.0,
    A_log=None,
    dt_bias=None,
    use_gate_in_kernel=False,
    lower_bound=-5.0,
    beta_is_logit=False,
    chunk_size=64,
):
    """Exact sgl-kernel-npu torch_native/chunk_kda_fwd.py mixed-precision reference."""
    B, T, H, D = q.shape
    V = v.shape[-1]
    scale = D**-0.5 if scaleValue <= 0 else float(scaleValue)
    qf = q.float()
    kf = k.float()
    vf = v.float()
    gf = g.float()
    bf = beta.float()
    if use_qk_l2norm:
        qf = (qf * torch.rsqrt((qf * qf).sum(dim=-1, keepdim=True) + 1e-6)).to(q.dtype).float()
        kf = (kf * torch.rsqrt((kf * kf).sum(dim=-1, keepdim=True) + 1e-6)).to(k.dtype).float()
    if use_gate_in_kernel:
        if dt_bias is not None:
            gf = gf + dt_bias.float().view(1, 1, H, D)
        if A_log is not None:
            gf = gf * torch.exp(A_log.float()).view(1, 1, H, 1)
        gf = float(lower_bound) * torch.sigmoid(gf)
    if beta_is_logit:
        bf = torch.sigmoid(bf)

    out = torch.empty((B, T, H, V), dtype=q.dtype, device=q.device)
    state = initial_state.float().clone()
    for b in range(B):
        cur = state[b]  # [H, D, V]
        for start in range(0, T, chunk_size):
            end = min(start + chunk_size, T)
            sz = end - start
            qc = qf[b, start:end].transpose(0, 1)  # [H, sz, D]
            kc = kf[b, start:end].transpose(0, 1)
            vc = vf[b, start:end].transpose(0, 1)
            bc = bf[b, start:end].transpose(0, 1)
            gn = gf[b, start:end].transpose(0, 1).cumsum(1)  # [H, sz, D]
            diff = (gn[:, :, None, :] - gn[:, None, :, :]).clamp(-80.0, 80.0).exp()
            scores = torch.einsum("hik,hjk,hijk->hij", qc, kc, diff)
            gram = torch.einsum("hik,hjk,hijk->hij", kc, kc, diff)
            causal = (scores * scale).tril().to(q.dtype)
            coeffs = (gram * bc[:, :, None]).tril(-1)
            inv = torch.eye(sz, device=q.device, dtype=torch.float32).expand(H, -1, -1).clone()
            for row in range(1, sz):
                inv[:, row, :row] = -(coeffs[:, row, :row, None] * inv[:, :row, :row]).sum(1)
            inv = inv.to(q.dtype)
            eg = gn.clamp(-80.0, 80.0).exp()
            wc = (inv.float() @ (kc * eg * bc[:, :, None]).to(q.dtype).float()).to(q.dtype)
            uc = (inv.float() @ (vc * bc[:, :, None]).to(q.dtype).float()).to(q.dtype)
            scaled_qg = (qc * scale * eg).to(q.dtype)
            kgc = (kc * (gn[:, -1:, :] - gn).clamp(-80.0, 80.0).exp()).to(q.dtype)
            entering = cur.to(q.dtype)
            new_v = (uc.float() - wc.float() @ entering.float()).to(q.dtype)
            res = scaled_qg.float() @ entering.float() + causal.float() @ new_v.float()
            out[b, start:end] = res.transpose(0, 1).to(q.dtype)
            cur = cur * gn[:, -1].clamp(-80.0, 80.0).exp()[:, :, None] + kgc.float().transpose(-1, -2) @ new_v.float()
        state[b] = cur
    return out, state


def make_inputs(B, T, H, D=128, V=128, *, seed=42, device="npu", collinear=False, fused=True):
    gen = torch.Generator(device="cpu").manual_seed(seed)
    if collinear:
        base_k = torch.randn(B, 1, H, D, generator=gen)
        k = (base_k + 0.05 * torch.randn(B, T, H, D, generator=gen)).to(torch.bfloat16)
        q = (base_k + 0.1 * torch.randn(B, T, H, D, generator=gen)).to(torch.bfloat16)
        v = (torch.randn(B, T, H, V, generator=gen) * 0.5).to(torch.bfloat16)
        g = torch.full((B, T, H, D), -0.02, dtype=torch.float32) if not fused else (
            torch.randn(B, T, H, D, generator=gen) * 0.2 - 3.0
        )
        beta = torch.full((B, T, H), 0.95, dtype=torch.float32) if not fused else (
            torch.full((B, T, H), 2.94, dtype=torch.float32)  # sigmoid(2.94) ~ 0.95
        )
    else:
        q = torch.randn(B, T, H, D, generator=gen).to(torch.bfloat16)
        k = torch.randn(B, T, H, D, generator=gen).to(torch.bfloat16)
        v = (torch.randn(B, T, H, V, generator=gen) * 0.5).to(torch.bfloat16)
        if fused:
            g = torch.randn(B, T, H, D, generator=gen) * 0.5
            beta = torch.randn(B, T, H, generator=gen)
        else:
            g = -F.softplus(torch.randn(B, T, H, D, generator=gen)).clamp(max=5.0)
            beta = torch.sigmoid(torch.randn(B, T, H, generator=gen))
    s0 = torch.randn(B, H, D, V, generator=gen, dtype=torch.float32) * 0.1
    a_log = torch.randn(H, generator=gen, dtype=torch.float32) * 0.2 - 1.0
    dt_bias = torch.randn(H, D, generator=gen, dtype=torch.float32) * 0.2
    return (
        q.to(device),
        k.to(device),
        v.to(device),
        g.to(device),
        beta.to(device),
        s0.to(device),
        a_log.to(device),
        dt_bias.to(device),
    )


def main():
    device = os.environ.get("KDA_DEVICE", "npu:0")
    torch.npu.set_device(device)
    all_ok = True

    print("=== Suite 1: Standard Inputs vs FP64 & sgl-kernel-npu Mixed-Prec Ref ===")
    cases = [
        ("B2_T64_H4_P2_unfused", 2, 64, 4, False),
        ("B2_T128_H4_P2_fused", 2, 128, 4, True),
        ("B2_T192_H12_P1_fused", 2, 192, 12, True),
        ("B1_T97_H4_P2_tail", 1, 97, 4, True),
        ("B1_T33_H18_P1_tail", 1, 33, 18, True),
        ("B1_T131_H18_P1_tail", 1, 131, 18, True),
        ("B1_T512_H4_P2_long", 1, 512, 4, True),
    ]
    for name, B, T, H, fused in cases:
        q, k, v, g, beta, s0, a_log, dt_bias = make_inputs(B, T, H, device=device, fused=fused)
        kw = dict(
            use_qk_l2norm=True,
            use_gate_in_kernel=fused,
            lower_bound=-5.0,
            A_log=a_log if fused else None,
            dt_bias=dt_bias if fused else None,
            beta_is_logit=fused,
        )
        t0 = time.perf_counter()
        y, sf = kda.kimi_delta_attention(q, k, v, g, beta, s0, **kw)
        torch.npu.synchronize()
        dt_ms = (time.perf_counter() - t0) * 1e3

        kw_cpu = dict(
            kw,
            A_log=a_log.cpu() if fused else None,
            dt_bias=dt_bias.cpu() if fused else None,
        )
        y64, s64 = kda_ref_fp64(q.cpu(), k.cpu(), v.cpu(), g.cpu(), beta.cpu(), s0.cpu(), **kw_cpu)
        ysgl, ssgl = kda_ref_sgl_mixed(q.cpu(), k.cpu(), v.cpu(), g.cpu(), beta.cpu(), s0.cpu(), **kw_cpu)

        y_rms64, y_max64, _ = rel_metrics(y.cpu(), y64)
        s_rms64, s_max64, _ = rel_metrics(sf.cpu(), s64)
        y_rmss, y_maxs, _ = rel_metrics(y.cpu(), ysgl)
        s_rmss, s_maxs, _ = rel_metrics(sf.cpu(), ssgl)
        ok = (y_rms64 <= 1e-2 and y_max64 <= 2e-2 and s_rms64 <= 1e-2 and s_max64 <= 2e-2)
        all_ok &= ok
        print(
            f"  [{('PASS' if ok else 'FAIL')}] {name:24s} ({dt_ms:6.1f}ms) | "
            f"vsFP64 Y:{y_rms64:.2e}/{y_max64:.2e} S:{s_rms64:.2e}/{s_max64:.2e} | "
            f"vsSGL Y:{y_rmss:.2e}/{y_maxs:.2e} S:{s_rmss:.2e}/{s_maxs:.2e}"
        )

    print("\n=== Suite 2: Collinear Keys (Ill-Conditioned Triangular Solve) vs FP64 ===")
    for name, B, T, H, fused in [
        ("collinear_T128_H4_unfused", 1, 128, 4, False),
        ("collinear_T256_H18_fused", 1, 256, 18, True),
    ]:
        q, k, v, g, beta, s0, a_log, dt_bias = make_inputs(B, T, H, device=device, collinear=True, fused=fused)
        kw = dict(
            use_qk_l2norm=True,
            use_gate_in_kernel=fused,
            lower_bound=-5.0,
            A_log=a_log if fused else None,
            dt_bias=dt_bias if fused else None,
            beta_is_logit=fused,
        )
        y, sf = kda.kimi_delta_attention(q, k, v, g, beta, s0, **kw)
        torch.npu.synchronize()
        kw_cpu = dict(
            kw,
            A_log=a_log.cpu() if fused else None,
            dt_bias=dt_bias.cpu() if fused else None,
        )
        y64, s64 = kda_ref_fp64(q.cpu(), k.cpu(), v.cpu(), g.cpu(), beta.cpu(), s0.cpu(), **kw_cpu)
        ysgl, ssgl = kda_ref_sgl_mixed(q.cpu(), k.cpu(), v.cpu(), g.cpu(), beta.cpu(), s0.cpu(), **kw_cpu)
        y_rms64, y_max64, _ = rel_metrics(y.cpu(), y64)
        s_rms64, s_max64, _ = rel_metrics(sf.cpu(), s64)
        y_rmss, y_maxs, _ = rel_metrics(y.cpu(), ysgl)
        ok = (y_rms64 <= 4e-2 and y_max64 <= 6e-2 and s_rms64 <= 4e-2 and s_max64 <= 6e-2)
        all_ok &= ok
        print(
            f"  [{('PASS' if ok else 'FAIL')}] {name:26s} | "
            f"vsFP64 Y:{y_rms64:.2e}/{y_max64:.2e} S:{s_rms64:.2e}/{s_max64:.2e} | "
            f"vsSGL Y:{y_rmss:.2e}/{y_maxs:.2e}"
        )

    print("\n=== Suite 3: CP Split vs Full Sequence (Aligned & Unaligned) ===")
    for name, B, T, split, H in [
        ("CP_aligned_256=128+128", 2, 256, 128, 12),
        ("CP_aligned_160=64+96", 2, 160, 64, 4),
        ("CP_unaligned_200=100+100", 2, 200, 100, 12),
    ]:
        q, k, v, g, beta, s0, a_log, dt_bias = make_inputs(B, T, H, device=device, fused=True)
        kw = dict(
            use_qk_l2norm=True,
            use_gate_in_kernel=True,
            lower_bound=-5.0,
            A_log=a_log,
            dt_bias=dt_bias,
            beta_is_logit=True,
        )
        y_full, s_full = kda.kimi_delta_attention(q, k, v, g, beta, s0, **kw)
        y1, s1 = kda.kimi_delta_attention(q[:, :split], k[:, :split], v[:, :split], g[:, :split], beta[:, :split], s0, **kw)
        y2, s2 = kda.kimi_delta_attention(q[:, split:], k[:, split:], v[:, split:], g[:, split:], beta[:, split:], s1, **kw)
        torch.npu.synchronize()
        y_cat = torch.cat([y1, y2], dim=1)
        y_rms, y_max, _ = rel_metrics(y_cat.cpu(), y_full.cpu())
        s_rms, s_max, _ = rel_metrics(s2.cpu(), s_full.cpu())
        ok = (y_rms <= 1e-2 and y_max <= 1.5e-2 and s_rms <= 1e-2 and s_max <= 1.5e-2)
        all_ok &= ok
        print(f"  [{('PASS' if ok else 'FAIL')}] {name:26s} | Y:{y_rms:.2e}/{y_max:.2e} S:{s_rms:.2e}/{s_max:.2e}")

    print("\n=== Suite 4: TP Split (Crossing panels=1 <-> panels=2 Boundary) ===")
    B, T, H = 2, 128, 12  # B*H=24 (panels=1) vs split H=6 (B*H=12, panels=2)
    q, k, v, g, beta, s0, a_log, dt_bias = make_inputs(B, T, H, device=device, fused=True)
    y_full, s_full = kda.kimi_delta_attention(
        q, k, v, g, beta, s0,
        use_qk_l2norm=True, use_gate_in_kernel=True, lower_bound=-5.0,
        A_log=a_log, dt_bias=dt_bias, beta_is_logit=True,
    )
    h1 = H // 2
    y_a, s_a = kda.kimi_delta_attention(
        q[:, :, :h1], k[:, :, :h1], v[:, :, :h1], g[:, :, :h1], beta[:, :, :h1], s0[:, :h1],
        use_qk_l2norm=True, use_gate_in_kernel=True, lower_bound=-5.0,
        A_log=a_log[:h1], dt_bias=dt_bias[:h1], beta_is_logit=True,
    )
    y_b, s_b = kda.kimi_delta_attention(
        q[:, :, h1:], k[:, :, h1:], v[:, :, h1:], g[:, :, h1:], beta[:, :, h1:], s0[:, h1:],
        use_qk_l2norm=True, use_gate_in_kernel=True, lower_bound=-5.0,
        A_log=a_log[h1:], dt_bias=dt_bias[h1:], beta_is_logit=True,
    )
    torch.npu.synchronize()
    y_tp = torch.cat([y_a, y_b], dim=2)
    s_tp = torch.cat([s_a, s_b], dim=1)
    y_rms, y_max, _ = rel_metrics(y_tp.cpu(), y_full.cpu())
    s_rms, s_max, _ = rel_metrics(s_tp.cpu(), s_full.cpu())
    ok = (y_rms <= 1e-6 and y_max <= 1e-5 and s_rms <= 1e-6 and s_max <= 1e-5)
    all_ok &= ok
    print(f"  [{('PASS' if ok else 'FAIL')}] TP_B2_T128_H12(P1)_vs_2xH6(P2) | Y:{y_rms:.2e}/{y_max:.2e} S:{s_rms:.2e}/{s_max:.2e}")

    print("\n=== Suite 5: Mega-Segment Workspace Splitting Bit-Exactness ===")
    B, T, H = 2, 512, 12  # 8 chunks; force 1 MB workspace (~13 tasks -> 1 chunk/seg -> 8 segments!)
    q, k, v, g, beta, s0, a_log, dt_bias = make_inputs(B, T, H, device=device, fused=True)
    kw = dict(
        use_qk_l2norm=True, use_gate_in_kernel=True, lower_bound=-5.0,
        A_log=a_log, dt_bias=dt_bias, beta_is_logit=True,
    )
    os.environ.pop("KDA_WY_MAX_WS_MB", None)
    y_1seg, s_1seg = kda.kimi_delta_attention(q, k, v, g, beta, s0, **kw)
    os.environ["KDA_WY_MAX_WS_MB"] = "3"  # ~42 tasks -> 1 chunk/seg (or 2 chunks/seg)
    y_mseg, s_mseg = kda.kimi_delta_attention(q, k, v, g, beta, s0, **kw)
    os.environ.pop("KDA_WY_MAX_WS_MB", None)
    torch.npu.synchronize()
    y_rms, y_max, _ = rel_metrics(y_mseg.cpu(), y_1seg.cpu())
    s_rms, s_max, _ = rel_metrics(s_mseg.cpu(), s_1seg.cpu())
    ok = (y_rms == 0.0 and y_max == 0.0 and s_rms == 0.0 and s_max == 0.0)
    all_ok &= ok
    print(f"  [{('PASS' if ok else 'FAIL')}] MegaSeg_B2_T512_H12_3MB_vs_1seg | Y:{y_rms:.2e}/{y_max:.2e} S:{s_rms:.2e}/{s_max:.2e}")

    print("\nOVERALL:", "PASS" if all_ok else "FAIL")
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
