"""Run FP64 reference checks for prefill and two decode paths on Ascend."""
import argparse
from unittest.mock import patch

import tilelang

import torch
import torch_npu  # noqa: F401

try:
    from kimi_delta_attention import kimi_delta_attention, kimi_delta_attention_bench, precompile
except ImportError:
    from examples.ascend.kimi_delta_attention import kimi_delta_attention, kimi_delta_attention_bench, precompile


def reference(q, k, v, g, beta, state):
    q, k, v, g, beta, state = (x.double() for x in (q, k, v, g, beta, state))
    q = q / (q.square().sum(-1, keepdim=True) + 1e-6).sqrt() / q.size(-1) ** 0.5
    k = k / (k.square().sum(-1, keepdim=True) + 1e-6).sqrt()
    outputs = []
    for t in range(q.size(1)):
        key = k[:, t, :, :, None]
        state = state * g[:, t, :, :, None].exp()
        pred = (key * state).sum(-2)
        delta = (v[:, t] - pred) * beta[:, t, :, None]
        state = state + key * delta.unsqueeze(-2)
        outputs.append((q[:, t, :, :, None] * state).sum(-2))
    return torch.stack(outputs, dim=1), state


def run(device, name, b, t, h, d):
    gen = torch.Generator().manual_seed(20261206)
    size = (b, t, h, d)
    q, k, v = (torch.empty(size).uniform_(-0.2, 0.2, generator=gen).bfloat16() for _ in range(3))
    g = torch.empty(size).uniform_(-0.1, -0.001, generator=gen)
    beta = torch.empty(size[:-1]).uniform_(0.1, 0.9, generator=gen)
    state = torch.empty(b, h, d, d).uniform_(-0.1, 0.1, generator=gen)
    args = (q, k, v, g, beta, state)
    ref = reference(*args)
    fn = kimi_delta_attention if t > 1 else kimi_delta_attention_bench
    y, final = fn(*(x.to(device) for x in args), use_qk_l2norm=True, scaleValue=-1.0)
    for output, target, dtype, rtol in ((y, ref[0], q.dtype, 0.008), (final, ref[1], state.dtype, 2e-5)):
        assert output.dtype == dtype and output.device == device
        torch.testing.assert_close(output.cpu().double(), target, atol=2e-6, rtol=rtol)
    print("PASS", name, size, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", type=int, default=0)
    index = parser.parse_args().device
    torch.npu.set_device(index)
    torch.set_num_threads(1)
    device = torch.device(f"npu:{index}")
    with patch.object(tilelang, "compile", wraps=tilelang.compile) as compile_kernel:
        for d in (64, 128):
            before = compile_kernel.call_count
            expected_kernels = 4 if d == 128 else 3
            precompile(d, d, torch.bfloat16, device=device)
            assert compile_kernel.call_count == before + expected_kernels
            prepared = compile_kernel.call_count
            for b, t, h in (
                (1, 1, 4), (1, 64, 8), (2, 31, 16), (3, 1, 16),
                (1, 32, 32), (1, 33, 33), (2, 95, 4), (1, 2, 8),
                (65, 1, 16), (1, 129, 16), (1, 1, 1), (5, 64, 8),
            ):
                run(device, "decode" if t == 1 else "prefill", b, t, h, d)
                assert compile_kernel.call_count == prepared, (b, t, h, d)
            print(f"D={d}: {expected_kernels} precompiled kernels, 0 additional compilations", flush=True)
