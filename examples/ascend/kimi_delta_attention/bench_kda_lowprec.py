"""Pure-device cold-HBM profiler benchmark for kda_wy_ring."""

import csv
import glob
import os
import shutil
import sys
import tempfile

import torch
import torch_npu

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kimi_delta_attention as kda


def alloc_case(B, T, H, D=128, V=128, device="npu:0"):
    q = torch.randn(B, T, H, D, dtype=torch.bfloat16, device=device)
    k = torch.randn(B, T, H, D, dtype=torch.bfloat16, device=device)
    v = torch.randn(B, T, H, V, dtype=torch.bfloat16, device=device).mul_(0.5)
    g = torch.randn(B, T, H, D, dtype=torch.float32, device=device).mul_(0.5)
    beta = torch.randn(B, T, H, dtype=torch.float32, device=device)
    s0 = torch.randn(B, H, D, V, dtype=torch.float32, device=device).mul_(0.1)
    a_log = torch.randn(H, dtype=torch.float32, device=device).mul_(0.2).sub_(1.0)
    dt_bias = torch.randn(H, D, dtype=torch.float32, device=device).mul_(0.2)
    return q, k, v, g, beta, s0, a_log, dt_bias


def measure_case(name, B, T, H, fused=True, iters=10, device="npu:0"):
    D = V = 128
    # Size per slot in bytes (Q,K,V,Y BF16 + G FP32)
    slot_bytes = B * T * H * D * (4 * 2 + 4)
    # Rotate slots so working set > 320 MB (exceeds 128 MB L2) when affordable
    if slot_bytes < 320 * 1024 * 1024:
        n_slots = min(16, max(2, (384 * 1024 * 1024 + slot_bytes - 1) // slot_bytes))
    else:
        n_slots = 1
    slots = [alloc_case(B, T, H, D, V, device) for _ in range(n_slots)]

    def run_slot(idx):
        q, k, v, g, beta, s0, a_log, dt_bias = slots[idx]
        return kda.kimi_delta_attention(
            q, k, v, g, beta, s0,
            use_qk_l2norm=True,
            use_gate_in_kernel=fused,
            lower_bound=-5.0,
            A_log=a_log if fused else None,
            dt_bias=dt_bias if fused else None,
            beta_is_logit=fused,
        )

    # Warmup (compile + warm runtime)
    for w in range(3):
        run_slot(w % n_slots)
    torch.npu.synchronize()

    tmpdir = tempfile.mkdtemp(prefix="kda_prof_")
    try:
        cfg = torch_npu.profiler._ExperimentalConfig(
            profiler_level=torch_npu.profiler.ProfilerLevel.Level1,
            aic_metrics=torch_npu.profiler.AiCMetrics.PipeUtilization,
        )
        with torch_npu.profiler.profile(
            activities=[torch_npu.profiler.ProfilerActivity.NPU],
            experimental_config=cfg,
            on_trace_ready=torch_npu.profiler.tensorboard_trace_handler(tmpdir),
        ):
            for i in range(iters):
                run_slot(i % n_slots)
            torch.npu.synchronize()

        csvs = glob.glob(os.path.join(tmpdir, "**", "kernel_details.csv"), recursive=True)
        s1_durs = []
        s2_durs = []
        other_durs = []
        knames = []
        for path in csvs:
            with open(path, newline="") as f:
                for row in csv.DictReader(f):
                    nm = row.get("Name", "")
                    nml = nm.lower()
                    if "kda" in nml:
                        dur = float(row["Duration(us)"])
                        if nm not in knames:
                            knames.append(nm)
                        if "stage1" in nml:
                            s1_durs.append(dur)
                        elif "stage2" in nml:
                            s2_durs.append(dur)
                        else:
                            other_durs.append(dur)

        if s1_durs and s2_durs:
            # Group by iteration: each call may launch n_segs pairs of (stage1, stage2)
            n_segs = max(1, len(s1_durs) // iters)
            iter_totals = []
            iter_s1 = []
            iter_s2 = []
            for i in range(min(iters, len(s1_durs) // n_segs, len(s2_durs) // n_segs)):
                t1 = sum(s1_durs[i * n_segs : (i + 1) * n_segs])
                t2 = sum(s2_durs[i * n_segs : (i + 1) * n_segs])
                iter_s1.append(t1)
                iter_s2.append(t2)
                iter_totals.append(t1 + t2)
            iter_totals.sort()
            iter_s1.sort()
            iter_s2.sort()
            med_us = iter_totals[len(iter_totals) // 2] if iter_totals else float("nan")
            min_us = iter_totals[0] if iter_totals else float("nan")
            s1_med = iter_s1[len(iter_s1) // 2] if iter_s1 else 0.0
            s2_med = iter_s2[len(iter_s2) // 2] if iter_s2 else 0.0
            klabel = f"2stg(x{n_segs}) S1={s1_med:6.1f} S2={s2_med:6.1f}"
        else:
            all_durs = other_durs + s1_durs + s2_durs
            nk_per_iter = max(1, len(all_durs) // iters) if len(all_durs) >= iters else 1
            if nk_per_iter > 1:
                iter_totals = sorted(
                    sum(all_durs[i * nk_per_iter : (i + 1) * nk_per_iter])
                    for i in range(min(iters, len(all_durs) // nk_per_iter))
                )
                med_us = iter_totals[len(iter_totals) // 2] if iter_totals else float("nan")
                min_us = iter_totals[0] if iter_totals else float("nan")
                klabel = f"multi(x{nk_per_iter}) " + (knames[0][:16] if knames else "?")
            else:
                durs = sorted(all_durs)
                med_us = durs[len(durs) // 2] if durs else float("nan")
                min_us = durs[0] if durs else float("nan")
                klabel = (knames[0][:26] if knames else "?")

        # Essential I/O bytes: Q,K,V,Y (BF16) + G (FP32) + Beta (FP32) + S0,Sf (FP32)
        io_bytes = B * T * H * D * (4 * 2 + 4) + B * T * H * 4 + 2 * B * H * D * V * 4
        eff_bw_gbs = (io_bytes / 1e9) / (med_us / 1e6) if med_us > 0 else 0.0
        # WY BF16 Cube FLOPs per 64-token chunk: 11.010048M FLOPs/chunk
        chunks = (T + 63) // 64
        bf16_flops = B * H * chunks * 11_010_048.0
        tflops = (bf16_flops / 1e12) / (med_us / 1e6) if med_us > 0 else 0.0
        mfu_bf16 = tflops / 432.0 * 100.0
        print(
            f"{name:22s} | {klabel:29s} | med={med_us:9.1f} us (min={min_us:8.1f} us) | "
            f"BF16={tflops:6.1f} TFLOPS (MFU={mfu_bf16:4.1f}%) | BW={eff_bw_gbs:6.0f} GB/s | slots={n_slots}"
        )
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)
        del slots
        torch.npu.empty_cache()


def main():
    device = os.environ.get("KDA_DEVICE", "npu:0")
    mode = os.environ.get("KDA_WY_MODE", "twostage")
    torch.npu.set_device(device)
    print(f"=== KDA WY Pure-Device Profiler Benchmark (mode={mode}, {device}, Ascend950DT 32AIC, 432 TFLOPS BF16, 4.0 TB/s HBM) ===")
    cases = [
        ("B1_T4096_H12_fused", 1, 4096, 12, True, 10),
        ("B1_T8192_H12_fused", 1, 8192, 12, True, 10),
        ("B1_T8192_H12_unfused", 1, 8192, 12, False, 10),
        ("B2_T8192_H12_fused", 2, 8192, 12, True, 10),
        ("B1_T8192_H32_fused", 1, 8192, 32, True, 10),
        ("B5_T4096_H12_fused", 5, 4096, 12, True, 10),
        ("B5_T8192_H12_fused", 5, 8192, 12, True, 10),
        ("B5_T8192_H12_unfused", 5, 8192, 12, False, 10),
        ("B5_T8192_H32_fused", 5, 8192, 32, True, 10),
        ("B5_T8192_H32_unfused", 5, 8192, 32, False, 10),
        ("B5_T153600_H12_fused", 5, 153600, 12, True, 5),
        ("B5_T153600_H12_unfused", 5, 153600, 12, False, 5),
        ("B5_T153600_H32_fused", 5, 153600, 32, True, 3),
    ]
    for args in cases:
        measure_case(*args, device=device)


if __name__ == "__main__":
    main()
