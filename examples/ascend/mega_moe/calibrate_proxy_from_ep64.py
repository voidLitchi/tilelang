"""Calibrate single-node 8-card EP64 proxy model against real 64-card EP64 measurements.

Reads:
  --proxy-json : single-node 8-card baseline JSON (e.g. decode_ep64_baseline.json)
  --ep64-json  : real 8-node 64-card results JSON (from bench_ep64_stage4.py)

Outputs a Markdown calibration report comparing:
  1. End-to-end latency across T=4, 16, 24, 96 (uniform), 96 (skew), 192
  2. Real 64-card 5-stage breakdown (URMA vs MTE+Sentinel vs MTE non-Sentinel) vs 8-card proxy
  3. Empirical cross-node communication delta (Delta T_meta, Delta T_first_wave, Delta T_tail_comm)
     and calibrated cycle-delay injection settings for stage4_ep64_proxy_bench.py.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ep64-json", required=True)
    p.add_argument("--proxy-json", default="")
    p.add_argument("--out-md", default="")
    args = p.parse_args()

    ep64 = json.loads(Path(args.ep64_json).read_text(encoding="utf-8"))
    proxy = json.loads(Path(args.proxy_json).read_text(encoding="utf-8")) if args.proxy_json and Path(args.proxy_json).exists() else {}

    lines = ["# Real 64-Card EP64 Calibration & Benchmark Summary", ""]
    m = ep64.get("meta", {})
    ac_mode = m.get("ascendc_combine_mode", "MTE")
    ac_urma_ref = m.get("ascendc_urma_ref_t96") or {"max_us": 220.83, "mean_us": 212.07, "min_us": 204.14, "r0_aic_mad": 73.94}
    lines.append(
        f"- Cluster: `{m.get('num_nodes')}x{m.get('local_world_size')} = {m.get('num_ranks')} ranks`, "
        f"`E={m.get('E')}` (`E_local={m.get('E_local')}`), `H={m.get('H')}`, `I={m.get('I')}`, `K={m.get('K')}`, `SH={m.get('SH')}`, "
        f"`ws96={m.get('ws96_bytes'):,} B`, trace clock=`{m.get('sys_counter_freq_mhz', 1000.0)} MHz`, "
        f"container `deep_gemm` mode=`{ac_mode}`."
    )
    lines.append("")

    # Table 1: Primary T=96 variants (including GLM soft_clamp, SGLang+GLM, and 1:1 URMA AscendC comparison)
    c96 = ep64["cases"].get("T96_uniform", {})
    if c96:
        lines.append("## 1. Primary Spec `T=96` (Uniform) — TileLang URMA vs AscendC")
        lines.append("| Mode | 64-Card Max (us) | Mean (us) | Min (us) | Spread (us) | R0 `aic_mad` | R0 `aiv_vec` | vs URMA AscendC | Accuracy / Determinism |")
        lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |")
        live_ac_max = c96.get("AscendC_DeepGEMM", {}).get("max_us", 0.0)
        urma_ref_max = live_ac_max if (ac_mode == "URMA" and live_ac_max > 0) else ac_urma_ref["max_us"]
        urma_ref_label = "live" if (ac_mode == "URMA" and live_ac_max > 0) else "ref"
        rows_t1 = [
            ("`TL_URMA_Sentinel`", c96.get("TL_URMA_Sentinel")),
            ("`TL_URMA_Sentinel_BaseSched`", c96.get("TL_URMA_Sentinel_BaseSched")),
            ("`TL_URMA_Sentinel_RouteB`", c96.get("TL_URMA_Sentinel_RouteB")),
            ("`TL_URMA_GLM_soft_clamp`", ep64["cases"].get("T96_uniform_GLM_soft_clamp")),
            ("`TL_URMA_SGLang_GLM`", ep64["cases"].get("T96_uniform_SGLang_GLM")),
            ("`TL_URMA_SGLang_GLM_BaseSched`", ep64["cases"].get("T96_uniform_SGLang_GLM_BaseSched")),
            ("`TL_URMA_SGLang_GLM_RouteB`", ep64["cases"].get("T96_uniform_SGLang_GLM_RouteB")),
            ("`TL_MTE_Sentinel`", c96.get("TL_MTE_Sentinel")),
            ("`TL_MTE_NoSentinel`", c96.get("TL_MTE_NoSentinel")),
            (f"`AscendC_DeepGEMM ({ac_mode})`", c96.get("AscendC_DeepGEMM")),
        ]
        for label, d in rows_t1:
            if not d or d.get("skipped"):
                continue
            acc = []
            if "det_neq_4runs" in d:
                acc.append(f"det4={d['det_neq_4runs']}")
            elif "det_neq" in d:
                acc.append(f"det={d['det_neq']}")
            if "neq_vs_urma" in d:
                acc.append(f"neq_vs_urma={d['neq_vs_urma']}")
            if "neq_vs_tl_urma" in d:
                acc.append(f"neq_vs_tl={d['neq_vs_tl_urma']}")
            if "cos_fp32" in d:
                acc.append(f"cos={d['cos_fp32']}")
            if "masked_cos_fp32" in d:
                acc.append(f"masked_cos={d['masked_cos_fp32']}")
            if "urma_rows" in d and d["urma_rows"]:
                acc.append(f"urma_rows={d['urma_rows']:,}")
            vs_str = f"`{d['max_us']/urma_ref_max:.4f}x` ({d['max_us']-urma_ref_max:+.2f}us, {urma_ref_label})" if urma_ref_max > 0 else "—"
            lines.append(
                f"| {label} | **{d['max_us']:.2f}** | {d['mean_us']:.2f} | {d['min_us']:.2f} | {d['spread_us']:.2f} | "
                f"{d.get('r0_aic_mad', 0.0):.1f}% | {d.get('r0_aiv_vec', 0.0):.1f}% | {vs_str} | {', '.join(acc)} |"
            )
        if ac_mode != "URMA":
            lines.append(
                f"| `AscendC_URMA_Ref (B09)` | **{ac_urma_ref['max_us']:.2f}** | {ac_urma_ref['mean_us']:.2f} | {ac_urma_ref['min_us']:.2f} | "
                f"{ac_urma_ref['max_us']-ac_urma_ref['min_us']:.2f} | {ac_urma_ref['r0_aic_mad']:.1f}% | {ac_urma_ref.get('r0_aiv_vec', 31.1):.1f}% | `1.0000x` (ref) | B09 URMA AscendC baseline |"
            )
        lines.append("")

    # Table 2: Shapes & proxy comparison
    proxy_map = {}
    if isinstance(proxy, dict):
        for r in (proxy.get("records") or proxy.get("results") or []):
            proxy_map[r.get("tag", "")] = r

    lines.append(f"## 2. EP64 Shape Sweep vs Single-Node 8-Card Proxy (Container AscendC mode: `{ac_mode}`)")
    lines.append(f"| Case | EP64 TL URMA Max (us) | EP64 AscendC ({ac_mode}) Max (us) | TL/AC | `neq` | 8-Card Proxy TL (us) | Empirical Inter-Node Delta (us) |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
    tag_pairs = [
        ("T4_uniform", "G1_ep64_B4_s1"),
        ("T16_uniform", "G2_ep64_B16_s1"),
        ("T24_uniform", "G3_ep64_B4_s6"),
        ("T96_uniform", "P1_ep64_uniform_r98"),
        ("T96_skew_p1.1", "P2_ep64_skew_worst8"),
        ("T192_uniform", "G4_ep64_B32_s6"),
    ]
    for ck, ptag in tag_pairs:
        c = ep64["cases"].get(ck)
        if not c or "TL_URMA_Sentinel" not in c:
            continue
        tl_u = c["TL_URMA_Sentinel"]["max_us"]
        ac_d = c.get("AscendC_DeepGEMM", {})
        ac_u = ac_d.get("max_us", 0.0)
        neq = ac_d.get("neq_vs_tl_urma", "—")
        pr = proxy_map.get(ptag, {})
        pr_tl = pr.get("tl_max_us", pr.get("tl_us"))
        pr_str = f"{pr_tl:.2f}" if isinstance(pr_tl, (int, float)) else "—"
        delta_str = f"{tl_u - pr_tl:+.2f}" if isinstance(pr_tl, (int, float)) else "—"
        ac_str = f"{ac_u:.2f}" if ac_u and ac_u > 0 else "—"
        ratio_str = f"`{tl_u/ac_u:.4f}x`" if ac_u and ac_u > 0 else "—"
        lines.append(f"| `{ck}` | **{tl_u:.2f}** | {ac_str} | {ratio_str} | `{neq}` | {pr_str} | **{delta_str}** |")
        for alt_key, alt_suffix in [("TL_URMA_Sentinel_BaseSched", "_BaseSched"), ("TL_URMA_Sentinel_RouteB", "_RouteB")]:
            if alt_key in c:
                rb_u = c[alt_key]["max_us"]
                rb_neq = c[alt_key].get("neq_vs_urma", "—")
                rb_ratio = f"`{rb_u/ac_u:.4f}x`" if ac_u and ac_u > 0 else "—"
                rb_delta = f"{rb_u - pr_tl:+.2f}" if isinstance(pr_tl, (int, float)) else "—"
                lines.append(f"| `{ck}{alt_suffix}` | **{rb_u:.2f}** | {ac_str} | {rb_ratio} | `neq={rb_neq}` | {pr_str} | **{rb_delta}** |")
    lines.append("")

    # Table 3: 5-stage hardware trace breakdown
    traces = ep64.get("traces", {})
    if traces:
        lines.append("## 3. Real 64-Card 5-Stage Hardware Breakdown (64-Rank Max / Mean, us)")
        lines.append("| Trace Case | `T_meta` | `T_first_wave_wait` | `T_compute_main` | `T_aiv0_weights` | `T_tail_comm` | `T_final_reduce` | `T_cleanup` | `T_total` |")
        lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        for tname, td in traces.items():
            def fmt(k):
                return f"{td[k]['max']:.1f} ({td[k]['mean']:.1f})" if k in td else "—"
            lines.append(
                f"| `{tname}` | {fmt('T_meta_us')} | {fmt('T_first_wave_wait_us')} | {fmt('T_compute_main_us')} | {fmt('T_aiv0_weights_us')} | {fmt('T_tail_comm_us')} | {fmt('T_final_reduce_us')} | {fmt('T_cleanup_us')} | **{fmt('T_total_cyc_us')}** |"
            )
        lines.append("")

    report = "\n".join(lines)
    if args.out_md:
        Path(args.out_md).write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
