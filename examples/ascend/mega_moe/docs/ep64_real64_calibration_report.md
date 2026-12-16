# Real 64-Card EP64 Calibration & Benchmark Summary (Round 3: `I6/2612170153`, commit `9c6692e8`)

- Cluster: `8x8 = 64 ranks`, `E=576` (`E_local=9`), `H=7168`, `I=3072`, `K=8`, `SH=1`, `ws96=339,738,624 B`, trace clock=`1000.0 MHz`, container `deep_gemm` mode=`MTE`.

## 1. Primary Spec `T=96` (Uniform) — TileLang URMA vs AscendC
| Mode | 64-Card Max (us) | Mean (us) | Min (us) | Spread (us) | R0 `aic_mad` | R0 `aiv_vec` | vs URMA AscendC | Accuracy / Determinism |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `TL_URMA_Sentinel` | **218.19** | 214.01 | 208.81 | 9.38 | 70.6% | 35.2% | `0.9880x` (-2.64us, ref) | det4=0, cos=0.999996, urma_rows=43,042 |
| `TL_URMA_Sentinel_RouteB` | **222.17** | 218.08 | 213.20 | 8.97 | 68.9% | 34.5% | `1.0061x` (+1.34us, ref) | det=0, neq_vs_urma=0, urma_rows=43,042 |
| `TL_URMA_GLM_soft_clamp` | **219.80** | 215.17 | 210.06 | 9.74 | 70.2% | 37.1% | `0.9953x` (-1.03us, ref) | det=0, cos=0.999996, urma_rows=43,042 |
| `TL_URMA_SGLang_GLM` | **217.11** | 212.68 | 207.25 | 9.86 | 71.1% | 38.4% | `0.9832x` (-3.72us, ref) | det=0, cos=1.0, masked_cos=1.0, urma_rows=43,042 |
| `TL_URMA_SGLang_GLM_RouteB` | **219.71** | 216.00 | 210.78 | 8.93 | 69.3% | 37.8% | `0.9949x` (-1.12us, ref) | det=0, neq_vs_urma=0, urma_rows=43,042 |
| `TL_MTE_Sentinel` | **274.30** | 263.94 | 255.73 | 18.57 | 57.3% | 30.7% | `1.2421x` (+53.47us, ref) | det=0, neq_vs_urma=0 |
| `TL_MTE_NoSentinel` | **273.38** | 270.30 | 265.21 | 8.17 | 56.5% | 26.4% | `1.2380x` (+52.55us, ref) | det=0, neq_vs_urma=0 |
| `AscendC_DeepGEMM (MTE)` | **291.50** | 281.23 | 275.27 | 16.23 | 55.7% | 23.1% | `1.3200x` (+70.67us, ref) | neq_vs_tl=0 |
| `AscendC_URMA_Ref (B09)` | **220.83** | 212.07 | 204.14 | 16.69 | 73.9% | 31.1% | `1.0000x` (ref) | B09 URMA AscendC baseline |

## 2. EP64 Shape Sweep vs Single-Node 8-Card Proxy (Container AscendC mode: `MTE`)
| Case | EP64 TL URMA Max (us) | EP64 AscendC (MTE) Max (us) | TL/AC | `neq` | 8-Card Proxy TL (us) | Empirical Inter-Node Delta (us) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `T4_uniform` | **144.55** | 162.11 | `0.8917x` | `0` | 134.18 | **+10.37** |
| `T16_uniform` | **151.82** | 168.35 | `0.9018x` | `0` | 136.95 | **+14.87** |
| `T24_uniform` | **154.62** | 170.85 | `0.9050x` | `0` | 138.49 | **+16.13** |
| `T96_uniform` | **218.19** | 291.50 | `0.7485x` | `0` | 190.24 | **+27.95** |
| `T96_uniform_RouteB` | **222.17** | 291.50 | `0.7622x` | `neqA=0` | 190.24 | **+31.93** |
| `T96_skew_p1.1` | **274.07** | 344.32 | `0.7960x` | `0` | 234.58 | **+39.49** |
| `T96_skew_p1.1_RouteB` | **276.60** | 344.32 | `0.8033x` | `neqA=0` | 234.58 | **+42.02** |
| `T192_uniform` | **389.82** | 511.45 | `0.7622x` | `0` | 330.03 | **+59.79** |

## 3. Real 64-Card 5-Stage Hardware Breakdown (64-Rank Max / Mean, us)
| Trace Case | `T_meta` | `T_first_wave_wait` | `T_compute_main` | `T_aiv0_weights` | `T_tail_comm` | `T_final_reduce` | `T_cleanup` | `T_total` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `T96_uniform_URMA` | 36.1 (23.7) | 25.4 (15.3) | 178.4 (162.0) | 173.7 (152.8) | 3.5 (0.4) | 44.9 (30.2) | 0.8 (0.5) | **221.5 (216.7)** |
| `T96_uniform_URMA_RouteB` | 36.9 (24.1) | 28.0 (13.9) | 183.1 (160.6) | 180.9 (158.4) | 7.0 (5.1) | 41.9 (27.9) | 0.7 (0.5) | **224.3 (218.2)** |
| `T96_uniform_MTE_Sent` | 36.5 (24.7) | 28.3 (15.5) | 216.7 (189.5) | 204.8 (175.4) | 33.8 (21.2) | 56.8 (29.0) | 0.7 (0.5) | **276.5 (264.9)** |
| `T96_uniform_MTE_NoSent` | 32.0 (22.2) | 22.4 (14.6) | 205.8 (183.1) | 195.0 (170.0) | 21.0 (1.4) | 85.0 (60.6) | 0.0 (0.0) | **267.1 (265.5)** |
| `T96_skew_URMA` | 30.3 (22.5) | 43.0 (28.8) | 236.9 (199.5) | 227.8 (190.9) | 0.0 (0.0) | 83.7 (45.5) | 0.8 (0.5) | **276.1 (268.0)** |
| `T96_skew_URMA_RouteB` | 33.1 (22.6) | 40.8 (27.5) | 234.4 (194.4) | 233.3 (193.3) | 3.8 (3.3) | 88.6 (49.4) | 0.7 (0.5) | **275.0 (270.2)** |
| `T4_uniform_URMA` | 20.9 (16.2) | 11.3 (6.9) | 118.8 (112.2) | 111.5 (105.2) | 0.0 (0.0) | 22.0 (9.6) | 0.7 (0.5) | **144.4 (138.5)** |
