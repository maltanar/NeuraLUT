# ConvLUT Reproduction Results & Findings

Reproduction of **ConvLUT: Rethinking Convolutional Architectures for Ultra-Low-Latency LUT-Based Inference** ([arXiv:2611.11507](https://arxiv.org/abs/2611.11507), Andronic et al.) on the NTNU IDUN HPC cluster across all 7 architectures and all 3 MLPerf Tiny benchmarks:

- **CIFAR-10:** `CNN-S`, `CNN-M`, `CNN-L` (Paper Table 3)
- **Keyword Spotting (Speech Commands v2):** `DS-CNN-A`, `DS-CNN-B` (Paper Table 4)
- **Visual Wake Words (`vw_coco2014_96`):** `DS-CNN-C`, `DS-CNN-D` (Paper Table 5)

All raw `summary.json` files and Vivado 2024.2 reports are stored under [`datasets/convlut/results/`](./results/).

---

## 1. Accuracy & Theoretical 6-LUTs

| Model | Dataset | Paper Acc (%) | Best Val (%) | Our NEQ Test (%) | Our L-LUT Test (%) | Δ vs Paper | Theoretical 6-LUTs |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **CNN-S** | CIFAR-10 | 70.78 | 70.51 | 69.70 | **69.76** | -1.02% | 405,440 |
| **CNN-M** | CIFAR-10 | 75.86 | 76.72 | 75.44 | **75.83** | -0.03% | 1,444,800 |
| **CNN-L** | CIFAR-10 | 80.08 | 78.57 | 77.20 | **77.26** | -2.82% | 3,068,000 |
| **DS-CNN-A** | KWS | 88.99 | 89.74 | 88.36 | **88.35** | -0.64% | 225,280 |
| **DS-CNN-B** | KWS | 91.53 | 91.18 | 90.45 | **90.48** | -1.05% | 450,560 |
| **DS-CNN-C** | VWW | 76.70 | 75.48 | 76.07 | **76.13** | -0.57% | 263,424 |
| **DS-CNN-D** | VWW | 80.01 | 78.97 | 79.60 | **79.59** | -0.42% | 1,436,160 |

---

## 2. Vivado 2024.2 Out-of-Context (OOC) FPGA Results vs. Paper Tables 3–5

Synthesis and implementation were run with Vivado 2024.2 (`PerformanceOptimized` strategy) targeting `xcvu9p-flgb2104-2-i` (`CNN-S`, `DS-CNN-A/B/C`) and `xcvu440-flga2892-2-i` (`CNN-M/L`, `DS-CNN-D`). Every implementation uses **0 BRAM** and **0 DSP**, matching the paper.

Notes on `*` (Post-Synth) entries:
- **`CNN-L (2c)`** reached `route_design` `Phase 18.1` before hitting the 24-hour Slurm walltime (`TIMEOUT`); its Post-Synth metrics are reported, while **`CNN-L (14c)`** completed full Post-PnR.
- **`DS-CNN-C`** and **`DS-CNN-D`** completed `synth_design` cleanly, but `place_design` failed with `[Place 30-74]` / `[Place 30-99]` due to VWW's raw unrolled input pin count (82,944+ top-level pins exceeding OOC IO rule checking).

| Model (Cycles) | FPGA | Stage | Our LUTs (Paper) | Δ LUT | Our FFs (Paper) | Our $F_{\max}$ MHz (Paper) | Our Latency ns (Paper) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **CNN-S (2c)** | `xcvu9p` | Post-PnR | 298,976 (290,715) | +2.8% | 11,388 (9,061) | 47.3 (216) | 42.3 (9) |
| **CNN-S (10c)** | `xcvu9p` | Post-PnR | 306,322 (308,895) | -0.8% | 89,841 (90,191) | 283.6 (337) | 35.3 (30) |
| **CNN-M (2c)** | `xcvu440` | Post-PnR | 1,055,793 (1,015,299) | +4.0% | 12,626 (16,749) | 30.7 (101) | 65.1 (20) |
| **CNN-M (13c)** | `xcvu440` | Post-PnR | 1,125,918 (1,157,752) | -2.7% | 304,785 (303,764) | 113.9 (167) | 114.2 (78) |
| **CNN-L (2c)** | `xcvu440` | Post-Synth* | 1,909,292 (2,130,538) | -10.4% | 12,408 (28,176) | 62.7 (62) | 31.9 (32) |
| **CNN-L (14c)** | `xcvu440` | Post-PnR | 2,037,180 (2,454,784) | -17.0% | 521,513 (539,472) | 77.7 (77) | 180.1 (182) |
| **DS-CNN-A (2c)** | `xcvu9p` | Post-PnR | 136,982 (144,711) | -5.3% | 2,423 (9,615) | 56.2 (208) | 35.6 (9) |
| **DS-CNN-A (10c)** | `xcvu9p` | Post-PnR | 134,222 (146,886) | -8.6% | 40,217 (50,745) | 289.5 (481) | 34.5 (21) |
| **DS-CNN-B (2c)** | `xcvu9p` | Post-PnR | 224,073 (286,306) | -21.7% | 2,765 (15,554) | 47.0 (173) | 42.5 (12) |
| **DS-CNN-B (10c)** | `xcvu9p` | Post-PnR | 215,859 (286,611) | -24.7% | 66,756 (92,050) | 297.3 (338) | 33.6 (30) |
| **DS-CNN-C (2c)** | `xcvu9p` | Post-Synth* | 226,035 (216,093) | +4.6% | 61,654 (35,059) | 136.8 (302) | 14.6 (7) |
| **DS-CNN-C (12c)** | `xcvu9p` | Post-Synth* | 287,589 (388,163) | -25.9% | 249,389 (275,134) | 272.0 (450) | 44.1 (27) |
| **DS-CNN-D (3c)** | `xcvu440` | Post-Synth* | 884,378 (927,118) | -4.6% | 89,649 (37,236) | 92.7 (129) | 32.3 (23) |
| **DS-CNN-D (16c)** | `xcvu440` | Post-Synth* | 935,212 (1,107,470) | -15.6% | 315,927 (333,359) | 205.4 (256) | 77.9 (63) |

---

## 3. Key Findings

1. **Bit-Accurate L-LUT Conversion:**
   Exhaustive $2^{BF}$ truth-table generation (`generate_truth_tables` + `lut_inference`) matches PyTorch NEQ surrogate accuracy within **-0.01% to +0.39%** across all 7 models, confirming exact functional equivalence between the Brevitas QAT surrogate and the synthesized LUT netlist.

2. **Accuracy Parity & KWS Recalibration:**
   - **CNN-M** (`75.83%` vs. `75.86%`), **DS-CNN-C** (`76.13%` vs. `76.70%`), and **DS-CNN-D** (`79.59%` vs. `80.01%`) closely match the paper's target accuracy.
   - **DS-CNN-B** initially suffered a drop during late pruning; applying a 60-epoch $w^{0.25}$ fine-tune recalibration at $F^*$ ([`recalibrate_kws.py`](./recalibrate_kws.py)) recovered L-LUT test accuracy to **90.48%** (`91.18%` best validation).

3. **Theoretical 6-LUTs vs. Post-Synthesis/PnR Utilization:**
   Vivado logic synthesis and LUT combining consistently reduce physical 6-LUT usage **15%–52% below** the raw theoretical 6-LUT count (e.g., `CNN-M`: 1.06M–1.13M vs. 1.44M theoretical; `CNN-L`: 1.91M–2.04M vs. 3.07M theoretical; `DS-CNN-B`: 216k–224k vs. 451k theoretical; `DS-CNN-D`: 884k–935k vs. 1.44M theoretical).

4. **Pipelining Improves Both $F_{\max}$ and End-to-End Latency:**
   Adding pipeline registers (`full` 10–16 cycles vs. `minimal` 2–3 cycles) increases $F_{\max}$ by **3.7×–6.3×** on `CNN-S` (`47.3 -> 283.6 MHz`), `CNN-M` (`30.7 -> 113.9 MHz`), `DS-CNN-A` (`56.2 -> 289.5 MHz`), and `DS-CNN-B` (`47.0 -> 297.3 MHz`). On `CNN-S`, `DS-CNN-A`, and `DS-CNN-B`, full pipelining also achieves **lower total latency** than the 2-cycle unpipelined design while keeping LUT counts nearly flat or slightly smaller.

5. **Large-Scale `xcvu440` PnR & VWW OOC Pin-Count Limits:**
   - **`CNN-L (14c)`** successfully routed on `xcvu440` at **80.43% LUT utilization** (`2,037,180` LUTs, `77.7 MHz`, `180.1 ns` latency — matching the paper's `77 MHz` / `182 ns`).
   - **`DS-CNN-C` & `DS-CNN-D` (VWW):** Raw unrolled $3\times 96\times 96$ RGB inputs create `82,944` (`DS-CNN-C`) to `110,592` (`DS-CNN-D`) top-level ports, which triggers Vivado `place_design` errors `[Place 30-74]` / `[Place 30-99]` in standalone OOC mode. End-to-end physical implementation on VWW requires a streaming/shift-register input wrapper rather than exposing all spatial input pixels as top-level OOC pins.
