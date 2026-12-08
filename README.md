# `uav-snn-hls`

**Quantized Spiking State-Space Model (SNN) Inference & e-prop Hardware Core (Vitis HLS + Fixed-Point Emulation + UAV Event-Camera Benchmarks)**

[![CI](https://github.com/7mertyavuz/uav-snn-hls/actions/workflows/ci.yml/badge.svg)](https://github.com/7mertyavuz/uav-snn-hls/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776AB.svg)](pyproject.toml)
[![C++17 / Vitis HLS](https://img.shields.io/badge/C%2B%2B17-Vitis%20HLS-00599C.svg)](hw/hls/nowa_infer.cpp)

> **Türkçe Özet:** Bu depo, Zynq UltraScale+ (Kria K26 / XCK26) hedef donanımı için geliştirilen sabit-nokta Spiking SSM2 çekirdeğini, host `g++` ve Vitis HLS (`ap_fixed`) ile birebir derlenebilen C++ çıkarım/e-prop öğrenme modüllerini ve İHA DVS olay kamerası arka-plan bastırma kıyaslamalarını içerir. Tüm metrikler `[MEASURED]` (ölçülü), `[ESTIMATED]` (analitik model) ve `[PENDING]` (kart-üzeri donanım) etiketleriyle dürüst biçimde ayrılmıştır.

---

## Architecture & Pipeline

```mermaid
flowchart LR
    A["DVS Event Stream (16x16x2 = 512 ch) + IMU Shift"] --> B["IMU-Conditioned Event Gate (benchmarks/iha)"]
    B --> C["Quantized SpikingSSM2 (hw/fixedpoint: W8_V16_D18 / W4_V8_D8)"]
    C --> D["Static ap_fixed Export (hw/hls/export_weights.py)"]
    D --> E["Vitis HLS C++ Kernels (nowa_infer.cpp / nowa_learn.cpp)"]
    E --> F["Host C-Sim (g++ ap_shim.hpp) & Kria XCK26 Synthesis (run_hls.tcl)"]
```

## Verified Hardware & Benchmark Summary

| Domain | Key Result | Evidence | Details |
| :--- | :--- | :--- | :--- |
| **HLS C-Simulation (`nowa_infer.cpp`)** | `64/64 (1.0000)` exact class match vs Python fixed-point (`max logit diff: 4.688e-09`) | `[MEASURED]` | [HLS Results](docs/HLS_RESULTS.md) |
| **Event Sparsity Gain** | `12.79x` temporal (`365,088 -> 28,543` MACs), `17.32x` UAV (`742,912 -> 42,899` MACs) | `[MEASURED]` | [HLS Results](docs/HLS_RESULTS.md) |
| **XCK26 Analytical Footprint (`512->64->8`)** | `5,572` cycles (`18.57 us`, `53.84 ksps` @ 300 MHz), `46.63%` DSP (`582/1,248`), `1.11%` SRAM (`0.296 / 26.6 Mb`) | `[ESTIMATED]` | [HLS Results](docs/HLS_RESULTS.md) |
| **UAV Event Suppression (`6` seeds)** | `52.82% ± 0.92%` (`95% CI [52.09%, 53.54%]`) input event & energy cut (`29.58 -> 13.96 nJ`) | `[MEASURED]` | [UAV Benchmarks](docs/UAV_BENCHMARKS.md) |
| **UAV Decoupled Fixed-Point Decision** | `0.69375` accuracy (`N=160`, `chance=0.125`); naive global-inhibition accuracy drop (`0.668 -> 0.198`) noted | `[MEASURED]` | [UAV Benchmarks](docs/UAV_BENCHMARKS.md) |
| **Min Lossless Quantization (`W4/V8/D8`)** | `0.0` accuracy loss on temporal (`1.0`) and baseline UAV (`0.65`) proxies | `[MEASURED]` | [Fixed-Point Results](docs/FIXEDPOINT_RESULTS.md) |
| **On-Chip Learning Envelope (`Kria K26`)** | `847` max neurons with eligibility trace vs `1,619` inference-only (`52.3%`); prune reclaims `50%` SRAM cleanly | `[ESTIMATED]` | [Fixed-Point Results](docs/FIXEDPOINT_RESULTS.md) |
| **On-Board FPGA + Physical DVS/IMU** | Live Kria KV260 bitstream timing & board power | `[PENDING]` | — |

---

## Visual Evidence

| Fixed-Point Quantization Sweep | On-Chip Learning Capacity Envelope |
| :---: | :---: |
| ![Quantization Sweep](figures/fxp_quant_sweep.png) | ![Learning Envelope](figures/fxp_learn_sweep.png) |

| Multi-Seed UAV Event Suppression | End-to-End KPI Summary |
| :---: | :---: |
| ![UAV Energy Suppression](figures/iha_energy_suppression.png) | ![UAV KPI Card](figures/iha_kpi_card.png) |

---

## Quickstart

### 1. Run Vitis HLS C-Simulation (Linux / macOS / Windows `g++`)

```bash
g++ -std=c++17 -O2 -Wall -Wextra -Ihw/hls -Ihw/hls/weights \
    hw/hls/tb_nowa.cpp hw/hls/nowa_infer.cpp -o /tmp/tb_nowa_check
/tmp/tb_nowa_check
```

Expected verification tail:
```text
  pred golden-esleme : 64/64 = 1.0000
  maks logit mutlak-fark : 4.688e-09
  H2 CSIM GECTI
```

### 2. Set Up Python Environment & Run Checks (`Makefile` or direct CLI)

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Run both inference and e-prop C-simulations + Python suite via Makefile
make csim csim-learn
make example
make lint test
```

You can also invoke each step directly:
```bash
python -W error::SyntaxWarning -m compileall -q .
python examples/quickstart_uav_pipeline.py
pytest tests/ -v
```

### 3. Run Analytical FPGA Resource & Fixed-Point Checks

```bash
python -m hw.hls.estimate_resources
python -m hw.hls.estimate_resources export_summary_iha.json
python -c "from hw.fixedpoint.mem_budget import footprint; print(footprint(512, 8, 64, 2, with_elig=True))"
```

---

## Repository Layout

```text
uav-snn-hls/
├── hw/
│   ├── fixedpoint/          # Bit-accurate fixed-point emulator, DSP48E2 & Kria SRAM budget
│   ├── hls/                 # Synthesizable C++17 / Vitis HLS inference & e-prop kernels + C-sim testbenches
│   │   └── weights/         # Static quantized weight header & 64-sample golden test vectors
│   └── iha_demo/            # UAV DVS decision-path & pipeline scripts (with standalone JSON fallback)
├── benchmarks/
│   ├── spiking_ssm2.py      # Spiking State-Space Model core (NumPy / optional CuPy)
│   ├── egomotion_data.py    # Synthetic DVS ego-motion + IMU inhibition proxy
│   └── iha/                 # Multi-seed UAV suppression & energy benchmarks
├── examples/                # Self-contained quickstart CLI (DVS gating + FXP + SRAM budget)
├── docs/                    # Technical notes (HLS_RESULTS, FIXEDPOINT_RESULTS, UAV_BENCHMARKS)
├── figures/                 # Sweep, suppression, and KPI figures
├── tests/                   # Automated pytest verification (C-sim inference/e-prop, estimator, UAV gating)
├── CITATION.cff
├── CODE_OF_CONDUCT.md
├── CONTRIBUTING.md
├── Makefile
├── SECURITY.md
└── pyproject.toml
```

## License

Released under the [MIT License](LICENSE).
