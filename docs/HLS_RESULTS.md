# Vitis HLS C++ Core & Resource Envelope

This document summarizes the measured C-simulation verification and analytical FPGA resource/latency/energy estimates for the synthesizable SNN kernels in [`hw/hls/`](../hw/hls/).

> **Evidence tags:** `[MEASURED]` denotes values directly executed in C-simulation (`g++` with `ap_shim.hpp`) or measured Python event counts. `[ESTIMATED]` denotes analytical scheduling, DSP/BRAM, and 45 nm CMOS energy models from [`hw/hls/estimate_resources.py`](../hw/hls/estimate_resources.py). `[PENDING]` denotes on-board Vitis HLS synthesis and Kria K26 hardware execution.

## Architecture Overview

- **Inference kernel ([`nowa_infer.hpp`](../hw/hls/nowa_infer.hpp), [`nowa_infer.cpp`](../hw/hls/nowa_infer.cpp)):** Two-block (`L=2`) diagonal spiking state-space model (`sel_dt=False`, soft reset `A`, LayerNorm on block 1 via LUT-based [`fixed_rsqrt.hpp`](../hw/hls/fixed_rsqrt.hpp)). Store points are quantized via static `ap_fixed<W, I, AP_RND, AP_SAT>` / `ap_ufixed` templates while inner accumulators remain wide (48-bit equivalent). Verified against Python fixed-point golden vectors in [`tb_nowa.cpp`](../hw/hls/tb_nowa.cpp).
- **Learning kernel ([`nowa_learn.hpp`](../hw/hls/nowa_learn.hpp), [`nowa_learn.cpp`](../hw/hls/nowa_learn.cpp)):** Forward eligibility-trace e-prop update (`e_ij(t) = a_j * e_ij(t-1) + sc_j * u_i(t)`), designed for on-chip continual weight updates (`W_in_rw`, `Wo_rw`). Host C++17 C-simulation verified via [`tb_nowa_learn.cpp`](../hw/hls/tb_nowa_learn.cpp) (`[MEASURED]` weight updates finite, non-zero eligibility/readout delta, and sample cross-entropy loss reduced `1.7777 -> 0.0000` over `8` steps).
- **Dual build target:** The exact same C++ source compiles on host Linux/macOS/Windows via [`ap_shim.hpp`](../hw/hls/ap_shim.hpp) for bit-accurate C-simulation (`-Wall -Wextra -Wno-unknown-pragmas -Werror`), and under Vitis HLS via `-DNOWA_USE_AP_FIXED` using [`run_hls.tcl`](../hw/hls/run_hls.tcl) targeting XCK26 (`xck26-sfvc784-2LV-c`).

## Summary of Results (Kria KV260 / XCK26 @ 300 MHz)

| Metric | Temporal Profile (`100 -> 48 -> 6`, `T=50`) | UAV DVS Profile (`512 -> 64 -> 8`, `T=20`) | Status |
| :--- | :--- | :--- | :--- |
| Golden C-sim class match (`64` samples) | `64/64 (1.0000)` | `64/64 (1.0000)` | `[MEASURED]` |
| Max logit absolute error vs Python fixed-point | `4.688e-09` (`4.7e-09`) | `4.7e-09` | `[MEASURED]` |
| e-prop C-sim weight update (`tb_nowa_learn.cpp`) | Loss `1.7777 -> 0.0000` (`8` steps, `max \|dWo\| = 0.293`) | — | `[MEASURED]` |
| Dense MACs / sample | `365,088` | `742,912` | `[MEASURED]` |
| Spike-gated MACs / sample | `28,543.0` | `42,899.2` | `[MEASURED]` |
| Sparsity gain (`dense / gated`) | `12.79x` | `17.32x` | `[MEASURED]` |
| Latency (`II=1`, realistic per-`t` drain) | `10,508` cycles (`35.03 us`) | `5,572` cycles (`18.57 us`) | `[ESTIMATED]` |
| Throughput (`II=1`, per-`t` drain) | `28.55 ksps` | `53.84 ksps` | `[ESTIMATED]` |
| DSP slices (peak shared / upper parallel) | `106` / `154` (`12.34%` of `1,248`) | `518` / `582` (`46.63%` of `1,248`) | `[ESTIMATED]` |
| Total on-chip weight + state memory | `0.067 Mb` (`2` BRAM, `0.25%` of `26.6 Mb`) | `0.296 Mb` (`9` BRAM, `1.11%` of `26.6 Mb`) | `[ESTIMATED]` |
| Core dynamic energy & power (45 nm model) | `39.96 nJ/sample` (`1.14 mW`) | `60.06 nJ/sample` (`3.23 mW`) | `[ESTIMATED]` |
| Vivado / Vitis bitstream & board power | — | — | `[PENDING]` |

> **Important hardware caveat:** The estimated `1.14 mW`–`3.23 mW` power numbers reflect *SNN core compute + SRAM dynamic energy only* (scaled from a 45 nm CMOS reference model). Full Zynq UltraScale+ MPSoC board power (PS Cortex-A53, DDR, clocks, PMIC) has a separate ~`2`–`5 W` platform baseline.

## Reproducing Locally

```bash
make csim csim-learn
python -m hw.hls.estimate_resources
python -m hw.hls.estimate_resources export_summary_iha.json
```
