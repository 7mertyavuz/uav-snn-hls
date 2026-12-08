# Contributing to `uav-snn-hls`

Thank you for your interest in contributing! This repository focuses on reproducible fixed-point SNN emulation, synthesizable Vitis HLS C++ kernels, and honest UAV event-camera suppression benchmarks.

## Development Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Verification Checks

Before opening a pull request, please ensure all checks pass locally:

1. **HLS C-simulation (`g++`):**
   ```bash
   g++ -std=c++17 -O2 -Ihw/hls -Ihw/hls/weights \
       hw/hls/tb_nowa.cpp hw/hls/nowa_infer.cpp -o tb_nowa_check
   ./tb_nowa_check
   ```
2. **Python syntax & unit tests:**
   ```bash
   python -W error::SyntaxWarning -m compileall -q .
   pytest tests/ -v
   ```

## Honesty & Evidence Policy

Every benchmark or hardware metric added to documentation must clearly distinguish between:
- `[MEASURED]`: Directly executed and observed in code, C-sim, or hardware.
- `[ESTIMATED]`: Analytical resource, latency, or 45 nm CMOS energy model.
- `[PENDING]`: Measurements requiring on-board FPGA/DVS hardware.
