# UAV Event-Camera Ego-Motion Suppression Benchmarks

[`benchmarks/iha/`](../benchmarks/iha/) and [`hw/iha_demo/`](../hw/iha_demo/) model a synthetic UAV event camera (`16 x 16 x 2` retina = `512` channels, `T = 20` frames, `8` target heading classes) under camera ego-motion and IMU-conditioned background event inhibition (`imu_inhibit`).

> **Scope & Honesty Note:** [`benchmarks/egomotion_data.py`](../benchmarks/egomotion_data.py) is a controlled **synthetic proxy**, not flight-recorded DVS hardware data. This benchmark isolates both what works cleanly (event/energy suppression) and where a naive single-readout setup fails (accuracy loss under aggressive background inhibition).

## Multi-Seed Suppression & SynOps Energy (`iha_energy_multiseed.json`)

Across `6` random seeds (`cap=64`, `epochs=12`, `0.9 pJ/AC` 45 nm accumulate reference):

| Condition | Input Events / Sample | Input SynOps Energy (`nJ`) | Accuracy (`chance = 0.125`) | Notes |
| :--- | :--- | :--- | :--- | :--- |
| Static camera (`noego`) | `620.7 ± 5.3` | `35.75 ± 0.31` | `0.467 ± 0.028` | Clean reference without camera motion |
| Raw ego-motion (`raw`) | `513.5 ± 2.8` | `29.58 ± 0.16` | `0.668 ± 0.015` | `[MEASURED]` Background floods field |
| IMU-conditioned inhibition (`inhib`) | `242.3 ± 5.4` | `13.96 ± 0.31` | `0.198 ± 0.080` | **52.82% ± 0.92% suppression** (`95% CI [52.09%, 53.54%]`) |

**Key takeaway:**
- **Event & Energy Reduction (`[MEASURED]`):** IMU-conditioned gating cuts background event traffic and input SynOps energy by **52.82%** (`29.58 nJ -> 13.96 nJ`), reproducible across all 6 seeds.
- **Accuracy Limitation (`[MEASURED - Negative Result]`):** Under naive spatial-cancellation inhibition paired with a global sum readout, target cues also get attenuated (`0.668 -> 0.198`). In the decoupled static fixed-point pipeline (`hw/iha_demo/demo_p3a.json`), uninhibited inference reaches `0.69375` (`N=160`), bit-identical to C++ HLS C-simulation. Preserving spatial localization under strong ego-motion inhibition remains open work.

## Visual Summary

| Event & Energy Suppression (`6` seeds) | End-to-End KPI Card |
| :---: | :---: |
| ![UAV event suppression](../figures/iha_energy_suppression.png) | ![UAV KPI card](../figures/iha_kpi_card.png) |
