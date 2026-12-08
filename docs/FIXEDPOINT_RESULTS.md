# Fixed-Point Quantization & On-Chip Learning Memory Envelope

[`hw/fixedpoint/`](../hw/fixedpoint/) provides a bit-faithful NumPy fixed-point emulator (block dynamic fixed-point with round-to-nearest-even and saturation) plus Xilinx DSP48E2 (`27 x 18 -> 48`-bit) and Kria K26 (`5.06 Mb` BRAM + `18.0 Mb` URAM = `26.6 Mb` envelope) capacity checks.

## Quantization Sensitivity (`sweep_results.json`)

The bit-width sweep evaluates isolated and joint quantization of weights (`W`), membrane/activation state (`V`), and decay multipliers (`decay`) across both benchmarks:

- **Default production configuration (`W8_V16_D18`):** Matches baseline accuracy (`1.0` on temporal task) and keeps relative spike-activity energy drift under `0.34%` (`0.19%` temporal, `0.33%` UAV).
- **Minimum lossless joint asymmetric format (`common_asymmetric_format`):** `W=4, V=8, decay=8` bits achieves `1.0` temporal accuracy (`0.0` loss) and `0.65` on the baseline UAV proxy (`0.0` loss).

![Fixed-point quantization sweep](../figures/fxp_quant_sweep.png)

## On-Chip Learning Capacity & Grow/Prune Envelope (`learn_envelope_results.json`)

On-chip e-prop learning stores an `(n_in x n_ch)` eligibility trace matrix per synapse, roughly halving the maximum neuron capacity that fits within the Kria K26 `26.6 Mb` on-chip SRAM envelope (evaluated at UAV dimensions `n_in=512, n_out=8, L=2, w_bits=8, v_bits=16, decay_bits=18`):

| Mode | Max Hidden Neurons (`n_max`) | Ratio vs Inference |
| :--- | :--- | :--- |
| Inference only (`with_elig=False`) | `1,619` | `1.00x` |
| On-chip e-prop learning (`with_elig=True`) | `847` | `0.523x` |

Progressive structural growth (`grow`) followed by apoptotic pruning (`prune`) manages memory utilization dynamically without retraining from scratch:

| Stage | Operation | Active Neurons (`n`) | Accuracy | Memory w/ Eligibility (`Mb`) | Envelope Share (`26.6 Mb`) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| 1 | `grow` | `16` | `0.784` | `0.198` | `0.74%` |
| 2 | `grow` | `32` | `0.936` | `0.407` | `1.53%` |
| 3 | `grow` | `48` | `1.000` | `0.629` | `2.36%` |
| 4 | `grow` | `64` | `1.000` | `0.862` | `3.24%` |
| 5 | `prune` | `32` | `1.000` | `0.407` | `1.53%` |

![Fixed-point learning envelope sweep](../figures/fxp_learn_sweep.png)
