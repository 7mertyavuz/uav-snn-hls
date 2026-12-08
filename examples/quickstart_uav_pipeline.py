"""Self-contained quickstart demonstrating UAV DVS event gating, fixed-point quantization, and Kria K26 SRAM budgets."""

from pathlib import Path
import sys

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
BENCH_DIR = REPO_ROOT / "benchmarks"
for _p in (str(REPO_ROOT), str(BENCH_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from benchmarks.egomotion_data import imu_inhibit, make_egomotion  # noqa: E402
from hw.fixedpoint.fxp import choose_format  # noqa: E402
from hw.fixedpoint.mem_budget import ON_CHIP_MB, footprint, max_capacity  # noqa: E402

E_AC_PJ = 0.9  # 45 nm CMOS FP accumulate reference energy (pJ)


def main() -> None:
    print("=" * 72)
    print("uav-snn-hls quickstart: UAV DVS suppression + Fixed-Point + Kria K26")
    print("=" * 72)

    # 1. Synthetic UAV DVS ego-motion + IMU-conditioned background suppression
    n_ch = 64
    X, imu, y = make_egomotion(n_per_class=6, n_classes=8, R=16, T=20, seed=0)
    X_inh = imu_inhibit(X, imu, R=16, eta=1.0)
    ev_raw = float(X.sum()) / len(X)
    ev_inh = float(X_inh.sum()) / len(X_inh)
    supp_pct = 100.0 * (1.0 - ev_inh / ev_raw)
    en_raw_nj = ev_raw * n_ch * E_AC_PJ / 1e3
    en_inh_nj = ev_inh * n_ch * E_AC_PJ / 1e3

    print("\n[1] UAV Synthetic DVS Ego-Motion & IMU Gating (R=16, T=20, N=48)")
    print(f"    tensor shape          : {X.shape}, classes={len(set(y.tolist()))}")
    print(f"    events/sample raw->inh: {ev_raw:.1f} -> {ev_inh:.1f} (-{supp_pct:.1f}%)")
    print(f"    input SynOps energy   : {en_raw_nj:.2f} nJ -> {en_inh_nj:.2f} nJ (@ 0.9 pJ/AC)")

    # 2. Fixed-point quantization check (W8/V16 vs W4/V8)
    rng = np.random.default_rng(7)
    w_sample = rng.normal(0.0, 0.25, size=(512, 64))
    v_sample = rng.normal(0.0, 0.80, size=(64, 64))

    print("\n[2] Dynamic Fixed-Point Quantization Precision")
    for label, w_bits, v_bits in [("Conservative W8/V16", 8, 16), ("Compact W4/V8", 4, 8)]:
        w_fmt = choose_format(w_sample, total_bits=w_bits, signed=True, headroom=0)
        v_fmt = choose_format(v_sample, total_bits=v_bits, signed=True, headroom=1)
        w_q = w_fmt.quantize(w_sample)
        v_q = v_fmt.quantize(v_sample)
        w_err = float(np.max(np.abs(w_q - w_sample)))
        v_err = float(np.max(np.abs(v_q - v_sample)))
        print(
            f"    {label:20s}: W_lsb={w_fmt.scale:.3e} max|err|={w_err:.3e} | "
            f"V_lsb={v_fmt.scale:.3e} max|err|={v_err:.3e} sat={v_fmt.last_saturation:.2%}"
        )

    # 3. Kria K26 SRAM footprint and learning capacity envelope
    fp_inf = footprint(n_in=512, n_out=8, n=64, L=2, with_elig=False)
    fp_lrn = footprint(n_in=512, n_out=8, n=64, L=2, with_elig=True)
    cap_inf = max_capacity(n_in=512, n_out=8, L=2, with_elig=False)
    cap_lrn = max_capacity(n_in=512, n_out=8, L=2, with_elig=True)

    print(f"\n[3] Kria K26 On-Chip Memory Envelope ({ON_CHIP_MB:.1f} Mb total SRAM)")
    print(f"    512->64->8 inference  : {fp_inf['total_mb']:.4f} Mb ({100.0 * fp_inf['frac_envelope']:.2f}%)")
    print(f"    512->64->8 + e-prop   : {fp_lrn['total_with_elig_mb']:.4f} Mb ({100.0 * fp_lrn['frac_envelope_elig']:.2f}%)")
    print(f"    max hidden neurons    : infer={cap_inf['n']} vs +elig={cap_lrn['n']}")
    print("=" * 72)


if __name__ == "__main__":
    main()
