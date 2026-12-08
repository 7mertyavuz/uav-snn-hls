"""Unit tests for dynamic fixed-point quantization and Kria K26 SRAM budgets."""

from pathlib import Path
import sys

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
BENCH_DIR = REPO_ROOT / "benchmarks"
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

from hw.fixedpoint.fxp import (  # noqa: E402
    DSP_A_BITS,
    DSP_ACC_BITS,
    DSP_B_BITS,
    FxpFormat,
    choose_format,
    quantize,
)
from hw.fixedpoint.mem_budget import ON_CHIP_MB, footprint, max_capacity  # noqa: E402


def test_fxp_format_saturation_and_rounding():
    fmt = FxpFormat(total_bits=8, frac_bits=4, signed=True)
    assert fmt.max_code == 127
    assert fmt.min_code == -128
    assert np.isclose(fmt.scale, 1.0 / 16.0)

    vals = np.array([-20.0, -0.5, 0.0, 0.25, 20.0], dtype=np.float64)
    q = fmt.quantize(vals)
    assert q[0] == fmt.min_val
    assert q[-1] == fmt.max_val
    assert np.isclose(q[1], -0.5)
    assert np.isclose(q[3], 0.25)
    assert fmt.last_saturation > 0.0


def test_choose_format_and_dsp_constants():
    assert (DSP_A_BITS, DSP_B_BITS, DSP_ACC_BITS) == (27, 18, 48)
    rng = np.random.default_rng(42)
    x = rng.normal(0.0, 0.5, size=(64, 32))
    fmt = choose_format(x, total_bits=8, signed=True, headroom=0)
    qx = quantize(x, total_bits=8, signed=True, headroom=0)
    assert qx.shape == x.shape
    assert np.max(np.abs(qx - x)) <= fmt.scale + 1e-12


def test_kria_k26_memory_envelope_and_eligibility_bound():
    fp_inf = footprint(n_in=512, n_out=8, n=64, L=2, with_elig=False)
    fp_lrn = footprint(n_in=512, n_out=8, n=64, L=2, with_elig=True)
    assert fp_lrn["total_with_elig_mb"] > fp_inf["total_mb"]
    assert fp_lrn["total_with_elig_mb"] < ON_CHIP_MB

    cap_inf = max_capacity(n_in=512, n_out=8, L=2, with_elig=False)
    cap_lrn = max_capacity(n_in=512, n_out=8, L=2, with_elig=True)
    assert cap_inf["n"] == 1619
    assert cap_lrn["n"] == 847
    assert cap_lrn["n"] < cap_inf["n"]
