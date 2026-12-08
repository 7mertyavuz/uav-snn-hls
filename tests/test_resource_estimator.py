"""Tests for analytical HLS resource estimator, quickstart example, and standalone KPI fallback."""

import json
from pathlib import Path
import subprocess
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
BENCH_DIR = REPO_ROOT / "benchmarks"
for _p in (str(REPO_ROOT), str(BENCH_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from hw.hls.estimate_resources import (  # noqa: E402
    dsp_estimate,
    latency_estimate,
    mac_counts,
    mem_estimate,
    power_estimate,
)
from hw.iha_demo.demo_p3a import measure_kpi  # noqa: E402


def test_export_summaries_and_analytical_estimator():
    for fn in ("export_summary.json", "export_summary_iha.json"):
        summary_path = REPO_ROOT / "hw" / "hls" / fn
        assert summary_path.exists()
        with open(summary_path, "r", encoding="utf-8") as fh:
            summary = json.load(fh)

        macs = mac_counts(summary)
        lat = latency_estimate(summary, II=1, per_t_drain=True)
        dsp = dsp_estimate(summary)
        mem = mem_estimate(summary)
        pwr = power_estimate(summary, lat, macs)

        assert macs["dense"] > macs["gated"] > 0
        assert macs["sparsity_gain"] > 5.0
        assert lat["cycles"] > 0 and lat["throughput_ksps"] > 0.0
        assert dsp["upper_parallel"] >= dsp["peak_shared"] > 0
        assert 0.0 < mem["envelope_pct"] < 10.0
        assert pwr["energy_core_nj"] > 0.0 and pwr["core_dyn_power_mw"] > 0.0


def test_quickstart_example_runs():
    script = REPO_ROOT / "examples" / "quickstart_uav_pipeline.py"
    res = subprocess.run(
        [sys.executable, str(script)],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, f"quickstart failed:\n{res.stderr}\n{res.stdout}"
    assert "UAV Synthetic DVS Ego-Motion" in res.stdout
    assert "Kria K26 On-Chip Memory Envelope" in res.stdout


def test_demo_p3a_standalone_kpi_fallback():
    lat, en = measure_kpi()
    assert lat["p999_us"] > 0.0
    assert lat["guaranteed_hz_p999"] > 1000.0
    assert 40.0 < en["supp_mean"] < 70.0
    assert en["en_inh"] < en["en_raw"]
