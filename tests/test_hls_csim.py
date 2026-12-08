"""Verify host C++ C-simulation for Vitis HLS inference and learning kernels."""

from pathlib import Path
import re
import shutil
import subprocess

import pytest


REPO_ROOT = Path(__file__).resolve().parents[1]
HLS_DIR = REPO_ROOT / "hw" / "hls"
WEIGHTS_DIR = HLS_DIR / "weights"


@pytest.mark.skipif(shutil.which("g++") is None, reason="g++ compiler not available")
def test_nowa_infer_csim_golden_match(tmp_path):
    """Compile and run tb_nowa.cpp + nowa_infer.cpp; require 64/64 golden match."""
    exe = tmp_path / "tb_nowa_check"
    cmd = [
        "g++",
        "-std=c++17",
        "-O2",
        "-Wall",
        "-Wextra",
        "-Wno-unknown-pragmas",
        "-Werror",
        f"-I{HLS_DIR}",
        f"-I{WEIGHTS_DIR}",
        str(HLS_DIR / "tb_nowa.cpp"),
        str(HLS_DIR / "nowa_infer.cpp"),
        "-o",
        str(exe),
    ]
    comp = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert comp.returncode == 0, f"g++ compilation failed:\n{comp.stderr}"

    run = subprocess.run([str(exe)], capture_output=True, text=True, check=False)
    assert run.returncode == 0, f"tb_nowa runtime failed:\n{run.stderr}\n{run.stdout}"
    assert "64/64 = 1.0000" in run.stdout
    assert "H2 CSIM GECTI" in run.stdout

    match = re.search(r"maks logit mutlak-fark\s*:\s*([0-9.eE+-]+)", run.stdout)
    assert match is not None, f"Could not parse max logit error from:\n{run.stdout}"
    assert float(match.group(1)) < 1e-6


@pytest.mark.skipif(shutil.which("g++") is None, reason="g++ compiler not available")
def test_nowa_learn_kernel_compiles(tmp_path):
    """Verify e-prop learning kernel compiles cleanly under host ap_shim.hpp."""
    obj = tmp_path / "nowa_learn.o"
    cmd = [
        "g++",
        "-std=c++17",
        "-O2",
        "-Wall",
        "-Wextra",
        "-Wno-unknown-pragmas",
        "-Werror",
        "-c",
        f"-I{HLS_DIR}",
        f"-I{WEIGHTS_DIR}",
        str(HLS_DIR / "nowa_learn.cpp"),
        "-o",
        str(obj),
    ]
    comp = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert comp.returncode == 0, f"nowa_learn.cpp compilation failed:\n{comp.stderr}"
    assert obj.exists() and obj.stat().st_size > 0


@pytest.mark.skipif(shutil.which("g++") is None, reason="g++ compiler not available")
def test_nowa_learn_csim_updates_weights(tmp_path):
    """Compile and run tb_nowa_learn.cpp + nowa_learn.cpp; verify weight update & loss drop."""
    exe = tmp_path / "tb_nowa_learn_check"
    cmd = [
        "g++",
        "-std=c++17",
        "-O2",
        "-Wall",
        "-Wextra",
        "-Wno-unknown-pragmas",
        "-Werror",
        f"-I{HLS_DIR}",
        f"-I{WEIGHTS_DIR}",
        str(HLS_DIR / "tb_nowa_learn.cpp"),
        str(HLS_DIR / "nowa_learn.cpp"),
        "-o",
        str(exe),
    ]
    comp = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert comp.returncode == 0, f"tb_nowa_learn compilation failed:\n{comp.stderr}"

    run = subprocess.run([str(exe)], capture_output=True, text=True, check=False)
    assert run.returncode == 0, f"tb_nowa_learn runtime failed:\n{run.stderr}\n{run.stdout}"
    assert "P4C LEARN CSIM GECTI" in run.stdout
