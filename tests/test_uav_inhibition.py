"""Unit tests for synthetic UAV DVS ego-motion generation and IMU event inhibition."""

from pathlib import Path
import sys

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
BENCH_DIR = REPO_ROOT / "benchmarks"
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

from benchmarks.egomotion_data import imu_inhibit, make_egomotion  # noqa: E402


def test_make_egomotion_shapes_and_range():
    X, IMU, y = make_egomotion(n_per_class=4, n_classes=8, R=16, T=20, seed=0)
    assert X.shape == (32, 20, 512)
    assert IMU.shape == (32, 20, 2)
    assert y.shape == (32,)
    assert set(np.unique(X)).issubset({0.0, 1.0})
    assert set(np.unique(y)) == set(range(8))


def test_imu_inhibit_suppresses_background_events():
    X, IMU, _ = make_egomotion(n_per_class=6, n_classes=8, R=16, T=20, seed=0)
    X_inh = imu_inhibit(X, IMU, R=16, eta=1.0)
    assert X_inh.shape == X.shape
    assert float(X_inh.min()) >= 0.0
    # Frame t=0 has no previous frame, so it must stay unchanged.
    assert np.array_equal(X_inh[:, 0], X[:, 0])
    suppression = 1.0 - float(X_inh.sum()) / float(X.sum())
    assert 0.30 < suppression < 0.80
