"""Automated tests for NI USRP-2900 Antenna Benchmark Suite."""

from __future__ import annotations

import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from antenna_benchmark_core import (
    BenchmarkConfig,
    MockUSRP2900Controller,
    auto_calibrate_gains,
    compare_runs,
    compute_psd_metrics,
    export_comparison_csv,
    export_comparison_plot,
    export_run_csv,
    load_run_json,
    run_benchmark_sweep,
    save_run_json,
)


def test_psd_metrics_exact_tone_power_and_snr():
    fs = 2.0e6
    n = 16384
    t = np.arange(n) / fs
    amp = 0.25  # 20*log10(0.25) = -12.041 dBFS
    rng = np.random.default_rng(123)
    noise = 1e-4 * (rng.normal(size=n) + 1j * rng.normal(size=n))
    iq = (amp * np.exp(1j * 2.0 * np.pi * 250e3 * t) + noise).astype(np.complex64)

    m = compute_psd_metrics(iq, sample_rate_hz=fs, tone_offset_hz=250e3, fft_size=4096)
    expected_dbfs = 20.0 * math.log10(amp)
    assert abs(m["tone_power_dbfs"] - expected_dbfs) < 0.25
    assert abs(m["peak_power_dbfs"] - expected_dbfs) < 0.25
    assert m["tone_snr_db"] > 60.0
    assert not m["clipped"]


def test_psd_metrics_detects_clipping():
    fs = 2.0e6
    t = np.arange(8192) / fs
    iq = (0.96 * np.exp(1j * 2.0 * np.pi * 100e3 * t)).astype(np.complex64)
    m = compute_psd_metrics(iq, sample_rate_hz=fs, tone_offset_hz=100e3)
    assert m["clipped"] is True
    assert m["peak_iq"] >= 0.90


def test_config_validation_rejects_tx_rx_conflict():
    cfg = BenchmarkConfig(mode="active_loopback", rx_port="TX/RX")
    with pytest.raises(ValueError, match="RX2"):
        cfg.validate()


def test_mock_ab_sweep_and_comparison_accuracy(tmp_path: Path):
    cfg = BenchmarkConfig(
        mode="active_loopback",
        start_freq_hz=2400e6,
        stop_freq_hz=2480e6,
        step_freq_hz=10e6,
        sample_rate_hz=2.0e6,
        rx_port="RX2",
        rx_gain_db=40.0,
        tx_gain_db=45.0,
        bursts_per_freq=2,
        settle_ms=0.0,
        use_mock=True,
    )

    sdr_old = MockUSRP2900Controller(profile="old", seed=1)
    sdr_new = MockUSRP2900Controller(profile="new", seed=2)

    run_old = run_benchmark_sweep(sdr_old, cfg, antenna_name="Old Whip")
    run_new = run_benchmark_sweep(sdr_new, cfg, antenna_name="New Patch")

    assert len(run_old.points) == 9
    assert len(run_new.points) == 9

    # Expected simulated delta at 2.44 GHz: new(+3.0) - old(-0.5 - 9*(0.08/0.12)^2 = -4.5) = +7.5 dB
    comp = compare_runs(run_old, run_new)
    idx_2440 = int(np.argmin(np.abs(comp.freqs_mhz - 2440.0)))
    assert abs(comp.delta_primary_db[idx_2440] - 7.5) < 0.5
    assert "OUTPERFORMS" in comp.verdict
    assert comp.warnings == []

    # Roundtrip JSON, CSV, and PNG plot
    json_old = save_run_json(run_old, tmp_path / "old.json")
    loaded_old = load_run_json(json_old)
    assert loaded_old.antenna_name == "Old Whip"
    assert len(loaded_old.points) == 9

    csv_single = export_run_csv(run_old, tmp_path / "old.csv")
    csv_comp = export_comparison_csv(comp, tmp_path / "comp.csv")
    png_comp = export_comparison_plot(comp, tmp_path / "comp.png")
    assert csv_single.exists() and csv_single.stat().st_size > 100
    assert csv_comp.exists() and csv_comp.stat().st_size > 100
    assert png_comp.exists() and png_comp.stat().st_size > 5000


def test_config_mismatch_generates_warnings():
    cfg1 = BenchmarkConfig(
        mode="passive_rx",
        start_freq_hz=2400e6,
        stop_freq_hz=2440e6,
        step_freq_hz=20e6,
        rx_gain_db=35.0,
        settle_ms=0.0,
        use_mock=True,
    )
    cfg2 = BenchmarkConfig(
        mode="passive_rx",
        start_freq_hz=2400e6,
        stop_freq_hz=2440e6,
        step_freq_hz=20e6,
        rx_gain_db=50.0,
        settle_ms=0.0,
        use_mock=True,
    )
    r1 = run_benchmark_sweep(MockUSRP2900Controller("old"), cfg1, "A")
    r2 = run_benchmark_sweep(MockUSRP2900Controller("new"), cfg2, "B")
    comp = compare_runs(r1, r2)
    assert any("RX gain mismatch" in w for w in comp.warnings)


def test_cli_end_to_end_mock(tmp_path: Path):
    cli = Path(__file__).resolve().parent / "antenna_benchmark_cli.py"
    old_json = tmp_path / "cli_old.json"
    new_json = tmp_path / "cli_new.json"
    diff_png = tmp_path / "cli_diff.png"
    diff_csv = tmp_path / "cli_diff.csv"

    subprocess.run(
        [
            sys.executable, str(cli), "sweep",
            "--mode", "active_loopback",
            "--start-mhz", "2420", "--stop-mhz", "2460", "--step-mhz", "20",
            "--bursts", "1", "--name", "CLI_Old", "--out", str(old_json),
            "--mock", "--mock-profile", "old",
        ],
        check=True,
    )
    subprocess.run(
        [
            sys.executable, str(cli), "sweep",
            "--mode", "active_loopback",
            "--start-mhz", "2420", "--stop-mhz", "2460", "--step-mhz", "20",
            "--bursts", "1", "--name", "CLI_New", "--out", str(new_json),
            "--mock", "--mock-profile", "new",
        ],
        check=True,
    )
    subprocess.run(
        [
            sys.executable, str(cli), "compare",
            str(old_json), str(new_json),
            "--plot", str(diff_png), "--csv", str(diff_csv),
        ],
        check=True,
    )
    assert diff_png.exists() and diff_png.stat().st_size > 5000
    assert diff_csv.exists() and diff_csv.stat().st_size > 50


def test_auto_calibrate_gains_prevents_clipping():
    cfg = BenchmarkConfig(
        mode="active_loopback",
        start_freq_hz=2400e6,
        stop_freq_hz=2480e6,
        rx_gain_db=72.0,
        tx_gain_db=75.0,
        settle_ms=0.0,
        use_mock=True,
    )
    sdr = MockUSRP2900Controller(profile="new", seed=7)
    rx_g, tx_g, peak_iq = auto_calibrate_gains(sdr, cfg)
    assert rx_g < 72.0
    assert peak_iq < 0.85


def test_quick_dashboard_offscreen_smoke(monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PyQt5 import QtWidgets
    from quick_antenna_dashboard import QuickAntennaDashboard

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    win = QuickAntennaDashboard(force_mock=True)
    assert "USRP-2900" in win.windowTitle()
    assert win.hw_ready is True
    assert win.btn_measure.isEnabled() is True

    # Two measurements with neutral flat simulator must be consistent (< 0.5 dB RMS)
    cfg = win._make_config()
    sdr1 = MockUSRP2900Controller(profile="flat", seed=10)
    sdr2 = MockUSRP2900Controller(profile="flat", seed=11)
    r1 = run_benchmark_sweep(sdr1, cfg, "Run #1")
    r2 = run_benchmark_sweep(sdr2, cfg, "Run #2")
    comp = compare_runs(r1, r2)
    rms = float(np.sqrt(np.mean(comp.delta_primary_db**2)))
    assert rms < 0.5
    win.close()

