"""Interactive PyQt5 + Matplotlib Antenna Benchmark GUI for NI USRP-2900.

Launch directly via `launch_antenna_benchmark.bat` or `python antenna_benchmark_gui.py`.
Supports `--mock` to run with the physics-accurate simulator without hardware.
"""

from __future__ import annotations

import argparse
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.backends.backend_qt5agg import NavigationToolbar2QT as NavigationToolbar
from matplotlib.figure import Figure
from PyQt5 import QtCore, QtGui, QtWidgets

try:
    from .antenna_benchmark_core import (
        BAND_PRESETS,
        HAS_UHD,
        BenchmarkConfig,
        BenchmarkRun,
        ComparisonResult,
        FreqPointResult,
        compare_runs,
        compute_psd_metrics,
        create_sdr_controller,
        export_comparison_csv,
        export_comparison_plot,
        export_run_csv,
        load_run_json,
        run_benchmark_sweep,
        save_run_json,
    )
except ImportError:
    from antenna_benchmark_core import (
        BAND_PRESETS,
        HAS_UHD,
        BenchmarkConfig,
        BenchmarkRun,
        ComparisonResult,
        FreqPointResult,
        compare_runs,
        compute_psd_metrics,
        create_sdr_controller,
        export_comparison_csv,
        export_comparison_plot,
        export_run_csv,
        load_run_json,
        run_benchmark_sweep,
        save_run_json,
    )


RESULTS_DIR = Path(__file__).resolve().parent / "results"


# =============================================================================
# Background Worker Threads
# =============================================================================


class SweepWorker(QtCore.QThread):
    """Executes a frequency sweep in a background thread."""

    sig_point = QtCore.pyqtSignal(int, int, object)  # idx, total, FreqPointResult
    sig_finished = QtCore.pyqtSignal(object, str)  # BenchmarkRun, slot ("baseline"|"candidate")
    sig_error = QtCore.pyqtSignal(str)

    def __init__(
        self,
        cfg: BenchmarkConfig,
        antenna_name: str,
        notes: str,
        slot: str,
        mock_profile: str = "old",
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.antenna_name = antenna_name
        self.notes = notes
        self.slot = slot
        self.mock_profile = mock_profile
        self.stop_event = threading.Event()

    def request_stop(self) -> None:
        self.stop_event.set()

    def run(self) -> None:
        sdr = None
        try:
            sdr = create_sdr_controller(
                use_mock=self.cfg.use_mock,
                device_args=self.cfg.device_args,
                mock_profile=self.mock_profile,
            )

            def _on_point(idx: int, total: int, pt: FreqPointResult) -> None:
                self.sig_point.emit(idx, total, pt)

            run_res = run_benchmark_sweep(
                sdr=sdr,
                cfg=self.cfg,
                antenna_name=self.antenna_name,
                notes=self.notes,
                progress_cb=_on_point,
                stop_event=self.stop_event,
            )
            self.sig_finished.emit(run_res, self.slot)
        except Exception as exc:
            self.sig_error.emit(str(exc))
        finally:
            if sdr is not None:
                try:
                    sdr.close()
                except Exception:
                    pass


class LiveMonitorWorker(QtCore.QThread):
    """Continuously monitors a single center frequency for gain tuning & sanity checks."""

    sig_frame = QtCore.pyqtSignal(dict)
    sig_error = QtCore.pyqtSignal(str)

    def __init__(self, cfg: BenchmarkConfig, center_freq_hz: float, mock_profile: str = "old") -> None:
        super().__init__()
        self.cfg = cfg
        self.center_freq_hz = center_freq_hz
        self.mock_profile = mock_profile
        self.stop_event = threading.Event()

    def request_stop(self) -> None:
        self.stop_event.set()

    def run(self) -> None:
        sdr = None
        try:
            self.cfg.validate()
            sdr = create_sdr_controller(
                use_mock=self.cfg.use_mock,
                device_args=self.cfg.device_args,
                mock_profile=self.mock_profile,
            )
            sdr.configure(self.cfg)
            sdr.start_tx_if_needed(self.cfg)
            num_samples = max(self.cfg.fft_size * 4, int(round(0.015 * self.cfg.sample_rate_hz)))
            tone_off = self.cfg.tone_offset_hz if self.cfg.mode == "active_loopback" else None
            sub_hz = self.cfg.subcarrier_hz if self.cfg.mode == "backscatter" else None

            while not self.stop_event.is_set():
                iq, rssi_db, lo_ok = sdr.tune_and_capture(self.center_freq_hz, self.cfg, num_samples)
                m = compute_psd_metrics(
                    iq,
                    sample_rate_hz=self.cfg.sample_rate_hz,
                    tone_offset_hz=tone_off,
                    subcarrier_hz=sub_hz,
                    fft_size=self.cfg.fft_size,
                )
                m["rssi_sensor_db"] = rssi_db
                m["lo_locked"] = lo_ok
                m["center_freq_mhz"] = self.center_freq_hz / 1e6
                self.sig_frame.emit(m)
                time.sleep(0.06)
        except Exception as exc:
            self.sig_error.emit(str(exc))
        finally:
            if sdr is not None:
                try:
                    sdr.close()
                except Exception:
                    pass


# =============================================================================
# Main Window
# =============================================================================


class AntennaBenchmarkWindow(QtWidgets.QMainWindow):
    def __init__(self, force_mock: bool = False) -> None:
        super().__init__()
        self.force_mock = force_mock
        self.setWindowTitle("NI USRP-2900 Antenna Benchmark Suite")
        self.resize(1440, 900)

        self.baseline_run: Optional[BenchmarkRun] = None
        self.candidate_run: Optional[BenchmarkRun] = None
        self.last_comparison: Optional[ComparisonResult] = None

        self._live_freqs: list[float] = []
        self._live_primary: list[float] = []
        self._live_snr: list[float] = []
        self._live_noise: list[float] = []
        self._active_slot: str = "baseline"

        self._sweep_worker: Optional[SweepWorker] = None
        self._monitor_worker: Optional[LiveMonitorWorker] = None

        self._apply_dark_theme()
        self._build_ui()
        self._on_preset_changed()
        self._on_mode_changed()
        self._probe_hardware()

    def _apply_dark_theme(self) -> None:
        self.setStyleSheet(
            """
            QMainWindow, QWidget {
                background-color: #0f172a;
                color: #e2e8f0;
                font-family: "Segoe UI", Arial, sans-serif;
                font-size: 10pt;
            }
            QGroupBox {
                border: 1px solid #334155;
                border-radius: 6px;
                margin-top: 10px;
                padding-top: 10px;
                font-weight: bold;
                color: #93c5fd;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 10px;
                padding: 0 4px;
            }
            QLineEdit, QComboBox, QDoubleSpinBox, QSpinBox {
                background-color: #1e293b;
                border: 1px solid #475569;
                border-radius: 4px;
                padding: 4px 6px;
                color: #f8fafc;
            }
            QPushButton {
                background-color: #1e293b;
                border: 1px solid #475569;
                border-radius: 5px;
                padding: 6px 10px;
                font-weight: 600;
            }
            QPushButton:hover { background-color: #334155; }
            QPushButton:disabled { color: #64748b; border-color: #1e293b; }
            QPushButton#btn_baseline {
                background-color: #0369a1;
                border-color: #0ea5e9;
                color: #ffffff;
            }
            QPushButton#btn_baseline:hover { background-color: #0284c7; }
            QPushButton#btn_candidate {
                background-color: #b45309;
                border-color: #f59e0b;
                color: #ffffff;
            }
            QPushButton#btn_candidate:hover { background-color: #d97706; }
            QPushButton#btn_stop {
                background-color: #991b1b;
                border-color: #ef4444;
                color: #ffffff;
            }
            QPushButton#btn_stop:hover { background-color: #b91c1c; }
            QProgressBar {
                border: 1px solid #334155;
                border-radius: 4px;
                text-align: center;
                background-color: #1e293b;
            }
            QProgressBar::chunk { background-color: #22c55e; }
            """
        )

    def _build_ui(self) -> None:
        central = QtWidgets.QWidget()
        self.setCentralWidget(central)
        root_layout = QtWidgets.QHBoxLayout(central)
        root_layout.setContentsMargins(10, 10, 10, 10)
        root_layout.setSpacing(10)

        # ---------------- Left Scrollable Control Panel ----------------
        scroll = QtWidgets.QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFixedWidth(420)
        scroll.setFrameShape(QtWidgets.QFrame.NoFrame)
        ctrl_host = QtWidgets.QWidget()
        ctrl_layout = QtWidgets.QVBoxLayout(ctrl_host)
        ctrl_layout.setSpacing(8)
        scroll.setWidget(ctrl_host)
        root_layout.addWidget(scroll)

        # 1. Hardware Status Box
        hw_box = QtWidgets.QGroupBox("1. USRP-2900 Hardware")
        hw_lay = QtWidgets.QVBoxLayout(hw_box)
        self.lbl_hw = QtWidgets.QLabel("Probing...")
        self.lbl_hw.setWordWrap(True)
        hw_row = QtWidgets.QHBoxLayout()
        self.chk_mock = QtWidgets.QCheckBox("Use Mock Simulator")
        self.chk_mock.setChecked(self.force_mock or not HAS_UHD)
        self.chk_mock.toggled.connect(self._probe_hardware)
        self.btn_probe = QtWidgets.QPushButton("Re-Probe USRP")
        self.btn_probe.clicked.connect(self._probe_hardware)
        hw_row.addWidget(self.chk_mock)
        hw_row.addWidget(self.btn_probe)
        hw_lay.addWidget(self.lbl_hw)
        hw_lay.addLayout(hw_row)
        ctrl_layout.addWidget(hw_box)

        # 2. Benchmark Mode & Cabling Guide
        mode_box = QtWidgets.QGroupBox("2. Benchmark Mode & Setup")
        mode_lay = QtWidgets.QVBoxLayout(mode_box)
        self.cmb_mode = QtWidgets.QComboBox()
        self.cmb_mode.addItem("Active Loopback (TX/RX -> RX2 Tone)", "active_loopback")
        self.cmb_mode.addItem("Passive RX Sweep (Ambient / External Source)", "passive_rx")
        self.cmb_mode.addItem("Backscatter Link (CW TX + Tag Subcarrier)", "backscatter")
        self.cmb_mode.currentIndexChanged.connect(self._on_mode_changed)
        mode_lay.addWidget(self.cmb_mode)

        self.lbl_setup_tip = QtWidgets.QLabel()
        self.lbl_setup_tip.setWordWrap(True)
        self.lbl_setup_tip.setStyleSheet(
            "background-color: #1e293b; border: 1px solid #334155; border-radius: 4px; padding: 6px; color: #cbd5e1; font-size: 9pt;"
        )
        mode_lay.addWidget(self.lbl_setup_tip)
        ctrl_layout.addWidget(mode_box)

        # 3. Frequency & RF Parameters
        rf_box = QtWidgets.QGroupBox("3. Frequency Sweep & RF Gains")
        rf_grid = QtWidgets.QGridLayout(rf_box)

        self.cmb_preset = QtWidgets.QComboBox()
        for name in BAND_PRESETS:
            self.cmb_preset.addItem(name)
        self.cmb_preset.addItem("Custom Range")
        self.cmb_preset.currentIndexChanged.connect(self._on_preset_changed)
        rf_grid.addWidget(QtWidgets.QLabel("Band Preset:"), 0, 0)
        rf_grid.addWidget(self.cmb_preset, 0, 1, 1, 3)

        self.spn_start = QtWidgets.QDoubleSpinBox()
        self.spn_start.setRange(50.0, 6000.0)
        self.spn_start.setDecimals(2)
        self.spn_start.setSuffix(" MHz")
        self.spn_stop = QtWidgets.QDoubleSpinBox()
        self.spn_stop.setRange(50.0, 6000.0)
        self.spn_stop.setDecimals(2)
        self.spn_stop.setSuffix(" MHz")
        rf_grid.addWidget(QtWidgets.QLabel("Start:"), 1, 0)
        rf_grid.addWidget(self.spn_start, 1, 1)
        rf_grid.addWidget(QtWidgets.QLabel("Stop:"), 1, 2)
        rf_grid.addWidget(self.spn_stop, 1, 3)

        self.spn_step = QtWidgets.QDoubleSpinBox()
        self.spn_step.setRange(0.1, 200.0)
        self.spn_step.setDecimals(2)
        self.spn_step.setSuffix(" MHz")
        self.spn_rate = QtWidgets.QDoubleSpinBox()
        self.spn_rate.setRange(0.25, 20.0)
        self.spn_rate.setDecimals(2)
        self.spn_rate.setValue(2.0)
        self.spn_rate.setSuffix(" MS/s")
        rf_grid.addWidget(QtWidgets.QLabel("Step:"), 2, 0)
        rf_grid.addWidget(self.spn_step, 2, 1)
        rf_grid.addWidget(QtWidgets.QLabel("Rate:"), 2, 2)
        rf_grid.addWidget(self.spn_rate, 2, 3)

        self.cmb_rx_port = QtWidgets.QComboBox()
        self.cmb_rx_port.addItems(["RX2", "TX/RX"])
        self.spn_bursts = QtWidgets.QSpinBox()
        self.spn_bursts.setRange(1, 20)
        self.spn_bursts.setValue(3)
        rf_grid.addWidget(QtWidgets.QLabel("RX Port:"), 3, 0)
        rf_grid.addWidget(self.cmb_rx_port, 3, 1)
        rf_grid.addWidget(QtWidgets.QLabel("Bursts/pt:"), 3, 2)
        rf_grid.addWidget(self.spn_bursts, 3, 3)

        self.spn_rx_gain = QtWidgets.QDoubleSpinBox()
        self.spn_rx_gain.setRange(0.0, 76.0)
        self.spn_rx_gain.setSingleStep(1.0)
        self.spn_rx_gain.setValue(40.0)
        self.spn_rx_gain.setSuffix(" dB")
        self.spn_tx_gain = QtWidgets.QDoubleSpinBox()
        self.spn_tx_gain.setRange(0.0, 89.5)
        self.spn_tx_gain.setSingleStep(1.0)
        self.spn_tx_gain.setValue(45.0)
        self.spn_tx_gain.setSuffix(" dB")
        rf_grid.addWidget(QtWidgets.QLabel("RX Gain:"), 4, 0)
        rf_grid.addWidget(self.spn_rx_gain, 4, 1)
        rf_grid.addWidget(QtWidgets.QLabel("TX Gain:"), 4, 2)
        rf_grid.addWidget(self.spn_tx_gain, 4, 3)

        self.spn_offset_khz = QtWidgets.QDoubleSpinBox()
        self.spn_offset_khz.setRange(25.0, 2000.0)
        self.spn_offset_khz.setValue(250.0)
        self.spn_offset_khz.setSuffix(" kHz")
        self.spn_quick_mhz = QtWidgets.QDoubleSpinBox()
        self.spn_quick_mhz.setRange(50.0, 6000.0)
        self.spn_quick_mhz.setValue(2440.0)
        self.spn_quick_mhz.setSuffix(" MHz")
        rf_grid.addWidget(QtWidgets.QLabel("Tone/Sub:"), 5, 0)
        rf_grid.addWidget(self.spn_offset_khz, 5, 1)
        rf_grid.addWidget(QtWidgets.QLabel("Quick f_c:"), 5, 2)
        rf_grid.addWidget(self.spn_quick_mhz, 5, 3)

        ctrl_layout.addWidget(rf_box)

        # 4. Live Quick Check (Gain / Clipping Sanity Check)
        live_box = QtWidgets.QGroupBox("4. Live Quick Check (Gain & Clipping)")
        live_lay = QtWidgets.QVBoxLayout(live_box)
        self.btn_live = QtWidgets.QPushButton("Start Live Single-Freq Monitor")
        self.btn_live.setCheckable(True)
        self.btn_live.toggled.connect(self._toggle_live_monitor)
        self.lbl_live_stats = QtWidgets.QLabel("Idle — check Peak IQ < 0.85 before sweeping.")
        self.lbl_live_stats.setWordWrap(True)
        self.lbl_live_stats.setStyleSheet("color: #cbd5e1; font-family: Consolas, monospace; font-size: 9pt;")
        live_lay.addWidget(self.btn_live)
        live_lay.addWidget(self.lbl_live_stats)
        ctrl_layout.addWidget(live_box)

        # 5. Capture A / B Runs
        cap_box = QtWidgets.QGroupBox("5. A/B Antenna Capture")
        cap_lay = QtWidgets.QVBoxLayout(cap_box)

        form = QtWidgets.QFormLayout()
        self.txt_base_name = QtWidgets.QLineEdit("Old Antenna (Current)")
        self.txt_cand_name = QtWidgets.QLineEdit("New Antenna (Purchased)")
        self.txt_notes = QtWidgets.QLineEdit("Same position, cable, and orientation")
        form.addRow("Baseline Name:", self.txt_base_name)
        form.addRow("Candidate Name:", self.txt_cand_name)
        form.addRow("Test Notes:", self.txt_notes)
        cap_lay.addLayout(form)

        row_cap = QtWidgets.QHBoxLayout()
        self.btn_cap_base = QtWidgets.QPushButton("Measure Baseline (Old)")
        self.btn_cap_base.setObjectName("btn_baseline")
        self.btn_cap_base.clicked.connect(lambda: self._start_sweep("baseline"))
        self.btn_cap_cand = QtWidgets.QPushButton("Measure Candidate (New)")
        self.btn_cap_cand.setObjectName("btn_candidate")
        self.btn_cap_cand.clicked.connect(lambda: self._start_sweep("candidate"))
        row_cap.addWidget(self.btn_cap_base)
        row_cap.addWidget(self.btn_cap_cand)
        cap_lay.addLayout(row_cap)

        row_stop = QtWidgets.QHBoxLayout()
        self.progress = QtWidgets.QProgressBar()
        self.progress.setValue(0)
        self.btn_stop = QtWidgets.QPushButton("Stop")
        self.btn_stop.setObjectName("btn_stop")
        self.btn_stop.setEnabled(False)
        self.btn_stop.clicked.connect(self._stop_active_task)
        row_stop.addWidget(self.progress, 1)
        row_stop.addWidget(self.btn_stop)
        cap_lay.addLayout(row_stop)

        self.lbl_base_status = QtWidgets.QLabel("Baseline: Not captured")
        self.lbl_cand_status = QtWidgets.QLabel("Candidate: Not captured")
        cap_lay.addWidget(self.lbl_base_status)
        cap_lay.addWidget(self.lbl_cand_status)
        ctrl_layout.addWidget(cap_box)

        # 6. Load & Export
        io_box = QtWidgets.QGroupBox("6. Save / Load / Export")
        io_grid = QtWidgets.QGridLayout(io_box)
        btn_load_base = QtWidgets.QPushButton("Load Baseline JSON")
        btn_load_base.clicked.connect(lambda: self._load_run_dialog("baseline"))
        btn_load_cand = QtWidgets.QPushButton("Load Candidate JSON")
        btn_load_cand.clicked.connect(lambda: self._load_run_dialog("candidate"))
        btn_exp_plot = QtWidgets.QPushButton("Export Plot (PNG)")
        btn_exp_plot.clicked.connect(self._export_plot_dialog)
        btn_exp_csv = QtWidgets.QPushButton("Export Comparison CSV")
        btn_exp_csv.clicked.connect(self._export_csv_dialog)
        io_grid.addWidget(btn_load_base, 0, 0)
        io_grid.addWidget(btn_load_cand, 0, 1)
        io_grid.addWidget(btn_exp_plot, 1, 0)
        io_grid.addWidget(btn_exp_csv, 1, 1)
        ctrl_layout.addWidget(io_box)

        ctrl_layout.addStretch(1)

        # ---------------- Right Plot & Verdict Panel ----------------
        right_panel = QtWidgets.QWidget()
        right_lay = QtWidgets.QVBoxLayout(right_panel)
        right_lay.setContentsMargins(0, 0, 0, 0)
        right_lay.setSpacing(8)
        root_layout.addWidget(right_panel, 1)

        # Verdict Banner + KPI Cards
        self.lbl_verdict = QtWidgets.QLabel(
            "Ready. Step 1: Verify gain with Live Quick Check (Peak IQ < 0.85). "
            "Step 2: Measure Baseline (Old Antenna). Step 3: Swap antenna and Measure Candidate (New Antenna)."
        )
        self.lbl_verdict.setWordWrap(True)
        self.lbl_verdict.setStyleSheet(
            "background-color: #1e293b; border: 1px solid #334155; border-radius: 6px; "
            "padding: 10px; font-weight: bold; font-size: 10.5pt; color: #f8fafc;"
        )
        right_lay.addWidget(self.lbl_verdict)

        kpi_row = QtWidgets.QHBoxLayout()
        self.card_mean_delta = self._make_kpi_card("Mean Delta Gain", "-- dB")
        self.card_peak_delta = self._make_kpi_card("Peak Delta Gain", "-- dB")
        self.card_snr_delta = self._make_kpi_card("Mean Delta SNR", "-- dB")
        self.card_health = self._make_kpi_card("ADC / Config Health", "--")
        for card in (self.card_mean_delta, self.card_peak_delta, self.card_snr_delta, self.card_health):
            kpi_row.addWidget(card)
        right_lay.addLayout(kpi_row)

        # Matplotlib Canvas (3 subplots)
        self.fig = Figure(figsize=(9, 7), facecolor="#0f172a")
        self.canvas = FigureCanvas(self.fig)
        self.toolbar = NavigationToolbar(self.canvas, self)
        self.toolbar.setStyleSheet("background-color: #1e293b; color: #e2e8f0;")
        right_lay.addWidget(self.toolbar)
        right_lay.addWidget(self.canvas, 1)

        self.ax_power = self.fig.add_subplot(3, 1, 1)
        self.ax_delta = self.fig.add_subplot(3, 1, 2, sharex=self.ax_power)
        self.ax_snr = self.fig.add_subplot(3, 1, 3, sharex=self.ax_power)
        self._style_axes()
        self.fig.tight_layout()

    def _make_kpi_card(self, title: str, value: str) -> QtWidgets.QFrame:
        frame = QtWidgets.QFrame()
        frame.setStyleSheet("background-color: #1e293b; border: 1px solid #334155; border-radius: 6px; padding: 6px;")
        lay = QtWidgets.QVBoxLayout(frame)
        lay.setContentsMargins(8, 6, 8, 6)
        lbl_t = QtWidgets.QLabel(title)
        lbl_t.setStyleSheet("color: #94a3b8; font-size: 8.5pt; border: none;")
        lbl_v = QtWidgets.QLabel(value)
        lbl_v.setObjectName("kpi_value")
        lbl_v.setStyleSheet("color: #f8fafc; font-size: 13pt; font-weight: bold; border: none;")
        lay.addWidget(lbl_t)
        lay.addWidget(lbl_v)
        return frame

    def _set_kpi(self, card: QtWidgets.QFrame, text: str, color: str = "#f8fafc") -> None:
        lbl = card.findChild(QtWidgets.QLabel, "kpi_value")
        if lbl is not None:
            lbl.setText(text)
            lbl.setStyleSheet(f"color: {color}; font-size: 13pt; font-weight: bold; border: none;")

    def _style_axes(self) -> None:
        for ax in (self.ax_power, self.ax_delta, self.ax_snr):
            ax.clear()
            ax.set_facecolor("#111827")
            ax.tick_params(colors="#cbd5e1")
            ax.grid(True, color="#334155", alpha=0.45, linestyle="--")
            for spine in ax.spines.values():
                spine.set_color("#475569")
        self.ax_power.set_ylabel("Power (dBFS)", color="#e2e8f0")
        self.ax_delta.set_ylabel("Delta (New - Old) dB", color="#e2e8f0")
        self.ax_snr.set_ylabel("SNR / Noise (dB)", color="#e2e8f0")
        self.ax_snr.set_xlabel("Frequency (MHz)", color="#e2e8f0")

    # ---------------- Event Handlers ----------------

    def _probe_hardware(self) -> None:
        if self.chk_mock.isChecked():
            self.lbl_hw.setText("Mock Simulator Active (Physics-grounded USRP-2900 model)")
            self.lbl_hw.setStyleSheet("color: #fbbf24;")
            return
        if not HAS_UHD:
            self.lbl_hw.setText("UHD Python package not found in this Python — using Mock Simulator.")
            self.lbl_hw.setStyleSheet("color: #f87171;")
            self.chk_mock.setChecked(True)
            return
        try:
            sdr = create_sdr_controller(use_mock=False)
            info = sdr.get_hardware_info()
            sdr.close()
            self.lbl_hw.setText(
                f"CONNECTED: {info.get('name', 'NI2900')} ({info.get('product', 'B200')}) | Serial: {info.get('serial')}"
            )
            self.lbl_hw.setStyleSheet("color: #4ade80; font-weight: bold;")
        except Exception as exc:
            self.lbl_hw.setText(f"USRP-2900 probe failed ({exc}). Check USB3 / close GNU Radio, or enable Mock.")
            self.lbl_hw.setStyleSheet("color: #f87171;")

    def _on_preset_changed(self) -> None:
        name = self.cmb_preset.currentText()
        if name in BAND_PRESETS:
            p = BAND_PRESETS[name]
            self.spn_start.setValue(p["start_mhz"])
            self.spn_stop.setValue(p["stop_mhz"])
            self.spn_step.setValue(p["step_mhz"])
            self.spn_rate.setValue(p["sample_rate_mhz"])
            self.spn_quick_mhz.setValue(0.5 * (p["start_mhz"] + p["stop_mhz"]))

    def _on_mode_changed(self) -> None:
        mode = self.cmb_mode.currentData()
        if mode == "active_loopback":
            self.cmb_rx_port.setCurrentText("RX2")
            self.cmb_rx_port.setEnabled(False)
            self.spn_tx_gain.setEnabled(True)
            self.lbl_setup_tip.setText(
                "Active Loopback: USRP transmits a +offset CW tone on TX/RX and receives on RX2.\n"
                "• Best A/B test: Put a fixed reference antenna on TX/RX (ideally 1–2 m away via coax) "
                "and swap Old vs New antenna on RX2.\n"
                "• On-chassis test: Measures TX/RX-to-RX2 direct coupling/isolation (lower coupling helps backscatter!)."
            )
        elif mode == "passive_rx":
            self.cmb_rx_port.setEnabled(True)
            self.spn_tx_gain.setEnabled(False)
            self.lbl_setup_tip.setText(
                "Passive RX Sweep: TX is OFF. Connect the antenna under test to the selected RX port (RX2 or TX/RX).\n"
                "• Measures ambient beacons (Wi-Fi, BLE, FM, ISM) or an external fixed transmitter without self-TX."
            )
        else:
            self.cmb_rx_port.setCurrentText("RX2")
            self.cmb_rx_port.setEnabled(False)
            self.spn_tx_gain.setEnabled(True)
            self.lbl_setup_tip.setText(
                "Backscatter Link: TX/RX transmits CW exciter, RX2 receives tag subcarrier (+/- Tone/Sub).\n"
                "• Place your 2.4 GHz tag at a fixed distance (1–3 m) and compare SCNR & Subcarrier Power."
            )

    def _build_config(self) -> BenchmarkConfig:
        mode = str(self.cmb_mode.currentData())
        off_hz = self.spn_offset_khz.value() * 1e3
        return BenchmarkConfig(
            mode=mode,
            start_freq_hz=self.spn_start.value() * 1e6,
            stop_freq_hz=self.spn_stop.value() * 1e6,
            step_freq_hz=self.spn_step.value() * 1e6,
            sample_rate_hz=self.spn_rate.value() * 1e6,
            rx_port=self.cmb_rx_port.currentText(),
            tx_port="TX/RX",
            rx_gain_db=self.spn_rx_gain.value(),
            tx_gain_db=self.spn_tx_gain.value(),
            tone_offset_hz=off_hz,
            subcarrier_hz=off_hz,
            bursts_per_freq=self.spn_bursts.value(),
            use_mock=self.chk_mock.isChecked(),
        )

    def _set_busy(self, busy: bool) -> None:
        self.btn_cap_base.setEnabled(not busy)
        self.btn_cap_cand.setEnabled(not busy)
        self.btn_probe.setEnabled(not busy)
        self.btn_stop.setEnabled(busy)

    def _toggle_live_monitor(self, checked: bool) -> None:
        if checked:
            if self._sweep_worker is not None and self._sweep_worker.isRunning():
                self.btn_live.setChecked(False)
                return
            try:
                cfg = self._build_config()
                cfg.validate()
            except Exception as exc:
                QtWidgets.QMessageBox.warning(self, "Invalid Config", str(exc))
                self.btn_live.setChecked(False)
                return
            self.btn_live.setText("Stop Live Monitor")
            self._set_busy(True)
            self.btn_stop.setEnabled(False)
            self._monitor_worker = LiveMonitorWorker(
                cfg=cfg,
                center_freq_hz=self.spn_quick_mhz.value() * 1e6,
                mock_profile="new" if self.baseline_run is not None else "old",
            )
            self._monitor_worker.sig_frame.connect(self._on_live_frame)
            self._monitor_worker.sig_error.connect(self._on_worker_error)
            self._monitor_worker.finished.connect(self._on_live_stopped)
            self._monitor_worker.start()
        else:
            if self._monitor_worker is not None:
                self._monitor_worker.request_stop()

    def _on_live_stopped(self) -> None:
        self.btn_live.setChecked(False)
        self.btn_live.setText("Start Live Single-Freq Monitor")
        self._set_busy(False)

    def _on_live_frame(self, m: Dict[str, Any]) -> None:
        clip_txt = "CLIPPING!" if m["clipped"] else "Linear OK"
        clip_col = "#ef4444" if m["clipped"] else "#4ade80"
        self.lbl_live_stats.setText(
            f"f_c={m['center_freq_mhz']:.2f} MHz | Tone={m['tone_power_dbfs']:.1f} dBFS | "
            f"Peak={m['peak_power_dbfs']:.1f} dBFS | SNR={m['tone_snr_db']:.1f} dB | "
            f"RSSI={m['rssi_sensor_db']:.1f} dB | PeakIQ={m['peak_iq']:.3f} ({clip_txt})"
        )
        self.lbl_live_stats.setStyleSheet(f"color: {clip_col}; font-family: Consolas, monospace; font-size: 9pt;")

        # Show live spectrum in Panel 1 while monitoring
        self._style_axes()
        freqs_mhz = m["center_freq_mhz"] + m["freqs_hz"] / 1e6
        self.ax_power.plot(freqs_mhz, m["psd_db"], color="#38bdf8", linewidth=1.2)
        self.ax_power.set_title(
            f"Live Spectrum Monitor @ {m['center_freq_mhz']:.2f} MHz (Peak IQ = {m['peak_iq']:.3f} — {clip_txt})",
            color="#f8fafc",
            fontsize=10,
            fontweight="bold",
        )
        self.ax_power.set_ylabel("PSD (dBFS)", color="#e2e8f0")
        self.ax_power.set_xlabel("Frequency (MHz)", color="#e2e8f0")
        self.canvas.draw_idle()

    def _start_sweep(self, slot: str) -> None:
        if self.btn_live.isChecked():
            self.btn_live.setChecked(False)
            if self._monitor_worker is not None:
                self._monitor_worker.wait(1500)

        try:
            cfg = self._build_config()
            cfg.validate()
        except Exception as exc:
            QtWidgets.QMessageBox.warning(self, "Invalid Configuration", str(exc))
            return

        ant_name = self.txt_base_name.text() if slot == "baseline" else self.txt_cand_name.text()
        notes = self.txt_notes.text()
        self._active_slot = slot
        self._live_freqs.clear()
        self._live_primary.clear()
        self._live_snr.clear()
        self._live_noise.clear()

        self.progress.setValue(0)
        self._set_busy(True)
        self.btn_live.setEnabled(False)
        self.lbl_verdict.setText(f"Sweeping {slot.upper()} ('{ant_name}')...")

        mock_prof = "old" if slot == "baseline" else "new"
        self._sweep_worker = SweepWorker(cfg=cfg, antenna_name=ant_name, notes=notes, slot=slot, mock_profile=mock_prof)
        self._sweep_worker.sig_point.connect(self._on_sweep_point)
        self._sweep_worker.sig_finished.connect(self._on_sweep_finished)
        self._sweep_worker.sig_error.connect(self._on_worker_error)
        self._sweep_worker.start()

    def _stop_active_task(self) -> None:
        if self._sweep_worker is not None and self._sweep_worker.isRunning():
            self._sweep_worker.request_stop()
            self.lbl_verdict.setText("Stopping sweep...")

    def _on_sweep_point(self, idx: int, total: int, pt: FreqPointResult) -> None:
        pct = int(round(100.0 * idx / max(1, total)))
        self.progress.setValue(pct)
        self._live_freqs.append(pt.freq_hz / 1e6)
        mode = self.cmb_mode.currentData()
        if mode == "active_loopback":
            self._live_primary.append(pt.tone_power_dbfs)
            self._live_snr.append(pt.tone_snr_db)
        elif mode == "backscatter":
            self._live_primary.append(pt.subcarrier_power_dbfs)
            self._live_snr.append(pt.scnr_db)
        else:
            self._live_primary.append(pt.peak_power_dbfs)
            self._live_snr.append(pt.peak_snr_db)
        self._live_noise.append(pt.noise_floor_dbfs)
        self._redraw_plots(in_progress=True)

    def _on_sweep_finished(self, run_res: BenchmarkRun, slot: str) -> None:
        self._set_busy(False)
        self.btn_live.setEnabled(True)
        self.progress.setValue(100)

        if not run_res.points:
            self.lbl_verdict.setText("Sweep cancelled before capturing any points.")
            return

        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        ts = run_res.timestamp_iso.replace(":", "-")
        safe_name = "".join(c if c.isalnum() or c in "-_" else "_" for c in run_res.antenna_name)[:32]
        saved_path = save_run_json(run_res, RESULTS_DIR / f"{slot}_{safe_name}_{ts}.json")

        if slot == "baseline":
            self.baseline_run = run_res
            self.lbl_base_status.setText(
                f"Baseline: {run_res.antenna_name} ({len(run_res.points)} pts) -> {saved_path.name}"
            )
            self.lbl_base_status.setStyleSheet("color: #38bdf8;")
        else:
            self.candidate_run = run_res
            self.lbl_cand_status.setText(
                f"Candidate: {run_res.antenna_name} ({len(run_res.points)} pts) -> {saved_path.name}"
            )
            self.lbl_cand_status.setStyleSheet("color: #fbbf24;")

        self._update_comparison_and_plots()

    def _on_worker_error(self, msg: str) -> None:
        self._set_busy(False)
        self.btn_live.setEnabled(True)
        self.btn_live.setChecked(False)
        self.lbl_verdict.setText(f"Error: {msg}")
        QtWidgets.QMessageBox.critical(self, "SDR Error", msg)

    def _update_comparison_and_plots(self) -> None:
        if self.baseline_run is not None and self.candidate_run is not None:
            try:
                comp = compare_runs(self.baseline_run, self.candidate_run)
                self.last_comparison = comp
                banner = comp.verdict
                if comp.warnings:
                    banner += "  [WARNINGS: " + " | ".join(comp.warnings) + "]"
                self.lbl_verdict.setText(banner)

                d_col = "#4ade80" if comp.mean_delta_primary_db >= 0 else "#f87171"
                self._set_kpi(self.card_mean_delta, f"{comp.mean_delta_primary_db:+.2f} dB", d_col)
                self._set_kpi(
                    self.card_peak_delta,
                    f"{comp.peak_delta_primary_db:+.2f} dB @ {comp.peak_delta_freq_mhz:.1f} MHz",
                    "#4ade80" if comp.peak_delta_primary_db >= 0 else "#f87171",
                )
                s_col = "#4ade80" if comp.mean_delta_snr_db >= 0 else "#f87171"
                self._set_kpi(self.card_snr_delta, f"{comp.mean_delta_snr_db:+.2f} dB", s_col)
                if comp.warnings:
                    self._set_kpi(self.card_health, f"{len(comp.warnings)} Warning(s)", "#fbbf24")
                else:
                    self._set_kpi(self.card_health, "Valid A/B Match", "#4ade80")
            except Exception as exc:
                self.last_comparison = None
                self.lbl_verdict.setText(f"Comparison note: {exc}")
        elif self.baseline_run is not None:
            self.last_comparison = None
            clip = "CLIPPING!" if self.baseline_run.any_clipped() else "Linear OK"
            self.lbl_verdict.setText(
                f"Baseline '{self.baseline_run.antenna_name}' captured ({len(self.baseline_run.points)} pts). "
                "Now swap to the new antenna and click 'Measure Candidate (New)'."
            )
            self._set_kpi(self.card_health, clip, "#ef4444" if self.baseline_run.any_clipped() else "#4ade80")
        elif self.candidate_run is not None:
            self.last_comparison = None
            self.lbl_verdict.setText(
                f"Candidate '{self.candidate_run.antenna_name}' captured. Capture or load a Baseline to compare."
            )

        self._redraw_plots(in_progress=False)

    def _redraw_plots(self, in_progress: bool = False) -> None:
        self._style_axes()

        if in_progress:
            color = "#38bdf8" if self._active_slot == "baseline" else "#f59e0b"
            if self.baseline_run is not None and self._active_slot != "baseline":
                self.ax_power.plot(
                    self.baseline_run.freqs_mhz(),
                    self.baseline_run.get_primary_array(),
                    "-o",
                    markersize=3,
                    color="#38bdf8",
                    alpha=0.7,
                    label=f"Baseline: {self.baseline_run.antenna_name}",
                )
                self.ax_snr.plot(
                    self.baseline_run.freqs_mhz(),
                    self.baseline_run.get_snr_array(),
                    "-",
                    color="#38bdf8",
                    alpha=0.6,
                    label="Baseline SNR",
                )
            self.ax_power.plot(self._live_freqs, self._live_primary, "-o", markersize=3.5, color=color, label="Sweeping...")
            self.ax_snr.plot(self._live_freqs, self._live_snr, "-", color=color, label="Live SNR")
            self.ax_snr.plot(self._live_freqs, self._live_noise, "--", color=color, alpha=0.6, label="Noise Floor")
            self.ax_power.legend(facecolor="#1e293b", edgecolor="#475569", labelcolor="#f1f5f9", loc="best")
            self.ax_snr.legend(facecolor="#1e293b", edgecolor="#475569", labelcolor="#f1f5f9", loc="best")
            self.fig.tight_layout()
            self.canvas.draw_idle()
            return

        if self.baseline_run is not None:
            bf = self.baseline_run.freqs_mhz()
            bp = self.baseline_run.get_primary_array()
            bstd = np.array([pt.tone_power_std_db for pt in self.baseline_run.points])
            self.ax_power.plot(bf, bp, "-o", markersize=3.5, color="#38bdf8", linewidth=2, label=f"Baseline: {self.baseline_run.antenna_name}")
            self.ax_power.fill_between(bf, bp - bstd, bp + bstd, color="#38bdf8", alpha=0.15)
            self.ax_snr.plot(bf, self.baseline_run.get_snr_array(), "-", color="#38bdf8", linewidth=1.8, label="Baseline SNR")
            self.ax_snr.plot(bf, [pt.noise_floor_dbfs for pt in self.baseline_run.points], "--", color="#38bdf8", alpha=0.65, label="Baseline Noise")
            self.ax_power.set_ylabel(self.baseline_run.primary_metric_label, color="#e2e8f0")

        if self.candidate_run is not None:
            cf = self.candidate_run.freqs_mhz()
            cp = self.candidate_run.get_primary_array()
            cstd = np.array([pt.tone_power_std_db for pt in self.candidate_run.points])
            self.ax_power.plot(cf, cp, "-s", markersize=3.5, color="#f59e0b", linewidth=2, label=f"Candidate: {self.candidate_run.antenna_name}")
            self.ax_power.fill_between(cf, cp - cstd, cp + cstd, color="#f59e0b", alpha=0.15)
            self.ax_snr.plot(cf, self.candidate_run.get_snr_array(), "-", color="#f59e0b", linewidth=1.8, label="Candidate SNR")
            self.ax_snr.plot(cf, [pt.noise_floor_dbfs for pt in self.candidate_run.points], "--", color="#f59e0b", alpha=0.65, label="Candidate Noise")

        if self.last_comparison is not None:
            comp = self.last_comparison
            self.ax_delta.axhline(0.0, color="#94a3b8", linewidth=1.2)
            self.ax_delta.plot(comp.freqs_mhz, comp.delta_primary_db, color="#f8fafc", linewidth=1.8, label="Delta (New - Old)")
            self.ax_delta.fill_between(
                comp.freqs_mhz, 0.0, comp.delta_primary_db,
                where=comp.delta_primary_db >= 0.0, interpolate=True, color="#22c55e", alpha=0.35, label="Gain > 0 dB"
            )
            self.ax_delta.fill_between(
                comp.freqs_mhz, 0.0, comp.delta_primary_db,
                where=comp.delta_primary_db < 0.0, interpolate=True, color="#ef4444", alpha=0.35, label="Loss < 0 dB"
            )
            self.ax_delta.axhline(
                comp.mean_delta_primary_db, color="#a855f7", linestyle=":", linewidth=1.5,
                label=f"Mean: {comp.mean_delta_primary_db:+.2f} dB"
            )
            self.ax_delta.legend(facecolor="#1e293b", edgecolor="#475569", labelcolor="#f1f5f9", loc="best")

        if self.baseline_run is not None or self.candidate_run is not None:
            self.ax_power.legend(facecolor="#1e293b", edgecolor="#475569", labelcolor="#f1f5f9", loc="best")
            self.ax_snr.legend(facecolor="#1e293b", edgecolor="#475569", labelcolor="#f1f5f9", ncol=2, loc="best")

        self.fig.tight_layout()
        self.canvas.draw_idle()

    def _load_run_dialog(self, slot: str) -> None:
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, f"Load {slot.title()} Benchmark JSON", str(RESULTS_DIR), "JSON Files (*.json)"
        )
        if not path:
            return
        try:
            run_res = load_run_json(path)
            if slot == "baseline":
                self.baseline_run = run_res
                self.txt_base_name.setText(run_res.antenna_name)
                self.lbl_base_status.setText(f"Baseline: {run_res.antenna_name} ({Path(path).name})")
                self.lbl_base_status.setStyleSheet("color: #38bdf8;")
            else:
                self.candidate_run = run_res
                self.txt_cand_name.setText(run_res.antenna_name)
                self.lbl_cand_status.setText(f"Candidate: {run_res.antenna_name} ({Path(path).name})")
                self.lbl_cand_status.setStyleSheet("color: #fbbf24;")
            self._update_comparison_and_plots()
        except Exception as exc:
            QtWidgets.QMessageBox.critical(self, "Load Failed", str(exc))

    def _export_plot_dialog(self) -> None:
        if self.last_comparison is None:
            QtWidgets.QMessageBox.information(self, "Need Both Runs", "Capture or load both Baseline and Candidate runs first.")
            return
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, "Save Comparison Plot", str(RESULTS_DIR / "antenna_comparison.png"), "PNG Images (*.png)"
        )
        if path:
            export_comparison_plot(self.last_comparison, path)
            QtWidgets.QMessageBox.information(self, "Exported", f"Plot saved to:\n{path}")

    def _export_csv_dialog(self) -> None:
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        if self.last_comparison is not None:
            path, _ = QtWidgets.QFileDialog.getSaveFileName(
                self, "Save Comparison CSV", str(RESULTS_DIR / "antenna_comparison.csv"), "CSV Files (*.csv)"
            )
            if path:
                export_comparison_csv(self.last_comparison, path)
                QtWidgets.QMessageBox.information(self, "Exported", f"Comparison CSV saved to:\n{path}")
        elif self.baseline_run is not None or self.candidate_run is not None:
            run_res = self.candidate_run if self.candidate_run is not None else self.baseline_run
            assert run_res is not None
            path, _ = QtWidgets.QFileDialog.getSaveFileName(
                self, "Save Single Run CSV", str(RESULTS_DIR / "antenna_sweep.csv"), "CSV Files (*.csv)"
            )
            if path:
                export_run_csv(run_res, path)
                QtWidgets.QMessageBox.information(self, "Exported", f"Run CSV saved to:\n{path}")
        else:
            QtWidgets.QMessageBox.information(self, "No Data", "Capture or load a sweep first.")

    def closeEvent(self, event: QtGui.QCloseEvent) -> None:
        if self._monitor_worker is not None and self._monitor_worker.isRunning():
            self._monitor_worker.request_stop()
            self._monitor_worker.wait(1500)
        if self._sweep_worker is not None and self._sweep_worker.isRunning():
            self._sweep_worker.request_stop()
            self._sweep_worker.wait(1500)
        super().closeEvent(event)


def main() -> int:
    parser = argparse.ArgumentParser(description="NI USRP-2900 Antenna Benchmark GUI")
    parser.add_argument("--mock", action="store_true", help="Start with simulated USRP-2900 backend")
    args = parser.parse_args()

    app = QtWidgets.QApplication(sys.argv)
    win = AntennaBenchmarkWindow(force_mock=args.mock)
    win.show()
    return app.exec_()


if __name__ == "__main__":
    raise SystemExit(main())
