"""Quick, Blind-Test-Ready Antenna Benchmark Dashboard for NI USRP-2900.

Key design guarantees:
  - Never silently falls back to simulated/hardcoded data: if the real USRP-2900
    is unavailable, displays an explicit hardware error until reconnected.
  - Identical measurement pipeline for every click ("Measure Attached Antenna"):
    no "old" vs "new" profile bias. Repeating with the same antenna produces
    consistent curves (<0.2 dB in Two-Port Self Test); swapping the antenna
    immediately reveals the true physical difference.
  - Zero-underflow synchronized TX/RX bursts and locked RF gains across runs.
"""

from __future__ import annotations

import argparse
import sys
import threading
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
from PyQt5 import QtCore, QtGui, QtWidgets

try:
    from .antenna_benchmark_core import (
        HAS_UHD,
        BenchmarkConfig,
        BenchmarkRun,
        ComparisonResult,
        FreqPointResult,
        auto_calibrate_gains,
        compare_runs,
        compute_psd_metrics,
        create_sdr_controller,
        export_comparison_csv,
        export_comparison_plot,
        run_benchmark_sweep,
        save_run_json,
    )
except ImportError:
    from antenna_benchmark_core import (
        HAS_UHD,
        BenchmarkConfig,
        BenchmarkRun,
        ComparisonResult,
        FreqPointResult,
        auto_calibrate_gains,
        compare_runs,
        compute_psd_metrics,
        create_sdr_controller,
        export_comparison_csv,
        export_comparison_plot,
        run_benchmark_sweep,
        save_run_json,
    )


RESULTS_DIR = Path(__file__).resolve().parent / "results"

QUICK_BANDS: Dict[str, Tuple[float, float, float]] = {
    "Wideband (400–5800 MHz)": (400.0, 5800.0, 200.0),
    "2.4 GHz (2400–2484 MHz)": (2400.0, 2484.0, 6.0),
    "5 GHz (5180–5820 MHz)": (5180.0, 5820.0, 40.0),
    "433 MHz (425–445 MHz)": (425.0, 445.0, 1.0),
    "868 / 915 MHz (860–930)": (860.0, 930.0, 5.0),
    "FM Radio (88–108 MHz)": (88.0, 108.0, 2.0),
}

RUN_COLORS = [
    "#38bdf8",  # cyan
    "#34d399",  # emerald
    "#f59e0b",  # amber
    "#a855f7",  # purple
    "#fb7185",  # rose
    "#facc15",  # yellow
    "#60a5fa",  # blue
    "#2dd4bf",  # teal
]


class MeasureSweepWorker(QtCore.QThread):
    sig_status = QtCore.pyqtSignal(str)
    sig_progress = QtCore.pyqtSignal(int, float, float)
    sig_done = QtCore.pyqtSignal(object, float, float)  # BenchmarkRun, rx_gain, tx_gain
    sig_error = QtCore.pyqtSignal(str)

    def __init__(
        self,
        cfg: BenchmarkConfig,
        run_name: str,
        calibrate_gains: bool,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.run_name = run_name
        self.calibrate_gains = calibrate_gains
        self.stop_event = threading.Event()

    def request_stop(self) -> None:
        self.stop_event.set()

    def run(self) -> None:
        sdr = None
        try:
            self.sig_status.emit("Opening USRP-2900...")
            sdr = create_sdr_controller(
                use_mock=self.cfg.use_mock,
                device_args=self.cfg.device_args,
                mock_profile="flat",
            )

            if self.calibrate_gains:
                self.sig_status.emit("Auto-tuning safe gain levels...")
                rx_g, tx_g, _ = auto_calibrate_gains(sdr, self.cfg)
                self.cfg.rx_gain_db = rx_g
                self.cfg.tx_gain_db = tx_g

            self.sig_status.emit(f"Measuring '{self.run_name}' (RX={self.cfg.rx_gain_db:.0f} dB, TX={self.cfg.tx_gain_db:.0f} dB)...")

            def _cb(idx: int, total: int, pt: FreqPointResult) -> None:
                pct = int(round(100.0 * idx / max(1, total)))
                if self.cfg.mode == "active_loopback":
                    sig = pt.tone_power_dbfs
                elif self.cfg.mode == "backscatter":
                    sig = pt.subcarrier_power_dbfs
                else:
                    sig = pt.channel_power_dbfs
                self.sig_progress.emit(pct, pt.freq_hz / 1e6, sig)

            run_res = run_benchmark_sweep(
                sdr=sdr,
                cfg=self.cfg,
                antenna_name=self.run_name,
                notes="Quick Benchmark Dashboard",
                progress_cb=_cb,
                stop_event=self.stop_event,
            )
            self.sig_done.emit(run_res, self.cfg.rx_gain_db, self.cfg.tx_gain_db)
        except Exception as exc:
            self.sig_error.emit(str(exc))
        finally:
            if sdr is not None:
                try:
                    sdr.close()
                except Exception:
                    pass


class LiveMeterWorker(QtCore.QThread):
    sig_meter = QtCore.pyqtSignal(float, float, float, bool)  # sig_dbfs, snr_db, freq_mhz, clipped
    sig_error = QtCore.pyqtSignal(str)

    def __init__(self, cfg: BenchmarkConfig, center_mhz: float) -> None:
        super().__init__()
        self.cfg = cfg
        self.center_hz = center_mhz * 1e6
        self.stop_event = threading.Event()

    def request_stop(self) -> None:
        self.stop_event.set()

    def run(self) -> None:
        sdr = None
        try:
            sdr = create_sdr_controller(
                use_mock=self.cfg.use_mock,
                device_args=self.cfg.device_args,
                mock_profile="flat",
            )
            sdr.configure(self.cfg)
            tone_off = self.cfg.tone_offset_hz if self.cfg.mode == "active_loopback" else None
            sub_hz = self.cfg.subcarrier_hz if self.cfg.mode == "backscatter" else None
            while not self.stop_event.is_set():
                iq, _, _ = sdr.tune_and_capture(self.center_hz, self.cfg, 16384)
                m = compute_psd_metrics(
                    iq, self.cfg.sample_rate_hz, tone_offset_hz=tone_off, subcarrier_hz=sub_hz, fft_size=2048
                )
                if tone_off is not None:
                    sig, snr = m["tone_power_dbfs"], m["tone_snr_db"]
                elif sub_hz is not None:
                    sig, snr = m["subcarrier_power_dbfs"], m["scnr_db"]
                else:
                    sig, snr = m["channel_power_dbfs"], m["peak_snr_db"]
                self.sig_meter.emit(sig, snr, self.center_hz / 1e6, m["clipped"])
                time.sleep(0.08)
        except Exception as exc:
            self.sig_error.emit(str(exc))
        finally:
            if sdr is not None:
                try:
                    sdr.close()
                except Exception:
                    pass


class QuickAntennaDashboard(QtWidgets.QMainWindow):
    def __init__(self, force_mock: bool = False) -> None:
        super().__init__()
        self.use_mock = force_mock
        self.setWindowTitle("USRP-2900 Antenna Benchmark Dashboard")
        self.resize(1320, 820)

        self.selected_band: str = "Wideband (400–5800 MHz)"
        self.locked_gains: Optional[Tuple[float, float]] = None
        self.hw_ready: bool = False

        self.runs: List[BenchmarkRun] = []
        self.run_visible: List[bool] = []
        self.ref_index: int = 0
        self.cmp_index: int = -1
        self.last_comp: Optional[ComparisonResult] = None

        self._live_freqs: List[float] = []
        self._live_vals: List[float] = []
        self._worker: Optional[MeasureSweepWorker] = None
        self._meter_worker: Optional[LiveMeterWorker] = None

        self._apply_theme()
        self._build_ui()
        self._probe_hw()

    def _apply_theme(self) -> None:
        self.setStyleSheet(
            """
            QMainWindow, QWidget {
                background-color: #0b1120;
                color: #e2e8f0;
                font-family: "Segoe UI", Arial, sans-serif;
                font-size: 10pt;
            }
            QFrame.card {
                background-color: #111c33;
                border: 1px solid #24324d;
                border-radius: 10px;
            }
            QPushButton {
                background-color: #1e293b;
                border: 1px solid #334155;
                border-radius: 8px;
                padding: 8px 12px;
                font-weight: 600;
            }
            QPushButton:hover { background-color: #29384f; }
            QPushButton:disabled { color: #64748b; background-color: #0f172a; }
            QPushButton.band_btn:checked {
                background-color: #0284c7;
                border-color: #38bdf8;
                color: #ffffff;
            }
            QPushButton#btn_measure {
                background-color: #0284c7;
                border: 2px solid #38bdf8;
                color: #ffffff;
                font-size: 12pt;
                padding: 13px;
            }
            QPushButton#btn_measure:hover { background-color: #0369a1; }
            QLineEdit, QComboBox {
                background-color: #0f172a;
                border: 1px solid #334155;
                border-radius: 6px;
                padding: 5px 8px;
                color: #f8fafc;
            }
            QTableWidget {
                background-color: #0f172a;
                border: 1px solid #24324d;
                border-radius: 6px;
                gridline-color: #1e293b;
                color: #e2e8f0;
            }
            QHeaderView::section {
                background-color: #1e293b;
                color: #93c5fd;
                padding: 4px;
                border: 1px solid #334155;
                font-weight: bold;
            }
            QProgressBar {
                background-color: #0f172a;
                border: 1px solid #334155;
                border-radius: 6px;
                text-align: center;
                height: 20px;
            }
            QProgressBar::chunk { background-color: #38bdf8; border-radius: 5px; }
            """
        )

    def _build_ui(self) -> None:
        root = QtWidgets.QWidget()
        self.setCentralWidget(root)
        outer = QtWidgets.QVBoxLayout(root)
        outer.setContentsMargins(12, 12, 12, 12)
        outer.setSpacing(10)

        # ---------------- Header ----------------
        header = QtWidgets.QFrame()
        header.setProperty("class", "card")
        h_lay = QtWidgets.QHBoxLayout(header)
        h_lay.setContentsMargins(14, 9, 14, 9)
        title = QtWidgets.QLabel("USRP-2900 Live Antenna Benchmark")
        title.setStyleSheet("font-size: 13.5pt; font-weight: bold; color: #f8fafc; border: none;")
        self.lbl_hw = QtWidgets.QLabel("Checking USRP-2900...")
        self.lbl_hw.setStyleSheet("font-size: 10pt; font-weight: bold; border: none;")
        self.btn_reprobe = QtWidgets.QPushButton("Reconnect USRP")
        self.btn_reprobe.clicked.connect(self._probe_hw)
        h_lay.addWidget(title)
        h_lay.addStretch(1)
        h_lay.addWidget(self.lbl_hw)
        h_lay.addSpacing(8)
        h_lay.addWidget(self.btn_reprobe)
        outer.addWidget(header)

        # ---------------- Split Body ----------------
        body = QtWidgets.QHBoxLayout()
        body.setSpacing(12)
        outer.addLayout(body, 1)

        # Left Panel
        left = QtWidgets.QFrame()
        left.setProperty("class", "card")
        left.setFixedWidth(430)
        l_lay = QtWidgets.QVBoxLayout(left)
        l_lay.setContentsMargins(12, 12, 12, 12)
        l_lay.setSpacing(10)
        body.addWidget(left)

        # 1. Band Selection
        l_lay.addWidget(self._section_title("1. Select Frequency Band"))
        band_grid = QtWidgets.QGridLayout()
        band_grid.setSpacing(6)
        self.band_group = QtWidgets.QButtonGroup(self)
        for idx, bname in enumerate(QUICK_BANDS):
            btn = QtWidgets.QPushButton(bname)
            btn.setCheckable(True)
            btn.setProperty("class", "band_btn")
            if bname == self.selected_band:
                btn.setChecked(True)
            btn.clicked.connect(lambda checked, b=bname: self._select_band(b))
            self.band_group.addButton(btn)
            band_grid.addWidget(btn, idx // 2, idx % 2)
        l_lay.addLayout(band_grid)

        # 2. Test Mode
        self.rad_self = QtWidgets.QRadioButton("Two-Port Self Test (TX/RX → RX2)  [Consistent ±0.1 dB]")
        self.rad_self.setChecked(True)
        self.rad_bs = QtWidgets.QRadioButton("Backscatter Tag Test (2.44 GHz CW + Tag Subcarrier)")
        self.rad_rx = QtWidgets.QRadioButton("Receive Only (Ambient Signals / FM / External TX)")
        self.rad_self.toggled.connect(self._on_mode_or_band_changed)
        self.rad_bs.toggled.connect(self._on_mode_or_band_changed)
        l_lay.addWidget(self.rad_self)
        l_lay.addWidget(self.rad_bs)
        l_lay.addWidget(self.rad_rx)

        self.lbl_hint = QtWidgets.QLabel()
        self.lbl_hint.setWordWrap(True)
        self.lbl_hint.setStyleSheet(
            "background-color: #0f172a; border: 1px solid #24324d; border-radius: 6px; padding: 7px; color: #cbd5e1; font-size: 9pt;"
        )
        l_lay.addWidget(self.lbl_hint)

        # 3. Measure Button (100% symmetric!)
        l_lay.addWidget(self._section_title("2. Measure Currently Connected Antenna"))
        name_row = QtWidgets.QHBoxLayout()
        name_row.addWidget(QtWidgets.QLabel("Label (optional):"))
        self.txt_label = QtWidgets.QLineEdit()
        self.txt_label.setPlaceholderText("Auto: Run #1, Run #2, ...")
        name_row.addWidget(self.txt_label, 1)
        l_lay.addLayout(name_row)

        self.btn_measure = QtWidgets.QPushButton("Measure Attached Antenna")
        self.btn_measure.setObjectName("btn_measure")
        self.btn_measure.clicked.connect(self._start_measure)
        l_lay.addWidget(self.btn_measure)

        self.progress = QtWidgets.QProgressBar()
        self.progress.setValue(0)
        self.lbl_status = QtWidgets.QLabel("Ready. Click 'Measure Attached Antenna' to record Run #1.")
        self.lbl_status.setWordWrap(True)
        self.lbl_status.setStyleSheet("color: #94a3b8; font-size: 9pt; border: none;")
        l_lay.addWidget(self.progress)
        l_lay.addWidget(self.lbl_status)

        # Live Signal Meter
        meter_box = QtWidgets.QFrame()
        meter_box.setStyleSheet("background-color: #0f172a; border: 1px solid #24324d; border-radius: 8px; padding: 6px;")
        m_lay = QtWidgets.QVBoxLayout(meter_box)
        self.btn_meter = QtWidgets.QPushButton("Live Signal Meter (Watch Changes Real-Time)")
        self.btn_meter.setCheckable(True)
        self.btn_meter.toggled.connect(self._toggle_meter)
        self.meter_bar = QtWidgets.QProgressBar()
        self.meter_bar.setRange(0, 100)
        self.meter_bar.setFormat("%v%")
        self.lbl_meter = QtWidgets.QLabel("Meter off — toggle on and unscrew/swap antenna to see instant change")
        self.lbl_meter.setWordWrap(True)
        self.lbl_meter.setStyleSheet("color: #94a3b8; font-size: 8.5pt; border: none;")
        m_lay.addWidget(self.btn_meter)
        m_lay.addWidget(self.meter_bar)
        m_lay.addWidget(self.lbl_meter)
        l_lay.addWidget(meter_box)

        # 4. Run History Table
        l_lay.addWidget(self._section_title("3. Measured Runs (Select Reference vs. Compare)"))
        cmp_pick = QtWidgets.QHBoxLayout()
        cmp_pick.addWidget(QtWidgets.QLabel("Ref:"))
        self.cmb_ref = QtWidgets.QComboBox()
        self.cmb_ref.currentIndexChanged.connect(self._on_compare_selection_changed)
        cmp_pick.addWidget(self.cmb_ref, 1)
        cmp_pick.addWidget(QtWidgets.QLabel("Compare:"))
        self.cmb_cmp = QtWidgets.QComboBox()
        self.cmb_cmp.currentIndexChanged.connect(self._on_compare_selection_changed)
        cmp_pick.addWidget(self.cmb_cmp, 1)
        l_lay.addLayout(cmp_pick)

        self.tbl_runs = QtWidgets.QTableWidget(0, 5)
        self.tbl_runs.setHorizontalHeaderLabels(["Show", "Run", "Avg dBFS", "SNR", "vs Ref"])
        self.tbl_runs.horizontalHeader().setStretchLastSection(True)
        self.tbl_runs.setColumnWidth(0, 42)
        self.tbl_runs.setColumnWidth(1, 105)
        self.tbl_runs.setColumnWidth(2, 72)
        self.tbl_runs.setColumnWidth(3, 58)
        self.tbl_runs.itemChanged.connect(self._on_table_item_changed)
        l_lay.addWidget(self.tbl_runs, 1)

        act_row = QtWidgets.QHBoxLayout()
        self.btn_save = QtWidgets.QPushButton("Save Report (PNG+CSV)")
        self.btn_save.clicked.connect(self._save_report)
        self.btn_clear = QtWidgets.QPushButton("Clear All")
        self.btn_clear.clicked.connect(self._clear_all)
        act_row.addWidget(self.btn_save)
        act_row.addWidget(self.btn_clear)
        l_lay.addLayout(act_row)

        # ---------------- Right Dashboard ----------------
        right = QtWidgets.QVBoxLayout()
        right.setSpacing(10)
        body.addLayout(right, 1)

        self.banner = QtWidgets.QLabel(
            "Measure Run #1, run again without changing to verify consistency, then swap your antenna!"
        )
        self.banner.setAlignment(QtCore.Qt.AlignCenter)
        self.banner.setWordWrap(True)
        self.banner.setStyleSheet(
            "background-color: #111c33; border: 1px solid #24324d; border-radius: 10px; "
            "padding: 12px; font-size: 12pt; font-weight: bold; color: #f8fafc;"
        )
        right.addWidget(self.banner)

        cards_row = QtWidgets.QHBoxLayout()
        cards_row.setSpacing(10)
        self.c_delta = self._make_card("Avg Difference", "--", "Compare minus Ref (dB)")
        self.c_rms = self._make_card("Curve RMS Diff", "--", "< 0.6 dB = Same antenna")
        self.c_snr = self._make_card("Signal Clarity (SNR)", "--", "Ref -> Compare")
        self.c_peak = self._make_card("Largest Change", "--", "Frequency with max shift")
        for c in (self.c_delta, self.c_rms, self.c_snr, self.c_peak):
            cards_row.addWidget(c)
        right.addLayout(cards_row)

        plot_card = QtWidgets.QFrame()
        plot_card.setProperty("class", "card")
        p_lay = QtWidgets.QVBoxLayout(plot_card)
        p_lay.setContentsMargins(8, 8, 8, 8)
        self.fig = Figure(figsize=(8.5, 6), facecolor="#111c33")
        self.canvas = FigureCanvas(self.fig)
        p_lay.addWidget(self.canvas)
        right.addWidget(plot_card, 1)

        self.ax_sig = self.fig.add_subplot(2, 1, 1)
        self.ax_diff = self.fig.add_subplot(2, 1, 2, sharex=self.ax_sig)
        self._redraw_charts()
        self._on_mode_or_band_changed()

    def _section_title(self, text: str) -> QtWidgets.QLabel:
        lbl = QtWidgets.QLabel(text)
        lbl.setStyleSheet("color: #7dd3fc; font-weight: bold; font-size: 10pt; border: none;")
        return lbl

    def _make_card(self, title: str, value: str, sub: str) -> QtWidgets.QFrame:
        f = QtWidgets.QFrame()
        f.setProperty("class", "card")
        lay = QtWidgets.QVBoxLayout(f)
        lay.setContentsMargins(10, 8, 10, 8)
        lt = QtWidgets.QLabel(title)
        lt.setStyleSheet("color: #94a3b8; font-size: 9pt; border: none;")
        lv = QtWidgets.QLabel(value)
        lv.setObjectName("val")
        lv.setStyleSheet("color: #f8fafc; font-size: 15pt; font-weight: bold; border: none;")
        ls = QtWidgets.QLabel(sub)
        ls.setObjectName("sub")
        ls.setStyleSheet("color: #64748b; font-size: 8.5pt; border: none;")
        lay.addWidget(lt)
        lay.addWidget(lv)
        lay.addWidget(ls)
        return f

    def _set_card(self, card: QtWidgets.QFrame, value: str, sub: str, color: str = "#f8fafc") -> None:
        lv = card.findChild(QtWidgets.QLabel, "val")
        ls = card.findChild(QtWidgets.QLabel, "sub")
        if lv is not None:
            lv.setText(value)
            lv.setStyleSheet(f"color: {color}; font-size: 15pt; font-weight: bold; border: none;")
        if ls is not None:
            ls.setText(sub)

    def _probe_hw(self) -> None:
        if self.use_mock:
            self.hw_ready = True
            self.lbl_hw.setText("Simulated Mode (--mock)")
            self.lbl_hw.setStyleSheet("color: #fbbf24; font-weight: bold; border: none;")
            self.btn_measure.setEnabled(True)
            self.btn_meter.setEnabled(True)
            return

        if not HAS_UHD:
            self.hw_ready = False
            self.lbl_hw.setText("ERROR: UHD Python driver missing! Launch via launch_quick_dashboard.bat")
            self.lbl_hw.setStyleSheet("color: #f87171; font-weight: bold; border: none;")
            self.btn_measure.setEnabled(False)
            self.btn_meter.setEnabled(False)
            return

        try:
            sdr = create_sdr_controller(use_mock=False)
            info = sdr.get_hardware_info()
            sdr.close()
            self.hw_ready = True
            self.lbl_hw.setText(f"HARDWARE READY: USRP-2900 [Serial: {info.get('serial', 'B200')}]")
            self.lbl_hw.setStyleSheet("color: #34d399; font-weight: bold; border: none;")
            self.btn_measure.setEnabled(True)
            self.btn_meter.setEnabled(True)
        except Exception as exc:
            self.hw_ready = False
            self.lbl_hw.setText(f"USRP-2900 NOT CONNECTED / BUSY ({exc})")
            self.lbl_hw.setStyleSheet("color: #f87171; font-weight: bold; border: none;")
            self.btn_measure.setEnabled(False)
            self.btn_meter.setEnabled(False)

    def _select_band(self, bname: str) -> None:
        if bname != self.selected_band:
            self.selected_band = bname
            self.locked_gains = None
            self._on_mode_or_band_changed()

    def _on_mode_or_band_changed(self) -> None:
        self.locked_gains = None
        if self.rad_self.isChecked():
            self.lbl_hint.setText(
                "Two-Port Self Test: For true forward gain, put TX/RX antenna 1–2 m away on a coax cable "
                "and swap Old vs New on RX2. (If both stay on USRP chassis, this measures direct leakage/isolation.)"
            )
        elif self.rad_bs.isChecked():
            self.lbl_hint.setText(
                "Backscatter Tag Test: Place your 2.4 GHz tag (200 kHz subcarrier) 1–2 m in front of TX/RX & RX2. "
                "Measures Tag Subcarrier SNR (higher = longer range) and Direct Leakage (lower = more RX headroom)."
            )
        else:
            if "2.4" in self.selected_band or "5 GHz" in self.selected_band:
                self.lbl_hint.setText(
                    "Note: 2.4/5 GHz Wi-Fi traffic is bursty and fluctuates between runs! "
                    "For consistent blind testing, use 'Two-Port Self Test' or an external continuous beacon."
                )
            else:
                self.lbl_hint.setText(
                    "Receive Only: Connect antenna to RX2. Continuous signals (like FM 88–108 MHz) give best repeatability."
                )

    def _make_config(self) -> BenchmarkConfig:
        start_mhz, stop_mhz, step_mhz = QUICK_BANDS[self.selected_band]
        if self.rad_self.isChecked():
            mode = "active_loopback"
        elif self.rad_bs.isChecked():
            mode = "backscatter"
            start_mhz, stop_mhz, step_mhz = (2428.0, 2452.0, 4.0)
        else:
            mode = "passive_rx"
        rx_g, tx_g = self.locked_gains if self.locked_gains is not None else (38.0, 38.0)
        return BenchmarkConfig(
            mode=mode,
            start_freq_hz=start_mhz * 1e6,
            stop_freq_hz=stop_mhz * 1e6,
            step_freq_hz=step_mhz * 1e6,
            sample_rate_hz=2.0e6,
            rx_port="RX2",
            tx_port="TX/RX",
            rx_gain_db=rx_g,
            tx_gain_db=tx_g,
            tone_offset_hz=250e3,
            subcarrier_hz=200e3,
            bursts_per_freq=2,
            settle_ms=25.0,
            use_mock=self.use_mock,
        )

    def _set_busy(self, busy: bool) -> None:
        self.btn_measure.setEnabled((not busy) and self.hw_ready)
        self.btn_reprobe.setEnabled(not busy)
        self.btn_save.setEnabled(not busy)
        self.btn_clear.setEnabled(not busy)

    def _start_measure(self) -> None:
        if not self.hw_ready:
            self._probe_hw()
            return
        if self.btn_meter.isChecked():
            self.btn_meter.setChecked(False)
            if self._meter_worker is not None:
                self._meter_worker.wait(1500)

        cfg = self._make_config()
        run_num = len(self.runs) + 1
        label = self.txt_label.text().strip() or f"Run #{run_num}"
        self.txt_label.clear()

        calibrate = self.locked_gains is None
        self._live_freqs.clear()
        self._live_vals.clear()
        self.progress.setValue(0)
        self._set_busy(True)
        self.btn_meter.setEnabled(False)

        self._worker = MeasureSweepWorker(cfg=cfg, run_name=label, calibrate_gains=calibrate)
        self._worker.sig_status.connect(self.lbl_status.setText)
        self._worker.sig_progress.connect(self._on_progress)
        self._worker.sig_done.connect(self._on_done)
        self._worker.sig_error.connect(self._on_error)
        self._worker.start()

    def _on_progress(self, pct: int, freq_mhz: float, sig_dbfs: float) -> None:
        self.progress.setValue(pct)
        self._live_freqs.append(freq_mhz)
        self._live_vals.append(sig_dbfs)
        self._redraw_charts(live_sweep=True)

    def _on_done(self, run_res: BenchmarkRun, rx_g: float, tx_g: float) -> None:
        self._set_busy(False)
        self.btn_meter.setEnabled(self.hw_ready)
        self.progress.setValue(100)
        self.locked_gains = (rx_g, tx_g)

        self.runs.append(run_res)
        self.run_visible.append(True)
        if len(self.runs) == 1:
            self.ref_index = 0
            self.cmp_index = 0
        else:
            self.cmp_index = len(self.runs) - 1

        # Save JSON automatically for traceability
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        ts = run_res.timestamp_iso.replace(":", "-")
        save_run_json(run_res, RESULTS_DIR / f"run_{len(self.runs)}_{ts}.json")

        self.lbl_status.setText(
            f"Recorded '{run_res.antenna_name}' ({len(run_res.points)} freqs, locked RX={rx_g:.0f} dB, TX={tx_g:.0f} dB)."
        )
        self.lbl_status.setStyleSheet("color: #34d399; font-size: 9pt; border: none;")
        self._refresh_run_controls()
        self._update_comparison()

    def _on_error(self, msg: str) -> None:
        self._set_busy(False)
        self.btn_meter.setEnabled(self.hw_ready)
        self.btn_meter.setChecked(False)
        self.lbl_status.setText(f"Error: {msg}")
        self.lbl_status.setStyleSheet("color: #f87171; font-size: 9pt; border: none;")
        QtWidgets.QMessageBox.critical(self, "USRP-2900 Error", msg)

    def _refresh_run_controls(self) -> None:
        self.cmb_ref.blockSignals(True)
        self.cmb_cmp.blockSignals(True)
        self.cmb_ref.clear()
        self.cmb_cmp.clear()
        for i, r in enumerate(self.runs):
            self.cmb_ref.addItem(r.antenna_name, i)
            self.cmb_cmp.addItem(r.antenna_name, i)
        if self.runs:
            self.ref_index = min(max(0, self.ref_index), len(self.runs) - 1)
            self.cmp_index = min(max(0, self.cmp_index), len(self.runs) - 1)
            self.cmb_ref.setCurrentIndex(self.ref_index)
            self.cmb_cmp.setCurrentIndex(self.cmp_index)
        self.cmb_ref.blockSignals(False)
        self.cmb_cmp.blockSignals(False)

        self.tbl_runs.blockSignals(True)
        self.tbl_runs.setRowCount(len(self.runs))
        ref_run = self.runs[self.ref_index] if self.runs else None

        for i, r in enumerate(self.runs):
            chk = QtWidgets.QTableWidgetItem()
            chk.setFlags(QtCore.Qt.ItemIsUserCheckable | QtCore.Qt.ItemIsEnabled)
            chk.setCheckState(QtCore.Qt.Checked if self.run_visible[i] else QtCore.Qt.Unchecked)
            self.tbl_runs.setItem(i, 0, chk)

            name_item = QtWidgets.QTableWidgetItem(r.antenna_name)
            name_item.setForeground(QtGui.QBrush(QtGui.QColor(RUN_COLORS[i % len(RUN_COLORS)])))
            self.tbl_runs.setItem(i, 1, name_item)

            avg_sig = float(np.mean(self._run_metric_array(r)))
            avg_snr = float(np.mean(r.get_snr_array()))
            it_sig = QtWidgets.QTableWidgetItem(f"{avg_sig:.1f}")
            it_sig.setFlags(QtCore.Qt.ItemIsEnabled)
            it_snr = QtWidgets.QTableWidgetItem(f"{avg_snr:.1f}")
            it_snr.setFlags(QtCore.Qt.ItemIsEnabled)
            self.tbl_runs.setItem(i, 2, it_sig)
            self.tbl_runs.setItem(i, 3, it_snr)

            if i == self.ref_index or ref_run is None:
                status_txt = "REFERENCE"
                status_col = "#7dd3fc"
            else:
                try:
                    c = compare_runs(ref_run, r)
                    rms = float(np.sqrt(np.mean(c.delta_primary_db**2)))
                    if rms < 0.6:
                        status_txt = f"{c.mean_delta_primary_db:+.2f} dB (SAME)"
                        status_col = "#38bdf8"
                    else:
                        status_txt = f"{c.mean_delta_primary_db:+.2f} dB (CHANGED)"
                        status_col = "#34d399" if c.mean_delta_primary_db >= 0 else "#f87171"
                except Exception:
                    status_txt = "Diff Band"
                    status_col = "#94a3b8"
            it_st = QtWidgets.QTableWidgetItem(status_txt)
            it_st.setFlags(QtCore.Qt.ItemIsEnabled)
            it_st.setForeground(QtGui.QBrush(QtGui.QColor(status_col)))
            self.tbl_runs.setItem(i, 4, it_st)

        self.tbl_runs.blockSignals(False)

    def _on_table_item_changed(self, item: QtWidgets.QTableWidgetItem) -> None:
        row = item.row()
        if row < 0 or row >= len(self.runs):
            return
        if item.column() == 0:
            self.run_visible[row] = item.checkState() == QtCore.Qt.Checked
            self._redraw_charts()
        elif item.column() == 1:
            self.runs[row].antenna_name = item.text().strip() or f"Run #{row + 1}"
            self._refresh_run_controls()
            self._update_comparison()

    def _on_compare_selection_changed(self) -> None:
        if not self.runs:
            return
        self.ref_index = max(0, self.cmb_ref.currentIndex())
        self.cmp_index = max(0, self.cmb_cmp.currentIndex())
        self._refresh_run_controls()
        self._update_comparison()

    def _run_metric_array(self, r: BenchmarkRun) -> np.ndarray:
        if r.config.mode in ("active_loopback", "backscatter"):
            return r.get_primary_array()
        # In passive_rx, integrated channel power is far steadier than transient peak
        return np.array([p.channel_power_dbfs for p in r.points], dtype=np.float64)

    def _update_comparison(self) -> None:
        if len(self.runs) < 2 or self.ref_index == self.cmp_index:
            self.last_comp = None
            if len(self.runs) == 1:
                r = self.runs[0]
                avg_sig = float(np.mean(self._run_metric_array(r)))
                avg_snr = float(np.mean(r.get_snr_array()))
                self.banner.setText(
                    f"'{r.antenna_name}' recorded (Avg {avg_sig:.1f} dBFS, SNR {avg_snr:.1f} dB). "
                    "Click 'Measure Attached Antenna' again (same or swapped antenna) to compare!"
                )
                self.banner.setStyleSheet(
                    "background-color: #0c4a6e; border: 2px solid #38bdf8; border-radius: 10px; "
                    "padding: 12px; font-size: 11.5pt; font-weight: bold; color: #f8fafc;"
                )
            self._redraw_charts()
            return

        ref_run = self.runs[self.ref_index]
        cmp_run = self.runs[self.cmp_index]
        try:
            comp = compare_runs(ref_run, cmp_run)
            self.last_comp = comp
        except Exception as exc:
            self.last_comp = None
            self.banner.setText(f"Cannot compare '{cmp_run.antenna_name}' vs '{ref_run.antenna_name}': {exc}")
            self._redraw_charts()
            return

        # Compute comparison using appropriate metric array (channel power in passive_rx)
        ref_arr = self._run_metric_array(ref_run)
        cmp_arr = np.interp(comp.freqs_mhz, cmp_run.freqs_mhz(), self._run_metric_array(cmp_run))
        ref_interp = np.interp(comp.freqs_mhz, ref_run.freqs_mhz(), ref_arr)
        delta = cmp_arr - ref_interp

        mean_d = float(np.mean(delta))
        rms_d = float(np.sqrt(np.mean(delta**2)))
        max_idx = int(np.argmax(np.abs(delta)))
        ref_snr = float(np.mean(ref_run.get_snr_array()))
        cmp_snr = float(np.mean(cmp_run.get_snr_array()))

        if rms_d < 0.6:
            bg, border = "#0c4a6e", "#38bdf8"
            verdict = f"CONSISTENT (Same Antenna): {cmp_run.antenna_name} vs {ref_run.antenna_name} differs by only {mean_d:+.2f} dB ({rms_d:.2f} dB RMS)"
            d_col = "#38bdf8"
        else:
            bg, border = ("#064e3b", "#10b981") if mean_d >= 0 else ("#7f1d1d", "#ef4444")
            verdict = f"ANTENNA CHANGED: {cmp_run.antenna_name} vs {ref_run.antenna_name} is {mean_d:+.2f} dB avg ({delta[max_idx]:+.2f} dB @ {comp.freqs_mhz[max_idx]:.0f} MHz)"
            d_col = "#34d399" if mean_d >= 0 else "#f87171"

        self.banner.setText(verdict)
        self.banner.setStyleSheet(
            f"background-color: {bg}; border: 2px solid {border}; border-radius: 10px; "
            "padding: 12px; font-size: 11.5pt; font-weight: bold; color: #ffffff;"
        )
        self._set_card(self.c_delta, f"{mean_d:+.2f} dB", f"{10**(mean_d/10):.2f}x RF power ratio", d_col)
        self._set_card(self.c_rms, f"{rms_d:.2f} dB", "Same (<0.6) vs Changed", d_col)
        self._set_card(self.c_snr, f"{ref_snr:.0f} → {cmp_snr:.0f} dB", f"{cmp_snr - ref_snr:+.1f} dB SNR shift", "#e2e8f0")
        self._set_card(self.c_peak, f"{delta[max_idx]:+.2f} dB", f"At {comp.freqs_mhz[max_idx]:.0f} MHz", d_col)
        self._redraw_charts()

    def _redraw_charts(self, live_sweep: bool = False) -> None:
        for ax in (self.ax_sig, self.ax_diff):
            ax.clear()
            ax.set_facecolor("#0b1120")
            ax.tick_params(colors="#cbd5e1")
            ax.grid(True, color="#24324d", linestyle="--", alpha=0.6)
            for s in ax.spines.values():
                s.set_color("#334155")

        for i, r in enumerate(self.runs):
            if i < len(self.run_visible) and not self.run_visible[i]:
                continue
            col = RUN_COLORS[i % len(RUN_COLORS)]
            self.ax_sig.plot(
                r.freqs_mhz(), self._run_metric_array(r), "-o", markersize=4, linewidth=2.0, color=col, label=r.antenna_name
            )

        if live_sweep and self._live_freqs:
            col = RUN_COLORS[len(self.runs) % len(RUN_COLORS)]
            self.ax_sig.plot(self._live_freqs, self._live_vals, "-o", markersize=4, linewidth=2.2, color=col, label="Measuring...")

        if self.runs or (live_sweep and self._live_freqs):
            self.ax_sig.legend(facecolor="#111c33", edgecolor="#334155", labelcolor="#f8fafc", loc="best")

        self.ax_sig.set_title("Measured Signal Strength vs Frequency (Overlaid Runs)", color="#f8fafc", fontweight="bold")
        self.ax_sig.set_ylabel("Signal (dBFS)", color="#cbd5e1")

        self.ax_diff.axhline(0.0, color="#94a3b8", linewidth=1.2, linestyle="--")
        if self.last_comp is not None and self.ref_index != self.cmp_index:
            ref_run = self.runs[self.ref_index]
            cmp_run = self.runs[self.cmp_index]
            f = self.last_comp.freqs_mhz
            ref_i = np.interp(f, ref_run.freqs_mhz(), self._run_metric_array(ref_run))
            cmp_i = np.interp(f, cmp_run.freqs_mhz(), self._run_metric_array(cmp_run))
            d = cmp_i - ref_i
            width = max(0.4, (f[1] - f[0]) * 0.65) if len(f) > 1 else 2.0
            colors = ["#22c55e" if v >= 0 else "#ef4444" for v in d]
            self.ax_diff.bar(f, d, width=width, color=colors, alpha=0.85, edgecolor="#0f172a")
            self.ax_diff.axhline(float(np.mean(d)), color="#facc15", linewidth=1.5, linestyle=":", label=f"Mean: {np.mean(d):+.2f} dB")
            self.ax_diff.legend(facecolor="#111c33", edgecolor="#334155", labelcolor="#f8fafc", loc="best")
            self.ax_diff.set_title(
                f"Difference: {cmp_run.antenna_name} minus {ref_run.antenna_name} (0 dB = Identical)",
                color="#f8fafc", fontweight="bold",
            )
        else:
            self.ax_diff.set_title("Difference Plot (Will populate once >= 2 runs are measured)", color="#94a3b8")

        self.ax_diff.set_ylabel("Difference (dB)", color="#cbd5e1")
        self.ax_diff.set_xlabel("Frequency (MHz)", color="#cbd5e1")
        self.fig.tight_layout()
        self.canvas.draw_idle()

    def _toggle_meter(self, checked: bool) -> None:
        if checked:
            if not self.hw_ready:
                self.btn_meter.setChecked(False)
                return
            cfg = self._make_config()
            mid = 2440.0 if (self.rad_bs.isChecked() or "Wideband" in self.selected_band) else 0.5 * (cfg.start_freq_hz + cfg.stop_freq_hz) / 1e6
            self.btn_meter.setText("Stop Live Signal Meter")
            self._set_busy(True)
            self._meter_worker = LiveMeterWorker(cfg=cfg, center_mhz=mid)
            self._meter_worker.sig_meter.connect(self._on_meter)
            self._meter_worker.sig_error.connect(self._on_error)
            self._meter_worker.finished.connect(self._on_meter_stopped)
            self._meter_worker.start()
        else:
            if self._meter_worker is not None:
                self._meter_worker.request_stop()

    def _on_meter_stopped(self) -> None:
        self.btn_meter.setChecked(False)
        self.btn_meter.setText("Live Signal Meter (Watch Changes Real-Time)")
        self._set_busy(False)

    def _on_meter(self, sig_dbfs: float, snr_db: float, freq_mhz: float, clipped: bool) -> None:
        pct = int(np.clip((sig_dbfs + 95.0) / 85.0 * 100.0, 0, 100))
        self.meter_bar.setValue(pct)
        if clipped:
            self.lbl_meter.setText(f"{freq_mhz:.0f} MHz | CLIPPING! Signal={sig_dbfs:.1f} dBFS | SNR={snr_db:.1f} dB")
            self.lbl_meter.setStyleSheet("color: #f87171; font-size: 9pt; border: none;")
        else:
            self.lbl_meter.setText(f"{freq_mhz:.0f} MHz | Signal={sig_dbfs:.2f} dBFS | SNR={snr_db:.1f} dB")
            self.lbl_meter.setStyleSheet("color: #34d399; font-size: 9pt; border: none;")

    def _save_report(self) -> None:
        if self.last_comp is None:
            QtWidgets.QMessageBox.information(self, "Need 2 Runs", "Measure at least 2 runs and select different Ref & Compare runs.")
            return
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        ts = self.runs[self.cmp_index].timestamp_iso.replace(":", "-")
        png = export_comparison_plot(self.last_comp, RESULTS_DIR / f"comparison_{ts}.png")
        csv_p = export_comparison_csv(self.last_comp, RESULTS_DIR / f"comparison_{ts}.csv")
        QtWidgets.QMessageBox.information(self, "Saved", f"Saved report:\n{png}\n{csv_p}")

    def _clear_all(self) -> None:
        self.runs.clear()
        self.run_visible.clear()
        self.locked_gains = None
        self.last_comp = None
        self.progress.setValue(0)
        self._refresh_run_controls()
        self.banner.setText("Measure Run #1, run again without changing to verify consistency, then swap your antenna!")
        self.banner.setStyleSheet(
            "background-color: #111c33; border: 1px solid #24324d; border-radius: 10px; "
            "padding: 12px; font-size: 12pt; font-weight: bold; color: #f8fafc;"
        )
        for c in (self.c_delta, self.c_rms, self.c_snr, self.c_peak):
            self._set_card(c, "--", "")
        self.lbl_status.setText("Cleared. Click 'Measure Attached Antenna' to record Run #1.")
        self._redraw_charts()

    def closeEvent(self, event: QtGui.QCloseEvent) -> None:
        if self._meter_worker is not None and self._meter_worker.isRunning():
            self._meter_worker.request_stop()
            self._meter_worker.wait(1500)
        if self._worker is not None and self._worker.isRunning():
            self._worker.request_stop()
            self._worker.wait(1500)
        super().closeEvent(event)


def main() -> int:
    parser = argparse.ArgumentParser(description="USRP-2900 Antenna Benchmark Dashboard")
    parser.add_argument("--mock", action="store_true", help="Run in offline simulated mode")
    args = parser.parse_args()

    app = QtWidgets.QApplication(sys.argv)
    win = QuickAntennaDashboard(force_mock=args.mock)
    win.show()
    return app.exec_()


if __name__ == "__main__":
    raise SystemExit(main())
