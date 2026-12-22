# NI USRP-2900 Antenna Benchmark Suite

A standalone Python + PyQt5 + UHD benchmarking suite for **quantitative, repeatable A/B comparison of RF antennas** using an **NI USRP-2900** (or compatible Ettus USRP B200/B210) software-defined radio — with no external VNA or spectrum analyzer required.

![Quick Live Antenna Benchmark Dashboard](docs/screenshot_quick_dashboard.png)

---

## Goal

When developing, purchasing, or tuning RF antennas (PCB antennas, SMA whips, patch antennas, or backscatter tag antennas), it is often difficult to tell whether a new antenna genuinely outperforms an existing one across a frequency band without expensive lab equipment.

This project turns an **NI USRP-2900** (`70 MHz – 6 GHz`) into a calibrated, repeatable **A/B antenna comparison bench** that:

- Measures **relative antenna gain ($\Delta G$ in dB)**, **SNR**, **noise floor**, **channel power**, **AD9361 RSSI**, and **burst-to-burst repeatability** across any user-defined sweep (`50 MHz – 6000 MHz`).
- Enforces **identical RF gains, sample rate, and DSP settings** across runs, flagging any configuration mismatch or ADC clipping (`Peak IQ >= 0.90 FS`) automatically.
- Provides **two complementary desktop GUIs** (a fast blind-test dashboard and a full engineering A/B suite) plus a **scriptable CLI** and a **physics-grounded mock USRP-2900 simulator** for offline testing.

---

## Screenshots

### 1. Quick Live Antenna Benchmark Dashboard (`quick_antenna_dashboard.py`)

Designed for rapid, bias-free blind A/B testing with one-click band presets, locked RF gains, multi-run overlay, a real-time **Live Signal Meter**, and an automatic **Same vs. Changed Antenna** RMS consistency verdict (`< 0.6 dB RMS` = consistent).

![Quick Live Antenna Benchmark Dashboard](docs/screenshot_quick_dashboard.png)

### 2. Full A/B Antenna Benchmark Suite (`antenna_benchmark_gui.py`)

Full engineering workstation with 6 control sections (hardware probe, mode selector & cabling tips, frequency sweep & RF gain controls, single-frequency Live Quick Check, Baseline vs. Candidate capture, and JSON/CSV/PNG I/O) paired with a 3-panel Matplotlib analysis view (Signal Power with $\pm 1\sigma$ uncertainty band, $\Delta G$ Gain/Loss shaded curve, and SNR + Noise Floor).

![Full A/B Antenna Benchmark Suite](docs/screenshot_benchmark_suite.png)

### 3. Publication-Ready Exported Comparison Plot

Both GUIs and the CLI export high-resolution 3-panel comparison figures (`PNG`) alongside per-frequency `CSV` and raw `JSON` archives:

![Exported Comparison Plot](docs/sample_comparison_plot.png)

---

## Key Features

- **Three RF Measurement Modes:**
  1. **Active Loopback (`active_loopback` — `TX/RX -> RX2`):** Transmits a phase-continuous digital CW offset tone (`+250 kHz` default, avoiding DC/LO leakage) on `TX/RX` and measures coherent tone power, SNR, noise floor, AD9361 RSSI, and burst-to-burst standard deviation on `RX2`. Keeps a fixed reference antenna on `TX/RX` and swaps candidate antennas on `RX2` for clean relative gain ($\Delta G$ in dB).
  2. **Passive RX Sweep (`passive_rx` — Receive-Only):** Disables TX and sweeps across a band to measure ambient peak signal power, integrated channel power, robust 25th-percentile noise floor, SNR, and spectrum occupancy (`%` bins > noise floor + 10 dB) from external beacons (Wi-Fi, BLE, FM, ISM, etc.).
  3. **Backscatter Link Benchmark (`backscatter`):** Transmits a CW exciter on `TX/RX` and measures direct carrier leakage, tag subcarrier sideband power ($\pm f_{\text{sub}}$), and Subcarrier-to-Noise Ratio (SCNR) on `RX2`.
- **Calibrated DSP Pipeline (`antenna_benchmark_core.py`):**
  - Welch-averaged Blackman-windowed FFT (`4096`-point default, 50% overlap) normalized to Full Scale (`0 dBFS` = unit-amplitude complex sinusoid).
  - Automatic ENBW correction and $\pm 2$-bin narrowband peak integration to eliminate scalloping loss.
  - Robust 25th-percentile noise floor estimation excluding DC ($\pm 15\text{ kHz}$) and active signal tones.
  - Real-time **ADC saturation / clipping detection** (`Peak IQ >= 0.90 FS`) and automatic safe gain calibration (`auto_calibrate_gains`).
- **Strict A/B Validity & Anti-Bias Guarantees:**
  - Locks RX/TX gains across runs in the Quick Dashboard and warns on any gain, mode, sample rate, or port mismatch during comparison.
  - Never silently falls back to simulated data when hardware is expected — displays an explicit USRP status banner until connected (or `--mock` is explicitly passed).
- **Built-in Band Presets:**
  - `2.4 GHz ISM (2400–2485 MHz)`
  - `433 MHz ISM (425–445 MHz)`
  - `868 MHz EU ISM (860–876 MHz)`
  - `915 MHz US ISM (900–930 MHz)`
  - `5 GHz Wi-Fi (5150–5850 MHz)`
  - `FM Broadcast (88–108 MHz)`
  - `Wideband (400–3000 / 400–5800 MHz)` + full custom range (`50–6000 MHz`).
- **Offline Mock USRP-2900 Simulator & Unit Tests:**
  - Physics-grounded `MockUSRP2900Controller` (`old`, `new`, and `flat` antenna profiles) for testing, demos, and CI without physical SDR hardware.
  - Automated `pytest` suite covering DSP accuracy, clipping detection, config validation, A/B comparison, gain auto-calibration, CLI end-to-end flow, and offscreen GUI smoke tests.

---

## Hardware Setup (NI USRP-2900)

| Mode | `TX/RX` Port | `RX2` Port | What It Measures |
| :--- | :--- | :--- | :--- |
| **Active Loopback** *(Recommended)* | Fixed reference antenna (ideally 1–2 m away via coax) | **Antenna Under Test (AUT)** — swap Baseline vs. Candidate here | Relative forward antenna gain ($\Delta G$ in dB) & SNR |
| **Active Loopback (On-Chassis)** | Fixed antenna on USRP chassis | **AUT** on USRP chassis | Direct `TX/RX`-to-`RX2` coupling / isolation |
| **Passive RX Sweep** | Unused (or receive-only) | **AUT** | Ambient signal reception (Wi-Fi, BLE, FM, external beacon) |
| **Backscatter Link** | CW exciter antenna aimed at backscatter tag | **AUT** | Tag subcarrier sideband power ($\pm f_{\text{sub}}$) & SCNR |

> **Best Practice for Repeatable A/B Results:** Keep the reference TX antenna, coax cable, USRP-2900 position, and your own body position identical between sweeps. Only swap the antenna on `RX2` and verify `Peak IQ < 0.85` (no clipping) before starting the baseline sweep.

---

## Installation

### Prerequisites

- **Hardware:** NI USRP-2900 (or Ettus USRP B200/B210) over USB 3.0 *(optional if using `--mock` mode)*.
- **Python 3.10+** with **UHD Python bindings (`uhd`)** — on Windows, [Radioconda](https://github.com/ryanvolz/radioconda) is the easiest all-in-one installer (`uhd`, `numpy`, `matplotlib`, `PyQt5` pre-packaged).

### Clone & Install Python Dependencies

```bash
git clone https://github.com/hjafari890/usrp2900-antenna-benchmark.git
cd usrp2900-antenna-benchmark
pip install -r requirements.txt
```

*(Note: `uhd` is provided by Radioconda / Ettus UHD system packages rather than PyPI. Without `uhd`, all tools still run in `--mock` simulation mode.)*

---

## How to Use

### Option 1: Quick Live Antenna Benchmark Dashboard (Recommended for Fast A/B Tests)

On Windows (auto-detects Radioconda):

```bat
launch_quick_dashboard.bat
```

Or via Python (add `--mock` to test without hardware):

```bash
python quick_antenna_dashboard.py
# Offline simulation mode:
python quick_antenna_dashboard.py --mock
```

**Workflow:**
1. Pick a frequency band preset (e.g., `2.4 GHz (2400–2484 MHz)`) and test mode (`Two-Port Self Test`).
2. Click **Measure Attached Antenna** to record **Run #1** (RF gains are auto-calibrated once and locked for all subsequent runs).
3. *(Optional)* Click **Measure Attached Antenna** again without touching the antenna to confirm repeatability (`< 0.6 dB RMS`).
4. Swap to your candidate antenna on `RX2` and click **Measure Attached Antenna** again to see the instant $\Delta G$ bar chart and verdict.
5. Click **Save Report (PNG+CSV)** to export results into `results/`.

---

### Option 2: Full Engineering Benchmark Suite GUI

On Windows:

```bat
launch_antenna_benchmark.bat
```

Or via Python:

```bash
python antenna_benchmark_gui.py
# Offline simulation mode:
python antenna_benchmark_gui.py --mock
```

**Workflow:**
1. Verify USRP-2900 connection in **1. USRP-2900 Hardware**.
2. Select mode, band preset (or custom start/stop/step), RX/TX gain, and bursts per frequency.
3. Toggle **Start Live Single-Freq Monitor** to confirm `Peak IQ < 0.85` (linear, unclipped operation).
4. Click **Measure Baseline (Old)**, swap the antenna on `RX2`, then click **Measure Candidate (New)**.
5. Inspect the 3-panel plot and KPI cards, then export **PNG** or **CSV** (raw `JSON` runs are auto-saved in `results/`).

---

### Option 3: Command-Line Interface (`antenna_benchmark_cli.py`)

```bash
# 1. Probe connected NI USRP-2900
python antenna_benchmark_cli.py --probe

# 2. Sweep Baseline (Old) antenna across 2.4 GHz ISM band
python antenna_benchmark_cli.py sweep \
  --mode active_loopback \
  --preset 2.4ghz \
  --rx-gain 40 --tx-gain 45 \
  --name "Old Whip Antenna" \
  --out results/old_antenna.json \
  --csv results/old_antenna.csv

# 3. Swap antenna on RX2 and sweep Candidate (New) antenna with identical settings
python antenna_benchmark_cli.py sweep \
  --mode active_loopback \
  --preset 2.4ghz \
  --rx-gain 40 --tx-gain 45 \
  --name "New Patch Antenna" \
  --out results/new_antenna.json \
  --csv results/new_antenna.csv

# 4. Compare runs and generate PNG plot + CSV delta table
python antenna_benchmark_cli.py compare \
  results/old_antenna.json \
  results/new_antenna.json \
  --plot results/comparison.png \
  --csv results/comparison.csv
```

Add `--mock --mock-profile old` (or `new`) to any `sweep` command to run offline without a USRP connected.

---

## Project Structure

```text
usrp2900-antenna-benchmark/
├── antenna_benchmark_core.py     # UHD USRP-2900 driver, mock backend, Welch PSD DSP, A/B comparison & exporters
├── quick_antenna_dashboard.py    # Fast blind-test multi-run PyQt5 dashboard with Live Signal Meter
├── antenna_benchmark_gui.py      # Full 6-panel A/B engineering benchmark GUI
├── antenna_benchmark_cli.py      # Scriptable CLI for probe, sweep, and compare workflows
├── test_antenna_benchmark.py     # Automated pytest suite (DSP, validation, mock A/B, CLI, GUI smoke)
├── launch_quick_dashboard.bat    # Windows one-click launcher (Quick Dashboard, auto-detects Radioconda)
├── launch_antenna_benchmark.bat  # Windows one-click launcher (Full Suite, auto-detects Radioconda)
├── requirements.txt              # Python package dependencies
├── docs/                         # Screenshots and sample comparison plots
└── LICENSE                       # MIT License
```

---

## Running Tests

```bash
pytest -v test_antenna_benchmark.py
```

All 8 unit & integration tests run offline using the built-in `MockUSRP2900Controller` (no USRP hardware required).

---

## License

This project is released under the [MIT License](LICENSE).
