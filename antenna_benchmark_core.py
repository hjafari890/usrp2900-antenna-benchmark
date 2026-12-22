"""Core RF Acquisition, DSP, and A/B Comparison Engine for NI USRP-2900 Antenna Benchmarking.

Supports:
  1. Active Loopback (TX/RX -> RX2): Transmits a phase-continuous digital CW offset tone
     (+f_offset from LO) on TX/RX and measures coherent tone power, SNR, noise floor,
     AD9361 RSSI, and burst-to-burst stability on RX2. Ideal for relative antenna gain
     (Delta-G in dB) when keeping a fixed reference TX antenna and swapping RX antennas,
     or for measuring TX/RX-to-RX2 direct coupling/isolation.
  2. Passive RX Sweep (Receive-Only): Sweeps across a frequency band with TX disabled,
     measuring ambient signal peak power, integrated channel power, robust noise floor,
     SNR, and spectrum occupancy using external beacons (Wi-Fi, BLE, FM, ISM, etc.).
  3. Backscatter Link Benchmark: Transmits a CW exciter on TX/RX and measures carrier
     leakage, tag subcarrier sideband power (+/- f_sub), and SCNR on RX2.
  4. Physics-grounded Mock USRP-2900 backend for offline testing and validation.
"""

from __future__ import annotations

import csv
import datetime
import json
import math
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

try:
    import uhd  # type: ignore

    HAS_UHD = True
except ImportError:
    uhd = None
    HAS_UHD = False


# =============================================================================
# Band Presets & Constants
# =============================================================================

BAND_PRESETS: Dict[str, Dict[str, float]] = {
    "2.4 GHz ISM (2400–2485 MHz)": {
        "start_mhz": 2400.0,
        "stop_mhz": 2485.0,
        "step_mhz": 2.5,
        "sample_rate_mhz": 2.0,
    },
    "433 MHz ISM (425–445 MHz)": {
        "start_mhz": 425.0,
        "stop_mhz": 445.0,
        "step_mhz": 1.0,
        "sample_rate_mhz": 2.0,
    },
    "868 MHz EU ISM (860–876 MHz)": {
        "start_mhz": 860.0,
        "stop_mhz": 876.0,
        "step_mhz": 1.0,
        "sample_rate_mhz": 2.0,
    },
    "915 MHz US ISM (900–930 MHz)": {
        "start_mhz": 900.0,
        "stop_mhz": 930.0,
        "step_mhz": 1.5,
        "sample_rate_mhz": 2.0,
    },
    "5 GHz Wi-Fi (5150–5850 MHz)": {
        "start_mhz": 5150.0,
        "stop_mhz": 5850.0,
        "step_mhz": 20.0,
        "sample_rate_mhz": 4.0,
    },
    "FM Broadcast (88–108 MHz)": {
        "start_mhz": 88.0,
        "stop_mhz": 108.0,
        "step_mhz": 1.0,
        "sample_rate_mhz": 2.0,
    },
    "Wideband 400–3000 MHz (Coarse)": {
        "start_mhz": 400.0,
        "stop_mhz": 3000.0,
        "step_mhz": 50.0,
        "sample_rate_mhz": 2.0,
    },
}

VALID_MODES = ("active_loopback", "passive_rx", "backscatter")
USRP_MIN_FREQ_HZ = 50e6
USRP_MAX_FREQ_HZ = 6000e6
USRP_MAX_RX_GAIN_DB = 76.0
USRP_MAX_TX_GAIN_DB = 89.75


# =============================================================================
# Data Models
# =============================================================================


@dataclass
class BenchmarkConfig:
    mode: str = "active_loopback"  # "active_loopback", "passive_rx", "backscatter"
    start_freq_hz: float = 2400e6
    stop_freq_hz: float = 2485e6
    step_freq_hz: float = 2.5e6
    sample_rate_hz: float = 2.0e6
    rx_port: str = "RX2"  # "RX2" or "TX/RX"
    tx_port: str = "TX/RX"
    rx_gain_db: float = 40.0
    tx_gain_db: float = 45.0
    tone_offset_hz: float = 250e3  # Digital CW offset for active_loopback
    subcarrier_hz: float = 200e3  # Tag modulation subcarrier for backscatter mode
    tx_amplitude: float = 0.45  # Linear baseband amplitude (0..0.7)
    fft_size: int = 4096
    bursts_per_freq: int = 3
    settle_ms: float = 35.0
    use_mock: bool = False
    device_args: str = "type=b200"

    def validate(self) -> None:
        if self.mode not in VALID_MODES:
            raise ValueError(f"Unsupported mode '{self.mode}'. Expected one of {VALID_MODES}.")
        if self.start_freq_hz < USRP_MIN_FREQ_HZ or self.stop_freq_hz > USRP_MAX_FREQ_HZ:
            raise ValueError(
                f"Frequency range must be within {USRP_MIN_FREQ_HZ/1e6:.1f}–{USRP_MAX_FREQ_HZ/1e6:.1f} MHz."
            )
        if self.stop_freq_hz < self.start_freq_hz:
            raise ValueError("stop_freq_hz must be >= start_freq_hz.")
        if self.step_freq_hz <= 0:
            raise ValueError("step_freq_hz must be > 0.")
        if self.sample_rate_hz < 200e3 or self.sample_rate_hz > 56e6:
            raise ValueError("sample_rate_hz must be between 200 kHz and 56 MHz.")
        if self.rx_port not in ("RX2", "TX/RX"):
            raise ValueError("rx_port must be 'RX2' or 'TX/RX'.")
        if self.mode in ("active_loopback", "backscatter") and self.rx_port == "TX/RX":
            raise ValueError(
                "Active TX modes transmit on TX/RX and must receive on RX2 (cannot use TX/RX for both simultaneously)."
            )
        if not (0.0 <= self.rx_gain_db <= USRP_MAX_RX_GAIN_DB):
            raise ValueError(f"rx_gain_db must be in [0, {USRP_MAX_RX_GAIN_DB}].")
        if not (0.0 <= self.tx_gain_db <= USRP_MAX_TX_GAIN_DB):
            raise ValueError(f"tx_gain_db must be in [0, {USRP_MAX_TX_GAIN_DB}].")
        if self.mode == "active_loopback" and abs(self.tone_offset_hz) >= 0.42 * self.sample_rate_hz:
            raise ValueError("tone_offset_hz must be well inside +/- 0.42 * sample_rate_hz.")
        if self.fft_size < 256 or (self.fft_size & (self.fft_size - 1)) != 0:
            raise ValueError("fft_size must be a power of 2 >= 256.")
        if self.bursts_per_freq < 1:
            raise ValueError("bursts_per_freq must be >= 1.")

    def build_freq_grid(self) -> np.ndarray:
        if math.isclose(self.start_freq_hz, self.stop_freq_hz, rel_tol=0.0, abs_tol=1.0):
            return np.array([self.start_freq_hz], dtype=np.float64)
        n_steps = int(math.floor((self.stop_freq_hz - self.start_freq_hz) / self.step_freq_hz + 1e-9)) + 1
        grid = self.start_freq_hz + np.arange(n_steps, dtype=np.float64) * self.step_freq_hz
        if self.stop_freq_hz - grid[-1] > 0.25 * self.step_freq_hz:
            grid = np.append(grid, self.stop_freq_hz)
        return grid


@dataclass
class FreqPointResult:
    freq_hz: float
    tone_power_dbfs: float
    tone_power_std_db: float
    tone_snr_db: float
    noise_floor_dbfs: float
    peak_power_dbfs: float
    peak_offset_hz: float
    peak_snr_db: float
    channel_power_dbfs: float
    occupancy_pct: float
    rssi_sensor_db: float
    carrier_power_dbfs: float
    subcarrier_power_dbfs: float
    scnr_db: float
    peak_iq: float
    clipped: bool
    lo_locked: bool


@dataclass
class BenchmarkRun:
    antenna_name: str
    notes: str
    timestamp_iso: str
    hardware_info: Dict[str, Any]
    config: BenchmarkConfig
    points: List[FreqPointResult] = field(default_factory=list)

    @property
    def primary_metric_label(self) -> str:
        if self.config.mode == "active_loopback":
            return "Tone Power (dBFS)"
        if self.config.mode == "backscatter":
            return "Subcarrier Power (dBFS)"
        return "Peak Signal Power (dBFS)"

    def get_primary_array(self) -> np.ndarray:
        if self.config.mode == "active_loopback":
            return np.array([p.tone_power_dbfs for p in self.points], dtype=np.float64)
        if self.config.mode == "backscatter":
            return np.array([p.subcarrier_power_dbfs for p in self.points], dtype=np.float64)
        return np.array([p.peak_power_dbfs for p in self.points], dtype=np.float64)

    def get_snr_array(self) -> np.ndarray:
        if self.config.mode == "active_loopback":
            return np.array([p.tone_snr_db for p in self.points], dtype=np.float64)
        if self.config.mode == "backscatter":
            return np.array([p.scnr_db for p in self.points], dtype=np.float64)
        return np.array([p.peak_snr_db for p in self.points], dtype=np.float64)

    def freqs_mhz(self) -> np.ndarray:
        return np.array([p.freq_hz / 1e6 for p in self.points], dtype=np.float64)

    def any_clipped(self) -> bool:
        return any(p.clipped for p in self.points)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "antenna_name": self.antenna_name,
            "notes": self.notes,
            "timestamp_iso": self.timestamp_iso,
            "hardware_info": self.hardware_info,
            "config": asdict(self.config),
            "points": [asdict(p) for p in self.points],
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "BenchmarkRun":
        cfg = BenchmarkConfig(**data["config"])
        pts = [FreqPointResult(**pt) for pt in data.get("points", [])]
        return cls(
            antenna_name=data.get("antenna_name", "Unknown Antenna"),
            notes=data.get("notes", ""),
            timestamp_iso=data.get("timestamp_iso", ""),
            hardware_info=data.get("hardware_info", {}),
            config=cfg,
            points=pts,
        )


@dataclass
class ComparisonResult:
    baseline: BenchmarkRun
    candidate: BenchmarkRun
    freqs_mhz: np.ndarray
    delta_primary_db: np.ndarray
    delta_channel_db: np.ndarray
    delta_snr_db: np.ndarray
    delta_noise_db: np.ndarray
    delta_rssi_db: np.ndarray
    mean_delta_primary_db: float
    median_delta_primary_db: float
    peak_delta_primary_db: float
    peak_delta_freq_mhz: float
    worst_delta_primary_db: float
    worst_delta_freq_mhz: float
    mean_delta_snr_db: float
    mean_delta_channel_db: float
    warnings: List[str]
    verdict: str


# =============================================================================
# DSP Spectrum & Power Metrics
# =============================================================================


def compute_psd_metrics(
    samples: np.ndarray,
    sample_rate_hz: float,
    tone_offset_hz: Optional[float] = None,
    subcarrier_hz: Optional[float] = None,
    fft_size: int = 4096,
) -> Dict[str, Any]:
    """Compute calibrated Welch-averaged Blackman-Harris PSD and narrowband metrics.

    All powers are referenced to Full Scale (0 dBFS = unit-amplitude complex sinusoid).
    """
    x = np.asarray(samples, dtype=np.complex64)
    if x.size == 0:
        raise ValueError("Empty sample buffer.")

    peak_iq = float(max(np.max(np.abs(x.real)), np.max(np.abs(x.imag))))
    clipped = peak_iq >= 0.90

    nfft = min(fft_size, x.size)
    # Use 50% overlapping segments for low-variance PSD
    step = max(1, nfft // 2)
    win = np.blackman(nfft).astype(np.float64)
    coherent_gain = float(np.sum(win))
    enbw_bins = float(nfft * np.sum(win**2) / (coherent_gain**2))

    # Remove mean DC only when computing off-DC metrics? Keep raw copy for carrier power!
    n_segs = max(1, 1 + (x.size - nfft) // step)
    acc_power = np.zeros(nfft, dtype=np.float64)

    for i in range(n_segs):
        seg = x[i * step : i * step + nfft].astype(np.complex128)
        spec = np.fft.fftshift(np.fft.fft(seg * win, n=nfft))
        # Normalized so unit sinusoid A=1 gives bin peak power = 1.0 (0 dBFS)
        mag_sq = (np.abs(spec) / coherent_gain) ** 2
        acc_power += mag_sq

    psd_lin = acc_power / n_segs
    freqs = np.fft.fftshift(np.fft.fftfreq(nfft, d=1.0 / sample_rate_hz))
    bin_hz = sample_rate_hz / nfft

    # Masks: usable 84% passband (exclude roll-off edges), exclude DC +/- 15 kHz for noise/peak
    usable_mask = np.abs(freqs) <= (0.42 * sample_rate_hz)
    dc_excl_hz = max(15e3, 3.0 * bin_hz)
    non_dc_mask = usable_mask & (np.abs(freqs) > dc_excl_hz)

    noise_mask = non_dc_mask.copy()
    if tone_offset_hz is not None:
        noise_mask &= np.abs(freqs - tone_offset_hz) > max(20e3, 5.0 * bin_hz)
    if subcarrier_hz is not None:
        noise_mask &= np.abs(freqs - subcarrier_hz) > max(20e3, 5.0 * bin_hz)
        noise_mask &= np.abs(freqs + subcarrier_hz) > max(20e3, 5.0 * bin_hz)

    if not np.any(noise_mask):
        noise_mask = usable_mask

    # Robust noise floor per bin (25th percentile avoids upward bias from wideband signals)
    noise_bins = psd_lin[noise_mask]
    noise_bin_lin = max(float(np.percentile(noise_bins, 25)), 1e-18)
    noise_floor_dbfs = 10.0 * math.log10(noise_bin_lin)

    # Integrated channel power across usable passband (accounting for window ENBW)
    # Total power in time domain excluding DC:
    x_ac = x - np.mean(x)
    chan_lin = max(float(np.mean(np.abs(x_ac) ** 2)), 1e-18)
    channel_power_dbfs = 10.0 * math.log10(chan_lin)

    # Peak signal in usable non-DC passband
    valid_idxs = np.where(non_dc_mask)[0]
    if valid_idxs.size == 0:
        valid_idxs = np.where(usable_mask)[0]
    best_idx = int(valid_idxs[np.argmax(psd_lin[valid_idxs])])
    peak_offset_hz = float(freqs[best_idx])

    # Integrate narrowband peak energy (+/- 2 bins around peak to capture scalloping loss)
    lo_b = max(0, best_idx - 2)
    hi_b = min(nfft, best_idx + 3)
    peak_lin = max(float(np.sum(psd_lin[lo_b:hi_b]) / enbw_bins), 1e-18)
    peak_power_dbfs = 10.0 * math.log10(peak_lin)
    peak_snr_db = peak_power_dbfs - noise_floor_dbfs

    # Spectrum occupancy (% of non-DC usable bins > noise floor + 10 dB)
    psd_db = 10.0 * np.log10(np.maximum(psd_lin, 1e-18))
    occupancy_pct = float(100.0 * np.mean(psd_db[non_dc_mask] > (noise_floor_dbfs + 10.0)))

    # Active tone metric (coherent integration around expected tone_offset_hz +/- 8 kHz)
    tone_power_dbfs = peak_power_dbfs
    tone_snr_db = peak_snr_db
    if tone_offset_hz is not None:
        search_bw = max(8e3, 4.0 * bin_hz)
        tone_region = np.where(np.abs(freqs - tone_offset_hz) <= search_bw)[0]
        if tone_region.size > 0:
            t_peak = int(tone_region[np.argmax(psd_lin[tone_region])])
            tl = max(0, t_peak - 2)
            th = min(nfft, t_peak + 3)
            tone_lin = max(float(np.sum(psd_lin[tl:th]) / enbw_bins), 1e-18)
            tone_power_dbfs = 10.0 * math.log10(tone_lin)
            tone_snr_db = tone_power_dbfs - noise_floor_dbfs

    # Carrier & Backscatter Subcarrier metrics
    dc_region = np.where(np.abs(freqs) <= dc_excl_hz)[0]
    carrier_lin = max(float(np.sum(psd_lin[dc_region]) / enbw_bins), 1e-18) if dc_region.size else 1e-18
    carrier_power_dbfs = 10.0 * math.log10(carrier_lin)

    subcarrier_power_dbfs = -120.0
    scnr_db = 0.0
    if subcarrier_hz is not None:
        sb_bw = max(12e3, 5.0 * bin_hz)
        pos_reg = np.where(np.abs(freqs - subcarrier_hz) <= sb_bw)[0]
        neg_reg = np.where(np.abs(freqs + subcarrier_hz) <= sb_bw)[0]
        sb_powers = []
        for reg in (pos_reg, neg_reg):
            if reg.size > 0:
                sp = int(reg[np.argmax(psd_lin[reg])])
                sl = max(0, sp - 2)
                sh = min(nfft, sp + 3)
                sb_powers.append(float(np.sum(psd_lin[sl:sh]) / enbw_bins))
        if sb_powers:
            sb_lin = max(max(sb_powers), 1e-18)
            subcarrier_power_dbfs = 10.0 * math.log10(sb_lin)
            scnr_db = subcarrier_power_dbfs - noise_floor_dbfs

    return {
        "tone_power_dbfs": tone_power_dbfs,
        "tone_snr_db": tone_snr_db,
        "noise_floor_dbfs": noise_floor_dbfs,
        "peak_power_dbfs": peak_power_dbfs,
        "peak_offset_hz": peak_offset_hz,
        "peak_snr_db": peak_snr_db,
        "channel_power_dbfs": channel_power_dbfs,
        "occupancy_pct": occupancy_pct,
        "carrier_power_dbfs": carrier_power_dbfs,
        "subcarrier_power_dbfs": subcarrier_power_dbfs,
        "scnr_db": scnr_db,
        "peak_iq": peak_iq,
        "clipped": clipped,
        "freqs_hz": freqs,
        "psd_db": psd_db,
    }


# =============================================================================
# Hardware & Mock Controllers
# =============================================================================


class BaseBenchmarkSDR:
    """Common interface for USRP-2900 hardware and mock simulator."""

    def get_hardware_info(self) -> Dict[str, Any]:
        raise NotImplementedError

    def configure(self, cfg: BenchmarkConfig) -> None:
        raise NotImplementedError

    def start_tx_if_needed(self, cfg: BenchmarkConfig) -> None:
        raise NotImplementedError

    def stop_tx(self) -> None:
        raise NotImplementedError

    def tune_and_capture(
        self,
        freq_hz: float,
        cfg: BenchmarkConfig,
        num_samples: int,
    ) -> Tuple[np.ndarray, float, bool]:
        """Tune to freq_hz, settle, capture complex64 samples, return (samples, rssi_db, lo_locked)."""
        raise NotImplementedError

    def close(self) -> None:
        pass


class USRP2900Controller(BaseBenchmarkSDR):
    """Real NI USRP-2900 / Ettus B200 controller via UHD 4.x."""

    def __init__(self, device_args: str = "type=b200") -> None:
        if not HAS_UHD:
            raise RuntimeError("Python 'uhd' module is not available in this environment.")
        self.usrp = uhd.usrp.MultiUSRP(device_args)
        self.rx_streamer = None
        self.tx_streamer = None
        self._tx_thread: Optional[threading.Thread] = None
        self._tx_stop = threading.Event()
        self._hw_info = self._read_hw_info()

    def _read_hw_info(self) -> Dict[str, Any]:
        rx_info = self.usrp.get_usrp_rx_info(0)
        return {
            "backend": "uhd_hardware",
            "product": rx_info.get("product", "B200"),
            "name": rx_info.get("name", "NI2900"),
            "serial": rx_info.get("mboard_serial", "Unknown"),
            "rx_antennas": list(self.usrp.get_rx_antennas(0)),
            "tx_antennas": list(self.usrp.get_tx_antennas(0)),
        }

    def get_hardware_info(self) -> Dict[str, Any]:
        return dict(self._hw_info)

    def configure(self, cfg: BenchmarkConfig) -> None:
        self.usrp.set_rx_rate(cfg.sample_rate_hz, 0)
        self.usrp.set_rx_antenna(cfg.rx_port, 0)
        self.usrp.set_rx_gain(cfg.rx_gain_db, 0)
        self.usrp.set_rx_agc(False, 0)
        # Set analog bandwidth cleanly to ~sample rate
        try:
            self.usrp.set_rx_bandwidth(cfg.sample_rate_hz, 0)
        except Exception:
            pass

        if cfg.mode in ("active_loopback", "backscatter"):
            self.usrp.set_tx_rate(cfg.sample_rate_hz, 0)
            self.usrp.set_tx_antenna(cfg.tx_port, 0)
            self.usrp.set_tx_gain(cfg.tx_gain_db, 0)
            try:
                self.usrp.set_tx_bandwidth(cfg.sample_rate_hz, 0)
            except Exception:
                pass
        else:
            # Ensure TX gain is muted during passive receive sweeps
            try:
                self.usrp.set_tx_gain(0.0, 0)
            except Exception:
                pass

        if self.rx_streamer is None:
            st_args = uhd.usrp.StreamArgs("fc32", "sc16")
            st_args.channels = [0]
            self.rx_streamer = self.usrp.get_rx_stream(st_args)

        if cfg.mode in ("active_loopback", "backscatter") and self.tx_streamer is None:
            st_args = uhd.usrp.StreamArgs("fc32", "sc16")
            st_args.channels = [0]
            self.tx_streamer = self.usrp.get_tx_stream(st_args)

    def start_tx_if_needed(self, cfg: BenchmarkConfig) -> None:
        # TX bursts are now cleanly synchronized per frequency inside tune_and_capture()
        # to eliminate AD9361 retune underflows ('U') and guarantee deterministic power.
        self.stop_tx()

    def stop_tx(self) -> None:
        self._tx_stop.set()
        if self._tx_thread is not None:
            self._tx_thread.join(timeout=1.0)
            self._tx_thread = None

    def _wait_lo_locked(self, check_tx: bool, timeout_s: float = 0.25) -> bool:
        deadline = time.time() + timeout_s
        while time.time() < deadline:
            try:
                rx_ok = self.usrp.get_rx_sensor("lo_locked", 0).to_bool()
                tx_ok = self.usrp.get_tx_sensor("lo_locked", 0).to_bool() if check_tx else True
                if rx_ok and tx_ok:
                    return True
            except Exception:
                pass
            time.sleep(0.005)
        return False

    def tune_and_capture(
        self,
        freq_hz: float,
        cfg: BenchmarkConfig,
        num_samples: int,
    ) -> Tuple[np.ndarray, float, bool]:
        is_tx = cfg.mode in ("active_loopback", "backscatter")
        tune_req = uhd.types.TuneRequest(freq_hz)
        self.usrp.set_rx_freq(tune_req, 0)
        if is_tx:
            self.usrp.set_tx_freq(tune_req, 0)

        lo_locked = self._wait_lo_locked(check_tx=is_tx, timeout_s=0.35)
        if cfg.settle_ms > 0:
            time.sleep(cfg.settle_ms / 1000.0)

        # Discard initial transient samples so USB/DDC FIFO holds post-tune steady-state data only
        discard_samps = int(max(8192, 0.015 * cfg.sample_rate_hz))
        total_samps = discard_samps + num_samples

        tx_thread: Optional[threading.Thread] = None
        if is_tx and self.tx_streamer is not None:
            chunk_len = 4096
            fs = cfg.sample_rate_hz
            amp = cfg.tx_amplitude
            f_off = cfg.tone_offset_hz if cfg.mode == "active_loopback" else 0.0
            # Pad TX burst generously beyond RX capture window so TX covers 100% of RX samples
            tx_total_samps = total_samps + int(0.030 * fs)
            n_tx_chunks = max(6, int(math.ceil(tx_total_samps / chunk_len)))
            n = np.arange(chunk_len, dtype=np.float64)
            base_wave = amp * np.exp(1j * 2.0 * np.pi * f_off * n / fs)
            phase_step = np.exp(1j * 2.0 * np.pi * f_off * chunk_len / fs)

            def _finite_tx_burst() -> None:
                tx_md = uhd.types.TXMetadata()
                tx_md.start_of_burst = True
                tx_md.end_of_burst = False
                cur_phase = 1.0 + 0.0j
                buf = np.zeros((1, chunk_len), dtype=np.complex64)
                for i in range(n_tx_chunks):
                    buf[0, :] = (base_wave * cur_phase).astype(np.complex64)
                    cur_phase *= phase_step
                    cur_phase /= abs(cur_phase)
                    if i == n_tx_chunks - 1:
                        tx_md.end_of_burst = True
                    try:
                        self.tx_streamer.send(buf, tx_md, timeout=0.3)
                    except Exception:
                        break
                    tx_md.start_of_burst = False

            tx_thread = threading.Thread(target=_finite_tx_burst, daemon=True)
            tx_thread.start()
            # Let TX pipeline prime before starting RX capture
            time.sleep(0.010)

        stream_cmd = uhd.types.StreamCMD(uhd.types.StreamMode.num_done)
        stream_cmd.num_samps = total_samps
        stream_cmd.stream_now = True
        self.rx_streamer.issue_stream_cmd(stream_cmd)

        rx_md = uhd.types.RXMetadata()
        chunk_cap = min(8192, total_samps)
        recv_buf = np.zeros((1, chunk_cap), dtype=np.complex64)
        out = np.empty(total_samps, dtype=np.complex64)
        collected = 0
        deadline = time.time() + max(0.5, total_samps / cfg.sample_rate_hz + 0.5)

        while collected < total_samps and time.time() < deadline:
            want = min(chunk_cap, total_samps - collected)
            n = self.rx_streamer.recv(recv_buf[:, :want], rx_md, timeout=0.25)
            if n > 0:
                out[collected : collected + n] = recv_buf[0, :n]
                collected += n
            elif rx_md.error_code != uhd.types.RXMetadataErrorCode.none:
                if rx_md.error_code == uhd.types.RXMetadataErrorCode.timeout:
                    continue
                break

        try:
            rssi_db = float(self.usrp.get_rx_sensor("rssi", 0).to_real())
        except Exception:
            rssi_db = float("nan")

        if tx_thread is not None:
            tx_thread.join(timeout=1.0)

        if collected <= discard_samps:
            return out[: max(1, collected)], rssi_db, lo_locked
        return out[discard_samps:collected], rssi_db, lo_locked

    def close(self) -> None:
        self.stop_tx()
        self.rx_streamer = None
        self.tx_streamer = None


class MockUSRP2900Controller(BaseBenchmarkSDR):
    """Physics-accurate mock USRP-2900 for offline testing and antenna curve simulation.

    Simulates two selectable antenna profiles ("baseline_old" vs "candidate_new") when
    profile="old" or "new" is specified, or a realistic 2.4 GHz antenna response.
    """

    def __init__(self, profile: str = "flat", seed: int = 42) -> None:
        self.profile = profile
        self.rng = np.random.default_rng(seed)

    def get_hardware_info(self) -> Dict[str, Any]:
        return {
            "backend": "mock_usrp2900",
            "product": "B200 (Simulated)",
            "name": "Mock_NI2900",
            "serial": "MOCK-30BF6B0",
            "rx_antennas": ["TX/RX", "RX2"],
            "tx_antennas": ["TX/RX"],
        }

    def configure(self, cfg: BenchmarkConfig) -> None:
        pass

    def start_tx_if_needed(self, cfg: BenchmarkConfig) -> None:
        pass

    def stop_tx(self) -> None:
        pass

    def _antenna_gain_db(self, freq_hz: float) -> float:
        f_ghz = freq_hz / 1e9
        if self.profile.lower() == "flat":
            return 0.0
        if "new" in self.profile.lower():
            detune = ((f_ghz - 2.44) / 0.14) ** 2
            return 3.0 - 8.0 * detune
        detune = ((f_ghz - 2.52) / 0.12) ** 2
        return -0.5 - 9.0 * detune

    def tune_and_capture(
        self,
        freq_hz: float,
        cfg: BenchmarkConfig,
        num_samples: int,
    ) -> Tuple[np.ndarray, float, bool]:
        fs = cfg.sample_rate_hz
        t = np.arange(num_samples, dtype=np.float64) / fs
        ant_gain_db = self._antenna_gain_db(freq_hz)
        rx_gain_lin = 10.0 ** ((cfg.rx_gain_db - 40.0) / 20.0)
        ant_lin = 10.0 ** (ant_gain_db / 20.0)

        # Thermal noise floor (~ -68 dBFS per bin at 40 dB RX gain -> total ~ -32 dBFS)
        noise_sigma = 0.015 * rx_gain_lin
        sig = (
            self.rng.normal(0.0, noise_sigma / math.sqrt(2.0), size=num_samples)
            + 1j * self.rng.normal(0.0, noise_sigma / math.sqrt(2.0), size=num_samples)
        )

        if cfg.mode == "active_loopback":
            tx_lin = 10.0 ** ((cfg.tx_gain_db - 45.0) / 20.0)
            tone_amp = cfg.tx_amplitude * 0.18 * tx_lin * rx_gain_lin * ant_lin
            phase = self.rng.uniform(0.0, 2.0 * np.pi)
            sig += tone_amp * np.exp(1j * (2.0 * np.pi * cfg.tone_offset_hz * t + phase))
            # Small LO leakage at DC
            sig += 0.008 * rx_gain_lin * np.exp(1j * 0.4)
        elif cfg.mode == "backscatter":
            tx_lin = 10.0 ** ((cfg.tx_gain_db - 45.0) / 20.0)
            leak_amp = cfg.tx_amplitude * 0.25 * tx_lin * rx_gain_lin
            sb_amp = cfg.tx_amplitude * 0.025 * tx_lin * rx_gain_lin * ant_lin
            sig += leak_amp * np.exp(1j * 0.3)
            sig += sb_amp * np.exp(1j * 2.0 * np.pi * cfg.subcarrier_hz * t)
            sig += 0.9 * sb_amp * np.exp(-1j * 2.0 * np.pi * cfg.subcarrier_hz * t)
        else:
            # Passive RX ambient beacons (e.g. Wi-Fi Ch 1/6/11 & BLE 2402/2426/2480 & FM)
            beacons = [2402e6, 2412e6, 2426e6, 2437e6, 2462e6, 2480e6, 98.5e6, 433.92e6, 868.3e6, 915.0e6]
            for bf in beacons:
                df = bf - freq_hz
                if abs(df) < 0.40 * fs:
                    b_amp = 0.08 * rx_gain_lin * ant_lin
                    sig += b_amp * np.exp(1j * 2.0 * np.pi * df * t)

        # Simulate ADC saturation clipping if amplitude > 1.0
        sig_real = np.clip(sig.real, -1.0, 1.0)
        sig_imag = np.clip(sig.imag, -1.0, 1.0)
        iq = (sig_real + 1j * sig_imag).astype(np.complex64)

        avg_p = max(float(np.mean(np.abs(iq) ** 2)), 1e-12)
        rssi_db = -40.0 + 10.0 * math.log10(avg_p) - (cfg.rx_gain_db - 40.0) * 0.2
        return iq, rssi_db, True


def create_sdr_controller(use_mock: bool = False, device_args: str = "type=b200", mock_profile: str = "old") -> BaseBenchmarkSDR:
    """Instantiate real USRP-2900 controller or mock fallback."""
    if use_mock or not HAS_UHD:
        return MockUSRP2900Controller(profile=mock_profile)
    return USRP2900Controller(device_args=device_args)


# =============================================================================
# Sweep Runner & A/B Comparison
# =============================================================================


def auto_calibrate_gains(
    sdr: BaseBenchmarkSDR,
    cfg: BenchmarkConfig,
    target_peak_iq: float = 0.35,
) -> Tuple[float, float, float]:
    """Quickly probe mid-band and adjust RX/TX gains to avoid ADC clipping while maximizing dynamic range.

    Returns (rx_gain_db, tx_gain_db, measured_peak_iq).
    """
    cfg.validate()
    mid_freq = 0.5 * (cfg.start_freq_hz + cfg.stop_freq_hz)
    rx_g = float(cfg.rx_gain_db)
    tx_g = float(cfg.tx_gain_db)
    peak_iq = 0.0

    try:
        for _ in range(5):
            test_cfg = BenchmarkConfig(**{**asdict(cfg), "rx_gain_db": rx_g, "tx_gain_db": tx_g})
            sdr.configure(test_cfg)
            sdr.start_tx_if_needed(test_cfg)
            iq, _, _ = sdr.tune_and_capture(mid_freq, test_cfg, max(cfg.fft_size * 2, 8192))
            peak_iq = float(max(np.max(np.abs(iq.real)), np.max(np.abs(iq.imag))))

            if peak_iq >= 0.78:
                # Back off strongly to stay linear (leave headroom for +10 dB better new antenna!)
                step = 12.0 if peak_iq >= 0.90 else 6.0
                if rx_g > 15.0:
                    rx_g = max(0.0, rx_g - step)
                elif cfg.mode in ("active_loopback", "backscatter") and tx_g > 10.0:
                    tx_g = max(0.0, tx_g - step)
                else:
                    break
            elif peak_iq < 0.04:
                # Boost gently while leaving >= 15 dB headroom below 0.90 FS
                needed_db = min(15.0, 20.0 * math.log10(target_peak_iq / max(peak_iq, 1e-4)))
                if rx_g + needed_db <= 65.0:
                    rx_g = round(rx_g + needed_db)
                elif cfg.mode in ("active_loopback", "backscatter") and tx_g + needed_db <= 75.0:
                    tx_g = round(tx_g + needed_db)
                else:
                    break
            else:
                break
    finally:
        sdr.stop_tx()

    return rx_g, tx_g, peak_iq


def run_benchmark_sweep(
    sdr: BaseBenchmarkSDR,
    cfg: BenchmarkConfig,
    antenna_name: str,
    notes: str = "",
    progress_cb: Optional[Callable[[int, int, FreqPointResult], None]] = None,
    stop_event: Optional[threading.Event] = None,
) -> BenchmarkRun:
    """Execute a full frequency sweep benchmark and return structured BenchmarkRun."""
    cfg.validate()
    freqs = cfg.build_freq_grid()
    hw_info = sdr.get_hardware_info()

    sdr.configure(cfg)
    sdr.start_tx_if_needed(cfg)

    # Capture enough samples for multiple overlapping Welch segments
    num_samples = max(cfg.fft_size * 4, int(round(0.015 * cfg.sample_rate_hz)))
    tone_off = cfg.tone_offset_hz if cfg.mode == "active_loopback" else None
    sub_hz = cfg.subcarrier_hz if cfg.mode == "backscatter" else None

    points: List[FreqPointResult] = []
    try:
        total = len(freqs)
        for idx, f_hz in enumerate(freqs):
            if stop_event is not None and stop_event.is_set():
                break

            burst_metrics: List[Dict[str, Any]] = []
            rssi_vals: List[float] = []
            lo_ok_all = True

            for _ in range(cfg.bursts_per_freq):
                if stop_event is not None and stop_event.is_set():
                    break
                iq, rssi_db, lo_ok = sdr.tune_and_capture(float(f_hz), cfg, num_samples)
                lo_ok_all = lo_ok_all and lo_ok
                m = compute_psd_metrics(
                    iq,
                    sample_rate_hz=cfg.sample_rate_hz,
                    tone_offset_hz=tone_off,
                    subcarrier_hz=sub_hz,
                    fft_size=cfg.fft_size,
                )
                burst_metrics.append(m)
                if not math.isnan(rssi_db):
                    rssi_vals.append(rssi_db)

            if not burst_metrics:
                break

            tone_powers = [b["tone_power_dbfs"] for b in burst_metrics]
            pt = FreqPointResult(
                freq_hz=float(f_hz),
                tone_power_dbfs=float(np.mean(tone_powers)),
                tone_power_std_db=float(np.std(tone_powers)),
                tone_snr_db=float(np.mean([b["tone_snr_db"] for b in burst_metrics])),
                noise_floor_dbfs=float(np.mean([b["noise_floor_dbfs"] for b in burst_metrics])),
                peak_power_dbfs=float(np.mean([b["peak_power_dbfs"] for b in burst_metrics])),
                peak_offset_hz=float(burst_metrics[0]["peak_offset_hz"]),
                peak_snr_db=float(np.mean([b["peak_snr_db"] for b in burst_metrics])),
                channel_power_dbfs=float(np.mean([b["channel_power_dbfs"] for b in burst_metrics])),
                occupancy_pct=float(np.mean([b["occupancy_pct"] for b in burst_metrics])),
                rssi_sensor_db=float(np.mean(rssi_vals)) if rssi_vals else float("nan"),
                carrier_power_dbfs=float(np.mean([b["carrier_power_dbfs"] for b in burst_metrics])),
                subcarrier_power_dbfs=float(np.mean([b["subcarrier_power_dbfs"] for b in burst_metrics])),
                scnr_db=float(np.mean([b["scnr_db"] for b in burst_metrics])),
                peak_iq=float(max(b["peak_iq"] for b in burst_metrics)),
                clipped=any(b["clipped"] for b in burst_metrics),
                lo_locked=lo_ok_all,
            )
            points.append(pt)
            if progress_cb is not None:
                progress_cb(idx + 1, total, pt)
    finally:
        sdr.stop_tx()

    return BenchmarkRun(
        antenna_name=antenna_name.strip() or "Unnamed Antenna",
        notes=notes.strip(),
        timestamp_iso=datetime.datetime.now().isoformat(timespec="seconds"),
        hardware_info=hw_info,
        config=cfg,
        points=points,
    )


def compare_runs(baseline: BenchmarkRun, candidate: BenchmarkRun) -> ComparisonResult:
    """Compare Candidate (new antenna) against Baseline (old antenna) with config guardrails."""
    if not baseline.points or not candidate.points:
        raise ValueError("Both baseline and candidate runs must contain at least one frequency point.")

    warnings: List[str] = []
    bc, cc = baseline.config, candidate.config
    if bc.mode != cc.mode:
        warnings.append(f"Mode mismatch: baseline='{bc.mode}' vs candidate='{cc.mode}'.")
    if bc.rx_port != cc.rx_port:
        warnings.append(f"RX port mismatch: baseline='{bc.rx_port}' vs candidate='{cc.rx_port}'.")
    if not math.isclose(bc.rx_gain_db, cc.rx_gain_db, abs_tol=0.1):
        warnings.append(f"RX gain mismatch: {bc.rx_gain_db:.1f} dB vs {cc.rx_gain_db:.1f} dB.")
    if bc.mode in ("active_loopback", "backscatter") and not math.isclose(bc.tx_gain_db, cc.tx_gain_db, abs_tol=0.1):
        warnings.append(f"TX gain mismatch: {bc.tx_gain_db:.1f} dB vs {cc.tx_gain_db:.1f} dB.")
    if not math.isclose(bc.sample_rate_hz, cc.sample_rate_hz, rel_tol=1e-3):
        warnings.append(
            f"Sample rate mismatch: {bc.sample_rate_hz/1e6:.2f} MHz vs {cc.sample_rate_hz/1e6:.2f} MHz."
        )
    if baseline.any_clipped() or candidate.any_clipped():
        warnings.append("ADC saturation (clipping >= 0.90 FS) detected! Reduce TX or RX gain for linear dB accuracy.")

    f_base = baseline.freqs_mhz()
    f_cand = candidate.freqs_mhz()

    # Align on exact matching frequencies or interpolate candidate onto baseline overlap
    f_min = max(float(np.min(f_base)), float(np.min(f_cand)))
    f_max = min(float(np.max(f_base)), float(np.max(f_cand)))
    mask = (f_base >= f_min - 1e-6) & (f_base <= f_max + 1e-6)
    if not np.any(mask):
        raise ValueError("Baseline and candidate frequency ranges do not overlap.")

    f_common = f_base[mask]
    p_base = baseline.get_primary_array()[mask]
    p_cand = np.interp(f_common, f_cand, candidate.get_primary_array())

    s_base = baseline.get_snr_array()[mask]
    s_cand = np.interp(f_common, f_cand, candidate.get_snr_array())

    c_base = np.array([p.channel_power_dbfs for p in baseline.points])[mask]
    c_cand = np.interp(f_common, f_cand, [p.channel_power_dbfs for p in candidate.points])

    n_base = np.array([p.noise_floor_dbfs for p in baseline.points])[mask]
    n_cand = np.interp(f_common, f_cand, [p.noise_floor_dbfs for p in candidate.points])

    r_base = np.array([p.rssi_sensor_db for p in baseline.points])[mask]
    r_cand = np.interp(f_common, f_cand, [p.rssi_sensor_db for p in candidate.points])

    delta_p = p_cand - p_base
    delta_c = c_cand - c_base
    delta_s = s_cand - s_base
    delta_n = n_cand - n_base
    delta_r = r_cand - r_base

    mean_dp = float(np.mean(delta_p))
    median_dp = float(np.median(delta_p))
    peak_idx = int(np.argmax(delta_p))
    worst_idx = int(np.argmin(delta_p))
    mean_ds = float(np.mean(delta_s))
    mean_dc = float(np.mean(delta_c))

    if mean_dp >= 1.5 and mean_ds >= 1.0:
        verdict = (
            f"'{candidate.antenna_name}' OUTPERFORMS '{baseline.antenna_name}' "
            f"(+{mean_dp:.2f} dB mean signal, +{mean_ds:.2f} dB mean SNR)."
        )
    elif mean_dp <= -1.5 and mean_ds <= -1.0:
        verdict = (
            f"'{baseline.antenna_name}' OUTPERFORMS '{candidate.antenna_name}' "
            f"({mean_dp:.2f} dB mean signal, {mean_ds:.2f} dB mean SNR)."
        )
    else:
        verdict = (
            f"COMPARABLE AVERAGE PERFORMANCE ({mean_dp:+.2f} dB mean signal, "
            f"{mean_ds:+.2f} dB mean SNR) — check sub-band peaks."
        )

    return ComparisonResult(
        baseline=baseline,
        candidate=candidate,
        freqs_mhz=f_common,
        delta_primary_db=delta_p,
        delta_channel_db=delta_c,
        delta_snr_db=delta_s,
        delta_noise_db=delta_n,
        delta_rssi_db=delta_r,
        mean_delta_primary_db=mean_dp,
        median_delta_primary_db=median_dp,
        peak_delta_primary_db=float(delta_p[peak_idx]),
        peak_delta_freq_mhz=float(f_common[peak_idx]),
        worst_delta_primary_db=float(delta_p[worst_idx]),
        worst_delta_freq_mhz=float(f_common[worst_idx]),
        mean_delta_snr_db=mean_ds,
        mean_delta_channel_db=mean_dc,
        warnings=warnings,
        verdict=verdict,
    )


# =============================================================================
# Persistence & Export Helpers
# =============================================================================


def save_run_json(run: BenchmarkRun, filepath: str | Path) -> Path:
    path = Path(filepath)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(run.to_dict(), f, indent=2)
    return path


def load_run_json(filepath: str | Path) -> BenchmarkRun:
    path = Path(filepath)
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    return BenchmarkRun.from_dict(data)


def export_run_csv(run: BenchmarkRun, filepath: str | Path) -> Path:
    path = Path(filepath)
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "freq_mhz",
        "tone_power_dbfs",
        "tone_power_std_db",
        "tone_snr_db",
        "noise_floor_dbfs",
        "peak_power_dbfs",
        "peak_offset_hz",
        "peak_snr_db",
        "channel_power_dbfs",
        "occupancy_pct",
        "rssi_sensor_db",
        "carrier_power_dbfs",
        "subcarrier_power_dbfs",
        "scnr_db",
        "peak_iq",
        "clipped",
        "lo_locked",
    ]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for pt in run.points:
            row = asdict(pt)
            row["freq_mhz"] = round(row.pop("freq_hz") / 1e6, 6)
            writer.writerow(row)
    return path


def export_comparison_csv(comp: ComparisonResult, filepath: str | Path) -> Path:
    path = Path(filepath)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "freq_mhz",
            "baseline_primary_dbfs",
            "candidate_primary_dbfs",
            "delta_primary_db",
            "delta_snr_db",
            "delta_noise_db",
            "delta_channel_db",
            "delta_rssi_db",
        ])
        b_p = comp.baseline.get_primary_array()
        b_f = comp.baseline.freqs_mhz()
        c_p = comp.candidate.get_primary_array()
        c_f = comp.candidate.freqs_mhz()
        b_interp = np.interp(comp.freqs_mhz, b_f, b_p)
        c_interp = np.interp(comp.freqs_mhz, c_f, c_p)
        for i, fmhz in enumerate(comp.freqs_mhz):
            writer.writerow([
                f"{fmhz:.4f}",
                f"{b_interp[i]:.3f}",
                f"{c_interp[i]:.3f}",
                f"{comp.delta_primary_db[i]:.3f}",
                f"{comp.delta_snr_db[i]:.3f}",
                f"{comp.delta_noise_db[i]:.3f}",
                f"{comp.delta_channel_db[i]:.3f}",
                f"{comp.delta_rssi_db[i]:.3f}",
            ])
    return path


def export_comparison_plot(comp: ComparisonResult, filepath: str | Path) -> Path:
    """Render a 3-panel A/B comparison figure to PNG/PDF without requiring a display."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    path = Path(filepath)
    path.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(3, 1, figsize=(11, 9.5), sharex=True, gridspec_kw={"height_ratios": [1.2, 1.0, 1.0]})
    fig.patch.set_facecolor("#0f172a")
    for ax in axes:
        ax.set_facecolor("#111827")
        ax.tick_params(colors="#cbd5e1")
        ax.grid(True, color="#334155", alpha=0.45, linestyle="--")
        for spine in ax.spines.values():
            spine.set_color("#475569")

    b_f = comp.baseline.freqs_mhz()
    b_p = comp.baseline.get_primary_array()
    b_std = np.array([pt.tone_power_std_db for pt in comp.baseline.points])
    c_f = comp.candidate.freqs_mhz()
    c_p = comp.candidate.get_primary_array()
    c_std = np.array([pt.tone_power_std_db for pt in comp.candidate.points])

    # Panel 1: Signal Power
    ax1 = axes[0]
    ax1.plot(b_f, b_p, "-o", markersize=3.5, color="#38bdf8", linewidth=2, label=f"Baseline: {comp.baseline.antenna_name}")
    ax1.fill_between(b_f, b_p - b_std, b_p + b_std, color="#38bdf8", alpha=0.15)
    ax1.plot(c_f, c_p, "-s", markersize=3.5, color="#f59e0b", linewidth=2, label=f"Candidate: {comp.candidate.antenna_name}")
    ax1.fill_between(c_f, c_p - c_std, c_p + c_std, color="#f59e0b", alpha=0.15)
    ax1.set_ylabel(comp.baseline.primary_metric_label, color="#e2e8f0", fontweight="bold")
    ax1.set_title(
        f"NI USRP-2900 Antenna Benchmark ({comp.baseline.config.mode}) — {comp.verdict}",
        color="#f8fafc",
        fontsize=11,
        fontweight="bold",
        pad=10,
    )
    ax1.legend(facecolor="#1e293b", edgecolor="#475569", labelcolor="#f1f5f9", loc="best")

    # Panel 2: Delta Gain (Candidate - Baseline)
    ax2 = axes[1]
    ax2.axhline(0.0, color="#94a3b8", linewidth=1.2, linestyle="-")
    ax2.plot(comp.freqs_mhz, comp.delta_primary_db, color="#e2e8f0", linewidth=1.8, label="Delta (New - Old)")
    ax2.fill_between(
        comp.freqs_mhz, 0.0, comp.delta_primary_db,
        where=comp.delta_primary_db >= 0.0, interpolate=True, color="#22c55e", alpha=0.35, label="Gain > 0 dB"
    )
    ax2.fill_between(
        comp.freqs_mhz, 0.0, comp.delta_primary_db,
        where=comp.delta_primary_db < 0.0, interpolate=True, color="#ef4444", alpha=0.35, label="Loss < 0 dB"
    )
    ax2.axhline(
        comp.mean_delta_primary_db, color="#a855f7", linestyle=":", linewidth=1.5,
        label=f"Mean Delta: {comp.mean_delta_primary_db:+.2f} dB"
    )
    ax2.set_ylabel("Delta Signal (dB)", color="#e2e8f0", fontweight="bold")
    ax2.legend(facecolor="#1e293b", edgecolor="#475569", labelcolor="#f1f5f9", loc="best")

    # Panel 3: SNR & Noise Floor
    ax3 = axes[2]
    ax3.plot(b_f, comp.baseline.get_snr_array(), "-", color="#38bdf8", linewidth=1.8, label="Baseline SNR (dB)")
    ax3.plot(c_f, comp.candidate.get_snr_array(), "-", color="#f59e0b", linewidth=1.8, label="Candidate SNR (dB)")
    ax3.plot(
        b_f, [pt.noise_floor_dbfs for pt in comp.baseline.points], "--",
        color="#38bdf8", alpha=0.65, linewidth=1.2, label="Baseline Noise (dBFS)"
    )
    ax3.plot(
        c_f, [pt.noise_floor_dbfs for pt in comp.candidate.points], "--",
        color="#f59e0b", alpha=0.65, linewidth=1.2, label="Candidate Noise (dBFS)"
    )
    ax3.set_ylabel("SNR (dB) / Noise (dBFS)", color="#e2e8f0", fontweight="bold")
    ax3.set_xlabel("Frequency (MHz)", color="#e2e8f0", fontweight="bold")
    ax3.legend(facecolor="#1e293b", edgecolor="#475569", labelcolor="#f1f5f9", ncol=2, loc="best")

    fig.tight_layout()
    fig.savefig(path, dpi=160, facecolor=fig.get_facecolor())
    plt.close(fig)
    return path
