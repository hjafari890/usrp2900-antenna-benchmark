"""Command-Line Runner for NI USRP-2900 Antenna Benchmarking & A/B Comparison.

Examples:
  # 1. Probe connected USRP-2900
  python antenna_benchmark_cli.py --probe

  # 2. Measure old antenna in Active Loopback mode (2.4 GHz preset)
  python antenna_benchmark_cli.py sweep --mode active_loopback --preset 2.4ghz --name "Old Antenna" --out results/old.json

  # 3. Swap antenna, measure new antenna with exact same settings
  python antenna_benchmark_cli.py sweep --mode active_loopback --preset 2.4ghz --name "New Antenna" --out results/new.json

  # 4. Compare old vs new and export PNG + CSV
  python antenna_benchmark_cli.py compare results/old.json results/new.json --plot results/diff.png --csv results/diff.csv
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

try:
    from .antenna_benchmark_core import (
        BAND_PRESETS,
        BenchmarkConfig,
        compare_runs,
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
        BenchmarkConfig,
        compare_runs,
        create_sdr_controller,
        export_comparison_csv,
        export_comparison_plot,
        export_run_csv,
        load_run_json,
        run_benchmark_sweep,
        save_run_json,
    )

PRESET_ALIASES = {
    "2.4ghz": "2.4 GHz ISM (2400–2485 MHz)",
    "433mhz": "433 MHz ISM (425–445 MHz)",
    "868mhz": "868 MHz EU ISM (860–876 MHz)",
    "915mhz": "915 MHz US ISM (900–930 MHz)",
    "5ghz": "5 GHz Wi-Fi (5150–5850 MHz)",
    "fm": "FM Broadcast (88–108 MHz)",
    "wideband": "Wideband 400–3000 MHz (Coarse)",
}


def cmd_probe(args: argparse.Namespace) -> int:
    sdr = create_sdr_controller(use_mock=args.mock)
    try:
        info = sdr.get_hardware_info()
        print("USRP-2900 Probe Result:")
        for k, v in info.items():
            print(f"  {k}: {v}")
        return 0
    finally:
        sdr.close()


def cmd_sweep(args: argparse.Namespace) -> int:
    preset_key = PRESET_ALIASES.get(args.preset.lower(), args.preset) if args.preset else None
    if preset_key and preset_key in BAND_PRESETS:
        p = BAND_PRESETS[preset_key]
        start_mhz = args.start_mhz if args.start_mhz is not None else p["start_mhz"]
        stop_mhz = args.stop_mhz if args.stop_mhz is not None else p["stop_mhz"]
        step_mhz = args.step_mhz if args.step_mhz is not None else p["step_mhz"]
        rate_mhz = args.rate_mhz if args.rate_mhz is not None else p["sample_rate_mhz"]
    else:
        start_mhz = args.start_mhz if args.start_mhz is not None else 2400.0
        stop_mhz = args.stop_mhz if args.stop_mhz is not None else 2485.0
        step_mhz = args.step_mhz if args.step_mhz is not None else 2.5
        rate_mhz = args.rate_mhz if args.rate_mhz is not None else 2.0

    cfg = BenchmarkConfig(
        mode=args.mode,
        start_freq_hz=start_mhz * 1e6,
        stop_freq_hz=stop_mhz * 1e6,
        step_freq_hz=step_mhz * 1e6,
        sample_rate_hz=rate_mhz * 1e6,
        rx_port=args.rx_port,
        rx_gain_db=args.rx_gain,
        tx_gain_db=args.tx_gain,
        tone_offset_hz=args.offset_khz * 1e3,
        subcarrier_hz=args.offset_khz * 1e3,
        bursts_per_freq=args.bursts,
        use_mock=args.mock,
    )
    cfg.validate()

    sdr = create_sdr_controller(use_mock=args.mock, mock_profile=args.mock_profile)
    try:
        print(
            f"Starting '{args.mode}' sweep for '{args.name}' "
            f"[{start_mhz:.2f} - {stop_mhz:.2f} MHz, step {step_mhz:.2f} MHz]..."
        )

        def _prog(idx: int, total: int, pt) -> None:
            sig = (
                pt.tone_power_dbfs
                if args.mode == "active_loopback"
                else (pt.subcarrier_power_dbfs if args.mode == "backscatter" else pt.peak_power_dbfs)
            )
            clip_tag = " [CLIP!]" if pt.clipped else ""
            print(
                f"  [{idx:3d}/{total:3d}] {pt.freq_hz/1e6:8.2f} MHz | "
                f"Sig={sig:6.2f} dBFS | Noise={pt.noise_floor_dbfs:6.2f} dBFS | "
                f"SNR={pt.tone_snr_db if args.mode=='active_loopback' else pt.peak_snr_db:5.2f} dB | "
                f"RSSI={pt.rssi_sensor_db:6.2f} dB{clip_tag}"
            )

        run_res = run_benchmark_sweep(
            sdr=sdr,
            cfg=cfg,
            antenna_name=args.name,
            notes=args.notes,
            progress_cb=_prog,
        )
    finally:
        sdr.close()

    out_path = save_run_json(run_res, args.out)
    print(f"Saved JSON: {out_path}")
    if args.csv:
        csv_path = export_run_csv(run_res, args.csv)
        print(f"Saved CSV:  {csv_path}")
    return 0


def cmd_compare(args: argparse.Namespace) -> int:
    base = load_run_json(args.baseline)
    cand = load_run_json(args.candidate)
    comp = compare_runs(base, cand)

    print("=" * 72)
    print(f"Baseline : {base.antenna_name} ({len(base.points)} pts)")
    print(f"Candidate: {cand.antenna_name} ({len(cand.points)} pts)")
    print(f"Verdict  : {comp.verdict}")
    print(f"Mean Delta Signal  : {comp.mean_delta_primary_db:+.2f} dB (median {comp.median_delta_primary_db:+.2f} dB)")
    print(f"Peak Delta Signal  : {comp.peak_delta_primary_db:+.2f} dB @ {comp.peak_delta_freq_mhz:.2f} MHz")
    print(f"Worst Delta Signal : {comp.worst_delta_primary_db:+.2f} dB @ {comp.worst_delta_freq_mhz:.2f} MHz")
    print(f"Mean Delta SNR     : {comp.mean_delta_snr_db:+.2f} dB")
    print(f"Mean Delta Chan Pwr: {comp.mean_delta_channel_db:+.2f} dB")
    if comp.warnings:
        print("WARNINGS:")
        for w in comp.warnings:
            print(f"  - {w}")
    print("=" * 72)

    if args.plot:
        p = export_comparison_plot(comp, args.plot)
        print(f"Saved Plot: {p}")
    if args.csv:
        c = export_comparison_csv(comp, args.csv)
        print(f"Saved CSV : {c}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="NI USRP-2900 Antenna Benchmark CLI")
    parser.add_argument("--probe", action="store_true", help="Probe USRP-2900 and exit")
    parser.add_argument("--mock", action="store_true", help="Use mock USRP-2900 simulator")
    sub = parser.add_subparsers(dest="command")

    p_sweep = sub.add_parser("sweep", help="Run a frequency sweep benchmark")
    p_sweep.add_argument("--mode", choices=["active_loopback", "passive_rx", "backscatter"], default="active_loopback")
    p_sweep.add_argument("--preset", default="2.4ghz", help="2.4ghz|433mhz|868mhz|915mhz|5ghz|fm|wideband")
    p_sweep.add_argument("--start-mhz", type=float, default=None)
    p_sweep.add_argument("--stop-mhz", type=float, default=None)
    p_sweep.add_argument("--step-mhz", type=float, default=None)
    p_sweep.add_argument("--rate-mhz", type=float, default=None)
    p_sweep.add_argument("--rx-port", choices=["RX2", "TX/RX"], default="RX2")
    p_sweep.add_argument("--rx-gain", type=float, default=40.0)
    p_sweep.add_argument("--tx-gain", type=float, default=45.0)
    p_sweep.add_argument("--offset-khz", type=float, default=250.0)
    p_sweep.add_argument("--bursts", type=int, default=3)
    p_sweep.add_argument("--name", default="Antenna_DUT")
    p_sweep.add_argument("--notes", default="")
    p_sweep.add_argument("--out", required=True, help="Output JSON filepath")
    p_sweep.add_argument("--csv", default=None, help="Optional CSV filepath")
    p_sweep.add_argument("--mock", action="store_true")
    p_sweep.add_argument("--mock-profile", default="old", choices=["old", "new"])

    p_cmp = sub.add_parser("compare", help="Compare two saved benchmark JSON runs")
    p_cmp.add_argument("baseline", help="Baseline (old antenna) JSON file")
    p_cmp.add_argument("candidate", help="Candidate (new antenna) JSON file")
    p_cmp.add_argument("--plot", default=None, help="Optional output PNG comparison plot")
    p_cmp.add_argument("--csv", default=None, help="Optional output CSV comparison table")

    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    if args.probe:
        return cmd_probe(args)
    if args.command == "sweep":
        return cmd_sweep(args)
    if args.command == "compare":
        return cmd_compare(args)
    parser.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
