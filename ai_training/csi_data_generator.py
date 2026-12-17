from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import numpy as np

from csi_signal_features import (
    CLASS_NAMES,
    FS_CSI_HZ,
    NUM_SUBCARRIERS,
    WINDOW_SAMPLES,
)


def synthesize_csi_window(
    label: str,
    rng: np.random.Generator,
    distance_m: float | None = None,
    nlos: bool | None = None,
    hard_negative: str | None = None,
    temp_c: float | None = None,
    humi_rh: float | None = None,
) -> dict:
    if label not in CLASS_NAMES:
        raise ValueError(f"Unknown label: {label}")

    t = np.arange(WINDOW_SAMPLES, dtype=np.float64) / FS_CSI_HZ
    dist = float(distance_m if distance_m is not None else rng.uniform(1.0, 3.2))
    is_nlos = bool(nlos if nlos is not None else (rng.random() < 0.20))
    room_temp = float(temp_c if temp_c is not None else rng.uniform(24.0, 33.0))
    room_humi = float(humi_rh if humi_rh is not None else rng.uniform(52.0, 86.0))

    dist_scale = (1.8 / max(0.9, dist)) ** 0.65 * (0.78 if is_nlos else 1.0)

    base_level = float(rng.uniform(11.0, 34.0))
    agc_scale = base_level / 28.0
    motion_scale = 0.55 + 0.45 * agc_scale

    sc_axis = np.linspace(0.0, 1.0, NUM_SUBCARRIERS)
    baseline = (
        base_level
        + (2.0 + 2.0 * agc_scale) * np.sin(2.0 * np.pi * rng.uniform(0.8, 2.2) * sc_axis + rng.uniform(0, 6.28))
    )
    sc_weights = 0.65 + 0.70 * np.abs(
        np.sin(np.pi * rng.uniform(1.0, 3.0) * sc_axis + rng.uniform(0, 6.28))
    )
    if rng.random() < 0.50:
        sc_weights = sc_weights * rng.choice([-1.0, 1.0], size=NUM_SUBCARRIERS)

    amps = np.tile(baseline, (WINDOW_SAMPLES, 1))
    subtype = hard_negative or "standard"

    if label == "EMPTY":
        if hard_negative == "fan_airflow" or (hard_negative is None and rng.random() < 0.20):
            subtype = "fan_airflow"
            fan_wave = 0.35 * motion_scale * np.sin(2.0 * np.pi * rng.uniform(0.6, 1.2) * t)
            amps += fan_wave[:, None] * sc_weights[None, :]
        noise_std = rng.uniform(0.32, 0.72)

    elif label == "STATIONARY":
        f_breath = rng.uniform(0.20, 0.55)
        breath = (
            rng.uniform(0.85, 2.10)
            * dist_scale
            * motion_scale
            * np.sin(2.0 * np.pi * f_breath * t + rng.uniform(0, 6.28))
        )
        amps += breath[:, None] * sc_weights[None, :]

        if hard_negative in ("sit_fast", "sit_fast_then_still") or (
            hard_negative is None and rng.random() < 0.30
        ):
            is_still_sit = (hard_negative == "sit_fast_then_still") or (
                hard_negative is None and rng.random() < 0.50
            )
            subtype = "sit_fast_then_still" if is_still_sit else "sit_fast"
            t0 = rng.uniform(0.45, 1.15)
            bump = np.exp(-0.5 * ((t - t0) / 0.16) ** 2) * rng.uniform(3.0, 5.6) * dist_scale * motion_scale
            if is_still_sit:
                fidget = np.zeros_like(t)
            else:
                fidget = np.where(
                    t > t0 + 0.18,
                    rng.uniform(1.1, 2.3) * dist_scale * motion_scale * np.sin(2.0 * np.pi * rng.uniform(1.2, 2.6) * t),
                    0.0,
                )
            amps += (bump + fidget)[:, None] * sc_weights[None, :]
        noise_std = rng.uniform(0.38, 0.78)

    elif label == "WALKING":
        f_step = rng.uniform(1.2, 3.4)
        ph0 = rng.uniform(0, 6.28)
        walk_amp = rng.uniform(3.0, 8.2) * dist_scale * motion_scale
        walk_wave = (
            walk_amp * np.sin(2.0 * np.pi * f_step * t + ph0)
            + 0.45 * walk_amp * np.cos(2.0 * np.pi * (2.0 * f_step) * t + ph0 + 0.8)
        )
        if hard_negative == "walk_then_stop" or (hard_negative is None and rng.random() < 0.28):
            subtype = "walk_then_stop"
            t_stop = rng.uniform(0.65, 1.48)
            decel = 1.0 / (1.0 + np.exp((t - t_stop) / 0.08))
            standing_breath = (
                rng.uniform(0.4, 1.1) * dist_scale * motion_scale * np.sin(2.0 * np.pi * 0.32 * t)
            )
            amps += (walk_wave * decel + standing_breath * (1.0 - decel))[:, None] * sc_weights[None, :]
        else:
            envelope = 0.72 + 0.28 * np.sin(2.0 * np.pi * 0.55 * t + rng.uniform(0, 6.28))
            amps += (walk_wave * envelope)[:, None] * sc_weights[None, :]
        noise_std = rng.uniform(0.45, 0.95)

    elif label == "FALL":
        fall_dur = rng.uniform(0.22, 0.50)
        t_start = rng.uniform(0.22, 1.52 - fall_dur)
        t_impact = t_start + fall_dur

        fall_sig = np.zeros_like(t)
        pre_mask = t < t_start
        fall_sig[pre_mask] = rng.uniform(0.4, 1.4) * dist_scale * motion_scale * np.sin(2.0 * np.pi * 1.2 * t[pre_mask])

        burst_mask = (t >= t_start) & (t <= t_impact)
        tau = np.clip((t[burst_mask] - t_start) / max(fall_dur, 1e-3), 0.0, 1.0)
        env = np.maximum(0.0, np.sin(np.pi * tau))
        burst_amp = rng.uniform(9.0, 19.0) * dist_scale * motion_scale

        if rng.random() < 0.35:
            subtype = "fast_slump"
            polarity = float(rng.choice([-1.0, 1.0]))
            fall_sig[burst_mask] = polarity * burst_amp * (env ** 0.70)
        else:
            fall_sig[burst_mask] = (
                burst_amp
                * (env ** 0.75)
                * np.sin(2.0 * np.pi * rng.uniform(3.2, 6.2) * (t[burst_mask] - t_start) + 0.6)
            )

        post_mask = t > t_impact
        shock = np.exp(-(t[post_mask] - t_impact) / 0.055)
        fall_sig[post_mask] = 0.22 * burst_amp * shock + 0.20 * motion_scale * np.sin(2.0 * np.pi * 0.3 * t[post_mask])

        floor_shift = np.where(t > t_impact, rng.uniform(1.4, 3.8) * dist_scale * motion_scale, 0.0)
        amps += (fall_sig + floor_shift)[:, None] * sc_weights[None, :]
        noise_std = rng.uniform(0.32, 0.68)

    if rng.random() < 0.35:
        noise_std = noise_std * rng.uniform(1.15, 1.55)
    amps += rng.normal(0.0, noise_std, size=amps.shape)

    if rng.random() < 0.40:
        n_agc = int(rng.integers(2, 7))
        agc_idx = rng.integers(0, WINDOW_SAMPLES, size=n_agc)
        agc_mult = rng.choice([-1.0, 1.0], size=n_agc) * rng.uniform(0.06, 0.18, size=n_agc) + 1.0
        amps[agc_idx] *= agc_mult[:, None]

    if rng.random() < 0.35:
        n_sp = int(rng.integers(1, 3))
        for _ in range(n_sp):
            spike_idx = int(rng.integers(1, WINDOW_SAMPLES - 1))
            amps[spike_idx] += rng.uniform(2.5, 6.5) * motion_scale

    amps = np.clip(amps, 0.5, 120.0).astype(np.float32)

    if rng.random() < 0.45:
        amps[:, 21:31] = 0.0
    rssi_dbm = int(
        np.clip(-44.0 - 18.0 * np.log10(max(0.8, dist)) - (7.0 if is_nlos else 0.0) + rng.normal(0, 1.5), -88, -32)
    )

    return {
        "label": label,
        "subtype": subtype,
        "distance_m": round(dist, 2),
        "nlos": is_nlos,
        "temp_c": round(room_temp, 2),
        "humi_rh": round(room_humi, 2),
        "rssi_dbm": rssi_dbm,
        "amps_52": amps,
    }


def generate_csv_dataset(output_dir: Path, samples_per_class: int = 800, seed: int = 2026) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    header = (
        ["sample_id", "frame_idx", "label", "subtype", "distance_m", "nlos", "temp_c", "humi_rh", "rssi_dbm"]
        + [f"sc_{k:02d}" for k in range(NUM_SUBCARRIERS)]
    )
    summary_counts: dict[str, int] = {}

    for label in CLASS_NAMES:
        csv_path = output_dir / f"{label.lower()}.csv"
        with csv_path.open("w", newline="", encoding="utf-8") as f_csv:
            writer = csv.writer(f_csv)
            writer.writerow(header)

            for s_idx in range(samples_per_class):
                win = synthesize_csi_window(label=label, rng=rng)
                amps = win["amps_52"]
                for frame_i in range(WINDOW_SAMPLES):
                    row = [
                        s_idx,
                        frame_i,
                        label,
                        win["subtype"],
                        win["distance_m"],
                        int(win["nlos"]),
                        win["temp_c"],
                        win["humi_rh"],
                        win["rssi_dbm"],
                    ] + [round(float(v), 2) for v in amps[frame_i]]
                    writer.writerow(row)

        summary_counts[label] = samples_per_class

    meta = {
        "total_windows": int(sum(summary_counts.values())),
        "samples_per_class": summary_counts,
        "window_frames": WINDOW_SAMPLES,
        "sampling_rate_hz": FS_CSI_HZ,
        "active_subcarriers": NUM_SUBCARRIERS,
        "format": "csv",
    }
    (output_dir / "dataset_manifest.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate labeled 20 Hz Wi-Fi CSI CSV dataset (T05)")
    parser.add_argument("--out-dir", type=Path, default=Path(__file__).parent / "dataset")
    parser.add_argument("--samples-per-class", type=int, default=800)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    info = generate_csv_dataset(args.out_dir, samples_per_class=args.samples_per_class, seed=args.seed)
    print(f"[T05 Dataset Generator] Generated {info['total_windows']} CSV windows (20 Hz, 40 frames) -> {args.out_dir}")
