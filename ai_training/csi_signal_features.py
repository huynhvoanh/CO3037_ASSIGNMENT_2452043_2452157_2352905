from __future__ import annotations

import numpy as np

FS_CSI_HZ: float = 20.0
WINDOW_SECONDS: float = 2.0
WINDOW_SAMPLES: int = 40
NUM_SUBCARRIERS: int = 52
SMOOTH_WINDOW: int = 3

CLASS_NAMES: list[str] = ["EMPTY", "STATIONARY", "WALKING", "FALL"]
CLASS_TO_IDX: dict[str, int] = {name: idx for idx, name in enumerate(CLASS_NAMES)}

FEATURE_NAMES: list[str] = [
    "std_all",
    "range_all",
    "max_range_sc",
    "activity_mean",
    "activity_std",
    "activity_max",
    "delta_mean",
    "delta_max",
    "std_first_half",
    "std_second_half",
    "post_peak_std",
    "peak_to_tail_ratio",
    "rel_std",
    "rel_range",
    "rel_delta_max",
    "burst_crest_factor",
    "active_frac",
    "raw_lag1_corr",
]


def moving_average_smooth(amps: np.ndarray, window_size: int = SMOOTH_WINDOW) -> np.ndarray:
    x = np.asarray(amps, dtype=np.float32)
    if x.ndim != 2 or x.shape[0] < window_size or window_size <= 1:
        return x.copy()

    pad_left = window_size // 2
    pad_right = window_size - 1 - pad_left
    padded = np.pad(x, ((pad_left, pad_right), (0, 0)), mode="edge")
    csum = np.cumsum(padded, axis=0, dtype=np.float64)
    csum = np.vstack([np.zeros((1, x.shape[1]), dtype=np.float64), csum])
    smoothed = (csum[window_size:] - csum[:-window_size]) / float(window_size)
    return smoothed.astype(np.float32)


def compute_disturbance_curve(amps: np.ndarray, smooth_win: int = SMOOTH_WINDOW) -> np.ndarray:
    smooth = moving_average_smooth(amps, window_size=smooth_win)
    centered = smooth - np.mean(smooth, axis=0, keepdims=True)
    return np.mean(np.abs(centered), axis=1).astype(np.float32)


def extract_statistical_features(amps_40x52: np.ndarray, smooth_win: int = SMOOTH_WINDOW) -> np.ndarray:
    raw = np.asarray(amps_40x52, dtype=np.float32)
    smooth = moving_average_smooth(raw, window_size=smooth_win)
    n_frames = smooth.shape[0]
    mean_amp = float(np.mean(smooth))

    sc_std = np.std(smooth, axis=0)
    sc_range = np.max(smooth, axis=0) - np.min(smooth, axis=0)
    std_all = float(np.mean(sc_std))
    range_all = float(np.mean(sc_range))
    max_range_sc = float(np.max(sc_range))

    centered = smooth - np.mean(smooth, axis=0, keepdims=True)
    activity = np.mean(np.abs(centered), axis=1)
    activity_mean = float(np.mean(activity))
    activity_std = float(np.std(activity))
    activity_max = float(np.max(activity))

    frame_deltas = np.mean(np.abs(np.diff(smooth, axis=0)), axis=1)
    delta_mean = float(np.mean(frame_deltas))
    delta_max = float(np.max(frame_deltas))
    peak_idx = int(np.argmax(frame_deltas))

    mid = n_frames // 2
    std_first_half = float(np.mean(np.std(smooth[:mid], axis=0)))
    std_second_half = float(np.mean(np.std(smooth[mid:], axis=0)))

    post_start = min(n_frames - 7, peak_idx + 4)
    post_segment = smooth[post_start:]
    post_peak_std = float(np.mean(np.std(post_segment, axis=0)))

    tail_segment = smooth[-8:]
    tail_std = float(np.mean(np.std(tail_segment, axis=0)))
    peak_to_tail_ratio = float(delta_max / (tail_std + 0.12))

    denom_amp = mean_amp + 1.0
    rel_std = float(std_all / denom_amp)
    rel_range = float(range_all / denom_amp)
    rel_delta_max = float(delta_max / denom_amp)
    burst_crest_factor = float(activity_max / (float(np.median(activity)) + 0.05))
    active_frac = float(np.mean(activity > (0.45 * (activity_max + 1e-6))))

    raw_c = raw - np.mean(raw, axis=0, keepdims=True)
    num = np.sum(raw_c[:-1] * raw_c[1:], axis=0)
    den = np.sum(raw_c[:-1] ** 2, axis=0) + 1e-4
    raw_lag1_corr = float(np.mean(np.clip(num / den, -1.0, 1.0)))

    return np.array(
        [
            std_all,
            range_all,
            max_range_sc,
            activity_mean,
            activity_std,
            activity_max,
            delta_mean,
            delta_max,
            std_first_half,
            std_second_half,
            post_peak_std,
            peak_to_tail_ratio,
            rel_std,
            rel_range,
            rel_delta_max,
            burst_crest_factor,
            active_frac,
            raw_lag1_corr,
        ],
        dtype=np.float32,
    )


def compute_signal_summary(amps_40x52: np.ndarray) -> dict:
    smooth = moving_average_smooth(amps_40x52, window_size=SMOOTH_WINDOW)
    sc_std = np.std(smooth, axis=0)
    sc_range = np.max(smooth, axis=0) - np.min(smooth, axis=0)
    curve = compute_disturbance_curve(amps_40x52, smooth_win=SMOOTH_WINDOW)
    return {
        "signal_std": round(float(np.mean(sc_std)), 3),
        "signal_range": round(float(np.mean(sc_range)), 3),
        "activity_curve": [round(float(v), 2) for v in curve],
    }
