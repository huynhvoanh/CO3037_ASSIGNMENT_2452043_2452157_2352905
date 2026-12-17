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
    "pre_peak_std",
    "delta_crest",
]


def _sanitize_csi_array(amps: np.ndarray) -> np.ndarray:
    arr = np.asarray(amps, dtype=np.float32)
    if arr.ndim == 1:
        if arr.size == 0:
            return np.zeros((2, NUM_SUBCARRIERS), dtype=np.float32)
        arr = np.tile(arr.reshape(1, -1), (2, 1))
    elif arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] == 0:
        return np.zeros((2, NUM_SUBCARRIERS), dtype=np.float32)
    elif arr.shape[0] == 1:
        arr = np.vstack([arr, arr])
    arr = np.nan_to_num(arr, nan=0.0, posinf=120.0, neginf=0.0)
    return np.clip(arr, 0.0, 120.0).astype(np.float32, copy=False)


def _rolling_median_1d_axis0(x: np.ndarray, k: int = 5) -> np.ndarray:
    k_eff = min(k, x.shape[0])
    if k_eff % 2 == 0:
        k_eff = max(1, k_eff - 1)
    if k_eff <= 1:
        return x.astype(np.float32, copy=True)
    pad = k_eff // 2
    if x.ndim == 1:
        padded = np.pad(x, (pad, pad), mode="edge")
        win = np.lib.stride_tricks.sliding_window_view(padded, k_eff)
        return np.median(win, axis=-1).astype(np.float32)
    padded = np.pad(x, ((pad, pad), (0, 0)), mode="edge")
    win = np.lib.stride_tricks.sliding_window_view(padded, k_eff, axis=0)
    return np.median(win, axis=-1).astype(np.float32)


def _trimmed_mean_1d(vals: np.ndarray, trim_frac: float = 0.10) -> float:
    arr = np.sort(np.asarray(vals, dtype=np.float64))
    n = arr.shape[0]
    if n == 0:
        return 0.0
    k = int(n * trim_frac)
    if n > 2 * k + 2 and k > 0:
        return float(np.mean(arr[k : n - k]))
    return float(np.mean(arr))


def _trimmed_mean_axis1(mat: np.ndarray, trim_frac: float = 0.10) -> np.ndarray:
    s = np.sort(mat, axis=1)
    n = s.shape[1]
    k = int(n * trim_frac)
    if n > 2 * k + 2 and k > 0:
        return np.mean(s[:, k : n - k], axis=1).astype(np.float32)
    return np.mean(s, axis=1).astype(np.float32)


def _active_subcarrier_mask(x: np.ndarray) -> np.ndarray:
    sc_mean = np.mean(x, axis=0)
    mask = sc_mean > 0.5
    if int(np.sum(mask)) < 8:
        return np.ones(x.shape[1], dtype=bool)
    return mask


def moving_average_smooth(amps: np.ndarray, window_size: int = SMOOTH_WINDOW) -> np.ndarray:
    x = _sanitize_csi_array(amps)
    if x.shape[0] < window_size or window_size <= 1:
        return x.copy()

    pad_left = window_size // 2
    pad_right = window_size - 1 - pad_left
    padded = np.pad(x, ((pad_left, pad_right), (0, 0)), mode="edge")
    csum = np.cumsum(padded, axis=0, dtype=np.float64)
    csum = np.vstack([np.zeros((1, x.shape[1]), dtype=np.float64), csum])
    smoothed = (csum[window_size:] - csum[:-window_size]) / float(window_size)
    return smoothed.astype(np.float32)


def hampel_filter_csi(amps: np.ndarray, k: int = 5, n_sigmas: float = 2.5) -> np.ndarray:
    x = _sanitize_csi_array(amps)
    if x.shape[0] < k:
        return x.copy()

    pad = k // 2
    padded = np.pad(x, ((pad, pad), (0, 0)), mode="edge")
    win = np.lib.stride_tricks.sliding_window_view(padded, k, axis=0)
    med = np.median(win, axis=-1)
    mad = np.median(np.abs(win - med[:, :, None]), axis=-1)
    sigma = np.maximum(1.4826 * mad, 0.18)
    outlier = np.abs(x - med) > (n_sigmas * sigma)
    return np.where(outlier, med, x).astype(np.float32)


def zero_phase_lowpass_csi(amps: np.ndarray, passes: int = 2) -> np.ndarray:
    y = _sanitize_csi_array(amps).copy()
    if y.shape[0] < 5:
        return y

    for _ in range(max(1, passes)):
        p = np.pad(y, ((2, 2), (0, 0)), mode="edge")
        y = (
            0.0625 * p[:-4]
            + 0.2500 * p[1:-3]
            + 0.3750 * p[2:-2]
            + 0.2500 * p[3:-1]
            + 0.0625 * p[4:]
        ).astype(np.float32)
    return y


def denoise_csi_window(amps_40x52: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    raw = _sanitize_csi_array(amps_40x52)
    mask = _active_subcarrier_mask(raw)
    act = raw[:, mask].copy()

    frame_gain = np.maximum(np.median(act, axis=1), 0.0)
    smooth_gain = _rolling_median_1d_axis0(frame_gain, k=7)
    gain_corr = np.where(
        frame_gain > 0.25,
        np.clip(smooth_gain / (frame_gain + 1e-4), 0.72, 1.38),
        1.0,
    ).astype(np.float32)
    act_agc = act * gain_corr[:, None]

    act_hampel = hampel_filter_csi(act_agc, k=5, n_sigmas=2.5)
    act_clean = zero_phase_lowpass_csi(act_hampel, passes=2)
    return act_clean, act_hampel, act


def compute_disturbance_curve(amps: np.ndarray, smooth_win: int = SMOOTH_WINDOW) -> np.ndarray:
    _ = smooth_win
    clean, _, _ = denoise_csi_window(amps)
    centered = clean - np.mean(clean, axis=0, keepdims=True)
    return _trimmed_mean_axis1(np.abs(centered), trim_frac=0.10)


def compute_raw_disturbance_curve(amps: np.ndarray) -> np.ndarray:
    raw = _sanitize_csi_array(amps)
    mask = _active_subcarrier_mask(raw)
    act = raw[:, mask]
    centered = act - np.mean(act, axis=0, keepdims=True)
    return np.mean(np.abs(centered), axis=1).astype(np.float32)


def extract_features_and_summary(amps_40x52: np.ndarray) -> tuple[np.ndarray, dict]:
    smooth, pre_lpf, raw_act = denoise_csi_window(amps_40x52)
    n_frames = smooth.shape[0]
    mean_amp = max(float(np.mean(smooth)), 0.0)

    sc_std = np.std(smooth, axis=0)
    sc_range = np.max(smooth, axis=0) - np.min(smooth, axis=0)
    std_all = _trimmed_mean_1d(sc_std, trim_frac=0.10)
    range_all = _trimmed_mean_1d(sc_range, trim_frac=0.10)
    max_range_sc = float(np.percentile(sc_range, 90))

    centered = smooth - np.mean(smooth, axis=0, keepdims=True)
    activity = _trimmed_mean_axis1(np.abs(centered), trim_frac=0.10)
    activity_mean = float(np.mean(activity))
    activity_std = float(np.std(activity))
    activity_max = float(np.max(activity))

    raw_centered = raw_act - np.mean(raw_act, axis=0, keepdims=True)
    raw_curve = np.mean(np.abs(raw_centered), axis=1).astype(np.float32)

    frame_deltas = _trimmed_mean_axis1(np.abs(np.diff(smooth, axis=0)), trim_frac=0.10)
    delta_mean = float(np.mean(frame_deltas))
    delta_max = float(np.max(frame_deltas))
    peak_idx = int(np.argmax(frame_deltas))

    mid = max(1, n_frames // 2)
    std_first_half = _trimmed_mean_1d(np.std(smooth[:mid], axis=0), trim_frac=0.10)
    std_second_half = _trimmed_mean_1d(np.std(smooth[mid:], axis=0), trim_frac=0.10)

    post_start = max(0, min(n_frames - 7, peak_idx + 4))
    post_segment = smooth[post_start:]
    post_peak_std = _trimmed_mean_1d(np.std(post_segment, axis=0), trim_frac=0.10)

    pre_end = max(6, min(n_frames, peak_idx - 3))
    pre_segment = smooth[:pre_end]
    pre_peak_std = _trimmed_mean_1d(np.std(pre_segment, axis=0), trim_frac=0.10)

    tail_len = min(8, n_frames)
    tail_segment = smooth[-tail_len:]
    tail_std = _trimmed_mean_1d(np.std(tail_segment, axis=0), trim_frac=0.10)
    peak_to_tail_ratio = float(delta_max / (tail_std + 0.12))

    denom_amp = mean_amp + 1.0
    rel_std = float(std_all / denom_amp)
    rel_range = float(range_all / denom_amp)
    rel_delta_max = float(delta_max / denom_amp)
    burst_crest_factor = float(activity_max / (float(np.median(activity)) + 0.05))
    active_frac = 0.0 if activity_max < 1e-3 else float(np.mean(activity > (0.45 * activity_max)))
    delta_crest = float(delta_max / (delta_mean + 0.05))

    pre_c = pre_lpf - np.mean(pre_lpf, axis=0, keepdims=True)
    num = np.sum(pre_c[:-1] * pre_c[1:], axis=0)
    den = np.sum(pre_c[:-1] ** 2, axis=0) + 1e-4
    raw_lag1_corr = _trimmed_mean_1d(np.clip(num / den, -1.0, 1.0), trim_frac=0.10)

    feats = np.nan_to_num(
        np.array(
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
                pre_peak_std,
                delta_crest,
            ],
            dtype=np.float32,
        ),
        nan=0.0,
        posinf=100.0,
        neginf=-100.0,
    )
    summary = {
        "signal_std": round(std_all, 3),
        "signal_range": round(range_all, 3),
        "activity_curve": [round(float(v), 2) for v in activity],
        "raw_curve": [round(float(v), 2) for v in raw_curve],
    }
    return feats, summary


def extract_statistical_features(amps_40x52: np.ndarray, smooth_win: int = SMOOTH_WINDOW) -> np.ndarray:
    _ = smooth_win
    feats, _ = extract_features_and_summary(amps_40x52)
    return feats


def compute_signal_summary(amps_40x52: np.ndarray) -> dict:
    _, summary = extract_features_and_summary(amps_40x52)
    return summary
