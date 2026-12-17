from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from csi_signal_features import (
    CLASS_NAMES,
    CLASS_TO_IDX,
    FEATURE_NAMES,
    FS_CSI_HZ,
    NUM_SUBCARRIERS,
    WINDOW_SAMPLES,
    extract_statistical_features,
)

SC_COLS = [f"sc_{k:02d}" for k in range(NUM_SUBCARRIERS)]
ROOT_DIR = Path(__file__).resolve().parents[1]


def load_raw_windows_from_csv_dir(dataset_dir: Path) -> tuple[list[np.ndarray], np.ndarray]:
    windows: list[np.ndarray] = []
    labels: list[int] = []

    for label in CLASS_NAMES:
        csv_path = dataset_dir / f"{label.lower()}.csv"
        if not csv_path.exists():
            raise FileNotFoundError(
                f"Missing {csv_path}. Run python ai_training/csi_data_generator.py first."
            )
        df = pd.read_csv(csv_path)
        count_cls = 0
        for _, grp in df.groupby("sample_id", sort=True):
            grp_sorted = grp.sort_values("frame_idx")
            amps = grp_sorted[SC_COLS].to_numpy(dtype=np.float32)
            if amps.shape[0] < WINDOW_SAMPLES:
                continue
            windows.append(amps[:WINDOW_SAMPLES])
            labels.append(CLASS_TO_IDX[label])
            count_cls += 1
        if count_cls == 0:
            raise ValueError(f"No valid {WINDOW_SAMPLES}-frame windows found for class '{label}' in {csv_path}.")

    return windows, np.array(labels, dtype=np.int64)


def load_features_from_csv_dir(dataset_dir: Path) -> tuple[np.ndarray, np.ndarray]:
    windows, labels = load_raw_windows_from_csv_dir(dataset_dir)
    feats = [extract_statistical_features(w) for w in windows]
    return np.stack(feats, axis=0), labels


def _augment_real_windows_train_only(
    windows: list[np.ndarray],
    labels: np.ndarray,
    augment_copies: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    feats: list[np.ndarray] = []
    ys: list[int] = []
    empty_idx = CLASS_TO_IDX["EMPTY"]

    for win, lbl in zip(windows, labels):
        feats.append(extract_statistical_features(win))
        ys.append(int(lbl))

        dead_mask = np.mean(win, axis=0) <= 0.5
        for _ in range(max(0, int(augment_copies))):
            scale_j = float(rng.uniform(0.92, 1.08))
            noise_j = rng.normal(0.0, 0.08, size=win.shape).astype(np.float32)
            aug = np.clip(win * scale_j + noise_j, 0.5, 120.0)
            aug[:, dead_mask] = 0.0
            if int(lbl) == empty_idx:
                shift = int(rng.integers(-4, 5))
                aug = np.roll(aug, shift=shift, axis=0)
            feats.append(extract_statistical_features(aug))
            ys.append(int(lbl))

    return np.stack(feats, axis=0), np.array(ys, dtype=np.int64)


def train_and_export(
    dataset_dir: Path,
    models_dir: Path,
    artifacts_dir: Path,
    seed: int = 42,
    extra_real_dir: Path | None = None,
    real_weight_copies: int = 6,
) -> dict:
    models_dir.mkdir(parents=True, exist_ok=True)
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    print(f"[T09 Training - Pure CPU] Loading CSV dataset from {dataset_dir}...")
    X_base, y_base = load_features_from_csv_dir(dataset_dir)
    X_train, X_test, y_train, y_test = train_test_split(
        X_base, y_base, test_size=0.20, random_state=seed, stratify=y_base
    )

    X_cv_all = X_base
    y_cv_all = y_base
    real_raw_windows = 0
    real_train_aug_windows = 0

    if extra_real_dir is not None and extra_real_dir.exists():
        all_real_present = all((extra_real_dir / f"{c.lower()}.csv").exists() for c in CLASS_NAMES)
        if all_real_present:
            real_wins, real_y = load_raw_windows_from_csv_dir(extra_real_dir)
            real_raw_windows = len(real_y)
            idx_all = np.arange(real_raw_windows)
            min_per_cls = int(np.min(np.bincount(real_y, minlength=len(CLASS_NAMES))))
            if min_per_cls >= 5:
                idx_tr, idx_te = train_test_split(
                    idx_all, test_size=0.20, random_state=seed, stratify=real_y
                )
            else:
                idx_tr, idx_te = idx_all, np.array([], dtype=np.int64)

            X_real_tr, y_real_tr = _augment_real_windows_train_only(
                [real_wins[i] for i in idx_tr],
                real_y[idx_tr],
                augment_copies=real_weight_copies,
                seed=seed + 7,
            )
            real_train_aug_windows = len(y_real_tr)
            X_train = np.vstack([X_train, X_real_tr])
            y_train = np.concatenate([y_train, y_real_tr])

            if len(idx_te) > 0:
                X_real_te = np.stack([extract_statistical_features(real_wins[i]) for i in idx_te], axis=0)
                y_real_te = real_y[idx_te]
                X_test = np.vstack([X_test, X_real_te])
                y_test = np.concatenate([y_test, y_real_te])

            X_real_unaug = np.stack([extract_statistical_features(w) for w in real_wins], axis=0)
            X_cv_all = np.vstack([X_base, X_real_unaug])
            y_cv_all = np.concatenate([y_base, real_y])
            print(
                f"  -> Blended {real_raw_windows} real-room windows "
                f"(train augmented={real_train_aug_windows}, test unaugmented={len(idx_te)}, zero leakage)"
            )

    print(
        f"  -> Dataset ready: train={len(y_train)}, test={len(y_test)} x {X_train.shape[1]} features "
        f"(4-stage AGC+Hampel+LPF)."
    )

    t0 = time.perf_counter()
    rf_model = RandomForestClassifier(
        n_estimators=220,
        max_depth=18,
        min_samples_leaf=1,
        max_features="sqrt",
        class_weight="balanced_subsample",
        random_state=seed,
        n_jobs=-1,
    )
    rf_model.fit(X_train, y_train)
    rf_train_sec = time.perf_counter() - t0

    y_pred_rf = rf_model.predict(X_test)
    rf_acc = float(accuracy_score(y_test, y_pred_rf))
    rf_macro_f1 = float(f1_score(y_test, y_pred_rf, average="macro"))
    rf_fall_f1 = float(f1_score(y_test == CLASS_TO_IDX["FALL"], y_pred_rf == CLASS_TO_IDX["FALL"]))

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    cv_scores = cross_val_score(
        RandomForestClassifier(
            n_estimators=160,
            max_depth=18,
            min_samples_leaf=1,
            max_features="sqrt",
            class_weight="balanced_subsample",
            random_state=seed,
            n_jobs=-1,
        ),
        X_cv_all,
        y_cv_all,
        cv=cv,
        scoring="f1_macro",
        n_jobs=-1,
    )
    rf_cv_macro_f1 = float(np.mean(cv_scores))

    rf_model.n_jobs = 1
    t_lat0 = time.perf_counter()
    n_bench = min(80, len(X_test))
    for i in range(n_bench):
        rf_model.predict_proba(X_test[i : i + 1])
    rf_infer_ms = (time.perf_counter() - t_lat0) * 1000.0 / max(1, n_bench)

    hgb_model = HistGradientBoostingClassifier(
        max_iter=180,
        max_depth=8,
        learning_rate=0.08,
        random_state=seed,
    )
    hgb_model.fit(X_train, y_train)
    y_pred_hgb = hgb_model.predict(X_test)
    hgb_acc = float(accuracy_score(y_test, y_pred_hgb))
    hgb_macro_f1 = float(f1_score(y_test, y_pred_hgb, average="macro"))

    mlp_model = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("mlp", MLPClassifier(hidden_layer_sizes=(48, 24), max_iter=400, random_state=seed)),
        ]
    )
    mlp_model.fit(X_train, y_train)
    y_pred_mlp = mlp_model.predict(X_test)
    mlp_acc = float(accuracy_score(y_test, y_pred_mlp))
    mlp_macro_f1 = float(f1_score(y_test, y_pred_mlp, average="macro"))

    model_path = models_dir / "fall_rf_model.joblib"
    bundle = {
        "model": rf_model,
        "model_name": f"RandomForestClassifier (scikit-learn CPU, {len(FEATURE_NAMES)} features)",
        "class_names": CLASS_NAMES,
        "feature_names": FEATURE_NAMES,
        "fs_hz": FS_CSI_HZ,
        "window_samples": WINDOW_SAMPLES,
        "test_accuracy": round(rf_acc, 4),
        "test_macro_f1": round(rf_macro_f1, 4),
        "cv5_macro_f1": round(rf_cv_macro_f1, 4),
        "real_blended_windows": int(real_raw_windows),
    }
    joblib.dump(bundle, model_path)

    cm = confusion_matrix(y_test, y_pred_rf)
    fig, ax = plt.subplots(figsize=(6.2, 5.2), dpi=130)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=CLASS_NAMES)
    disp.plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(
        f"Gateway AI (Random Forest CPU) Confusion Matrix\n"
        f"Acc={rf_acc*100:.2f}% | Macro F1={rf_macro_f1*100:.2f}% | 5-Fold CV={rf_cv_macro_f1*100:.2f}%"
    )
    fig.tight_layout()
    fig.savefig(artifacts_dir / "confusion_matrix.png")
    plt.close(fig)

    importances = rf_model.feature_importances_
    order = np.argsort(importances)
    fig2, ax2 = plt.subplots(figsize=(7.6, 5.8), dpi=130)
    ax2.barh([FEATURE_NAMES[i] for i in order], importances[order], color="#2563eb")
    ax2.set_title(f"Random Forest Feature Importance ({len(FEATURE_NAMES)} Denoised CSI Features)")
    ax2.set_xlabel("Importance")
    fig2.tight_layout()
    fig2.savefig(artifacts_dir / "feature_importance.png")
    plt.close(fig2)

    try:
        rel_model_path = model_path.resolve().relative_to(ROOT_DIR).as_posix()
    except ValueError:
        rel_model_path = model_path.as_posix()

    metrics = {
        "primary_model": bundle["model_name"],
        "model_path": rel_model_path,
        "total_windows": int(len(y_train) + len(y_test)),
        "real_blended_windows": int(real_raw_windows),
        "train_windows": int(len(y_train)),
        "test_windows": int(len(y_test)),
        "rf_accuracy": round(rf_acc, 4),
        "rf_macro_f1": round(rf_macro_f1, 4),
        "rf_fall_f1": round(rf_fall_f1, 4),
        "rf_cv5_macro_f1": round(rf_cv_macro_f1, 4),
        "rf_train_seconds": round(rf_train_sec, 3),
        "rf_single_infer_ms": round(rf_infer_ms, 3),
        "hgb_comparison_accuracy": round(hgb_acc, 4),
        "hgb_comparison_macro_f1": round(hgb_macro_f1, 4),
        "mlp_comparison_accuracy": round(mlp_acc, 4),
        "mlp_comparison_macro_f1": round(mlp_macro_f1, 4),
        "feature_importance": {
            name: round(float(val), 4) for name, val in zip(FEATURE_NAMES, importances)
        },
        "classification_report": classification_report(
            y_test, y_pred_rf, target_names=CLASS_NAMES, output_dict=True
        ),
    }
    (artifacts_dir / "gateway_ai_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    print(
        f"[T09 Training - Pure CPU] Done in {rf_train_sec:.2f}s! "
        f"RF Acc={rf_acc*100:.2f}%, Macro F1={rf_macro_f1*100:.2f}%, Fall F1={rf_fall_f1*100:.2f}%, "
        f"5-Fold CV={rf_cv_macro_f1*100:.2f}% | Infer={rf_infer_ms:.2f} ms/win | "
        f"HGB={hgb_acc*100:.2f}% | MLP={mlp_acc*100:.2f}% | Saved -> {rel_model_path}"
    )
    return metrics


if __name__ == "__main__":
    base = Path(__file__).parent
    parser = argparse.ArgumentParser(description="Train pure-CPU scikit-learn Gateway Fall Detection AI (T09)")
    parser.add_argument("--dataset-dir", type=Path, default=base / "dataset")
    parser.add_argument("--extra-real-dir", type=Path, default=None, help="Optional real room CSV folder to blend")
    parser.add_argument("--real-weight-copies", type=int, default=6, help="Train-only augmentation multiplier for real room CSVs")
    parser.add_argument("--models-dir", type=Path, default=base / "models")
    parser.add_argument("--artifacts-dir", type=Path, default=base / "artifacts")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    train_and_export(
        args.dataset_dir,
        args.models_dir,
        args.artifacts_dir,
        seed=args.seed,
        extra_real_dir=args.extra_real_dir,
        real_weight_copies=args.real_weight_copies,
    )
