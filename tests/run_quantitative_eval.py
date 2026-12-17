from __future__ import annotations

import json
import sys
import time
from pathlib import Path
import joblib
import numpy as np
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

ROOT_DIR = Path(__file__).resolve().parents[1]
for p in (ROOT_DIR / "ai_training", ROOT_DIR / "gateway"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from csi_data_generator import synthesize_csi_window
from csi_signal_features import CLASS_NAMES, extract_statistical_features

try:
    from gateway_ai import GatewayFallAI
except ImportError:
    class GatewayFallAI:
        def __init__(self, model_path: Path | None = None) -> None:
            path = Path(model_path or (ROOT_DIR / "ai_training" / "models" / "fall_rf_model.joblib"))
            bundle = joblib.load(path)
            self.model = bundle["model"]
            if hasattr(self.model, "n_jobs"):
                self.model.n_jobs = 1
            self.model_name = bundle.get("model_name", "RandomForestClassifier (scikit-learn CPU)")
            self.class_names = list(bundle.get("class_names", CLASS_NAMES))

        def predict_window(self, amps_40x52: np.ndarray) -> dict:
            t0 = time.perf_counter()
            feats = extract_statistical_features(amps_40x52).reshape(1, -1)
            probs = self.model.predict_proba(feats)[0]
            infer_ms = (time.perf_counter() - t0) * 1000.0
            pred_idx = int(np.argmax(probs))
            return {
                "state": self.class_names[pred_idx],
                "confidence": round(float(probs[pred_idx]), 4),
                "infer_ms": round(infer_ms, 2),
            }

try:
    from coreiot_sync import evaluate_coreiot_rulechain_logic
except ImportError:
    def evaluate_coreiot_rulechain_logic(telemetry: dict) -> dict:
        is_fall = (
            telemetry.get("csi_state") == "FALL"
            and float(telemetry.get("ai_conf", 0.0)) >= float(telemetry.get("fall_threshold", 0.80))
        )
        return {"alarm_type": "CRITICAL_FALL_EMERGENCY" if is_fall else "NORMAL"}


def run_evaluation(trials_per_condition: int = 50, seed: int = 202611) -> dict:
    rng = np.random.default_rng(seed)
    ai = GatewayFallAI()

    conditions = [
        ("LOS_1.0m", 1.0, False),
        ("LOS_2.0m", 2.0, False),
        ("LOS_3.0m", 3.0, False),
        ("NLOS_2.5m_Wall", 2.5, True),
    ]

    by_condition = {}
    all_true, all_pred = [], []
    latencies_ms = []

    for cond_name, dist_m, is_nlos in conditions:
        y_t, y_p = [], []
        for cls_idx, label in enumerate(CLASS_NAMES):
            for _ in range(trials_per_condition):
                win = synthesize_csi_window(label=label, rng=rng, distance_m=dist_m, nlos=is_nlos)
                out = ai.predict_window(win["amps_52"])
                y_t.append(cls_idx)
                y_p.append(CLASS_NAMES.index(out["state"]))
                latencies_ms.append(out["infer_ms"])

        by_condition[cond_name] = {
            "trials_total": len(y_t),
            "accuracy_pct": round(float(accuracy_score(y_t, y_p)) * 100, 2),
            "fall_f1_pct": round(float(f1_score(np.array(y_t) == 3, np.array(y_p) == 3)) * 100, 2),
        }
        all_true.extend(y_t)
        all_pred.extend(y_p)

    sit_fast_false_alarms = 0
    for _ in range(trials_per_condition):
        win = synthesize_csi_window(label="STATIONARY", rng=rng, distance_m=2.0, hard_negative="sit_fast")
        out = ai.predict_window(win["amps_52"])
        rc = evaluate_coreiot_rulechain_logic(
            {"csi_state": out["state"], "ai_conf": out["confidence"], "fall_threshold": 0.80}
        )
        if rc["alarm_type"] == "CRITICAL_FALL_EMERGENCY":
            sit_fast_false_alarms += 1

    y_true_arr = np.array(all_true)
    y_pred_arr = np.array(all_pred)
    summary = {
        "model": ai.model_name,
        "total_windows_evaluated": int(len(all_true)),
        "overall_accuracy_pct": round(float(accuracy_score(y_true_arr, y_pred_arr)) * 100, 2),
        "overall_fall_precision_pct": round(float(precision_score(y_true_arr == 3, y_pred_arr == 3)) * 100, 2),
        "overall_fall_recall_pct": round(float(recall_score(y_true_arr == 3, y_pred_arr == 3)) * 100, 2),
        "overall_fall_f1_pct": round(float(f1_score(y_true_arr == 3, y_pred_arr == 3)) * 100, 2),
        "by_distance": by_condition,
        "sit_fast_specificity_pct": round((1.0 - sit_fast_false_alarms / trials_per_condition) * 100, 2),
        "cpu_infer_mean_ms": round(float(np.mean(latencies_ms)), 3),
    }

    out_json = ROOT_DIR / "tests" / "quantitative_eval_results.json"
    out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[Quantitative Eval] Evaluated {len(all_true)} windows -> {out_json}")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return summary


if __name__ == "__main__":
    run_evaluation(trials_per_condition=50)
