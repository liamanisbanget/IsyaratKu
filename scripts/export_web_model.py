"""Ekspor pipeline StandardScaler + MLPClassifier dari models/isyarat_model.pkl
ke format JSON ringan (static/models/web_model.json) agar inferensi 100% nyata
dapat berjalan langsung di browser (Vercel) tanpa memerlukan server backend.
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PKL = BASE_DIR / "models" / "isyarat_model.pkl"
OUT_JSON = BASE_DIR / "static" / "models" / "web_model.json"


def _round_nested(arr: np.ndarray, decimals: int = 5) -> list:
    return np.round(arr.astype(np.float64), decimals).tolist()


def export_web_model() -> None:
    if not MODEL_PKL.exists():
        raise FileNotFoundError(f"Model tidak ditemukan: {MODEL_PKL}")

    model = joblib.load(MODEL_PKL)
    labels = [str(c) for c in model.classes_]

    mlp_pipeline = None
    if hasattr(model, "named_estimators_") and "mlp" in model.named_estimators_:
        mlp_pipeline = model.named_estimators_["mlp"]
    elif hasattr(model, "steps"):
        mlp_pipeline = model

    if mlp_pipeline is None:
        raise ValueError("Pipeline MLP tidak ditemukan di dalam isyarat_model.pkl.")

    scaler = mlp_pipeline.named_steps["scaler"]
    mlp = mlp_pipeline.named_steps["mlp"]

    payload = {
        "format": "isyaratku-mlp-v1",
        "feature_dim": int(scaler.mean_.shape[0]),
        "labels": labels,
        "scaler": {
            "mean": _round_nested(scaler.mean_, 6),
            "scale": _round_nested(scaler.scale_, 6),
        },
        "layers": [
            {
                "w": _round_nested(coef, 5),
                "b": _round_nested(intercept, 5),
                "activation": "relu" if idx < len(mlp.coefs_) - 1 else "softmax",
            }
            for idx, (coef, intercept) in enumerate(zip(mlp.coefs_, mlp.intercepts_))
        ],
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")

    # Verifikasi konsistensi prediksi antara sklearn MLP asli vs bobot JSON terekspor
    rng = np.random.default_rng(42)
    test_x = rng.normal(0.0, 0.5, size=(50, payload["feature_dim"])).astype(np.float32)
    sk_probs = mlp_pipeline.predict_proba(test_x)

    loaded = json.loads(OUT_JSON.read_text(encoding="utf-8"))
    x = (test_x - np.array(loaded["scaler"]["mean"])) / np.array(loaded["scaler"]["scale"])
    for layer in loaded["layers"]:
        x = x @ np.array(layer["w"]) + np.array(layer["b"])
        if layer["activation"] == "relu":
            x = np.maximum(0.0, x)
        elif layer["activation"] == "softmax":
            x = x - np.max(x, axis=1, keepdims=True)
            ex = np.exp(x)
            x = ex / np.sum(ex, axis=1, keepdims=True)

    max_diff = float(np.max(np.abs(sk_probs - x)))
    top1_match = float(np.mean(np.argmax(sk_probs, axis=1) == np.argmax(x, axis=1)) * 100.0)
    size_kb = OUT_JSON.stat().st_size / 1024.0
    print(f"[OK] Exported {OUT_JSON} ({size_kb:.1f} KB)")
    print(f"[OK] Classes: {len(labels)} | Feature dim: {payload['feature_dim']}")
    print(f"[OK] Verification: max_prob_diff={max_diff:.6f}, top1_match={top1_match:.1f}%")
    assert max_diff < 1e-3 and top1_match == 100.0, "Export precision mismatch!"


if __name__ == "__main__":
    export_web_model()
