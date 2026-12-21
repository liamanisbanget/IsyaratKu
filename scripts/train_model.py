"""Skrip pelatihan model klasifikasi SIBI/BISINDO berketahanan tinggi untuk IsyaratKu.

Peningkatan utama:
- Augmentasi geometris realistis pada data latih (rotasi 2D ±18°, skala anisotropik jari ±10%,
  dan noise kamera mikro) agar model jauh lebih toleran terhadap tangan orang baru & sudut webcam.
- Rekayasa fitur geometri jari (129 -> 179 fitur: +30 sudut sendi jari tahan rotasi & +20 jarak ujung jari).
- Model Ensemble Soft-Voting: Neural Network (MLPClassifier + StandardScaler) + ExtraTreesClassifier.

Cara pakai:
    python scripts/train_model.py
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier, VotingClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from core.detector import TWO_HAND_FEATURE_DIM, enrich_two_hand_features  # noqa: E402

DEFAULT_DATASET = BASE_DIR / "data" / "dataset_landmarks.csv"
DEFAULT_ROBOFLOW_CSV = BASE_DIR / "data" / "roboflow_landmarks.csv"
DEFAULT_DATASET_DIR = BASE_DIR / "dataset"
DEFAULT_MODEL_OUT = BASE_DIR / "models" / "isyarat_model.pkl"
DEFAULT_LABELS_OUT = BASE_DIR / "models" / "labels.json"
SETTINGS_FILE = BASE_DIR / "data" / "settings.json"


def _read_feature_csv(csv_path: Path) -> tuple[list[list[float]], list[str]]:
    feats_out: list[list[float]] = []
    labels_out: list[str] = []
    if not csv_path.exists():
        return feats_out, labels_out

    with csv_path.open("r", newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader, None)
        if not header or len(header) not in {64, 130}:
            return feats_out, labels_out
        expected_cols = len(header)
        for row_idx, row in enumerate(reader, start=2):
            if not row or len(row) != expected_cols:
                continue
            label = row[0].strip()
            if not label:
                continue
            try:
                feats = [float(v) for v in row[1:]]
            except ValueError:
                print(f"[PERINGATAN] Melewati baris {row_idx} pada {csv_path.name} karena nilai non-numerik.")
                continue
            labels_out.append(label)
            feats_out.append(feats)
    return feats_out, labels_out


def load_recorded_dataset_dir(dataset_dir: Path) -> tuple[list[list[float]], list[str]]:
    """Muat sampel 129-fitur dari seluruh folder label di `dataset/<label>/sample_*.json`."""
    feats_out: list[list[float]] = []
    labels_out: list[str] = []
    if not dataset_dir.exists():
        return feats_out, labels_out

    for json_file in sorted(dataset_dir.glob("*/*.json")):
        try:
            payload = json.loads(json_file.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(payload, dict):
            continue
        label = str(payload.get("label") or json_file.parent.name).strip()
        frames = payload.get("frames")
        if not label or not isinstance(frames, list):
            continue
        for fr in frames:
            if not isinstance(fr, dict):
                continue
            vec = fr.get("features_129")
            if isinstance(vec, list) and len(vec) == TWO_HAND_FEATURE_DIM:
                try:
                    feats_out.append([float(v) for v in vec])
                    labels_out.append(label)
                except (TypeError, ValueError):
                    continue
    return feats_out, labels_out


def load_dataset(
    csv_path: Path,
    dataset_dir: Path | None = DEFAULT_DATASET_DIR,
    include_base_csv: bool = True,
    roboflow_csv: Path | None = DEFAULT_ROBOFLOW_CSV,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Muat dataset gabungan dan tandai sumbernya ('video', 'roboflow', 'webcam')."""
    features_list: list[list[float]] = []
    labels_list: list[str] = []
    sources_list: list[str] = []

    if include_base_csv and csv_path.exists():
        v_feats, v_labels = _read_feature_csv(csv_path)
        features_list.extend(v_feats)
        labels_list.extend(v_labels)
        sources_list.extend(["video"] * len(v_labels))

    if include_base_csv and roboflow_csv is not None and roboflow_csv.exists():
        rf_feats, rf_labels = _read_feature_csv(roboflow_csv)
        if rf_feats and (not features_list or len(features_list[0]) == len(rf_feats[0])):
            features_list.extend(rf_feats)
            labels_list.extend(rf_labels)
            sources_list.extend(["roboflow"] * len(rf_labels))

    if dataset_dir is not None and dataset_dir.exists():
        rec_feats, rec_labels = load_recorded_dataset_dir(dataset_dir)
        if rec_feats and (not features_list or len(features_list[0]) == TWO_HAND_FEATURE_DIM):
            features_list.extend(rec_feats)
            labels_list.extend(rec_labels)
            sources_list.extend(["webcam"] * len(rec_labels))

    if not features_list:
        raise ValueError(
            "Dataset kosong. Rekam data terlebih dahulu lewat halaman Perekam Dataset atau scripts/record_dataset.py."
        )

    return (
        np.array(features_list, dtype=np.float32),
        np.array(labels_list),
        np.array(sources_list),
    )


def _perturb_two_hand_sample(
    sample: np.ndarray,
    rng: np.random.Generator,
    max_angle_deg: float = 18.0,
    scale_jitter: float = 0.10,
    xy_noise: float = 0.014,
    z_noise: float = 0.035,
) -> np.ndarray:
    """Buat variasi realistis rotasi 2D, skala bentuk jari, dan noise webcam pada 1 sampel 129-fitur."""
    aug = sample.copy()
    angle = math.radians(float(rng.uniform(-max_angle_deg, max_angle_deg)))
    cos_a, sin_a = math.cos(angle), math.sin(angle)
    sx = float(rng.uniform(1.0 - scale_jitter, 1.0 + scale_jitter))
    sy = float(rng.uniform(1.0 - scale_jitter, 1.0 + scale_jitter))

    for hand_offset in (0, 63):
        hand_slice = aug[hand_offset : hand_offset + 63]
        if not np.any(np.abs(hand_slice) > 1e-6):
            continue
        pts = hand_slice.reshape(21, 3)
        x = pts[:, 0] * sx
        y = pts[:, 1] * sy
        z = pts[:, 2]

        rx = x * cos_a - y * sin_a + rng.normal(0.0, xy_noise, 21)
        ry = x * sin_a + y * cos_a + rng.normal(0.0, xy_noise, 21)
        rz = z + rng.normal(0.0, z_noise, 21)

        # Jaga titik wrist (indeks 0) tetap di titik asal (0, 0, 0) & re-normalisasi skala
        rx[0], ry[0], rz[0] = 0.0, 0.0, 0.0
        dists = np.sqrt(rx * rx + ry * ry + rz * rz)
        max_d = float(np.max(dists))
        if max_d > 1e-6:
            rx /= max_d
            ry /= max_d
            rz /= max_d

        pts[:, 0], pts[:, 1], pts[:, 2] = rx, ry, rz
        aug[hand_offset : hand_offset + 63] = pts.reshape(-1)

    # Putar & beri sedikit variasi pada vektor relasi 2 tangan jika 2 tangan aktif
    if aug[126] > 0.5:
        dx = aug[127] * sx
        dy = aug[128] * sy
        aug[127] = dx * cos_a - dy * sin_a + float(rng.normal(0.0, 0.06))
        aug[128] = dx * sin_a + dy * cos_a + float(rng.normal(0.0, 0.06))

    return aug


def augment_dataset(
    X: np.ndarray,
    y: np.ndarray,
    copies: int = 5,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Perbanyak data latih dengan variasi geometris (hanya dipanggil pada X_train)."""
    if copies <= 0 or X.shape[1] != TWO_HAND_FEATURE_DIM:
        return X, y

    rng = np.random.default_rng(seed)
    aug_X = [X]
    aug_y = [y]

    for _ in range(copies):
        batch = np.vstack([_perturb_two_hand_sample(row, rng) for row in X])
        aug_X.append(batch.astype(np.float32))
        aug_y.append(y)

    return np.vstack(aug_X), np.concatenate(aug_y)


def apply_feature_engineering(X: np.ndarray) -> np.ndarray:
    """Perkaya 129 fitur menjadi 179 fitur (menambahkan sudut & jarak jari tahan rotasi)."""
    if X.shape[1] != TWO_HAND_FEATURE_DIM:
        return X
    enriched = [enrich_two_hand_features(row.tolist()) for row in X]
    return np.array(enriched, dtype=np.float32)


def update_settings_model_path(model_out: Path) -> None:
    """Selaraskan `model_path` di data/settings.json agar langsung menunjuk ke file model baru."""
    if not SETTINGS_FILE.exists():
        return
    try:
        data = json.loads(SETTINGS_FILE.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            data["model_path"] = f"models/{model_out.name}"
            SETTINGS_FILE.write_text(
                json.dumps(data, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
    except Exception:
        pass


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Latih model klasifikasi isyarat IsyaratKu (.pkl).")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET, help="Path file CSV dataset dasar")
    parser.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATASET_DIR, help="Folder rekaman dataset/<label>/")
    parser.add_argument(
        "--dataset-only",
        action="store_true",
        help="Latih HANYA dari folder dataset/ tanpa menggabungkan data/dataset_landmarks.csv",
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_MODEL_OUT, help="Path output model .pkl")
    parser.add_argument("--trees", type=int, default=220, help="Jumlah pohon ExtraTrees/RF (default: 220)")
    parser.add_argument("--augment-copies", type=int, default=5, help="Jumlah salinan augmentasi per sampel latih (default: 5)")
    parser.add_argument("--test-size", type=float, default=0.2, help="Proporsi data uji (default: 0.2)")
    parser.add_argument(
        "--no-update-settings",
        action="store_true",
        help="Jangan ubah model_path di data/settings.json",
    )
    return parser.parse_args()


def train_model_pipeline(
    dataset_csv: Path = DEFAULT_DATASET,
    dataset_dir: Path | None = DEFAULT_DATASET_DIR,
    include_base_csv: bool = True,
    output_path: Path = DEFAULT_MODEL_OUT,
    trees: int = 220,
    augment_copies: int = 5,
    test_size: float = 0.2,
    update_settings: bool = True,
    verbose: bool = True,
    roboflow_csv: Path | None = DEFAULT_ROBOFLOW_CSV,
) -> dict:
    """Jalankan pelatihan model lengkap dan kembalikan ringkasan metrik evaluasi."""
    X, y, sources = load_dataset(
        dataset_csv,
        dataset_dir=dataset_dir,
        include_base_csv=include_base_csv,
        roboflow_csv=roboflow_csv,
    )
    counts = Counter(y.tolist())
    src_counts = Counter(sources.tolist())

    if verbose:
        print("\n=== Ringkasan Dataset Gabungan ===")
        print(f"Total sampel : {len(y)} (dimensi awal: {X.shape[1]})")
        print(f"Sumber data  : {dict(src_counts)}")
        print(f"Jumlah kelas : {len(counts)}")
        for lbl, cnt in sorted(counts.items()):
            print(f"  - {lbl}: {cnt} sampel")

    if len(counts) < 2:
        raise ValueError("Minimal diperlukan 2 kelas/label berbeda untuk melatih model klasifikasi.")

    if min(counts.values()) < 5:
        raise ValueError("Setiap kelas minimal membutuhkan 5 sampel frame.")

    X_train_raw, X_test_raw, y_train_raw, y_test, src_train, src_test = train_test_split(
        X,
        y,
        sources,
        test_size=test_size,
        random_state=42,
        stratify=y,
    )

    use_enriched_ensemble = X.shape[1] == TWO_HAND_FEATURE_DIM and len(X_train_raw) >= 40
    if use_enriched_ensemble:
        # Seimbangkan bobot data non-video (Roboflow & rekaman webcam sendiri) agar
        # tidak tenggelam oleh jumlah frame dari 1 video tutorial.
        has_video = np.any(src_train == "video")
        if has_video and np.any(src_train != "video"):
            extra_mask = src_train != "video"
            X_train_balanced = np.vstack([X_train_raw, X_train_raw[extra_mask], X_train_raw[extra_mask]])
            y_train_balanced = np.concatenate([y_train_raw, y_train_raw[extra_mask], y_train_raw[extra_mask]])
        else:
            X_train_balanced, y_train_balanced = X_train_raw, y_train_raw

        if verbose:
            print(
                f"\nMenerapkan augmentasi geometris ({augment_copies}x rotasi ±18°, variasi skala jari & noise webcam)..."
            )
        X_train_aug, y_train = augment_dataset(X_train_balanced, y_train_balanced, copies=augment_copies)
        if verbose:
            print(f"Total sampel latih setelah penyeimbangan & augmentasi : {len(y_train)}")
            print("Menghitung fitur geometri jari tahan rotasi (129 -> 179 fitur)...")
        X_train = apply_feature_engineering(X_train_aug)
        X_test = apply_feature_engineering(X_test_raw)

        rng_stress = np.random.default_rng(123)
        X_test_stress_raw = np.vstack(
            [_perturb_two_hand_sample(row, rng_stress, max_angle_deg=15.0) for row in X_test_raw]
        ).astype(np.float32)
        X_test_stress = apply_feature_engineering(X_test_stress_raw)

        if verbose:
            print("Melatih Ensemble Model (MLP Neural Network + ExtraTreesClassifier)...")
        mlp_pipe = Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "mlp",
                    MLPClassifier(
                        hidden_layer_sizes=(256, 128),
                        activation="relu",
                        alpha=2e-3,
                        batch_size=min(128, max(16, len(X_train) // 8)),
                        learning_rate_init=1e-3,
                        max_iter=250,
                        early_stopping=len(X_train) >= 120,
                        n_iter_no_change=12,
                        random_state=42,
                    ),
                ),
            ]
        )
        et_clf = ExtraTreesClassifier(
            n_estimators=trees,
            max_depth=28,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1,
        )
        clf = VotingClassifier(
            estimators=[("mlp", mlp_pipe), ("et", et_clf)],
            voting="soft",
            weights=[2, 1],
        )
    else:
        X_train, y_train, X_test = X_train_raw, y_train_raw, X_test_raw
        X_test_stress = None
        if verbose:
            print(f"\nMelatih RandomForestClassifier ({trees} trees)...")
        clf = RandomForestClassifier(
            n_estimators=trees,
            random_state=42,
            n_jobs=-1,
        )

    clf.fit(X_train, y_train)

    y_pred = clf.predict(X_test)
    acc = float(accuracy_score(y_test, y_pred))
    stress_acc = float(accuracy_score(y_test, clf.predict(X_test_stress))) if X_test_stress is not None else None
    rf_mask = src_test == "roboflow"
    rf_acc = float(accuracy_score(y_test[rf_mask], y_pred[rf_mask])) if np.any(rf_mask) else None

    if verbose:
        print("\n=== Hasil Evaluasi ===")
        print(f"Akurasi Uji Gabungan           : {acc * 100:.2f}%")
        if rf_acc is not None:
            print(f"Akurasi Uji Khusus Roboflow    : {rf_acc * 100:.2f}% ({int(np.sum(rf_mask))} sampel)")
        if stress_acc is not None:
            print(f"Akurasi Uji Rotasi ±15°+Noise  : {stress_acc * 100:.2f}%")
        print("\nLaporan per Kelas (Uji Gabungan):")
        print(classification_report(y_test, y_pred, zero_division=0))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(clf, output_path, compress=3)

    labels = [str(c) for c in clf.classes_]
    labels_path = output_path.parent / DEFAULT_LABELS_OUT.name
    labels_path.write_text(json.dumps(labels, ensure_ascii=False, indent=2), encoding="utf-8")

    if update_settings:
        update_settings_model_path(output_path)

    if verbose:
        print(f"[SUKSES] Model disimpan ke  : {output_path}")
        print(f"[SUKSES] Labels disimpan ke : {labels_path}")
        print("\nLangkah selanjutnya:")
        print("  1. Restart server atau klik Simpan Pengaturan / Periksa Ulang di web.")
        print("  2. Buka http://localhost:8000 -> Penerjemah Isyarat -> Aktifkan Kamera.")

    return {
        "total_samples": int(len(y)),
        "sources": dict(src_counts),
        "num_classes": int(len(labels)),
        "labels": labels,
        "accuracy": round(acc, 4),
        "roboflow_accuracy": round(rf_acc, 4) if rf_acc is not None else None,
        "stress_accuracy": round(stress_acc, 4) if stress_acc is not None else None,
        "model_file": f"models/{output_path.name}",
    }


def main() -> None:
    args = parse_args()
    try:
        train_model_pipeline(
            dataset_csv=args.dataset,
            dataset_dir=args.dataset_dir,
            include_base_csv=not args.dataset_only,
            output_path=args.output,
            trees=args.trees,
            augment_copies=args.augment_copies,
            test_size=args.test_size,
            update_settings=not args.no_update_settings,
            verbose=True,
        )
    except ValueError as exc:
        print(f"\n[ERROR] {exc}")
        sys.exit(1)


if __name__ == "__main__":
    main()
