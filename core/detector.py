"""Wrapper MediaPipe Hands & loader model klasifikasi SIBI/BISINDO.

PENTING (Aturan Anti-Fake Detection):
Modul ini TIDAK PERNAH menghasilkan prediksi palsu atau acak.
Jika file model terlatih (.h5, .keras, .pkl, .joblib, .tflite) belum tersedia di
direktori `models/`, sistem akan secara eksplisit mengembalikan status
`model_not_loaded`.
"""

from __future__ import annotations

import base64
import json
import logging
import pickle
import threading
from pathlib import Path
from typing import Any

logger = logging.getLogger("isyaratku.detector")

SUPPORTED_EXTENSIONS = (".h5", ".keras", ".pkl", ".joblib", ".tflite")
MAX_FRAME_B64_LENGTH = 1_500_000  # ~1.1 MB gambar terenkode base64
SINGLE_HAND_FEATURE_DIM = 63
TWO_HAND_FEATURE_DIM = 129  # 63 (tangan 1) + 63 (tangan 2) + 3 (relasi 2 tangan)
ENRICHED_FEATURE_DIM = 179  # 129 dasar + 25 geometri tangan 1 + 25 geometri tangan 2

# Triplet sendi untuk menghitung sudut tekukan (cos theta) pada 5 jari (15 sudut per tangan)
_FINGER_ANGLE_TRIPLETS = (
    (0, 1, 2), (1, 2, 3), (2, 3, 4),       # Ibu jari
    (0, 5, 6), (5, 6, 7), (6, 7, 8),       # Telunjuk
    (0, 9, 10), (9, 10, 11), (10, 11, 12), # Jari tengah
    (0, 13, 14), (13, 14, 15), (14, 15, 16), # Jari manis
    (0, 17, 18), (17, 18, 19), (18, 19, 20), # Kelingking
)

# Pasangan ujung jari penting untuk jarak relatif (10 jarak per tangan)
_FINGER_DIST_PAIRS = (
    (0, 4), (0, 8), (0, 12), (0, 16), (0, 20),  # Wrist ke 5 ujung jari
    (4, 8), (4, 12), (4, 16), (4, 20), (8, 12), # Jarak jempol-ujung jari & telunjuk-tengah
)


def _hand_geometry_features(hand_63: list[float]) -> list[float]:
    """Hitung 25 fitur geometri (15 sudut sendi + 10 jarak ujung jari) yang tahan rotasi & ukuran tangan."""
    if not any(abs(v) > 1e-7 for v in hand_63):
        return [0.0] * 25

    pts = [(hand_63[i * 3], hand_63[i * 3 + 1], hand_63[i * 3 + 2]) for i in range(21)]
    out: list[float] = []

    # 15 cosinus sudut antar segmen jari (rentang [-1, 1], 100% rotation-invariant)
    for a, b, c in _FINGER_ANGLE_TRIPLETS:
        v1x, v1y, v1z = pts[a][0] - pts[b][0], pts[a][1] - pts[b][1], pts[a][2] - pts[b][2]
        v2x, v2y, v2z = pts[c][0] - pts[b][0], pts[c][1] - pts[b][1], pts[c][2] - pts[b][2]
        n1 = (v1x * v1x + v1y * v1y + v1z * v1z) ** 0.5
        n2 = (v2x * v2x + v2y * v2y + v2z * v2z) ** 0.5
        if n1 < 1e-6 or n2 < 1e-6:
            out.append(0.0)
        else:
            cos_val = (v1x * v2x + v1y * v2y + v1z * v2z) / (n1 * n2)
            out.append(max(-1.0, min(1.0, cos_val)))

    # 10 jarak Euclidean 2D (x, y) antar titik kunci (tahan noise sumbu z webcam)
    for a, b in _FINGER_DIST_PAIRS:
        dx = pts[a][0] - pts[b][0]
        dy = pts[a][1] - pts[b][1]
        out.append((dx * dx + dy * dy) ** 0.5)

    return out


def enrich_two_hand_features(base_129: list[float]) -> list[float]:
    """Perkaya vektor 129 fitur menjadi 179 fitur (+50 fitur geometri jari tahan rotasi)."""
    h1_geo = _hand_geometry_features(base_129[:63])
    h2_geo = _hand_geometry_features(base_129[63:126])
    return list(base_129) + h1_geo + h2_geo


def _normalize_single_hand(hand_landmarks: Any) -> tuple[list[float], float]:
    """Ekstrak 63 fitur (x, y, z) ternormalisasi posisi wrist dan skala ukuran tangan."""
    wrist = hand_landmarks.landmark[0]
    raw_deltas: list[tuple[float, float, float]] = []
    max_dist = 1e-6
    for lm in hand_landmarks.landmark:
        dx = lm.x - wrist.x
        dy = lm.y - wrist.y
        dz = lm.z - wrist.z
        dist = (dx * dx + dy * dy + dz * dz) ** 0.5
        if dist > max_dist:
            max_dist = dist
        raw_deltas.append((dx, dy, dz))

    coords: list[float] = []
    for dx, dy, dz in raw_deltas:
        coords.extend([dx / max_dist, dy / max_dist, dz / max_dist])
    return coords, max_dist


def extract_hand_features(multi_hand_landmarks: Any, feature_dim: int = TWO_HAND_FEATURE_DIM) -> list[float]:
    """Ekstrak fitur landmark konsisten untuk 1 tangan (63) atau 2 tangan BISINDO (129).

    Pengurutan tangan dilakukan berdasarkan `wrist.x` (kiri -> kanan) agar deterministik.
    """
    ordered = sorted(multi_hand_landmarks, key=lambda h: h.landmark[0].x)

    if feature_dim == SINGLE_HAND_FEATURE_DIM:
        first_hand = ordered[0]
        wrist = first_hand.landmark[0]
        coords: list[float] = []
        for lm in first_hand.landmark:
            coords.extend([lm.x - wrist.x, lm.y - wrist.y, lm.z - wrist.z])
        return coords

    hand1_feats, scale1 = _normalize_single_hand(ordered[0])
    if len(ordered) >= 2:
        hand2_feats, scale2 = _normalize_single_hand(ordered[1])
        avg_scale = max((scale1 + scale2) * 0.5, 1e-6)
        w1 = ordered[0].landmark[0]
        w2 = ordered[1].landmark[0]
        relation = [
            1.0,
            (w2.x - w1.x) / avg_scale,
            (w2.y - w1.y) / avg_scale,
        ]
    else:
        hand2_feats = [0.0] * SINGLE_HAND_FEATURE_DIM
        relation = [0.0, 0.0, 0.0]

    return hand1_feats + hand2_feats + relation

WAITING_MODEL_MESSAGE = (
    "Kamera Aktif — Menunggu Integrasi Model Computer Vision. "
    "Hubungkan model klasifikasi SIBI/BISINDO pada backend Python (models/) "
    "untuk memulai deteksi otomatis."
)

try:
    import numpy as np
except ImportError:  # pragma: no cover
    np = None  # type: ignore[assignment]

try:
    import cv2
except ImportError:  # pragma: no cover
    cv2 = None  # type: ignore[assignment]

try:
    import mediapipe as mp
except ImportError:  # pragma: no cover
    mp = None  # type: ignore[assignment]


class SignLanguageDetector:
    """Ekstraktor landmark tangan MediaPipe & antarmuka inferensi model klasifikasi."""

    def __init__(
        self,
        models_dir: str | Path = "models",
        preferred_model_path: str | None = None,
    ) -> None:
        self.models_dir = Path(models_dir)
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self._models_root = self.models_dir.resolve()
        self.display_models_dir = f"{self.models_dir.name}/"
        self.preferred_model_path = preferred_model_path
        self._inference_lock = threading.Lock()

        self.model: Any = None
        self.model_type: str | None = None
        self.model_file: str | None = None
        self.model_loaded: bool = False
        self.model_error: str | None = None
        self.labels: list[str] = []

        self._hands: Any = None
        self.mediapipe_ready: bool = False
        self.opencv_ready: bool = cv2 is not None and np is not None

        self._init_mediapipe()
        self.load_model(preferred_model_path)

    def _init_mediapipe(self) -> None:
        """Inisialisasi MediaPipe Hands secara aman apabila paket tersedia."""
        if mp is None:
            logger.info("MediaPipe tidak terpasang; ekstraksi landmark dinonaktifkan.")
            return
        try:
            solutions = getattr(mp, "solutions", None)
            if solutions is not None and hasattr(solutions, "hands"):
                self._hands = solutions.hands.Hands(
                    static_image_mode=False,
                    max_num_hands=2,
                    min_detection_confidence=0.35,
                    min_tracking_confidence=0.35,
                )
                self.mediapipe_ready = True
                logger.info("MediaPipe Hands berhasil diinisialisasi.")
            else:
                logger.warning(
                    "MediaPipe terpasang, namun API `mp.solutions.hands` tidak tersedia pada versi ini."
                )
        except Exception as exc:
            logger.warning("Gagal menginisialisasi MediaPipe Hands: %s", exc)
            self._hands = None
            self.mediapipe_ready = False

    def _load_labels(self) -> list[str]:
        """Muat daftar label dari models/labels.json atau models/labels.txt jika ada."""
        json_labels = self.models_dir / "labels.json"
        if json_labels.exists():
            try:
                data = json.loads(json_labels.read_text(encoding="utf-8"))
                if isinstance(data, list):
                    return [str(x) for x in data]
                if isinstance(data, dict):
                    return [str(v) for _, v in sorted(data.items(), key=lambda kv: int(kv[0]))]
            except Exception as exc:
                logger.warning("Gagal membaca labels.json: %s", exc)

        txt_labels = self.models_dir / "labels.txt"
        if txt_labels.exists():
            try:
                return [
                    line.strip()
                    for line in txt_labels.read_text(encoding="utf-8").splitlines()
                    if line.strip()
                ]
            except Exception as exc:
                logger.warning("Gagal membaca labels.txt: %s", exc)

        return []

    def _is_within_models_dir(self, path: Path) -> bool:
        """Pastikan file model berada di dalam direktori models/ (mencegah path traversal)."""
        try:
            resolved = path.resolve()
            return resolved.is_relative_to(self._models_root)
        except OSError:
            return False

    def _discover_model_file(self, preferred_path: str | None = None) -> Path | None:
        """Cari file model valid secara aman hanya di dalam direktori models/."""
        if preferred_path:
            raw_candidate = Path(preferred_path)
            candidates = [
                self._models_root / raw_candidate.name,
                (self._models_root.parent / raw_candidate),
            ]
            for candidate in candidates:
                if (
                    self._is_within_models_dir(candidate)
                    and candidate.is_file()
                    and candidate.suffix.lower() in SUPPORTED_EXTENSIONS
                ):
                    return candidate.resolve()

        for ext in SUPPORTED_EXTENSIONS:
            matches = sorted(self._models_root.glob(f"*{ext}"))
            if matches:
                return matches[0].resolve()
        return None

    def load_model(self, preferred_path: str | None = None) -> dict[str, Any]:
        """Muat model klasifikasi dari disk jika tersedia; reset bersih jika belum ada."""
        with self._inference_lock:
            self.preferred_model_path = preferred_path
            self.model = None
            self.model_type = None
            self.model_file = None
            self.model_loaded = False
            self.model_error = None
            self.labels = self._load_labels()

            model_path = self._discover_model_file(preferred_path)
            if model_path is None:
                return self.get_status()

            suffix = model_path.suffix.lower()
            try:
                if suffix in {".pkl", ".joblib"}:
                    try:
                        import joblib

                        self.model = joblib.load(model_path)
                    except ImportError:
                        with model_path.open("rb") as f:
                            self.model = pickle.load(f)
                    self.model_type = "sklearn"
                    if not self.labels and hasattr(self.model, "classes_"):
                        self.labels = [str(c) for c in self.model.classes_]

                elif suffix in {".h5", ".keras"}:
                    try:
                        from tensorflow.keras.models import load_model as keras_load_model
                    except ImportError:
                        from keras.models import load_model as keras_load_model  # type: ignore[no-redef]
                    self.model = keras_load_model(str(model_path))
                    self.model_type = "keras"

                elif suffix == ".tflite":
                    try:
                        from tflite_runtime.interpreter import Interpreter  # type: ignore[import-not-found]
                    except ImportError:
                        from tensorflow.lite import Interpreter  # type: ignore[no-redef]
                    interpreter = Interpreter(model_path=str(model_path))
                    interpreter.allocate_tensors()
                    self.model = interpreter
                    self.model_type = "tflite"

                rel_name = model_path.relative_to(self._models_root).as_posix()
                self.model_file = f"{self.display_models_dir}{rel_name}"
                self.model_loaded = True
                logger.info("Model CV berhasil dimuat: %s (%s)", self.model_file, self.model_type)
            except Exception as exc:
                self.model = None
                self.model_type = None
                self.model_loaded = False
                self.model_error = f"Gagal memuat model {model_path.name}: {exc}"
                logger.error(self.model_error)

            return self.get_status()

    def get_status(self) -> dict[str, Any]:
        """Kembalikan status kesehatan dan kesiapan integrasi model CV."""
        if self.model_loaded:
            message = f"Model CV aktif ({Path(self.model_file).name})" if self.model_file else "Model CV siap"
        elif self.model_error:
            message = self.model_error
        else:
            message = "Menunggu integrasi model CV"

        return {
            "status": "online",
            "model_loaded": self.model_loaded,
            "model_path": self.display_models_dir,
            "model_file": self.model_file,
            "model_type": self.model_type,
            "labels": list(self.labels),
            "mediapipe_ready": self.mediapipe_ready,
            "opencv_ready": self.opencv_ready,
            "supported_formats": list(SUPPORTED_EXTENSIONS),
            "message": message,
        }

    def _decode_frame(self, frame_b64: str) -> Any | None:
        """Decode string gambar base64 menjadi array BGR OpenCV."""
        if not self.opencv_ready or not frame_b64 or len(frame_b64) > MAX_FRAME_B64_LENGTH:
            return None
        try:
            payload = frame_b64.split(",", 1)[1] if "," in frame_b64 else frame_b64
            raw_bytes = base64.b64decode(payload)
            arr = np.frombuffer(raw_bytes, dtype=np.uint8)
            frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            return frame
        except Exception:
            return None

    def _expected_feature_dim(self) -> int:
        """Deteksi otomatis dimensi input model (179 enriched, 129 dua tangan, atau 63 satu tangan)."""
        valid_dims = {SINGLE_HAND_FEATURE_DIM, TWO_HAND_FEATURE_DIM, ENRICHED_FEATURE_DIM}
        if self.model is not None:
            n_in = getattr(self.model, "n_features_in_", None)
            if isinstance(n_in, (int, np.integer)) and int(n_in) in valid_dims:
                return int(n_in)
            if self.model_type == "keras" and hasattr(self.model, "input_shape"):
                shape = self.model.input_shape
                if isinstance(shape, tuple) and len(shape) >= 2 and shape[-1] in valid_dims:
                    return int(shape[-1])
        return ENRICHED_FEATURE_DIM

    def _extract_hand_landmarks(
        self, frame_bgr: Any
    ) -> tuple[bool, int, Any | None, list[list[list[float]]]]:
        """Ekstrak fitur landmark tangan & koordinat 2D untuk overlay sensor visual."""
        if not self.mediapipe_ready or self._hands is None or frame_bgr is None or cv2 is None or np is None:
            return False, 0, None, []

        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        results = self._hands.process(frame_rgb)
        if not results.multi_hand_landmarks:
            return False, 0, None, []

        hand_count = len(results.multi_hand_landmarks)
        feat_dim = self._expected_feature_dim()
        if feat_dim == ENRICHED_FEATURE_DIM:
            base_129 = extract_hand_features(results.multi_hand_landmarks, feature_dim=TWO_HAND_FEATURE_DIM)
            coords = enrich_two_hand_features(base_129)
        else:
            coords = extract_hand_features(results.multi_hand_landmarks, feature_dim=feat_dim)
        features = np.array(coords, dtype=np.float32).reshape(1, -1)

        overlay_hands: list[list[list[float]]] = []
        for hand_lms in results.multi_hand_landmarks:
            overlay_hands.append(
                [[round(lm.x, 4), round(lm.y, 4)] for lm in hand_lms.landmark]
            )

        return True, hand_count, features, overlay_hands

    def _predict(self, features: Any) -> tuple[str | None, float]:
        """Jalankan inferensi nyata menggunakan model yang sudah dimuat."""
        if not self.model_loaded or self.model is None or features is None or np is None:
            return None, 0.0

        if self.model_type == "sklearn":
            if hasattr(self.model, "predict_proba"):
                probs = self.model.predict_proba(features)[0]
                best_idx = int(np.argmax(probs))
                confidence = float(probs[best_idx])
                label = (
                    self.labels[best_idx]
                    if best_idx < len(self.labels)
                    else str(best_idx)
                )
                return label, confidence
            pred = self.model.predict(features)[0]
            return str(pred), 1.0

        if self.model_type == "keras":
            probs = self.model.predict(features, verbose=0)[0]
            best_idx = int(np.argmax(probs))
            confidence = float(probs[best_idx])
            label = (
                self.labels[best_idx]
                if best_idx < len(self.labels)
                else str(best_idx)
            )
            return label, confidence

        if self.model_type == "tflite":
            input_details = self.model.get_input_details()
            output_details = self.model.get_output_details()
            input_data = features.astype(input_details[0]["dtype"])
            self.model.set_tensor(input_details[0]["index"], input_data)
            self.model.invoke()
            probs = self.model.get_tensor(output_details[0]["index"])[0]
            best_idx = int(np.argmax(probs))
            confidence = float(probs[best_idx])
            label = (
                self.labels[best_idx]
                if best_idx < len(self.labels)
                else str(best_idx)
            )
            return label, confidence

        return None, 0.0

    def process_frame(
        self,
        frame_b64: str,
        mode: str = "BISINDO",
        confidence_threshold: float = 0.75,
    ) -> dict[str, Any]:
        """Proses satu frame base64 dari webcam browser.

        Mengembalikan status jujur (`model_not_loaded`, `no_hand_detected`, `low_confidence`,
        atau `detected`) tanpa pernah mensimulasikan hasil terjemahan palsu.
        """
        normalized_mode = mode.upper() if mode.upper() in {"BISINDO", "SIBI"} else "BISINDO"
        frame = self._decode_frame(frame_b64)

        with self._inference_lock:
            hands_detected, hand_count, features, overlay_hands = self._extract_hand_landmarks(frame)

            # Aturan ketat: jangan pernah mengeluarkan prediksi palsu saat model belum dimuat.
            if not self.model_loaded:
                return {
                    "status": "model_not_loaded",
                    "model_loaded": False,
                    "prediction": None,
                    "confidence": 0.0,
                    "hands_detected": hands_detected,
                    "hand_count": hand_count,
                    "landmarks": overlay_hands,
                    "mediapipe_ready": self.mediapipe_ready,
                    "mode": normalized_mode,
                    "message": WAITING_MODEL_MESSAGE,
                }

            if not hands_detected or features is None:
                return {
                    "status": "no_hand_detected",
                    "model_loaded": True,
                    "prediction": None,
                    "confidence": 0.0,
                    "hands_detected": False,
                    "hand_count": 0,
                    "landmarks": [],
                    "mediapipe_ready": self.mediapipe_ready,
                    "mode": normalized_mode,
                    "message": "Arahkan tangan Anda ke area kamera untuk mendeteksi isyarat.",
                }

            try:
                label, confidence = self._predict(features)
            except Exception as exc:
                logger.error("Kesalahan saat inferensi model: %s", exc)
                return {
                    "status": "inference_error",
                    "model_loaded": True,
                    "prediction": None,
                    "confidence": 0.0,
                    "hands_detected": hands_detected,
                    "hand_count": hand_count,
                    "landmarks": overlay_hands,
                    "mediapipe_ready": self.mediapipe_ready,
                    "mode": normalized_mode,
                    "message": f"Gagal menjalankan inferensi model: {exc}",
                }

        if label is None or confidence < confidence_threshold:
            return {
                "status": "low_confidence",
                "model_loaded": True,
                "prediction": None,
                "top_prediction": label,
                "confidence": round(confidence, 4),
                "hands_detected": hands_detected,
                "hand_count": hand_count,
                "landmarks": overlay_hands,
                "mediapipe_ready": self.mediapipe_ready,
                "mode": normalized_mode,
                "message": "Gerakan terdeteksi namun tingkat kepercayaan di bawah ambang batas.",
            }

        return {
            "status": "detected",
            "model_loaded": True,
            "prediction": label,
            "top_prediction": label,
            "confidence": round(confidence, 4),
            "hands_detected": hands_detected,
            "hand_count": hand_count,
            "landmarks": overlay_hands,
            "mediapipe_ready": self.mediapipe_ready,
            "mode": normalized_mode,
            "message": f"Terdeteksi ({normalized_mode}): {label}",
        }

    def extract_frame_for_dataset(self, frame_b64: str) -> dict[str, Any]:
        """Ekstrak 21 koordinat mentah (x, y, z), overlay 2D, dan 129 fitur untuk perekaman dataset."""
        frame = self._decode_frame(frame_b64)
        if not self.mediapipe_ready or self._hands is None or frame is None or cv2 is None:
            return {
                "hands_detected": False,
                "hand_count": 0,
                "landmarks": [],
                "hands_xyz": [],
                "features_129": [],
            }

        with self._inference_lock:
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = self._hands.process(frame_rgb)
            if not results.multi_hand_landmarks:
                return {
                    "hands_detected": False,
                    "hand_count": 0,
                    "landmarks": [],
                    "hands_xyz": [],
                    "features_129": [],
                }

            ordered = sorted(results.multi_hand_landmarks, key=lambda h: h.landmark[0].x)
            overlay_hands = [
                [[round(lm.x, 4), round(lm.y, 4)] for lm in hand_lms.landmark]
                for hand_lms in ordered[:2]
            ]
            hands_xyz = [
                [
                    {
                        "id": idx,
                        "x": round(float(lm.x), 6),
                        "y": round(float(lm.y), 6),
                        "z": round(float(lm.z), 6),
                    }
                    for idx, lm in enumerate(hand_lms.landmark)
                ]
                for hand_lms in ordered[:2]
            ]
            features_129 = [
                round(float(v), 6)
                for v in extract_hand_features(ordered, feature_dim=TWO_HAND_FEATURE_DIM)
            ]

        return {
            "hands_detected": True,
            "hand_count": len(hands_xyz),
            "landmarks": overlay_hands,
            "hands_xyz": hands_xyz,
            "features_129": features_129,
        }

    def close(self) -> None:
        """Bebaskan resource MediaPipe saat aplikasi berhenti."""
        with self._inference_lock:
            if self._hands is not None:
                try:
                    self._hands.close()
                except Exception:
                    pass
                self._hands = None
