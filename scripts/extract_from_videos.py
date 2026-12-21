"""Ekstraktor dataset 2-tangan BISINDO (129 fitur) dari video ke data/dataset_landmarks.csv.

Mendukung:
1. Video panjang dengan peta segmen timestamp (`DEFAULT_BISINDO_SEGMENTS` untuk `video isyaratku.mp4`),
2. Otomatis menyertakan augmentasi mirror (horizontal flip) agar model mengenali baik pose asli
   maupun pose cermin saat pengguna meniru di depan webcam.

Cara pakai:
    python scripts/extract_from_videos.py
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import cv2
import mediapipe as mp

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from core.detector import TWO_HAND_FEATURE_DIM, extract_hand_features  # noqa: E402

DEFAULT_VIDEO = BASE_DIR / "data" / "videos" / "video isyaratku.mp4"
DEFAULT_OUTPUT = BASE_DIR / "data" / "dataset_landmarks.csv"

# Peta segmen pose FINAL (detik mulai, detik selesai) & jumlah tangan minimal
# untuk `data/videos/video isyaratku.mp4` (Tutorial Abjad BISINDO A-Z).
DEFAULT_BISINDO_SEGMENTS: dict[str, tuple[int, list[tuple[float, float]]]] = {
    "A": (2, [(32.0, 32.5), (37.2, 40.3)]),
    "B": (2, [(42.8, 43.5), (50.2, 53.3)]),
    "C": (1, [(55.8, 56.6), (61.0, 62.5)]),
    "D": (2, [(66.0, 67.5), (73.5, 75.4)]),
    "E": (1, [(77.8, 79.4), (84.0, 85.4)]),
    "F": (2, [(88.4, 90.4), (96.0, 98.3)]),
    "G": (2, [(101.2, 102.5), (108.0, 110.3)]),
    "H": (2, [(113.0, 114.6), (123.0, 125.4)]),
    "I": (1, [(129.0, 131.3), (135.0, 137.3)]),
    "J": (1, [(141.0, 142.3), (148.0, 150.4)]),
    "K": (2, [(154.0, 155.4), (162.0, 163.3), (166.0, 169.3)]),
    "L": (1, [(173.0, 175.4), (178.4, 180.4)]),
    "M": (2, [(184.0, 186.4), (191.0, 193.4)]),
    "N": (2, [(196.0, 197.4), (202.0, 203.4)]),
    "O": (1, [(206.0, 208.4), (212.0, 212.6), (214.0, 214.6)]),
    "P": (2, [(218.0, 221.3), (228.0, 230.4)]),
    "Q": (2, [(235.5, 236.4), (244.5, 248.3)]),
    "R": (1, [(250.2, 252.4), (256.4, 260.3)]),
    "S": (2, [(263.0, 264.4), (268.0, 271.4)]),
    "T": (2, [(275.0, 277.4), (281.5, 283.4)]),
    "U": (1, [(286.0, 288.4), (292.4, 294.4)]),
    "V": (1, [(298.0, 300.3), (302.2, 303.4)]),
    "W": (2, [(307.2, 308.4), (313.2, 315.4)]),
    "X": (2, [(318.0, 320.4), (324.0, 327.4)]),
    "Y": (2, [(331.0, 333.4), (340.0, 343.3)]),
    "Z": (2, [(346.0, 349.4)]),
}


def extract_dataset(
    video_path: Path,
    output_csv: Path,
    frame_step: int = 2,
    include_mirror: bool = True,
) -> dict[str, int]:
    if not video_path.exists():
        print(f"[ERROR] File video tidak ditemukan: {video_path}")
        sys.exit(1)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"[ERROR] Gagal membuka video: {video_path}")
        sys.exit(1)

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    mp_hands = mp.solutions.hands
    hands = mp_hands.Hands(
        static_image_mode=True,  # lebih akurat saat meloncat antar segmen video
        max_num_hands=2,
        min_detection_confidence=0.45,
    )

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    counts: dict[str, int] = {}

    try:
        with output_csv.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["label"] + [f"f{i}" for i in range(TWO_HAND_FEATURE_DIM)])

            for label, (expected_hands, ranges) in DEFAULT_BISINDO_SEGMENTS.items():
                label_count = 0
                for start_s, end_s in ranges:
                    start_f = int(start_s * fps)
                    end_f = int(end_s * fps)
                    cap.set(cv2.CAP_PROP_POS_FRAMES, start_f)

                    for f_idx in range(start_f, end_f + 1):
                        ok, frame = cap.read()
                        if not ok:
                            break
                        if (f_idx - start_f) % frame_step != 0:
                            continue

                        variants = [frame]
                        if include_mirror:
                            variants.append(cv2.flip(frame, 1))

                        for img in variants:
                            rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                            res = hands.process(rgb)
                            if not res.multi_hand_landmarks:
                                continue
                            # Untuk huruf 2 tangan, prioritaskan frame yang mendeteksi 2 tangan
                            # (dengan pengecualian jika tangan sangat bertumpuk seperti G/M/N/Q/Y/Z
                            # di mana kadang MediaPipe melihat 1 atau 2 tangan secara bergantian).
                            detected_n = len(res.multi_hand_landmarks)
                            if expected_hands == 1 and detected_n > 1:
                                continue

                            feats = extract_hand_features(
                                res.multi_hand_landmarks,
                                feature_dim=TWO_HAND_FEATURE_DIM,
                            )
                            writer.writerow([label] + [f"{v:.6f}" for v in feats])
                            label_count += 1

                counts[label] = label_count
                print(f"  [{label}] {label_count} sampel terekstrak")
    finally:
        hands.close()
        cap.release()

    return counts


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Ekstrak dataset BISINDO A-Z dari video.")
    parser.add_argument("--video", type=Path, default=DEFAULT_VIDEO, help="Path file video sumber")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="Path file CSV output")
    parser.add_argument("--step", type=int, default=2, help="Ambil setiap N frame (default: 2 -> ~30fps)")
    parser.add_argument("--no-mirror", action="store_true", help="Nonaktifkan augmentasi horizontal flip")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    print(f"Mengekstrak landmark tangan dari: {args.video}")
    counts = extract_dataset(
        video_path=args.video,
        output_csv=args.output,
        frame_step=max(1, args.step),
        include_mirror=not args.no_mirror,
    )
    total = sum(counts.values())
    print(f"\nSelesai! Total {total} sampel ({len(counts)} kelas) disimpan ke {args.output}")


if __name__ == "__main__":
    main()
