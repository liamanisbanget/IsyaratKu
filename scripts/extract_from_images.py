"""Ekstraktor landmark 2-tangan BISINDO (129 fitur) dari folder gambar (Roboflow / Kaggle).

Mendukung struktur folder:
    data/roboflow_bisindo/
      ├── train/<LABEL>/*.jpg
      ├── valid/<LABEL>/*.jpg
      └── test/<LABEL>/*.jpg
atau langsung:
    <input_dir>/<LABEL>/*.jpg

Fitur penting:
- Otomatis mencoba deteksi MediaPipe dengan border padding tambahan jika gambar close-up
  sehingga pergelangan tangan yang dekat tepi gambar tetap terdeteksi akurat.
- Menyertakan augmentasi mirror (horizontal flip) agar model mengenali baik versi asli
  maupun versi cermin di webcam.

Cara pakai:
    python scripts/extract_from_images.py
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections import Counter
from pathlib import Path

import cv2
import mediapipe as mp

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from core.detector import TWO_HAND_FEATURE_DIM, extract_hand_features  # noqa: E402

DEFAULT_INPUT_DIR = BASE_DIR / "data" / "roboflow_bisindo"
DEFAULT_OUTPUT_CSV = BASE_DIR / "data" / "roboflow_landmarks.csv"
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def collect_labeled_images(input_dir: Path) -> list[tuple[str, Path]]:
    """Kumpulkan pasangan (label, path_gambar) dari struktur train/valid/test atau flat folder."""
    pairs: list[tuple[str, Path]] = []
    split_dirs = [input_dir / s for s in ("train", "valid", "val", "test") if (input_dir / s).is_dir()]
    roots = split_dirs if split_dirs else [input_dir]

    for root in roots:
        for label_dir in sorted(root.iterdir()):
            if not label_dir.is_dir():
                continue
            label = label_dir.name.strip()
            if not label or label.startswith("."):
                continue
            for img_path in sorted(label_dir.iterdir()):
                if img_path.is_file() and img_path.suffix.lower() in IMAGE_EXTS:
                    pairs.append((label, img_path))
    return pairs


def detect_with_padding_fallback(hands, img_bgr):
    """Deteksi MediaPipe Hands dengan fallback padding 25% untuk gambar close-up."""
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    res = hands.process(rgb)
    if res.multi_hand_landmarks:
        return res

    # Fallback: tambahkan padding tepi + perbesar sedikit agar tangan close-up terdeteksi
    h, w = img_bgr.shape[:2]
    pad_y, pad_x = max(24, int(h * 0.25)), max(24, int(w * 0.25))
    padded = cv2.copyMakeBorder(img_bgr, pad_y, pad_y, pad_x, pad_x, cv2.BORDER_REPLICATE)
    if max(padded.shape[:2]) < 400:
        padded = cv2.resize(padded, (480, 480), interpolation=cv2.INTER_CUBIC)
    rgb_pad = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
    return hands.process(rgb_pad)


def extract_from_folder(
    input_dir: Path,
    output_csv: Path,
    include_mirror: bool = True,
) -> tuple[int, int, Counter]:
    pairs = collect_labeled_images(input_dir)
    if not pairs:
        print(f"[ERROR] Tidak ada gambar ditemukan di: {input_dir}")
        sys.exit(1)

    mp_hands = mp.solutions.hands
    hands = mp_hands.Hands(
        static_image_mode=True,
        max_num_hands=2,
        min_detection_confidence=0.30,
    )

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    detected_imgs = 0
    total_rows = 0
    counts: Counter = Counter()

    try:
        with output_csv.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["label"] + [f"f{i}" for i in range(TWO_HAND_FEATURE_DIM)])

            for label, img_path in pairs:
                img = cv2.imread(str(img_path))
                if img is None:
                    continue

                variants = [img]
                if include_mirror:
                    variants.append(cv2.flip(img, 1))

                img_had_detection = False
                for var in variants:
                    res = detect_with_padding_fallback(hands, var)
                    if not res.multi_hand_landmarks:
                        continue
                    feats = extract_hand_features(
                        res.multi_hand_landmarks,
                        feature_dim=TWO_HAND_FEATURE_DIM,
                    )
                    writer.writerow([label] + [f"{v:.6f}" for v in feats])
                    counts[label] += 1
                    total_rows += 1
                    img_had_detection = True

                if img_had_detection:
                    detected_imgs += 1
    finally:
        hands.close()

    return len(pairs), detected_imgs, counts


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Ekstrak landmark MediaPipe dari dataset gambar Roboflow.")
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT_DIR, help="Folder dataset gambar")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_CSV, help="Path file CSV output")
    parser.add_argument("--no-mirror", action="store_true", help="Nonaktifkan augmentasi horizontal flip")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    print(f"Mengekstrak landmark tangan dari gambar di: {args.input_dir}")
    total_imgs, detected_imgs, counts = extract_from_folder(
        input_dir=args.input_dir,
        output_csv=args.output,
        include_mirror=not args.no_mirror,
    )
    print(f"\nGambar terproses  : {total_imgs}")
    print(f"Tangan terdeteksi : {detected_imgs}/{total_imgs} ({(detected_imgs / max(1, total_imgs)) * 100:.1f}%)")
    print(f"Total baris CSV   : {sum(counts.values())} ({len(counts)} kelas)")
    for lbl, cnt in sorted(counts.items()):
        print(f"  [{lbl}] {cnt} sampel")
    print(f"\nTersimpan ke: {args.output}")


if __name__ == "__main__":
    main()
