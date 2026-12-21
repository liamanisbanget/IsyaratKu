"""Skrip perekam dataset 21 landmark tangan (63 fitur) untuk melatih model IsyaratKu.

Cara pakai:
    python scripts/collect_data.py
    # atau langsung dengan argumen:
    python scripts/collect_data.py --label "Halo" --samples 80

Kontrol saat jendela kamera terbuka:
    [SPASI] : Mulai / Jeda perekaman sampel
    [Q]     : Selesai & tutup jendela
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import cv2
import mediapipe as mp

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))
from core.detector import TWO_HAND_FEATURE_DIM, extract_hand_features  # noqa: E402

DEFAULT_DATASET = BASE_DIR / "data" / "dataset_landmarks.csv"


def ensure_csv_header(csv_path: Path) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    if csv_path.exists() and csv_path.stat().st_size > 0:
        return
    header = ["label"] + [f"f{i}" for i in range(TWO_HAND_FEATURE_DIM)]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow(header)


def count_existing_labels(csv_path: Path) -> dict[str, int]:
    counts: dict[str, int] = {}
    if not csv_path.exists():
        return counts
    with csv_path.open("r", newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        next(reader, None)  # lewati header
        for row in reader:
            if row:
                counts[row[0]] = counts.get(row[0], 0) + 1
    return counts


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Rekam sampel landmark tangan SIBI/BISINDO ke dataset CSV."
    )
    parser.add_argument("--label", type=str, default="", help="Nama huruf/kata isyarat (misal: Halo, A, B)")
    parser.add_argument("--samples", type=int, default=80, help="Jumlah sampel yang direkam (default: 80)")
    parser.add_argument("--camera", type=int, default=0, help="Indeks webcam (default: 0)")
    parser.add_argument("--output", type=Path, default=DEFAULT_DATASET, help="Lokasi file CSV output")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    csv_path: Path = args.output
    ensure_csv_header(csv_path)

    existing = count_existing_labels(csv_path)
    if existing:
        print("\nDataset saat ini berisi:")
        for lbl, cnt in sorted(existing.items()):
            print(f"  - {lbl}: {cnt} sampel")

    label = args.label.strip()
    if not label:
        label = input("\nMasukkan nama label isyarat (contoh: Halo, Terima Kasih, A, B): ").strip()
        if not label:
            print("Label tidak boleh kosong. Dibatalkan.")
            sys.exit(1)

    target_samples = max(10, args.samples)
    print(f"\nSiap merekam label '{label}' sebanyak {target_samples} sampel.")
    print("Tekan [SPASI] di jendela kamera untuk MULAI/JEDA, dan [Q] untuk keluar.\n")

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        print(f"Gagal membuka kamera indeks {args.camera}. Pastikan webcam tidak dipakai aplikasi lain.")
        sys.exit(1)

    mp_hands = mp.solutions.hands
    hands = mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=2,
        min_detection_confidence=0.6,
        min_tracking_confidence=0.6,
    )

    recording = False
    collected = 0
    last_capture_ts = 0.0
    capture_interval = 0.08  # jeda ~80ms antar sampel agar variasi posisi alami

    try:
        with csv_path.open("a", newline="", encoding="utf-8") as csv_file:
            writer = csv.writer(csv_file)

            while collected < target_samples:
                ok, raw_frame = cap.read()
                if not ok:
                    print("Gagal membaca frame dari webcam.")
                    break

                # PENTING: Ekstrak landmark dari frame ASLI (belum di-flip) agar
                # 100% cocok dengan frame yang dikirim canvas browser ke backend.
                rgb_raw = cv2.cvtColor(raw_frame, cv2.COLOR_BGR2RGB)
                results_raw = hands.process(rgb_raw)
                hand_detected = bool(results_raw.multi_hand_landmarks)

                if recording and hand_detected:
                    now = time.time()
                    if now - last_capture_ts >= capture_interval:
                        features = extract_hand_features(
                            results_raw.multi_hand_landmarks,
                            feature_dim=TWO_HAND_FEATURE_DIM,
                        )
                        writer.writerow([label] + [f"{v:.6f}" for v in features])
                        csv_file.flush()
                        collected += 1
                        last_capture_ts = now

                # Tampilan di layar dicerminkan (mirror) agar natural bagi pengguna
                display = cv2.flip(raw_frame, 1)
                h, w, _ = display.shape

                # Gambar titik landmark semua tangan pada frame tampilan (x dicerminkan 1 - x)
                if hand_detected:
                    for hand_lms in results_raw.multi_hand_landmarks:
                        for lm in hand_lms.landmark:
                            cx = int((1.0 - lm.x) * w)
                            cy = int(lm.y * h)
                            cv2.circle(display, (cx, cy), 4, (59, 130, 246), -1)
                        for conn in mp_hands.HAND_CONNECTIONS:
                            p1 = hand_lms.landmark[conn[0]]
                            p2 = hand_lms.landmark[conn[1]]
                            x1, y1 = int((1.0 - p1.x) * w), int(p1.y * h)
                            x2, y2 = int((1.0 - p2.x) * w), int(p2.y * h)
                            cv2.line(display, (x1, y1), (x2, y2), (139, 92, 246), 2)

                # Overlay header status
                cv2.rectangle(display, (0, 0), (w, 86), (15, 23, 42), -1)
                status_text = "MEREKAM..." if recording else "SIAGA (Tekan SPASI untuk rekam)"
                status_color = (16, 185, 129) if recording else (245, 158, 11)
                cv2.putText(
                    display,
                    f"Label: {label}  |  Terekam: {collected}/{target_samples}",
                    (16, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (255, 255, 255),
                    2,
                )
                cv2.putText(
                    display,
                    f"{status_text}  |  Tangan: {'Terdeteksi' if hand_detected else 'Tidak Ada'}",
                    (16, 62),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    status_color,
                    2,
                )

                # Progress bar
                bar_w = int((collected / target_samples) * w)
                cv2.rectangle(display, (0, 82), (bar_w, 86), (37, 99, 235), -1)

                cv2.imshow("IsyaratKu - Perekam Dataset Landmark", display)
                key = cv2.waitKey(1) & 0xFF
                if key == ord(" "):
                    recording = not recording
                elif key in (ord("q"), ord("Q"), 27):
                    break
    finally:
        hands.close()
        cap.release()
        cv2.destroyAllWindows()

    print(f"\nSelesai! {collected} sampel untuk label '{label}' disimpan ke: {csv_path}")
    print("Ulangi skrip ini untuk label lainnya, lalu jalankan: python scripts/train_model.py")


if __name__ == "__main__":
    main()
