"""Skrip perekam dataset gerakan tangan (30 frame per gerakan) berbasis OpenCV & MediaPipe Hands.

Fitur:
- Membuka webcam dan mendeteksi 21 titik koordinat tangan (mendukung 1 & 2 tangan).
- Menyediakan input nama label/kata isyarat (contoh: 'Halo', 'Terima Kasih', 'Tolong').
- Merekam tepat 30 frame per gerakan saat tombol rekam ditekan ([SPASI] atau [R]).
- Mengekstrak koordinat (x, y, z) mentah 21 landmark + vektor 129 fitur ternormalisasi
  dan menyimpannya ke folder `dataset/<nama_label>/` dalam format JSON dan CSV.

Cara pakai:
    python scripts/record_dataset.py
    # atau dengan argumen langsung:
    python scripts/record_dataset.py --label "Halo" --frames 30 --camera 0

Kontrol di jendela kamera:
    [SPASI] / [R] : Mulai merekam 1 klip gerakan (30 frame)
    [L]           : Ganti nama label/kata isyarat di terminal
    [Q] / [ESC]   : Keluar
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import mediapipe as mp

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from core.detector import TWO_HAND_FEATURE_DIM, extract_hand_features  # noqa: E402

DATASET_ROOT = BASE_DIR / "dataset"


def sanitize_label_folder(label: str) -> str:
    """Ubah nama label menjadi nama folder yang aman di Windows/Linux."""
    cleaned = re.sub(r'[<>:"/\\|?*]+', "_", label.strip())
    cleaned = re.sub(r"\s+", "_", cleaned).strip("._")
    return cleaned or "tanpa_label"


def build_frame_record(frame_index: int, multi_hand_landmarks: Any) -> dict[str, Any]:
    """Bangun struktur koordinat x, y, z (21 titik per tangan) + 129 fitur ternormalisasi."""
    ordered = sorted(multi_hand_landmarks, key=lambda h: h.landmark[0].x)
    raw_hands: list[list[dict[str, float]]] = []
    for hand_lms in ordered[:2]:
        pts = [
            {
                "id": idx,
                "x": round(float(lm.x), 6),
                "y": round(float(lm.y), 6),
                "z": round(float(lm.z), 6),
            }
            for idx, lm in enumerate(hand_lms.landmark)
        ]
        raw_hands.append(pts)

    features_129 = [
        round(float(v), 6)
        for v in extract_hand_features(ordered, feature_dim=TWO_HAND_FEATURE_DIM)
    ]

    return {
        "frame_index": frame_index,
        "hand_count": len(raw_hands),
        "hands_xyz": raw_hands,
        "features_129": features_129,
    }


def save_clip_to_dataset(
    label: str,
    frames: list[dict[str, Any]],
    dataset_root: Path = DATASET_ROOT,
) -> tuple[Path, Path]:
    """Simpan 1 klip rekaman (30 frame) ke dataset/<label>/ sebagai file JSON & append CSV."""
    folder_name = sanitize_label_folder(label)
    label_dir = dataset_root / folder_name
    label_dir.mkdir(parents=True, exist_ok=True)

    now = datetime.now(timezone.utc).astimezone()
    sample_id = f"sample_{now.strftime('%Y%m%d_%H%M%S_%f')[:-3]}"
    json_path = label_dir / f"{sample_id}.json"

    payload = {
        "label": label.strip(),
        "folder": folder_name,
        "sample_id": sample_id,
        "recorded_at": now.isoformat(),
        "frame_count": len(frames),
        "feature_dim": TWO_HAND_FEATURE_DIM,
        "frames": frames,
    }
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    # Simpan juga ke CSV terstruktur di folder label yang sama agar mudah dipakai/dianalisis
    csv_path = label_dir / "landmarks.csv"
    write_header = not csv_path.exists() or csv_path.stat().st_size == 0
    with csv_path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if write_header:
            header = (
                ["label", "sample_id", "frame_index", "hand_count"]
                + [f"h1_lm{i}_{axis}" for i in range(21) for axis in ("x", "y", "z")]
                + [f"f{i}" for i in range(TWO_HAND_FEATURE_DIM)]
            )
            writer.writerow(header)

        for fr in frames:
            hand1 = fr["hands_xyz"][0] if fr["hands_xyz"] else []
            raw_h1 = (
                [coord for pt in hand1 for coord in (pt["x"], pt["y"], pt["z"])]
                if len(hand1) == 21
                else [0.0] * 63
            )
            writer.writerow(
                [label.strip(), sample_id, fr["frame_index"], fr["hand_count"]]
                + raw_h1
                + fr["features_129"]
            )

    return json_path, csv_path


def count_label_clips(label: str, dataset_root: Path = DATASET_ROOT) -> int:
    label_dir = dataset_root / sanitize_label_folder(label)
    if not label_dir.exists():
        return 0
    return len(list(label_dir.glob("sample_*.json")))


def open_camera_with_fallback(camera_index: int) -> cv2.VideoCapture:
    """Buka webcam dengan fallback DirectShow di Windows agar lebih stabil."""
    cap = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap = cv2.VideoCapture(camera_index)
    if cap.isOpened():
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    return cap


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Rekam 30 frame koordinat 21 titik tangan MediaPipe ke folder dataset/<label>/."
    )
    parser.add_argument("--label", type=str, default="", help="Nama label/kata isyarat (misal: Halo, Terima Kasih, Tolong)")
    parser.add_argument("--frames", type=int, default=30, help="Jumlah frame per gerakan (default: 30)")
    parser.add_argument("--camera", type=int, default=0, help="Indeks webcam (default: 0)")
    parser.add_argument("--output-dir", type=Path, default=DATASET_ROOT, help="Folder root dataset (default: dataset/)")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    frames_per_clip = max(5, args.frames)
    dataset_root: Path = args.output_dir
    dataset_root.mkdir(parents=True, exist_ok=True)

    label = args.label.strip()
    if not label:
        print("=== Perekam Dataset Bahasa Isyarat — IsyaratKu ===")
        label = input("Masukkan nama label/kata isyarat (contoh: Halo, Terima Kasih, Tolong): ").strip()
        if not label:
            print("[BATAL] Nama label tidak boleh kosong.")
            sys.exit(1)

    cap = open_camera_with_fallback(args.camera)
    if not cap.isOpened():
        print(f"[ERROR] Gagal membuka webcam indeks {args.camera}. Pastikan kamera tidak dipakai aplikasi lain.")
        sys.exit(1)

    mp_hands = mp.solutions.hands
    hands = mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=2,
        min_detection_confidence=0.45,
        min_tracking_confidence=0.45,
    )

    recording = False
    recorded_frames: list[dict[str, Any]] = []
    last_saved_msg = ""
    last_saved_until = 0.0
    clips_saved = count_label_clips(label, dataset_root)

    print(f"\nLabel aktif      : {label} (folder: dataset/{sanitize_label_folder(label)}/)")
    print(f"Frame per klip   : {frames_per_clip} frame")
    print("Kontrol keyboard : [SPASI]/[R] Rekam 30 frame | [L] Ganti Label | [Q] Keluar\n")

    try:
        while True:
            ok, raw_frame = cap.read()
            if not ok:
                print("[ERROR] Gagal membaca frame dari webcam.")
                break

            # Ekstrak landmark dari frame ASLI (belum di-flip) agar 100% cocok dengan canvas browser
            rgb_raw = cv2.cvtColor(raw_frame, cv2.COLOR_BGR2RGB)
            results = hands.process(rgb_raw)
            hand_detected = bool(results.multi_hand_landmarks)
            hand_count = len(results.multi_hand_landmarks) if hand_detected else 0

            if recording and hand_detected:
                rec = build_frame_record(len(recorded_frames), results.multi_hand_landmarks)
                recorded_frames.append(rec)

                if len(recorded_frames) >= frames_per_clip:
                    json_path, csv_path = save_clip_to_dataset(label, recorded_frames, dataset_root)
                    clips_saved = count_label_clips(label, dataset_root)
                    recording = False
                    recorded_frames = []
                    last_saved_msg = f"Tersimpan! Klip #{clips_saved} -> {json_path.parent.name}/{json_path.name}"
                    last_saved_until = time.time() + 3.0
                    print(f"[SAVED] {frames_per_clip} frame -> {json_path} & {csv_path}")

            # Tampilkan cermin (mirror) di jendela agar natural bagi pengguna
            display = cv2.flip(raw_frame, 1)
            h, w, _ = display.shape

            # Gambar 21 titik koordinat tangan + koneksi tulang
            if hand_detected:
                for hand_idx, hand_lms in enumerate(results.multi_hand_landmarks):
                    line_color = (248, 189, 56) if hand_idx == 0 else (250, 139, 167)  # BGR
                    for conn in mp_hands.HAND_CONNECTIONS:
                        p1 = hand_lms.landmark[conn[0]]
                        p2 = hand_lms.landmark[conn[1]]
                        x1, y1 = int((1.0 - p1.x) * w), int(p1.y * h)
                        x2, y2 = int((1.0 - p2.x) * w), int(p2.y * h)
                        cv2.line(display, (x1, y1), (x2, y2), line_color, 2)
                    for idx, lm in enumerate(hand_lms.landmark):
                        cx, cy = int((1.0 - lm.x) * w), int(lm.y * h)
                        is_tip = idx in {4, 8, 12, 16, 20}
                        pt_color = (129, 185, 16) if is_tip else (235, 99, 37)  # BGR
                        cv2.circle(display, (cx, cy), 5 if is_tip else 3, pt_color, -1)
                        cv2.circle(display, (cx, cy), 5 if is_tip else 3, (255, 255, 255), 1)

            # Header UI overlay
            cv2.rectangle(display, (0, 0), (w, 94), (15, 23, 42), -1)
            cv2.putText(
                display,
                f"Label: {label}  |  Klip Tersimpan: {clips_saved}",
                (14, 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.68,
                (255, 255, 255),
                2,
            )

            if recording:
                status_text = (
                    f"MEREKAM: {len(recorded_frames)}/{frames_per_clip} frame "
                    f"({'Tangan OK' if hand_detected else 'Tunjukkan tangan!'})"
                )
                status_color = (129, 185, 16) if hand_detected else (68, 68, 239)
            else:
                status_text = f"SIAGA | Tangan: {hand_count} | [SPASI] Rekam {frames_per_clip} Frame | [L] Ganti Label | [Q] Keluar"
                status_color = (11, 158, 245)

            cv2.putText(display, status_text, (14, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.48, status_color, 1, cv2.LINE_AA)

            # Progress bar perekaman 30 frame
            if recording:
                bar_w = int((len(recorded_frames) / frames_per_clip) * w)
                cv2.rectangle(display, (0, 88), (bar_w, 94), (129, 185, 16), -1)

            # Notifikasi tersimpan di bagian bawah
            if time.time() < last_saved_until and last_saved_msg:
                cv2.rectangle(display, (0, h - 38), (w, h), (16, 120, 80), -1)
                cv2.putText(display, last_saved_msg, (14, h - 13), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1, cv2.LINE_AA)

            cv2.imshow("IsyaratKu - Perekam Dataset (30 Frame)", display)
            key = cv2.waitKey(1) & 0xFF

            if key in (ord(" "), ord("r"), ord("R")):
                if not recording:
                    recorded_frames = []
                    recording = True
                    print(f"[REC] Mulai merekam {frames_per_clip} frame untuk '{label}'...")
            elif key in (ord("l"), ord("L")):
                recording = False
                recorded_frames = []
                new_label = input("\nMasukkan nama label baru: ").strip()
                if new_label:
                    label = new_label
                    clips_saved = count_label_clips(label, dataset_root)
                    print(f"Label diganti ke: '{label}' (klip tersimpan: {clips_saved})")
            elif key in (ord("q"), ord("Q"), 27):
                break
    finally:
        hands.close()
        cap.release()
        cv2.destroyAllWindows()

    print("\nSelesai merekam! Untuk melatih model dengan data di folder dataset/, jalankan:")
    print("  python scripts/train_model.py")


if __name__ == "__main__":
    main()
