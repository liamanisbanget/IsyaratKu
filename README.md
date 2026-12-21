---
title: IsyaratKu
sdk: docker
app_port: 7860
short_description: Penerjemah Bahasa Isyarat Indonesia (BISINDO & SIBI)
pinned: false
---

# IsyaratKu — Penerjemah Bahasa Isyarat Indonesia (SIBI & BISINDO)

**IsyaratKu** adalah aplikasi web berbasis *Computer Vision* dan *Web Speech API* untuk menerjemahkan gerakan tangan bahasa isyarat Indonesia (**BISINDO** dan **SIBI**) menjadi teks dan suara berbahasa Indonesia (`id-ID`) secara *real-time*.

---

## Fitur Utama

- **Beranda Interaktif**: Sambutan personal, ringkasan statistik dinamis (total riwayat, jumlah kosakata kamus, mode bahasa aktif, status model CV), dan panduan alur kerja 3 langkah.
- **Penerjemah Isyarat (`#penerjemah`)**:
  - Akses webcam browser (`getUserMedia`) dengan tampilan cermin (*mirror*) dan kontrol aktif/nonaktif kamera.
  - Pilihan mode **BISINDO** / **SIBI**.
  - **Transparansi Penuh (Anti-Fake Detection)**: Tidak pernah menghasilkan prediksi palsu. Saat file model belum tersedia di `models/`, aplikasi menampilkan status integrasi model CV secara jujur disertai panel diagnostik teknis.
  - Panel hasil terjemahan lengkap dengan **Text-to-Speech (`id-ID`)**, salin teks, simpan ke riwayat, dan bersihkan teks.
- **Kamus Isyarat (`#kamus`)**: 16 kosakata representatif SIBI & BISINDO dilengkapi ilustrasi vektor tangan SVG, pencarian *real-time*, filter kategori, serta modal panduan langkah demi langkah + pengucapan TTS.
- **Riwayat Terjemahan (`#riwayat`)**: Pencarian, filter mode, putar ulang suara (TTS), salin, hapus per item, hapus semua dengan konfirmasi, serta ekspor ke CSV.
- **Pengaturan (`#pengaturan`)**: Profil pengguna & warna avatar, preferensi suara TTS (pilihan suara `id-ID`, kecepatan, nada, *auto-speak*, tombol uji suara), serta konfigurasi URL backend, path model, dan *confidence threshold*.

---

## Struktur Proyek

```text
webIsyaratKu/
├── main.py                  # Entry point server FastAPI & WebSocket endpoint
├── requirements.txt         # Daftar dependensi Python
├── README.md                # Dokumentasi instalasi & panduan integrasi model CV
├── core/
│   ├── __init__.py
│   ├── detector.py          # Wrapper MediaPipe Hands & loader model klasifikasi
│   └── storage.py           # Manajemen penyimpanan riwayat & pengaturan (JSON)
├── models/                  # Direktori file model terlatih (.h5/.keras/.pkl/.tflite)
│   └── .gitkeep
├── data/                    # Penyimpanan data runtime (history.json, settings.json)
├── templates/
│   └── index.html           # Single-Page Dashboard UI lengkap
└── static/
    ├── css/
    │   └── custom.css       # Gaya tambahan (animasi scanner, scrollbar, mirror video)
    └── js/
        └── app.js           # Logika interaktif frontend, kamera, WebSocket, & TTS
```

---

## Cara Instalasi & Menjalankan Server

### 1. Prasyarat
- Python **3.10+**
- Browser modern (Chrome / Edge / Firefox) dengan dukungan Webcam & Web Speech API.

### 2. Instalasi Dependensi
```bash
pip install -r requirements.txt
```

### 3. Jalankan Server FastAPI
```bash
uvicorn main:app --reload
```

Buka browser dan kunjungi:
- **Dashboard Aplikasi:** `http://localhost:8000`
- **Cek Kesehatan API:** `http://localhost:8000/api/health`
- **Dokumentasi Swagger API:** `http://localhost:8000/docs`

---

## Panduan Integrasi Model Computer Vision (SIBI / BISINDO)

`core/detector.py` sudah menyediakan ekstraksi 21 titik *landmark* tangan (63 fitur `(x, y, z)` ternormalisasi terhadap titik pergelangan tangan *wrist landmark 0*) menggunakan **MediaPipe Hands** serta loader multi-format.

### Cara Cepat: Rekam Dataset & Latih Model Sendiri (Direkomendasikan)
Proyek ini sudah dilengkapi skrip siap pakai di folder `scripts/` yang kompatibel 100% dengan `core/detector.py`:

1. **Rekam sampel gerakan tangan** melalui webcam (ulangi untuk minimal 2 kata/huruf berbeda, misal `Halo`, `Terima Kasih`, `A`, `B`):
   ```bash
   python scripts/collect_data.py --label "Halo" --samples 80
   python scripts/collect_data.py --label "Terima Kasih" --samples 80
   ```
   *(Tekan **SPASI** di jendela kamera untuk mulai/jeda merekam, **Q** untuk selesai. Data otomatis disimpan ke `data/dataset_landmarks.csv`.)*
2. **Latih model klasifikasi** (`RandomForestClassifier`):
   ```bash
   python scripts/train_model.py
   ```
   Skrip ini akan menghasilkan `models/isyarat_model.pkl` dan `models/labels.json`.
3. **Jalankan ulang server** `uvicorn main:app --reload` lalu buka halaman **Penerjemah Isyarat** — status otomatis berubah menjadi **Model Siap**.

### Langkah Menghubungkan Model Terlatih Eksternal
1. Latih model klasifikasi Anda menggunakan vektor fitur 63-dimensi dari MediaPipe Hands (21 landmark × 3 koordinat relatif terhadap `landmark[0]`).
2. Simpan model dalam salah satu format yang didukung ke dalam folder `models/`:
   - **Scikit-Learn / Joblib**: `models/isyarat_model.pkl` atau `.joblib`
   - **Keras / TensorFlow**: `models/isyarat_model.h5` atau `.keras`
   - **TensorFlow Lite**: `models/isyarat_model.tflite`
3. *(Opsional untuk `.h5`/`.keras`/`.tflite`)* Tambahkan file pemetaan kelas `models/labels.json`:
   ```json
   ["A", "B", "C", "Halo", "Terima Kasih", "Maaf", "Tolong"]
   ```
   atau `models/labels.txt` (satu label per baris).
4. Jika menggunakan `scikit-learn` atau `tensorflow`, pastikan paket terkait telah diinstal (`pip install scikit-learn joblib` atau `pip install tensorflow`).
5. Sesuaikan path model di halaman **Pengaturan** (default: `models/isyarat_model.h5`) lalu klik **Simpan Pengaturan**, atau restart server `uvicorn`.
6. Verifikasi melalui `GET /api/health` bahwa `"model_loaded": true`.

---

## Daftar Endpoint API

| Method / Protocol | Endpoint | Deskripsi |
| :--- | :--- | :--- |
| `GET` | `/` | Merender halaman utama SPA `templates/index.html` |
| `GET` | `/api/health` | Status server Python, MediaPipe/OpenCV, & kesiapan model CV |
| `WS` | `/ws/translate` | Pemrosesan frame webcam base64 secara *real-time* |
| `GET` | `/api/history` | Mengambil seluruh daftar riwayat terjemahan |
| `POST` | `/api/history` | Menyimpan terjemahan baru (`{"text": "...", "mode": "BISINDO"}`) |
| `DELETE` | `/api/history/{id}` | Menghapus satu item riwayat berdasarkan ID |
| `DELETE` | `/api/history` | Menghapus seluruh riwayat terjemahan |
| `GET` | `/api/settings` | Mengambil pengaturan profil, TTS, dan model CV |
| `POST` | `/api/settings` | Memperbarui pengaturan aplikasi |
