# Product Requirements Document (PRD) — IsyaratKu

| Atribut Dokumen       | Detail                                                                                                                    |
| :-------------------- | :------------------------------------------------------------------------------------------------------------------------ |
| **Nama Produk**       | **IsyaratKu**                                                                                                             |
| **Versi Dokumen**     | 1.0.0                                                                                                                     |
| **Status**            | Ready for AI Implementation                                                                                               |
| **Target Tech Stack** | Python (FastAPI / Flask), OpenCV, MediaPipe Hands, HTML5, Tailwind CSS, Vanilla JS / WebSockets, Web Speech API (`id-ID`) |
| **Fokus Domain**      | Computer Vision, Aksesibilitas, Penerjemah Bahasa Isyarat Indonesia (SIBI & BISINDO)                                      |

---

## 1. Ringkasan Eksekutif & Tujuan Produk

### 1.1 Latar Belakang

Komunikasi antara teman Tuli/Wicara dengan masyarakat umum sering kali terhambat oleh kurangnya pemahaman terhadap Sistem Isyarat Bahasa Indonesia (SIBI) maupun Bahasa Isyarat Indonesia (BISINDO). **IsyaratKu** hadir sebagai aplikasi web berbasis _Computer Vision_ yang menerjemahkan gerakan tangan dari webcam laptop/komputer menjadi teks dan suara berbahasa Indonesia secara _real-time_.

### 1.2 Tujuan Utama

1. Menyediakan antarmuka web modern, bersih, dan sangat responsif untuk menerjemahkan bahasa isyarat SIBI/BISINDO secara _real-time_.
2. Membangun fondasi arsitektur **Python Backend** yang modular sehingga tim pengembang dapat dengan mudah menyambungkan file model _Machine Learning / Deep Learning_ (`.pkl`, `.h5`, `.keras`, atau `.tflite`) ke depannya.
3. Menjamin transparansi sistem: **tidak ada simulasi deteksi palsu**. Jika model CV belum dimuat, sistem wajib menampilkan status integrasi secara eksplisit.

---

## 2. Arsitektur Sistem & Tech Stack

### 2.1 Arsitektur Teknis

```text
[Webcam Browser] ──(Frame / WebSocket / REST)──> [Python Backend (FastAPI)]
                                                        │
                                        ┌───────────────┴───────────────┐
                                        ▼                               ▼
                              [MediaPipe Hands]               [Model Classifier]
                              (Ekstraksi Landmark)            (.h5 / .pkl / .tflite)
                                        │                               │
                                        └───────────────┬───────────────┘
                                                        ▼
[Browser UI & TTS] <──(JSON: Label, Confidence, Status)─┘
```

### 2.2 Spesifikasi Teknologi

- **Backend:** Python 3.10+, FastAPI, Uvicorn, OpenCV (`opencv-python`), MediaPipe (`mediapipe`), NumPy, Pydantic.
- **Frontend:** HTML5, Tailwind CSS (via CDN atau build lokal), JavaScript (ES6+), Lucide Icons, Web Speech API (`speechSynthesis` dengan lokalisasi `id-ID`).
- **Penyimpanan Data Ringan:** File JSON lokal (`data/history.json`, `data/settings.json`) pada backend Python yang disinkronkan dengan `localStorage` browser agar data persisten tanpa memerlukan setup database berat.

### 2.3 Struktur Direktori Proyek yang Wajib Dibuat

```text
isyaratku/
├── main.py                  # Entry point server FastAPI & WebSocket endpoint
├── requirements.txt         # Daftar dependensi Python
├── README.md                # Dokumentasi instalasi & panduan integrasi model CV
├── core/
│   ├── __init__.py
│   ├── detector.py          # Wrapper MediaPipe Hands & loader model klasifikasi
│   └── storage.py           # Manajemen penyimpanan riwayat & pengaturan (JSON)
├── models/                  # Direktori tempat menaruh file model terlatih (.h5/.pkl)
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

## 3. Desain UI/UX & Identitas Visual

### 3.1 Palet Warna

- **Warna Utama (Primary Blue):** `#2563EB` (Blue 600) & `#3B82F6` (Blue 500)
- **Latar Belakang Utama:** `#F8FAFC` (Slate 50) & `#FFFFFF` (Pure White untuk Card/Sidebar)
- **Warna Aksen (Soft Purple):** `#8B5CF6` (Violet 500) & `#EDE9FE` (Violet 100 untuk badge/highlight)
- **Warna Status:**
  - _Sukses / Kamera Aktif:_ `#10B981` (Emerald 500)
  - _Peringatan / Model Belum Terhubung:_ `#F59E0B` (Amber 500)
  - _Error / Kamera Ditolak:_ `#EF4444` (Red 500)

### 3.2 Tipografi & Komponen

- **Font:** `Plus Jakarta Sans` (Judul & Angka Statistik) dan `Inter` (Teks UI & Paragraf).
- **Bentuk Komponen:** Kartu menggunakan sudut membulat `rounded-2xl` (16px), border halus `border-slate-200/80`, dan bayangan lembut (`shadow-sm`).
- **Responsivitas:** Pada layar desktop (`>= 1024px`), sidebar kiri tampil tetap (_fixed/sticky_). Pada layar tablet/mobile (`< 1024px`), sidebar berubah menjadi _drawer_ yang dapat dibuka/tutup lewat tombol hamburger.

---

## 4. Spesifikasi Fungsional Mendetail

### 4.1 Navigasi Utama (Sidebar Kiri)

Sidebar berada di sisi kiri dan memuat elemen berikut:

1. **Header Logo:** Ikon tangan/gelombang + nama **IsyaratKu** + sub-label _Computer Vision Translator_.
2. **Menu Navigasi (SPA Routing tanpa page reload):**
   - `Beranda`
   - `Penerjemah Isyarat`
   - `Kamus Isyarat`
   - `Riwayat Terjemahan`
   - `Pengaturan`
3. **Indikator Status Sistem (Footer Sidebar):** Menampilkan status _real-time_ koneksi backend Python (`Terhubung` / `Offline`) dan status kesiapan model CV (`Model Belum Dimuat` / `Model Siap`).

---

### 4.2 Halaman 1: Beranda (`#beranda`)

- **Hero Banner:** Ucapan sambutan personal (mengambil nama dari Pengaturan), deskripsi singkat kemampuan **IsyaratKu** dalam menjembatani komunikasi isyarat SIBI dan BISINDO menjadi teks dan suara secara _real-time_.
- **Call-to-Action (CTA) Utama:** Tombol besar **"Mulai Penerjemahan"** yang langsung mengalihkan tampilan ke halaman **Penerjemah Isyarat**.
- **Kartu Statistik Penggunaan (4 Kolom):**
  1. _Total Terjemahan Tersimpan_ (dinamis dari data Riwayat).
  2. _Kosakata Kamus Tersedia_ (jumlah item di Kamus Isyarat).
  3. _Mode Bahasa Aktif_ (`BISINDO` atau `SIBI`).
  4. _Status Model CV_ (menampilkan status integrasi model saat ini).
- **Ringkasan Alur Kerja:** 3 kartu langkah singkat (_1. Aktifkan Kamera -> 2. Deteksi Gerakan Tangan -> 3. Konversi Teks & Suara_).

---

### 4.3 Halaman 2: Penerjemah Isyarat (`#penerjemah`) — _Core Feature_

Halaman ini dibagi menjadi dua kolom utama pada layar desktop (Kiri: Viewport Kamera 60%, Kanan: Panel Hasil & Kontrol 40%).

1. **Viewport Webcam & Kontrol Kamera:**
   - Menggunakan `navigator.mediaDevices.getUserMedia({ video: true })`.
   - Tampilan video di-mirror (`scaleX(-1)`) agar alami bagi pengguna.
   - Tombol **Aktifkan Kamera** dan **Matikan Kamera**.
   - Selector mode bahasa isyarat: **BISINDO** / **SIBI**.
   - Overlay indikator status langsung di atas layar kamera.
2. **Aturan Ketat Integrasi Model Computer Vision (ANTI-FAKE DETECTION):**
   - **DILARANG** membuat fungsi `Math.random()` atau _timer_ yang memunculkan kata/huruf terjemahan palsu saat kamera menyala.
   - Ketika kamera aktif tetapi backend belum memiliki file model terlatih (`.h5` / `.pkl` / `.tflite`), sistem wajib menampilkan banner status yang jelas:
     > _"Kamera Aktif — Menunggu Integrasi Model Computer Vision. Hubungkan model klasifikasi SIBI/BISINDO pada backend Python (`models/`) untuk memulai deteksi otomatis."_
   - Menyediakan panel **Diagnostik Teknis** kecil yang menampilkan: Status Kamera (`Aktif/Nonaktif`), Status WebSocket/API Python, dan Status File Model.
3. **Panel Hasil Terjemahan & Text-to-Speech (TTS):**
   - Area teks terjemahan (_read-only_ atau dapat diedit/dibersihkan manual untuk menguji fitur TTS).
   - Tombol **Ucapkan Suara (TTS):** Menggunakan `window.speechSynthesis` dengan bahasa `id-ID`, menerapkan pengaturan _rate_ (kecepatan) dan _pitch_ (nada) dari halaman Pengaturan.
   - Tombol **Salin Teks:** Menyalin hasil terjemahan ke _clipboard_ dengan notifikasi _toast_.
   - Tombol **Simpan ke Riwayat:** Menyimpan teks beserta timestamp dan mode (SIBI/BISINDO) ke backend/storage, lalu memperbarui statistik Beranda & daftar Riwayat.
   - Tombol **Bersihkan Teks**.

---

### 4.4 Halaman 3: Kamus Isyarat (`#kamus`)

- **Header & Filter:**
  - Kotak pencarian _real-time_ berdasarkan kata atau arti isyarat.
  - Tab filter kategori: `Semua`, `BISINDO`, `SIBI`, `Alfabet & Angka`, `Sapaan & Sehari-hari`.
- **Grid Kartu Kosakata (Minimal 12–16 item representatif):**
  - Setiap kartu menampilkan:
    - Ilustrasi visual gerakan tangan (menggunakan SVG vektor tangan yang rapi dan informatif atau aset visual terstruktur).
    - Badge kategori (`BISINDO` / `SIBI`).
    - Judul kata/huruf (contoh: _Halo, Terima Kasih, Tolong, Maaf, Saya, Kamu, Cinta, A, B, C_, dll.).
    - Deskripsi singkat posisi jari dan arah gerakan tangan.
  - Klik pada kartu membuka **Modal Detail Gerakan** dengan panduan langkah demi langkah dan tombol **"Dengarkan Pengucapan (TTS)"**.

---

### 4.5 Halaman 4: Riwayat Terjemahan (`#riwayat`)

- **Kontrol Atas:** Pencarian riwayat, filter berdasarkan mode (`Semua`, `SIBI`, `BISINDO`), tombol **Ekspor ke CSV**, dan tombol **Hapus Semua Riwayat** (dengan dialog konfirmasi).
- **Daftar / Tabel Riwayat:**
  - Menampilkan kartu/baris untuk setiap terjemahan yang pernah disimpan:
    - Tanggal & Waktu (`DD MMM YYYY, HH:mm`).
    - Badge Mode (`SIBI` / `BISINDO`).
    - Teks hasil terjemahan lengkap.
    - Tombol aksi cepat: **Putar Suara (TTS)**, **Salin Teks**, dan **Hapus Item**.
  - Jika belum ada riwayat, tampilkan _Empty State_ yang ramah dengan tombol menuju halaman Penerjemah.

---

### 4.6 Halaman 5: Pengaturan (`#pengaturan`)

Dibagi menjadi beberapa kartu pengaturan yang terorganisir rapi:

1. **Pengaturan Profil Pengguna:**
   - Input Nama Lengkap (default: _Pengguna IsyaratKu_).
   - Input Instansi / Peran (contoh: _Mahasiswa / Umum / Pendidik_).
   - Pilihan warna avatar inisial.
2. **Preferensi Suara (Text-to-Speech):**
   - Pilihan suara browser yang tersedia (prioritas `id-ID`).
   - Slider **Kecepatan Bicara (Rate):** `0.5x` hingga `1.5x` (default `1.0x`).
   - Slider **Nada Suara (Pitch):** `0.5` hingga `1.5` (default `1.0`).
   - Toggle **Auto-Speak:** Otomatis membacakan teks saat kalimat terdeteksi selesai.
   - Tombol **Uji Suara:** Memutar contoh kalimat _"Halo, ini adalah uji coba suara dari aplikasi IsyaratKu."_
3. **Konfigurasi Backend & Model Computer Vision:**
   - Input URL Backend API / WebSocket (default: `http://localhost:8000`).
   - Tampilan path direktori model yang diharapkan (`models/isyarat_model.h5` atau `.pkl`) dan ambang batas kepercayaan (_Confidence Threshold_ slider `50% - 95%`).
   - Tombol **Simpan Pengaturan** dengan umpan balik _toast notification_.

---

## 5. Spesifikasi API Backend Python (`main.py`)

AI pengembang harus menyediakan endpoint berikut pada backend FastAPI:

| Method / Protocol | Endpoint            | Deskripsi                                                                      | Response / Payload                                                                                               |
| :---------------- | :------------------ | :----------------------------------------------------------------------------- | :--------------------------------------------------------------------------------------------------------------- |
| `GET`             | `/`                 | Merender halaman utama `templates/index.html`                                  | HTML Response                                                                                                    |
| `GET`             | `/api/health`       | Mengecek status server Python & keberadaan file model CV                       | `{"status": "online", "model_loaded": false, "model_path": "models/", "message": "Menunggu integrasi model CV"}` |
| `WS`              | `/ws/translate`     | Menerima frame gambar base64 dari webcam untuk diproses MediaPipe + Classifier | Mengembalikan status `model_not_loaded` jika model belum ada, atau hasil prediksi jika model tersedia            |
| `GET`             | `/api/history`      | Mengambil seluruh daftar riwayat terjemahan                                    | `Array<HistoryItem>`                                                                                             |
| `POST`            | `/api/history`      | Menyimpan item terjemahan baru                                                 | Payload: `{"text": str, "mode": str}`                                                                            |
| `DELETE`          | `/api/history/{id}` | Menghapus satu item riwayat berdasarkan ID                                     | `{"success": true}`                                                                                              |
| `GET`             | `/api/settings`     | Mengambil konfigurasi profil & preferensi suara                                | `Object<Settings>`                                                                                               |
| `POST`            | `/api/settings`     | Memperbarui konfigurasi profil & preferensi suara                              | `Object<Settings>`                                                                                               |

---

## 6. Kriteria Penerimaan (Acceptance Criteria)

Aplikasi dinyatakan selesai dan memenuhi standar apabila:

1. [ ] Server Python dapat dijalankan dengan perintah sederhana (`uvicorn main:app --reload`) tanpa error.
2. [ ] Seluruh 5 menu sidebar berpindah halaman dengan mulus, interaktif, dan responsif di layar desktop maupun mobile.
3. [ ] Webcam dapat diaktifkan dan dimatikan dengan izin browser yang benar.
4. [ ] Saat webcam menyala tanpa model terlatih, **tidak ada hasil deteksi palsu** yang muncul; status kebutuhan integrasi model ditampilkan secara jujur dan jelas.
5. [ ] Fitur _Text-to-Speech_ (`id-ID`) berfungsi nyata membacakan teks dan merespons perubahan kecepatan (_rate_) serta nada (_pitch_) dari halaman Pengaturan.
6. [ ] Fitur pencarian & filter pada Kamus Isyarat berjalan secara _real-time_.
7. [ ] Penambahan, pemutaran ulang suara, penghapusan, dan ekspor Riwayat Terjemahan berfungsi sepenuhnya.

```

---

Dokumen **PRD_IsyaratKu.md** telah siap. Anda dapat menyalin seluruh isi file di atas atau mengunduhnya sebagai file `.md` lalu memberikannya langsung ke AI Anda sebagai panduan pengembangan utama.
```
