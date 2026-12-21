# AGENTS.md — webIsyaratKu

Panduan aturan proyek yang selalu aktif untuk setiap pengembangan, perbaikan, dan audit pada aplikasi **webIsyaratKu** (Penerjemah Bahasa Isyarat Indonesia — SIBI & BISINDO).

---

## 1. Gambaran Proyek & Tech Stack
* **Backend:** Python 3.12, FastAPI, Uvicorn, OpenCV, MediaPipe Hands, NumPy, Pydantic, Scikit-Learn (`VotingClassifier` MLP + ExtraTrees, 179 fitur geometri 2 tangan).
* **Frontend:** Single-Page Dashboard (`templates/index.html`), Tailwind CSS v3 CDN, Custom CSS (`static/css/custom.css`), Vanilla JS ES6+ (`static/js/app.js`), Lucide Icons, Web Speech API (`id-ID`).
* **Persistensi Ringan:** JSON lokal di `data/` (`history.json`, `settings.json`, `admin.json`) tanpa database eksternal.

---

## 2. Struktur Direktori Utama
* `main.py` — Entry point FastAPI, WebSocket `/ws/translate`, API publik & API terproteksi Admin (`/api/auth/*`, `/api/dataset/*`, `/api/kamus/images/*`).
* `core/detector.py` — Wrapper MediaPipe Hands (thread-safe), ekstraktor 129→179 fitur (1 & 2 tangan), loader model (`.pkl`, `.joblib`, `.h5`, `.keras`, `.tflite`).
* `core/storage.py` — Penyimpanan JSON *thread-safe* & *atomic write*.
* `core/auth.py` — Autentikasi Admin (`PBKDF2-HMAC-SHA256` + sesi cookie `HttpOnly` + rate limit).
* `scripts/` — Utilitas dataset & training: `record_dataset.py` (30 frame ke `dataset/<label>/`), `extract_from_videos.py`, `extract_from_images.py`, `train_model.py` (`compress=3`).
* `models/` — File model terlatih (`isyarat_model.pkl`, `labels.json`).
* `dataset/` — Rekaman webcam per label (`dataset/<label>/sample_*.json` & `landmarks.csv`).
* `static/images/kamus/` — Foto & video peragaan untuk 46 kosakata Kamus Isyarat (26 huruf A–Z, 10 sapaan, Angka 1–10).

---

## 3. Perintah Utama (Windows PowerShell)
* **Jalankan server dev:** `uvicorn main:app --reload` → buka `http://localhost:8000`
* **Rekam dataset webcam (30 frame/klip):** `python scripts/record_dataset.py --label "Halo" --frames 30`
* **Latih ulang model:** `python scripts/train_model.py` (otomatis menggabungkan `data/dataset_landmarks.csv`, `data/roboflow_landmarks.csv`, dan `dataset/<label>/`)

---

## 4. Aturan Wajib (Non-Negotiable)
1. **Anti-Fake Detection (PRD):** DILARANG menggunakan `Math.random()`, `random.*`, atau timer simulasi untuk menghasilkan prediksi palsu. Jika file model tidak ada, tampilkan status `model_not_loaded` secara jujur.
2. **Design System (`design.md`):**
   * Ikuti gaya *Modern Editorial / Minimal Utility*: latar `#F8FAFC`, kartu `#FFFFFF`, border `1px solid #E2E8F0`, teks `#0F172A` / `#475569`, aksen utama Teal Tenang `#0D9488` (hover `#0F766E`, soft `#F0FDFA`), sorotan hangat `#B45309`, sukses `#16A34A`, bahaya `#DC2626`.
   * Gunakan Google Fonts **`Plus Jakarta Sans`** (heading) & **`DM Sans`** (body/terjemahan) serta **Lucide Icons** (tanpa emoji di judul/tombol).
   * Hindari gradasi biru-ungu, glow/neon, glassmorphism kabur, dan drop shadow tebal.
   * Karena memakai **Tailwind CSS v3 CDN**, JANGAN gunakan kelas v4 yang tidak dikenali (`shadow-xs`, `backdrop-blur-xs`, `h-4.5`, `w-4.5`).
3. **Kontrak DOM `app.js` ↔ `templates/index.html`:** Saat mengubah UI, jangan menghapus atau mengganti `id`, class, maupun `data-*` yang dirujuk `static/js/app.js`. Pastikan seluruh input punya label aksesibel dan hindari *nested interactive elements* (WCAG).
4. **Keamanan & RBAC (Mode Pengguna vs Admin):**
   * Mode default adalah **Pengguna** (*Kamus Isyarat* bersifat *read-only*, menu *Perekam Dataset* tersembunyi, dan input teknis server tidak ditampilkan).
   * Seluruh endpoint sensitif (`/api/dataset/*`, `POST /api/kamus/images/{item_id}`, perubahan `model_path`/`backend_url`) WAJIB dilindungi `Depends(require_admin)`.
   * Pertahankan validasi *magic bytes* pada upload media, guard *path traversal* (`is_relative_to`) pada `models/` & `dataset/`, `_training_lock` untuk mencegah training konkuren, serta sanitasi *CSV Formula Injection* pada ekspor riwayat.
5. **Konsistensi Pipeline ML:** Perubahan ekstraksi fitur di `core/detector.py` harus selalu selaras dengan seluruh skrip di `scripts/` agar tidak terjadi *train-serving skew*.
