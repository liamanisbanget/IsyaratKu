# Design System — webIsyaratKu

## 1. Arah Visual & Gaya
- **Konsep:** Bersih, hangat, humanis, dan fungsional (modern editorial / minimal utility).
- **Hindari:** Gradasi ungu/biru tua, efek neon/glow berlebihan, glassmorphism kabur, dan emoji di judul atau tombol.
- **Fokus Utama:** Area kamera deteksi bahasa isyarat dan hasil teks terjemahan harus menjadi pusat perhatian dengan kontras tinggi dan ruang kosong (*whitespace*) yang lega.

## 2. Palet Warna
- **Background Utama:** `#F8FAFC` (putih abu-abu sangat lembut)
- **Surface / Kartu:** `#FFFFFF` (putih bersih)
- **Border Halus:** `1px solid #E2E8F0`
- **Teks Utama:** `#0F172A` (charcoal gelap, bukan hitam pekat)
- **Teks Sekunder / Deskripsi:** `#475569`
- **Aksen Utama (Tombol & Indikator Aktif):** `#2563EB` (biru bersih) atau ubah sesuai selera, misalnya `#0D9488` (teal tenang)
- **Hover Aksen:** `#1D4ED8` (biru sedikit lebih gelap)
- **Status Sukses / Kamera Aktif:** `#16A34A` (hijau lembut)
- **Status Berhenti / Peringatan:** `#DC2626` (merah lembut)

## 3. Tipografi (Google Fonts)
- **Heading & Judul:** `'Plus Jakarta Sans'`, sans-serif (weight: 600, 700)
- **Body & Teks Terjemahan:** `'DM Sans'`, sans-serif (weight: 400, 500)
- **Hierarki:**
  - Judul Halaman (H1): `1.75rem – 2.25rem`, letter-spacing `-0.02em`
  - Teks Hasil Terjemahan Isyarat: `1.5rem – 2rem`, bold, mudah dibaca dari jarak jauh
  - Label & Info Kecil: `0.875rem`, warna teks sekunder

## 4. Tata Letak (Layout) & Spacing
- **Gunakan grid 2 kolom asimetris** pada layar desktop:
  - Kolom kiri (lebih lebar, ~65%): Area video/kamera deteksi isyarat dengan rasio rapi (`aspect-video` atau `rounded-xl`).
  - Kolom kanan (~35%): Panel hasil terjemahan *real-time*, riwayat kata yang terdeteksi, dan tombol kontrol (Mulai/Berhenti/Hapus).
- **Layar Mobile:** Tumpuk secara vertikal (kamera di atas, hasil terjemahan di bawah).
- **Padding:** Minimal `24px` (`p-6`) di dalam kartu dan jarak antar elemen `16px–24px`.

## 5. Komponen UI
- **Kartu:** Gunakan sudut tegas yang rapi (`border-radius: 12px` / `rounded-xl`), `border: 1px solid #E2E8F0`, tanpa *drop shadow* tebal (maksimal shadow sangat tipis: `0 1px 2px rgba(0,0,0,0.04)`).
- **Tombol:** Tinggi nyaman (`py-2.5 px-5`), radius `8px` (`rounded-lg`), teks jelas tanpa huruf kapital semua.
- **Ikon:** Gunakan **Lucide Icons** (`lucide`) secara konsisten, jangan gunakan emoji.
- **Navigasi Atas (Navbar):** Sederhana, latar `#FFFFFF` dengan border bawah tipis `1px solid #E2E8F0`, cukup berisi nama/logo **webIsyaratKu** dan navigasi singkat.