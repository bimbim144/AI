# Catatan Perubahan

## 2026-12-24

- Menambahkan endpoint khusus GFPGAN: `POST /gfpgan` dan alias `POST /enhance-face`.
- Endpoint menerima `file`, `strength` (0.0–1.0, default 0.5), dan `return_base64` opsional.
- Endpoint GFPGAN hanya memperbaiki wajah; tidak menjalankan remove background atau Real-ESRGAN.
- Menambahkan pengaturan `strength` pada fungsi GFPGAN untuk mencampur hasil model dengan foto asli. Pemanggilan pipeline lama tetap memakai kekuatan penuh secara default.

## 2026-12-23

- Menyiapkan repositori GitHub dan branch `main`.
- Menambahkan `.gitignore` dan `.env.example` agar file lokal dan konfigurasi rahasia tidak ikut diunggah.
- Mengunggah model ONNX melalui Git LFS.
