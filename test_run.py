# test_run.py
import os
import time
from PIL import Image
from core import PhotoboothEngine, bytes_to_bgr, composite_background

INPUT_DIR = "samples/input"
OUTPUT_DIR = "samples/output"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# 1. Cek status ketiga model ONNX
print("Memuat engine AI...")
t0 = time.perf_counter()
engine = PhotoboothEngine()
print(f"Engine siap dalam {time.perf_counter() - t0:.2f} detik:")
print(f"  - U2-Net Custom : AKTIF")
print(f"  - GFPGAN v1.4   : {'AKTIF' if engine.gfpgan_sess else 'TIDAK DITEMUKAN (dilewati)'}")
print(f"  - Real-ESRGAN   : {'AKTIF' if engine.esrgan_sess else 'TIDAK DITEMUKAN (dilewati)'}")

# 2. Ambil otomatis foto pertama di samples/input/
valid_ext = (".jpg", ".jpeg", ".png", ".webp")
images = [f for f in os.listdir(INPUT_DIR) if f.lower().endswith(valid_ext)]
if not images:
    raise FileNotFoundError(
        f"Belum ada foto di '{INPUT_DIR}'. Taruh 1 foto (.jpg/.png) di sana lalu jalankan ulang."
    )

input_path = os.path.join(INPUT_DIR, images[0])
print(f"\nMemproses foto: {input_path} ...")

with open(input_path, "rb") as f:
    img_bgr = bytes_to_bgr(f.read())

# 3. Jalankan pipeline lengkap (U2-Net -> Refine Edges -> GFPGAN -> Real-ESRGAN)
t_proc = time.perf_counter()
hasil_rgba = engine.process(img_bgr, use_gfpgan=True, use_upscale=True)
elapsed = time.perf_counter() - t_proc

# 4. Simpan hasil transparan & preview background putih
out_png = os.path.join(OUTPUT_DIR, "hasil_transparan.png")
out_preview = os.path.join(OUTPUT_DIR, "hasil_preview_putih.jpg")

Image.fromarray(hasil_rgba, mode="RGBA").save(out_png)
preview_rgb = composite_background(hasil_rgba, bg_color=(255, 255, 255))
Image.fromarray(preview_rgb, mode="RGB").save(out_preview, quality=95)

h, w = hasil_rgba.shape[:2]
print(f"\nSUKSES! Selesai dalam {elapsed:.2f} detik (Resolusi output: {w}x{h} px)")
print(f"  -> PNG Transparan   : {out_png}")
print(f"  -> Preview BG Putih : {out_preview}")