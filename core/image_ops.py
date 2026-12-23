# core/image_ops.py
import io
import cv2
import numpy as np
from PIL import Image


def bytes_to_bgr(image_bytes: bytes) -> np.ndarray:
    """Mengubah raw bytes gambar upload menjadi array OpenCV BGR."""
    arr = np.frombuffer(image_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("File gambar tidak valid atau rusak.")
    return img


def rgba_to_png_bytes(rgba_img: np.ndarray) -> bytes:
    """Mengubah array RGBA menjadi bytes PNG siap kirim ke API/Frontend."""
    buf = io.BytesIO()
    Image.fromarray(rgba_img, mode="RGBA").save(buf, format="PNG")
    return buf.getvalue()


def resize_max_side(img_bgr: np.ndarray, max_side: int = 1024) -> np.ndarray:
    """Mengecilkan gambar jika sisi terpanjang melebihi batas agar inferensi CPU cepat."""
    h, w = img_bgr.shape[:2]
    longest = max(h, w)
    if longest <= max_side:
        return img_bgr

    scale = max_side / float(longest)
    new_w, new_h = int(round(w * scale)), int(round(h * scale))
    return cv2.resize(img_bgr, (new_w, new_h), interpolation=cv2.INTER_AREA)


def apply_alpha(img_bgr: np.ndarray, alpha_mask: np.ndarray) -> np.ndarray:
    """Menggabungkan BGR dan alpha mask menjadi array RGBA."""
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    return np.dstack([rgb, alpha_mask])


def composite_background(
    rgba_img: np.ndarray,
    bg_path: str | None = None,
    bg_color: tuple[int, int, int] = (255, 255, 255),
) -> np.ndarray:
    """Menempelkan subjek transparan ke gambar background atau warna solid (RGB)."""
    h, w = rgba_img.shape[:2]

    if bg_path:
        bg_pil = Image.open(bg_path).convert("RGB").resize((w, h), Image.Resampling.LANCZOS)
        bg = np.array(bg_pil, dtype=np.float32)
    else:
        bg = np.full((h, w, 3), bg_color, dtype=np.float32)

    fg = rgba_img[:, :, :3].astype(np.float32)
    alpha = (rgba_img[:, :, 3:4].astype(np.float32)) / 255.0

    blended = fg * alpha + bg * (1.0 - alpha)
    return np.clip(blended, 0, 255).astype(np.uint8)