# core/refine_edges.py
import cv2
import numpy as np


def refine_alpha_mask(img_bgr: np.ndarray, alpha_mask: np.ndarray) -> np.ndarray:
    """Membersihkan noise kecil dan menghaluskan tepi alpha mask mengikuti kontur gambar."""
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    cleaned = cv2.morphologyEx(alpha_mask, cv2.MORPH_OPEN, kernel, iterations=1)
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, kernel, iterations=1)

    if hasattr(cv2, "ximgproc"):
        guided = cv2.ximgproc.guidedFilter(
            guide=img_bgr, src=cleaned, radius=4, eps=1e-2
        )
        return np.clip(guided, 0, 255).astype(np.uint8)

    smooth = cv2.bilateralFilter(cleaned, d=5, sigmaColor=35, sigmaSpace=35)
    return cv2.GaussianBlur(smooth, (3, 3), 0)


def decontaminate_edges(img_bgr: np.ndarray, alpha_mask: np.ndarray) -> np.ndarray:
    """Menghilangkan color bleed / halo background pada piksel tepi semi-transparan."""
    alpha_f = alpha_mask.astype(np.float32) / 255.0
    edge_zone = (alpha_f > 0.04) & (alpha_f < 0.92)

    if not np.any(edge_zone):
        return img_bgr

    solid_fg = (alpha_f >= 0.92).astype(np.float32)
    fg_weighted = img_bgr.astype(np.float32) * solid_fg[..., None]

    fg_blur = cv2.GaussianBlur(fg_weighted, (15, 15), 0)
    weight_blur = cv2.GaussianBlur(solid_fg, (15, 15), 0)[..., None] + 1e-6
    estimated_fg = fg_blur / weight_blur

    result = img_bgr.astype(np.float32)
    result[edge_zone] = (
        0.65 * estimated_fg[edge_zone] + 0.35 * result[edge_zone]
    )
    return np.clip(result, 0, 255).astype(np.uint8)