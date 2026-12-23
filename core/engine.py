# core/engine.py
import os
import cv2
import numpy as np
import onnxruntime as ort
from dotenv import load_dotenv

from core.refine_edges import refine_alpha_mask, decontaminate_edges
from core.image_ops import resize_max_side, apply_alpha

load_dotenv()


class PhotoboothEngine:
    def __init__(self):
        providers = ["CPUExecutionProvider"]

        u2net_path = os.getenv("MODEL_PATH", "models/u2net_custom.onnx")
        gfpgan_path = os.getenv("GFPGAN_PATH", "models/gfpgan_1.4.onnx")
        esrgan_path = os.getenv("ESRGAN_PATH", "models/realesrgan_x2.onnx")

        if not os.path.exists(u2net_path):
            raise FileNotFoundError(f"Model utama tidak ditemukan di: {u2net_path}")

        self.u2net_sess = ort.InferenceSession(u2net_path, providers=providers)
        self.u2net_input = self.u2net_sess.get_inputs()[0].name

        # Model enhancement opsional (tidak error jika file belum dipindah ke models/)
        self.gfpgan_sess = (
            ort.InferenceSession(gfpgan_path, providers=providers)
            if os.path.exists(gfpgan_path)
            else None
        )
        self.esrgan_sess = (
            ort.InferenceSession(esrgan_path, providers=providers)
            if os.path.exists(esrgan_path)
            else None
        )

        self.face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )

    def predict_mask(self, img_bgr: np.ndarray) -> np.ndarray:
        """Menghasilkan alpha mask (0-255) menggunakan u2net_custom.onnx."""
        orig_h, orig_w = img_bgr.shape[:2]

        rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(rgb, (320, 320), interpolation=cv2.INTER_LINEAR)

        inp = resized.astype(np.float32) / 255.0
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        inp = (inp - mean) / std
        inp = np.transpose(inp, (2, 0, 1))[None, ...]

        pred = self.u2net_sess.run(None, {self.u2net_input: inp})[0][0, 0]
        pred_norm = (pred - pred.min()) / (pred.max() - pred.min() + 1e-8)
        mask = (pred_norm * 255.0).astype(np.uint8)

        return cv2.resize(mask, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)

    def enhance_faces(self, img_bgr: np.ndarray, strength: float = 1.0) -> np.ndarray:
        """Memperhalus wajah dengan GFPGAN dan mengatur kekuatan hasilnya (0-1)."""
        if not 0.0 <= strength <= 1.0:
            raise ValueError("strength harus berada di antara 0.0 dan 1.0.")
        if self.gfpgan_sess is None or strength == 0.0:
            return img_bgr

        result = img_bgr.copy()
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        faces = self.face_cascade.detectMultiScale(
            gray, scaleFactor=1.15, minNeighbors=5, minSize=(60, 60)
        )

        h_img, w_img = img_bgr.shape[:2]
        input_name = self.gfpgan_sess.get_inputs()[0].name

        for (x, y, w, h) in faces:
            pad = int(w * 0.35)
            x1, y1 = max(0, x - pad), max(0, y - pad)
            x2, y2 = min(w_img, x + w + pad), min(h_img, y + h + pad)

            crop = img_bgr[y1:y2, x1:x2]
            orig_h, orig_w = crop.shape[:2]

            inp = cv2.resize(crop, (512, 512), interpolation=cv2.INTER_LINEAR)
            inp = cv2.cvtColor(inp, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            inp = (inp - 0.5) / 0.5
            inp = np.transpose(inp, (2, 0, 1))[None, ...]

            out = self.gfpgan_sess.run(None, {input_name: inp})[0][0]
            out = np.clip((np.transpose(out, (1, 2, 0)) * 0.5 + 0.5) * 255.0, 0, 255).astype(np.uint8)
            restored = cv2.resize(
                cv2.cvtColor(out, cv2.COLOR_RGB2BGR),
                (orig_w, orig_h),
                interpolation=cv2.INTER_LANCZOS4,
            )

            # Soft feather mask agar kotak tempelan wajah tidak terlihat kasar
            blend_mask = np.ones((orig_h, orig_w), dtype=np.float32)
            border = max(8, int(min(orig_h, orig_w) * 0.12))
            blend_mask[:border, :] = 0
            blend_mask[-border:, :] = 0
            blend_mask[:, :border] = 0
            blend_mask[:, -border:] = 0
            blend_mask = cv2.GaussianBlur(blend_mask, (0, 0), sigmaX=border / 2.0)[..., None]

            # Strength mengatur campuran hasil GFPGAN dengan foto asli.
            face_alpha = blend_mask * strength
            result[y1:y2, x1:x2] = (
                restored * face_alpha + crop * (1.0 - face_alpha)
            ).astype(np.uint8)

        return result

    def upscale_2x(self, img_bgr: np.ndarray) -> np.ndarray:
        """Meningkatkan ketajaman dan resolusi foto 2x dengan Real-ESRGAN."""
        if self.esrgan_sess is None:
            return img_bgr

        h, w = img_bgr.shape[:2]
        h_even, w_even = h - (h % 2), w - (w % 2)
        img_even = img_bgr[:h_even, :w_even]

        inp = cv2.cvtColor(img_even, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        inp = np.transpose(inp, (2, 0, 1))[None, ...]

        input_name = self.esrgan_sess.get_inputs()[0].name
        out = self.esrgan_sess.run(None, {input_name: inp})[0][0]
        out = np.clip(np.transpose(out, (1, 2, 0)) * 255.0, 0, 255).astype(np.uint8)
        return cv2.cvtColor(out, cv2.COLOR_RGB2BGR)

    def process(
        self,
        img_bgr: np.ndarray,
        use_gfpgan: bool = True,
        use_upscale: bool = True,
        max_input_side: int = 1024,
    ) -> np.ndarray:
        """Pipeline lengkap: Resize -> Cutout -> Refine Edges -> GFPGAN -> Real-ESRGAN."""
        img_work = resize_max_side(img_bgr, max_side=max_input_side)

        raw_alpha = self.predict_mask(img_work)
        clean_alpha = refine_alpha_mask(img_work, raw_alpha)
        clean_bgr = decontaminate_edges(img_work, clean_alpha)

        if use_gfpgan:
            clean_bgr = self.enhance_faces(clean_bgr)

        if use_upscale and self.esrgan_sess is not None:
            clean_bgr = self.upscale_2x(clean_bgr)
            h, w = clean_bgr.shape[:2]
            clean_alpha = cv2.resize(clean_alpha, (w, h), interpolation=cv2.INTER_LINEAR)

        return apply_alpha(clean_bgr, clean_alpha)
