# demo.py
import time
import cv2
import gradio as gr
import numpy as np

from core import PhotoboothEngine, composite_background

engine = PhotoboothEngine()

BG_PRESETS = {
    "Transparan (PNG)": None,
    "Putih Bersih (#FFFFFF)": (255, 255, 255),
    "Biru Studio (#1E3A8A)": (30, 58, 138),
    "Merah Studio (#B91C1C)": (185, 28, 28),
    "Abu Gelap (#1F2937)": (31, 41, 55),
}


def run_preview(input_rgb: np.ndarray, use_gfpgan: bool, use_upscale: bool, bg_choice: str):
    if input_rgb is None:
        return None, "Silakan unggah foto terlebih dahulu."

    start = time.perf_counter()
    img_bgr = cv2.cvtColor(input_rgb, cv2.COLOR_RGB2BGR)

    rgba_out = engine.process(
        img_bgr,
        use_gfpgan=use_gfpgan,
        use_upscale=use_upscale,
    )

    bg_color = BG_PRESETS.get(bg_choice)
    if bg_color is None:
        final_img = rgba_out
    else:
        final_img = composite_background(rgba_out, bg_color=bg_color)

    elapsed = time.perf_counter() - start
    h, w = final_img.shape[:2]
    info = f"Selesai dalam {elapsed:.2f} detik | Resolusi output: {w}x{h} px"
    return final_img, info


with gr.Blocks(title="PNB-PHOTOBOOTH AI Preview") as demo:
    gr.Markdown("## PNB-PHOTOBOOTH — Uji Coba Pipeline AI (U²-Net + GFPGAN + Real-ESRGAN)")

    with gr.Row():
        with gr.Column():
            inp_image = gr.Image(label="Foto Input", type="numpy", image_mode="RGB")
            chk_gfpgan = gr.Checkbox(label="Aktifkan GFPGAN (Perhalus Wajah)", value=True)
            chk_upscale = gr.Checkbox(label="Aktifkan Real-ESRGAN (Upscale 2x)", value=True)
            dd_bg = gr.Dropdown(
                choices=list(BG_PRESETS.keys()),
                value="Transparan (PNG)",
                label="Preview Background (untuk cek detail tepi rambut)",
            )
            btn_run = gr.Button("Proses Foto", variant="primary")

        with gr.Column():
            out_image = gr.Image(label="Hasil AI", type="numpy", format="png")
            out_status = gr.Textbox(label="Status & Waktu Proses", interactive=False)

    btn_run.click(
        fn=run_preview,
        inputs=[inp_image, chk_gfpgan, chk_upscale, dd_bg],
        outputs=[out_image, out_status],
    )

if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", server_port=7860)