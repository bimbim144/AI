# main.py
import io
import os
import time
import base64
from typing import Optional

import uvicorn
from PIL import Image
from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response

from core import (
    PhotoboothEngine,
    bytes_to_bgr,
    composite_background,
    rgba_to_png_bytes,
)

load_dotenv()

app = FastAPI(title="PNB-PHOTOBOOTH AI Service", version="2.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Muat ketiga model ONNX sekali saat server menyala
engine = PhotoboothEngine()


def _hex_to_rgb(hex_color: str) -> tuple[int, int, int]:
    cleaned = hex_color.strip().lstrip("#")
    if len(cleaned) != 6:
        raise ValueError("Format warna hex harus 6 digit, contoh: #FFFFFF")
    return tuple(int(cleaned[i : i + 2], 16) for i in (0, 2, 4))


@app.get("/")
@app.get("/health")
def health_check():
    return {
        "status": "online",
        "models": {
            "u2net": True,
            "gfpgan": engine.gfpgan_sess is not None,
            "realesrgan": engine.esrgan_sess is not None,
        },
    }


@app.post("/process")
@app.post("/remove-bg")
async def process_photo(
    file: UploadFile = File(...),
    use_gfpgan: bool = Form(True),
    use_upscale: bool = Form(True),
    bg_color: Optional[str] = Form(None),
    return_base64: bool = Form(False),
):
    start_time = time.perf_counter()

    try:
        raw_bytes = await file.read()
        if not raw_bytes:
            raise HTTPException(status_code=400, detail="File gambar kosong.")

        img_bgr = bytes_to_bgr(raw_bytes)
        rgba_result = engine.process(
            img_bgr,
            use_gfpgan=use_gfpgan,
            use_upscale=use_upscale,
        )

        # Jika bg_color diisi (misal "#FFFFFF"), tempel ke background warna solid
        if bg_color and bg_color.lower() != "transparent":
            rgb_solid = composite_background(rgba_result, bg_color=_hex_to_rgb(bg_color))
            buf = io.BytesIO()
            Image.fromarray(rgb_solid, mode="RGB").save(buf, format="PNG")
            out_bytes = buf.getvalue()
        else:
            out_bytes = rgba_to_png_bytes(rgba_result)

        elapsed = round(time.perf_counter() - start_time, 2)

        if return_base64:
            b64_str = base64.b64encode(out_bytes).decode("utf-8")
            return JSONResponse(
                {
                    "status": "success",
                    "processing_time_sec": elapsed,
                    "image_base64": f"data:image/png;base64,{b64_str}",
                }
            )

        return Response(
            content=out_bytes,
            media_type="image/png",
            headers={"X-Processing-Time": str(elapsed)},
        )

    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Gagal memproses gambar: {str(e)}")


if __name__ == "__main__":
    port = int(os.getenv("API_PORT", 8001))
    uvicorn.run("main:app", host="0.0.0.0", port=port, reload=True)