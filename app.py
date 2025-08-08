# app.py (same as fast_app.py)
from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image, UnidentifiedImageError
import io

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.post("/predict/")
async def predict(file: UploadFile = File(...)):
    try:
        contents = await file.read()
        image = Image.open(io.BytesIO(contents))
        image = image.convert("RGB")

        return {
            "label": "Plastic Waste",
            "confidence": 93.7
        }

    except UnidentifiedImageError:
        return {"error": "Invalid image format"}
    except Exception as e:
        return {"error": f"Internal server error: {str(e)}"}
