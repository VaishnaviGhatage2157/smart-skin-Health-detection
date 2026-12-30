from fastapi import FastAPI, UploadFile, File, HTTPException
from PIL import Image, UnidentifiedImageError
from io import BytesIO
from src.inference import predict

app = FastAPI(title="Smart Skin Health Detection API", version="1.0.0",
              description="Educational image-classification API; not for clinical use.")

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/predict")
async def predict_image(file: UploadFile = File(...)):
    if file.content_type not in {"image/jpeg", "image/png", "image/webp"}:
        raise HTTPException(status_code=415, detail="Upload a JPEG, PNG or WEBP image.")
    try:
        image = Image.open(BytesIO(await file.read())).convert("RGB")
        return {"predictions": predict(image), "notice": "Educational output only; not a medical diagnosis."}
    except UnidentifiedImageError:
        raise HTTPException(status_code=400, detail="Invalid image file.")
    except FileNotFoundError as e:
        raise HTTPException(status_code=503, detail=str(e))
