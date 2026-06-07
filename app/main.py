from fastapi import FastAPI, UploadFile, File, HTTPException
from app.inference import predict_image, MODEL_VERSION


app = FastAPI(
    title="Cancer Detection - Inference API",
    description="API for running image classification with a PyTorch model.",
    version="0.1.0",
)


@app.get("/health")
def health():
    return {
        "status": "ok",
        "model_version": MODEL_VERSION,
    }


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    # Check content type
    if file.content_type not in ["image/jpeg", "image/png"]:
        raise HTTPException(
            status_code=400,
            detail="Invalid file type. Please upload a JPEG or PNG image.",
        )

    # Read uploaded file into bytes
    image_bytes = await file.read()

    # Prevent empty uploads
    if len(image_bytes) == 0:
        raise HTTPException(
            status_code=400,
            detail="Uploaded file is empty.",
        )

    try:
        result = predict_image(image_bytes)
    except ValueError as e:
        raise HTTPException(
            status_code=400,
            detail=str(e),
        )
    except Exception:
        raise HTTPException(
            status_code=500,
            detail="Model inference failed.",
        )

    return result