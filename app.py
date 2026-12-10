import os
import io
import logging


import gradio as gr
import torch
from PIL import Image
from transformers import pipeline
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


MODEL_NAME = "google/vit-base-patch16-224"


classifier = None
model_error = None




def load_model():
    global classifier, model_error


    try:
        if classifier is None:
            classifier = pipeline(
                "image-classification",
                model=MODEL_NAME,
                device=-1
            )
        return classifier
    except Exception as exc:
        model_error = str(exc)
        logger.exception("Model loading failed")
        raise RuntimeError("Image recognition model could not load.") from exc




def recognize_image(image):
    if image is None:
        return {"error": "Please upload an image."}


    try:
        model = load_model()
        results = model(image.convert("RGB"), top_k=5)


        return {
            "success": True,
            "model": MODEL_NAME,
            "predictions": [
                {
                    "label": item["label"],
                    "confidence": round(float(item["score"]), 4)
                }
                for item in results
            ]
        }


    except Exception:
        logger.exception("Image recognition failed")
        return {"error": "Recognition failed. Please try again."}




def gradio_recognition(image):
    result = recognize_image(image)


    if "error" in result:
        return result["error"]


    return {
        item["label"]: item["confidence"]
        for item in result["predictions"]
    }




app = FastAPI(title="Compliment Recognition API")


app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)




@app.get("/health")
def health():
    return {
        "status": "online",
        "model": MODEL_NAME,
        "model_loaded": classifier is not None
    }




@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(
            status_code=400,
            detail="Please upload a valid image."
        )


    try:
        contents = await file.read()


        if not contents:
            raise HTTPException(status_code=400, detail="Empty image.")


        if len(contents) > 10 * 1024 * 1024:
            raise HTTPException(
                status_code=413,
                detail="Image must be smaller than 10 MB."
            )


        image = Image.open(io.BytesIO(contents)).convert("RGB")
        result = recognize_image(image)


        if "error" in result:
            raise HTTPException(status_code=503, detail=result["error"])


        return result


    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Invalid image or prediction error")
        raise HTTPException(
            status_code=400,
            detail="Could not process this image."
        ) from exc




demo = gr.Interface(
    fn=gradio_recognition,
    inputs=gr.Image(type="pil", label="Upload an image"),
    outputs=gr.Label(num_top_classes=5, label="Recognition results"),
    title="Image Recognition",
    description="Upload an image to identify its contents."
)


app = gr.mount_gradio_app(app, demo, path="/")




if __name__ == "__main__":
    import uvicorn


    uvicorn.run(
        app,
        host="0.0.0.0",
        port=int(os.environ.get("PORT", 7860))
    )
