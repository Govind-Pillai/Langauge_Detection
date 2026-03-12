from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import os
from transformers import pipeline

# 1. Define the path clearly
model_dir = os.path.abspath("./my_language_detector")

app = FastAPI()

# Initialize pipe as None so we can check it later
pipe = None

# Load the model from the directory at startup
if os.path.exists(model_dir):
    try:
        # This creates the 'pipe' variable
        pipe = pipeline("text-classification", model=model_dir)
        print("✅ Model loaded successfully from local folder!")
    except Exception as e:
        print(f"❌ Error during loading: {e}")
else:
    print(f"❌ Error: Folder not found at {model_dir}")
    print("Check if the folder name is spelled exactly 'my_language_detector'")


class TextData(BaseModel):
    text: str

@app.post("/predict")
async def predict(data: TextData):
    # Check if the model loaded successfully before predicting
    if pipe is None:
        raise HTTPException(status_code=503, detail="Model is not loaded or available.")
    
    result = pipe(data.text)[0]
    return {
        "language": result['label'],
        "confidence": result['score']
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)