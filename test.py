import os
from transformers import pipeline

# 1. Define the path clearly
model_dir = os.path.abspath("./my_language_detector")

# 2. Initialize pipe as None so we can check it later
pipe = None

# 3. Try to load the model
if os.path.exists(model_dir):
    try:
        # This creates the 'pipe' variable
        pipe = pipeline("text-classification", model=model_dir)
        print("✅ Model loaded successfully from local folder!")
    except Exception as e:
        print(f"❌ Error during loading: {e}")
else:
    print(f"❌ Error: Folder not found at {model_dir}")
    print("Check if the folder name is spelled exactly 'final_language_model'")

# 4. Only run the prediction if pipe was successfully created
if pipe is not None:
    result = pipe("നമസ്കാരം")
    print(f"Result: {result}")
else:
    print("🚫 Cannot predict because the model failed to load.")