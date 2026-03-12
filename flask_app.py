from flask import Flask, render_template, request
import os
from transformers import pipeline

# 1. Define the path clearly
model_dir = os.path.abspath("./my_language_detector")

app = Flask(__name__)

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

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/detect", methods=["POST"])
def detect():
    user_text = request.form.get("text_input")
    
    if not user_text:
        return '<p style="color: red;">Please enter some text!</p>'

    if pipe is None:
        return '<p style="color: red;">Error: Model is not loaded or available.</p>'
        
    try:
        # Predict using the loaded model
        result = pipe(user_text)[0]
        language = result['label']
        confidence = result['score']
        
        # We return ONLY the HTML for the result card
        return f'''
        <div class="result-card">
            <p><strong>Input:</strong> {user_text}</p>
            <p><strong>Language:</strong> <span class="lang-name">{language}</span></p>
            <p><strong>Confidence:</strong> {round(confidence * 100, 2)}%</p>
        </div>
        '''
    except Exception as e:
        return f'<p style="color: red;">Error: {str(e)}</p>'

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
