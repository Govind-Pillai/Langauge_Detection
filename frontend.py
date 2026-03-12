from flask import Flask, render_template, request
import requests

app = Flask(__name__)

# The URL for your FastAPI server (running your .pkl model)
FASTAPI_URL = "http://localhost:8000/predict"

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/detect", methods=["POST"])
def detect():
    user_text = request.form.get("text_input")
    
    if not user_text:
        return '<p style="color: red;">Please enter some text!</p>'

    try:
        # Communicate with your FastAPI model
        response = requests.post(FASTAPI_URL, json={"text": user_text})
        data = response.json()
        
        # We return ONLY the HTML for the result card
        return f'''
        <div class="result-card">
            <p><strong>Input:</strong> {user_text}</p>
            <p><strong>Language:</strong> <span class="lang-name">{data['language']}</span></p>
            <p><strong>Confidence:</strong> {round(data['confidence'] * 100, 2)}%</p>
        </div>
        '''
    except Exception as e:
        return f'<p style="color: red;">Error: {str(e)}</p>'

if __name__ == "__main__":
    app.run(port=5000, debug=True)