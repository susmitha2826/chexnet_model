from flask import Flask, request, jsonify
from model import load_model, predict
from PIL import Image
import io

app = Flask(__name__)
model = load_model()

@app.route('/analyze', methods=['POST'])
def analyze():
    if 'image' not in request.files:
        return jsonify({"error": "No image provided"}), 400

    img_file = request.files['image']
    pil_image = Image.open(io.BytesIO(img_file.read()))

    # Debug: show basic info about the image
    print("✅ Received image:", pil_image.format, pil_image.size, pil_image.mode)

    result = predict(model, pil_image)

    # Debug: print the raw result
    print("🔍 Prediction result:", result)

    return jsonify(result)

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=6000)
