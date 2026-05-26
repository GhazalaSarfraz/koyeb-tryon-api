from flask import Flask, request, jsonify, send_file
import os
import time
import random
import base64
from gradio_client import Client, handle_file
import urllib.request
import traceback
import shutil

app = Flask(__name__)

# Create directories for temporary storage
os.makedirs("uploads", exist_ok=True)
os.makedirs("results", exist_ok=True)

@app.route('/tryon', methods=['POST'])
def tryon():
    try:
        data = request.json
        if not data:
            return jsonify({"status": "error", "message": "No JSON payload provided"}), 400
            
        human_b64 = data.get('human_image')
        cloth_b64 = data.get('cloth_image')
        cloth_url = data.get('cloth_image_url')
        description = data.get('description', 'beautiful dress')
        
        if not human_b64:
            return jsonify({"status": "error", "message": "Missing human_image"}), 400
            
        if not cloth_b64 and not cloth_url:
            return jsonify({"status": "error", "message": "Missing cloth_image or cloth_image_url"}), 400

        timestamp = f"{int(time.time())}_{random.randint(1000, 9999)}"
        human_path = f"uploads/human_{timestamp}.jpg"
        cloth_path = f"uploads/cloth_{timestamp}.jpg"
        result_filename = f"result_{timestamp}.png"
        result_path = f"results/{result_filename}"

        # Decode human image
        with open(human_path, "wb") as fh:
            fh.write(base64.b64decode(human_b64))
            
        # Decode or download cloth image
        if cloth_b64:
            with open(cloth_path, "wb") as fh:
                fh.write(base64.b64decode(cloth_b64))
        else:
            urllib.request.urlretrieve(cloth_url, cloth_path)

        # Call Hugging Face API using environment variable
        hf_token = os.environ.get("HF_TOKEN")
        if not hf_token:
            return jsonify({"status": "error", "message": "HF_TOKEN environment variable is not set."}), 500
            
        client = Client("yisol/IDM-VTON", token=hf_token)
        
        result = client.predict(
            dict={"background": handle_file(human_path), "layers": [], "composite": None},
            garm_img=handle_file(cloth_path),
            garment_des=description,
            is_checked=True,
            is_checked_crop=False,
            denoise_steps=20,
            seed=42,
            api_name="/tryon"
        )
        
        result_file = result[0] if isinstance(result, (list, tuple)) else result
        if result_file and os.path.exists(result_file):
            shutil.copy(result_file, result_path)
            
            # Construct the public URL for the result image (using Koyeb's dynamic host)
            host = request.host_url.rstrip('/')
            image_url = f"{host}/results/{result_filename}"
            
            return jsonify({
                "status": "success",
                "image": image_url
            })
        else:
            return jsonify({"status": "error", "message": "API succeeded but image not found."}), 500

    except Exception as e:
        return jsonify({
            "status": "error",
            "message": f"Try-On Error: {str(e)}",
            "traceback": traceback.format_exc()
        }), 500

@app.route('/results/<filename>', methods=['GET'])
def get_result(filename):
    path = os.path.join("results", filename)
    if os.path.exists(path):
        return send_file(path, mimetype='image/png')
    return "File not found", 404

@app.route('/', methods=['GET'])
def health():
    return "Virtual Try-On API is running successfully on Koyeb!"

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=int(os.environ.get('PORT', 8000)))
