# app.py
from flask import Flask, render_template, request, redirect, url_for
import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing import image as kimage
import json
from utils import heuristic_inference

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'static/uploads'
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# Load model and classes mapping
MODEL_PATH = os.path.join('model', 'lung_model.h5')
CLASSES_PATH = os.path.join('model', 'classes.json')
model = None
class_map = None

if os.path.exists(MODEL_PATH):  
    model = tf.keras.models.load_model(MODEL_PATH)
    print("✅ Loaded model from", MODEL_PATH)
else:
    print("⚠️ model/lung_model.h5 not found. Run train_model.py first and place model in /model.")

if os.path.exists(CLASSES_PATH):
    with open(CLASSES_PATH, 'r') as f:
        class_map = json.load(f)  # index -> class_name (strings)
    # convert keys to integers (json saves keys as strings)
    class_map = {int(k): v for k, v in class_map.items()}
    print("✅ Loaded class mapping:", class_map)
else:
    print("⚠️ model/classes.json not found. Predictions will show numeric indices.")

@app.route('/')
def index():
    return render_template('index.html')

def prepare_image(img_path, target_size=(224,224)):
    img = kimage.load_img(img_path, target_size=target_size)
    arr = kimage.img_to_array(img)
    arr = arr / 255.0
    arr = np.expand_dims(arr, axis=0)
    return arr

@app.route('/predict', methods=['POST'])
def predict():
    # Read form inputs
    age = int(request.form.get('age', 45))
    smoker = request.form.get('smoker', 'no')
    pack_years = float(request.form.get('pack_years', 0))
    air_pollution = float(request.form.get('air_pollution', 5))
    radon_exposure = float(request.form.get('radon_exposure', 0))
    family_history = request.form.get('family_history', 'no')
    symptoms = request.form.getlist('symptoms')

    # Handle uploaded image 
    uploaded_file = request.files.get('image')
    pred_label = None
    pred_confidence = None

    if uploaded_file and uploaded_file.filename != '':
        fname = "input_" + uploaded_file.filename
        save_path = os.path.join(app.config['UPLOAD_FOLDER'], fname)
        uploaded_file.save(save_path)

        if model is not None:
            img_arr = prepare_image(save_path)
            preds = model.predict(img_arr)[0]  # softmax vector
            idx = int(np.argmax(preds))
            pred_confidence = float(preds[idx])
            pred_label = class_map.get(idx, str(idx)) if class_map else str(idx)
        else:
            # If model missing, fallback to heuristic label
            pred_label = "Model not available"
            pred_confidence = 0.0
    else:
        pred_label = "No image uploaded"
        pred_confidence = 0.0

    # Heuristic causes calculation
    prob, cause_pct = heuristic_inference(
        age=age,
        smoker=(smoker == 'yes'),
        pack_years=pack_years,
        air_pollution=air_pollution,
        radon_exposure=radon_exposure,
        family_history=(family_history == 'yes'),
        symptoms_count=len(symptoms)
    )

    # Build precautions based on cause_pct
    precautions = []
    if cause_pct.get("Tobacco / Smoking", 0) > 10:
        precautions.append("Stop smoking immediately and avoid second-hand smoke.")
    if cause_pct.get("Air Pollution", 0) > 10:
        precautions.append("Wear a mask outdoors and improve indoor air quality (air purifiers).")
    if cause_pct.get("Radon Gas", 0) > 10:
        precautions.append("Get home radon tested and improve ventilation if high.")
    if cause_pct.get("Family History", 0) > 10:
        precautions.append("Schedule regular lung screenings and consider genetic counseling.")
    if not precautions:
        precautions.append("Maintain healthy lifestyle: balanced diet, exercise, and regular checkups.")

    # Medical advice message
    medical_advice = ("If prediction indicates cancerous class, consult a pulmonologist/oncologist for CT/PET and biopsy."
                      if pred_label != "No image uploaded" and pred_label != "Model not available" 
                      else
                      "Upload a lung image for model prediction or train/load the model.")

    result = {
        "pred_label": pred_label,
        "pred_confidence": f"{pred_confidence*100:.1f}%",
        "heuristic_confidence": f"{prob*100:.1f}%",
        "cause_pct": cause_pct,
        "precautions": precautions,
        "medical_advice": medical_advice
    }

    return render_template('result.html', result=result, inputs=request.form)

if __name__ == '__main__':
    app.run(debug=True)

