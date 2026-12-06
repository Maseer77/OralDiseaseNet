from flask import Flask, render_template, request, redirect, url_for, flash, session
from werkzeug.utils import secure_filename

import os
import io
import json
import numpy as np
from io import BytesIO
from PIL import Image
import tensorflow as tf

from tensorflow.keras.utils import load_img, img_to_array
from keras.applications.vgg16 import preprocess_input, decode_predictions
from tensorflow.keras.applications.resnet50 import ResNet50


# ─────────────────────────────────────────
# APP CONFIGURATION
# ─────────────────────────────────────────

app = Flask(__name__)

app.config['SECRET_KEY'] = 'oralscan-secret-key-change-in-production'


# ─────────────────────────────────────────
# ML MODEL  (loaded once at startup)
# ─────────────────────────────────────────

MODEL = tf.keras.Sequential([
    tf.keras.layers.TFSMLayer("./saved_model/1", call_endpoint="serving_default")
])

CLASS_NAMES = [
    'hairytonguedataset',
    'healthytonguedataset',
    'leokoplakiatonguedataset',
    'oralcancerdataset',
    'orallichensdataset',
    'oralthrushdataset',
]

disease_dictionary = {}

with open("./saved_model/details.json", 'r') as source_file:
    CONDITION_DATA = json.load(source_file)
    if 'disease_condition' in CONDITION_DATA:
        disease_con = CONDITION_DATA['disease_condition']


def read_file_as_image(data) -> np.ndarray:
    image = Image.open(BytesIO(data))
    image = image.resize((256, 256)).convert("RGB")
    return np.array(image)


# ─────────────────────────────────────────
# PUBLIC ROUTES
# ─────────────────────────────────────────

@app.route('/')
@app.route('/first')
def first():
    return render_template('first.html')


@app.route('/chart')
def chart():
    return render_template('chart.html')


# ─────────────────────────────────────────
# DETECTION ROUTES
# ─────────────────────────────────────────

@app.route('/index', methods=['GET'])
def index():
    return render_template('index.html')


@app.route('/index', methods=['POST'])
def predict():
    global disease_dictionary

    image_file = request.files['imagefile']
    image = Image.open(image_file).convert("RGB")

    with io.BytesIO() as buf:
        image.save(buf, 'jpeg')
        image_bytes = buf.getvalue()

    image_arr  = read_file_as_image(image_bytes)
    img_batch  = np.expand_dims(image_arr, 0).astype(np.float32)

    predictions = MODEL.predict(img_batch)
    if isinstance(predictions, dict):
        predictions = next(iter(predictions.values()))
    predicted_class = CLASS_NAMES[np.argmax(predictions[0])]
    confidence     = float(np.max(predictions[0]))

    disease_dictionary = {}
    for item in disease_con:
        if 'predicted_class' in item and item['predicted_class'] == predicted_class:
            disease_dictionary = {
                "Disease":     item.get('condition', ''),
                "Description": item.get('description', ''),
                "Symptoms":    item.get('symptoms', ''),
                "Causes":      item.get('causes', ''),
                "Treatments":  item.get('treatment', ''),
            }
            break

    return render_template(
        'index.html',
        prediction  = disease_dictionary.get("Disease"),
        description = disease_dictionary.get("Description"),
        symptoms    = disease_dictionary.get("Symptoms"),
        causes      = disease_dictionary.get("Causes"),
        treatment   = disease_dictionary.get("Treatments"),
        confidence  = confidence,
    )


# ─────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────

if __name__ == '__main__':
    app.run(debug=True)
