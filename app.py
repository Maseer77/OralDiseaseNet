from flask import Flask, render_template, request

import os
import io
import json
import threading
import numpy as np
from io import BytesIO
from PIL import Image

try:
    from ai_edge_litert.interpreter import Interpreter
except ImportError:
    try:
        from tflite_runtime.interpreter import Interpreter
    except ImportError:
        import tensorflow as tf
        Interpreter = tf.lite.Interpreter


# ─────────────────────────────────────────
# APP CONFIGURATION
# ─────────────────────────────────────────

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

app = Flask(__name__)


# ─────────────────────────────────────────
# ML MODEL  (loaded once at startup)
# ─────────────────────────────────────────

MODEL_PATH = os.path.join(BASE_DIR, 'saved_model', 'model.tflite')
GATE_MODEL_PATH = os.path.join(BASE_DIR, 'saved_model', 'oral_gate.tflite')
PROTOTYPES_PATH = os.path.join(BASE_DIR, 'saved_model', 'oral_prototypes.npz')
DETAILS_PATH = os.path.join(BASE_DIR, 'saved_model', 'details.json')

INTERPRETER = Interpreter(model_path=MODEL_PATH)
INTERPRETER.allocate_tensors()
INPUT_DETAILS = INTERPRETER.get_input_details()
OUTPUT_DETAILS = INTERPRETER.get_output_details()
MODEL_LOCK = threading.Lock()

GATE_INTERPRETER = Interpreter(model_path=GATE_MODEL_PATH)
GATE_INTERPRETER.allocate_tensors()
GATE_INPUT_DETAILS = GATE_INTERPRETER.get_input_details()
GATE_OUTPUT_DETAILS = GATE_INTERPRETER.get_output_details()
GATE_LOCK = threading.Lock()

_proto_data = np.load(PROTOTYPES_PATH)
ORAL_CENTROID = _proto_data['centroid'].astype(np.float32)
ORAL_PROTOTYPES = _proto_data['prototypes'].astype(np.float32)
ORAL_CENTROID_THRESHOLD = 0.50
ORAL_PROTO_THRESHOLD = 0.50

CLASS_NAMES = [
    'hairytonguedataset',
    'healthytonguedataset',
    'leokoplakiatonguedataset',
    'oralcancerdataset',
    'orallichensdataset',
    'oralthrushdataset',
]

disease_con = []
with open(DETAILS_PATH, 'r', encoding='utf-8') as source_file:
    CONDITION_DATA = json.load(source_file)
    if 'disease_condition' in CONDITION_DATA:
        disease_con = CONDITION_DATA['disease_condition']


def read_file_as_image(data) -> np.ndarray:
    image = Image.open(BytesIO(data))
    image = image.resize((256, 256)).convert("RGB")
    return np.array(image)


def is_oral_image(image: Image.Image) -> bool:
    """Reject non-oral uploads (sky, buildings, objects, documents) using MobileNetV2 embeddings."""
    arr = np.array(image.resize((224, 224)).convert("RGB"), dtype=np.float32)
    arr = (arr / 127.5) - 1.0  # MobileNetV2 preprocess_input
    batch = np.expand_dims(arr, 0).astype(GATE_INPUT_DETAILS[0]['dtype'])
    with GATE_LOCK:
        GATE_INTERPRETER.set_tensor(GATE_INPUT_DETAILS[0]['index'], batch)
        GATE_INTERPRETER.invoke()
        emb = GATE_INTERPRETER.get_tensor(GATE_OUTPUT_DETAILS[0]['index'])[0].copy()
    emb = emb / (np.linalg.norm(emb) + 1e-8)
    c_sim = float(emb @ ORAL_CENTROID)
    proto_sim = float(np.max(emb @ ORAL_PROTOTYPES.T))
    return c_sim >= ORAL_CENTROID_THRESHOLD and proto_sim >= ORAL_PROTO_THRESHOLD


def run_inference(img_batch: np.ndarray) -> np.ndarray:
    input_tensor = img_batch.astype(INPUT_DETAILS[0]['dtype'])
    with MODEL_LOCK:
        INTERPRETER.set_tensor(INPUT_DETAILS[0]['index'], input_tensor)
        INTERPRETER.invoke()
        return INTERPRETER.get_tensor(OUTPUT_DETAILS[0]['index']).copy()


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
    image_file = request.files.get('imagefile')
    if not image_file or image_file.filename == '':
        return render_template(
            'index.html',
            error_message='Please select an image file before clicking Analyse Image.',
        )

    try:
        image = Image.open(image_file).convert('RGB')
    except Exception:
        return render_template(
            'index.html',
            error_message='Could not read this file as an image. Please upload a valid JPG, PNG, JPEG, or WEBP photo.',
        )

    if not is_oral_image(image):
        return render_template(
            'index.html',
            error_message='No oral or tongue region detected. Please upload a clear, close-up photograph of the mouth or tongue — non-oral images (such as skies, buildings, objects, or documents) cannot be analyzed.',
        )

    with io.BytesIO() as buf:
        image.save(buf, 'jpeg')
        image_bytes = buf.getvalue()

    image_arr  = read_file_as_image(image_bytes)
    img_batch  = np.expand_dims(image_arr, 0)

    predictions     = run_inference(img_batch)
    predicted_class = CLASS_NAMES[int(np.argmax(predictions[0]))]
    confidence      = float(np.max(predictions[0]))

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
    port = int(os.environ.get('PORT', 5000))
    app.run(host='0.0.0.0', port=port, debug=os.environ.get('FLASK_DEBUG', '0') == '1')
