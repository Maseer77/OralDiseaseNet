from flask import Flask, render_template, request, redirect, url_for, flash
from flask_sqlalchemy import SQLAlchemy
from flask_login import LoginManager, UserMixin, login_user, login_required, logout_user, current_user
from werkzeug.security import generate_password_hash, check_password_hash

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

app.config['SECRET_KEY'] = os.environ.get('SECRET_KEY', 'oralscan-secret-key-change-in-production')
database_url = os.environ.get('DATABASE_URL', f"sqlite:///{os.path.join(BASE_DIR, 'instance', 'users.db')}")
if database_url.startswith('postgres://'):
    database_url = database_url.replace('postgres://', 'postgresql://', 1)
app.config['SQLALCHEMY_DATABASE_URI'] = database_url
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False

os.makedirs(os.path.join(BASE_DIR, 'instance'), exist_ok=True)

# ─────────────────────────────────────────
# EXTENSIONS
# ─────────────────────────────────────────

db = SQLAlchemy(app)

login_manager = LoginManager(app)
login_manager.login_view = 'login'
login_manager.login_message = 'Please log in to access the detection tool.'
login_manager.login_message_category = 'warning'


# ─────────────────────────────────────────
# USER MODEL
# ─────────────────────────────────────────

class User(UserMixin, db.Model):
    __tablename__ = 'users'

    id            = db.Column(db.Integer, primary_key=True)
    username      = db.Column(db.String(80),  unique=True, nullable=False)
    email         = db.Column(db.String(120), unique=True, nullable=False)
    password_hash = db.Column(db.String(256), nullable=False)

    def set_password(self, password):
        self.password_hash = generate_password_hash(password)

    def check_password(self, password):
        return check_password_hash(self.password_hash, password)

    def __repr__(self):
        return f'<User {self.username}>'


@login_manager.user_loader
def load_user(user_id):
    return User.query.get(int(user_id))


# ─────────────────────────────────────────
# ML MODEL  (loaded once at startup)
# ─────────────────────────────────────────

MODEL_PATH = os.path.join(BASE_DIR, 'saved_model', 'model.tflite')
DETAILS_PATH = os.path.join(BASE_DIR, 'saved_model', 'details.json')

INTERPRETER = Interpreter(model_path=MODEL_PATH)
INTERPRETER.allocate_tensors()
INPUT_DETAILS = INTERPRETER.get_input_details()
OUTPUT_DETAILS = INTERPRETER.get_output_details()
MODEL_LOCK = threading.Lock()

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
# AUTH ROUTES
# ─────────────────────────────────────────

@app.route('/signup', methods=['GET', 'POST'])
def signup():
    if current_user.is_authenticated:
        return redirect(url_for('index'))

    if request.method == 'POST':
        username = request.form.get('username', '').strip()
        email    = request.form.get('email', '').strip().lower()
        password = request.form.get('password', '')
        confirm  = request.form.get('confirm_password', '')

        # ── Validation ──
        error = None
        if not username or not email or not password or not confirm:
            error = 'All fields are required.'
        elif len(username) < 3:
            error = 'Username must be at least 3 characters.'
        elif len(password) < 6:
            error = 'Password must be at least 6 characters.'
        elif password != confirm:
            error = 'Passwords do not match.'
        elif User.query.filter_by(username=username).first():
            error = 'Username already taken. Please choose another.'
        elif User.query.filter_by(email=email).first():
            error = 'An account with this email already exists.'

        if error:
            flash(error, 'danger')
            return render_template('signup.html',
                                   username=username, email=email)

        # ── Create user ──
        new_user = User(username=username, email=email)
        new_user.set_password(password)
        db.session.add(new_user)
        db.session.commit()

        flash('Account created successfully! Please log in.', 'success')
        return redirect(url_for('login'))

    return render_template('signup.html')


@app.route('/login', methods=['GET', 'POST'])
def login():
    if current_user.is_authenticated:
        return redirect(url_for('index'))

    if request.method == 'POST':
        identifier = request.form.get('identifier', '').strip()
        password   = request.form.get('password', '')
        remember   = bool(request.form.get('remember'))

        if not identifier or not password:
            flash('Please enter your username/email and password.', 'danger')
            return render_template('login.html', identifier=identifier)

        # Allow login with username OR email
        user = (User.query.filter_by(username=identifier).first() or
                User.query.filter_by(email=identifier.lower()).first())

        if user is None or not user.check_password(password):
            flash('Invalid credentials. Please try again.', 'danger')
            return render_template('login.html', identifier=identifier)

        login_user(user, remember=remember)
        flash(f'Welcome back, {user.username}!', 'success')

        next_page = request.args.get('next')
        return redirect(next_page or url_for('index'))

    return render_template('login.html')


@app.route('/logout')
@login_required
def logout():
    logout_user()
    flash('You have been logged out.', 'info')
    return redirect(url_for('first'))


# ─────────────────────────────────────────
# PROTECTED ROUTES  (login required)
# ─────────────────────────────────────────

@app.route('/index', methods=['GET'])
@login_required
def index():
    return render_template('index.html')


@app.route('/index', methods=['POST'])
@login_required
def predict():
    image_file = request.files.get('imagefile')
    if not image_file or image_file.filename == '':
        flash('Please upload an image file.', 'warning')
        return redirect(url_for('index'))

    image = Image.open(image_file).convert('RGB')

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


# Ensure database tables exist on startup (both Gunicorn and direct python execution)
with app.app_context():
    db.create_all()


# ─────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────

if __name__ == '__main__':
    print("✓ Database ready  →  users.db")
    port = int(os.environ.get('PORT', 5000))
    app.run(host='0.0.0.0', port=port, debug=os.environ.get('FLASK_DEBUG', '0') == '1')
