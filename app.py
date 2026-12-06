from flask import Flask, render_template, request, redirect, url_for, flash, session
from flask_sqlalchemy import SQLAlchemy
from flask_login import LoginManager, UserMixin, login_user, login_required, logout_user, current_user
from werkzeug.security import generate_password_hash, check_password_hash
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
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///users.db'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False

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

MODEL = tf.keras.models.load_model(r".\saved_model\1", compile=False)

CLASS_NAMES = [
    'hairytonguedataset',
    'healthytonguedataset',
    'leokoplakiatonguedataset',
    'oralcancerdataset',
    'orallichensdataset',
    'oralthrushdataset',
]

disease_dictionary = {}

with open(r".\saved_model\details.json", 'r') as source_file:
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
    global disease_dictionary

    image_file = request.files['imagefile']
    image = Image.open(image_file)

    with io.BytesIO() as buf:
        image.save(buf, 'jpeg')
        image_bytes = buf.getvalue()

    image_arr  = read_file_as_image(image_bytes)
    img_batch  = np.expand_dims(image_arr, 0)

    predictions    = MODEL.predict(img_batch)
    predicted_class = CLASS_NAMES[np.argmax(predictions[0])]
    confidence     = np.max(predictions[0])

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
    with app.app_context():
        db.create_all()          # auto-creates users.db + table on first run
        print("✓ Database ready  →  users.db")
    app.run(debug=True)
