"""
Flask Application — AI Healthcare Diagnosis Assistant.

Routes:
  GET  /              → Home page (symptom checker) [login required]
  POST /predict       → Disease prediction API
  GET  /vaccination   → Vaccination schedule page
  GET  /schemes       → Government healthcare schemes page
  GET  /api/symptoms  → Full symptom list for autocomplete
  GET  /login         → Login page
  GET  /register      → Registration page
  GET  /logout        → Logout
  GET  /history       → User prediction history
"""

import os
import sys
import json
import logging
from functools import wraps
from flask import Flask, render_template, request, jsonify, redirect, url_for, session, flash

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config
from ml.predictor import DiseasePredictor
from database.db import (
    log_prediction, get_stats, register_user, authenticate_user,
    get_user_by_id, get_user_predictions
)

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s')
logger = logging.getLogger(__name__)

# Initialize Flask
app = Flask(__name__)
app.secret_key = config.SECRET_KEY

# Initialize predictor (lazy loading)
predictor = DiseasePredictor()


# ═══════════════════════════════════════════════════════════════════════════════
# AUTH HELPERS
# ═══════════════════════════════════════════════════════════════════════════════

def login_required(f):
    """Decorator to require login for a route."""
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if 'user_id' not in session:
            flash('Please log in to access this page.', 'warning')
            return redirect(url_for('login', next=request.url))
        return f(*args, **kwargs)
    return decorated_function


def get_current_user():
    """Get the currently logged-in user or None."""
    if 'user_id' in session:
        return get_user_by_id(session['user_id'])
    return None


# ═══════════════════════════════════════════════════════════════════════════════
# AUTH ROUTES
# ═══════════════════════════════════════════════════════════════════════════════

@app.route('/login', methods=['GET', 'POST'])
def login():
    """Login page."""
    if 'user_id' in session:
        return redirect(url_for('index'))

    if request.method == 'POST':
        email = request.form.get('email', '').strip()
        password = request.form.get('password', '')

        if not email or not password:
            flash('Please fill in all fields.', 'error')
            return render_template('login.html')

        user = authenticate_user(email, password)
        if user:
            session['user_id'] = user['id']
            session['user_name'] = user['name']
            flash(f'Welcome back, {user["name"]}!', 'success')
            next_page = request.args.get('next', url_for('index'))
            return redirect(next_page)
        else:
            flash('Invalid email or password.', 'error')

    return render_template('login.html')


@app.route('/register', methods=['GET', 'POST'])
def register():
    """Registration page."""
    if 'user_id' in session:
        return redirect(url_for('index'))

    if request.method == 'POST':
        name = request.form.get('name', '').strip()
        email = request.form.get('email', '').strip()
        password = request.form.get('password', '')
        confirm = request.form.get('confirm_password', '')

        # Validation
        if not name or not email or not password:
            flash('Please fill in all fields.', 'error')
            return render_template('register.html')

        if len(password) < 6:
            flash('Password must be at least 6 characters.', 'error')
            return render_template('register.html')

        if password != confirm:
            flash('Passwords do not match.', 'error')
            return render_template('register.html')

        if '@' not in email or '.' not in email:
            flash('Please enter a valid email address.', 'error')
            return render_template('register.html')

        success, message = register_user(name, email, password)
        if success:
            # Auto-login after registration
            user = authenticate_user(email, password)
            if user:
                session['user_id'] = user['id']
                session['user_name'] = user['name']
            flash(message, 'success')
            return redirect(url_for('index'))
        else:
            flash(message, 'error')

    return render_template('register.html')


@app.route('/logout')
def logout():
    """Logout the user."""
    session.clear()
    flash('You have been logged out.', 'info')
    return redirect(url_for('login'))


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN ROUTES
# ═══════════════════════════════════════════════════════════════════════════════

@app.route('/')
@login_required
def index():
    """Home page — symptom checker with text and voice input."""
    return render_template('index.html', user=get_current_user())


@app.route('/predict', methods=['POST'])
@login_required
def predict():
    """
    Accept a list of symptoms and return disease predictions.
    Expects JSON: {"symptoms": ["fever", "cough", ...]}
    """
    try:
        data = request.get_json()
        if not data or 'symptoms' not in data:
            return jsonify({'error': 'No symptoms provided. Send {"symptoms": [...]}.'}), 400

        symptoms = data['symptoms']
        if not isinstance(symptoms, list) or len(symptoms) == 0:
            return jsonify({'error': 'Symptoms must be a non-empty list.'}), 400

        # Clean symptoms
        symptoms = [s.strip().lower().replace(' ', '_') for s in symptoms if s.strip()]

        if not symptoms:
            return jsonify({'error': 'All provided symptoms were empty.'}), 400

        # Predict
        result = predictor.predict(symptoms)

        # Log to database
        if result.get('predictions'):
            top_pred = result['predictions'][0]
            log_prediction(
                symptoms=symptoms,
                predicted_disease=top_pred['disease'],
                confidence=top_pred['confidence'],
                top3=json.dumps([p['disease'] for p in result['predictions']]),
                matched_count=result.get('total_symptoms_used', 0),
                unmatched=result.get('unmatched_symptoms'),
                ip_address=request.remote_addr,
                user_id=session.get('user_id')
            )

        return jsonify(result)

    except FileNotFoundError as e:
        return jsonify({'error': str(e)}), 503
    except Exception as e:
        logger.error(f"Prediction error: {e}", exc_info=True)
        return jsonify({'error': f'Internal error: {str(e)}'}), 500


@app.route('/api/symptoms')
@login_required
def get_symptoms():
    """Return the full list of known symptoms for autocomplete."""
    try:
        symptoms = predictor.get_all_symptoms()
        return jsonify({'symptoms': symptoms, 'count': len(symptoms)})
    except FileNotFoundError:
        return jsonify({'error': 'Model not trained yet. Run train_model.py first.'}), 503
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/vaccination')
@login_required
def vaccination():
    """Vaccination schedule page."""
    return render_template('vaccination.html', user=get_current_user())


@app.route('/schemes')
@login_required
def schemes():
    """Government healthcare schemes page."""
    return render_template('schemes.html', user=get_current_user())


@app.route('/history')
@login_required
def history():
    """User's prediction history."""
    user = get_current_user()
    predictions = get_user_predictions(session['user_id'], limit=50)
    return render_template('history.html', user=user, predictions=predictions)


@app.route('/api/stats')
def stats():
    """Return usage statistics."""
    try:
        return jsonify(get_stats())
    except Exception as e:
        return jsonify({'error': str(e)}), 500


# ═══════════════════════════════════════════════════════════════════════════════
# CONTEXT PROCESSOR
# ═══════════════════════════════════════════════════════════════════════════════

@app.context_processor
def inject_user():
    """Make current user available in all templates."""
    return dict(current_user=get_current_user())


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════════

if __name__ == '__main__':
    # Ensure model is available
    if os.path.exists(config.MODEL_PATH):
        predictor.load_model()
        logger.info("Model loaded successfully.")
    else:
        logger.warning(
            "⚠ Model not found! Run this command first:\n"
            "  python ml/train_model.py"
        )

    app.run(debug=config.DEBUG, host='0.0.0.0', port=5000)
