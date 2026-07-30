"""
Configuration for the AI Healthcare Diagnosis Assistant.
"""
import os

BASE_DIR = os.path.abspath(os.path.dirname(__file__))

# Flask
SECRET_KEY = os.environ.get('SECRET_KEY', 'healthcare-assistant-dev-key-2024')
DEBUG = os.environ.get('FLASK_DEBUG', 'True').lower() in ('true', '1', 'yes')

# Paths
DATA_DIR = os.path.join(BASE_DIR, 'data')
MODELS_DIR = os.path.join(BASE_DIR, 'models')
DATABASE_DIR = os.path.join(BASE_DIR, 'database')
MODEL_PATH = os.path.join(MODELS_DIR, 'disease_predictor.pkl')
DB_PATH = os.path.join(DATABASE_DIR, 'predictions.db')

# ML
TEST_SIZE = 0.1
VAL_SIZE = 0.1
RANDOM_STATE = 42
MIN_SAMPLES_PER_CLASS = 1  # Minimum samples required for a disease class
TOP_K_PREDICTIONS = 3      # Number of top predictions to return

# Ensure directories exist
for d in [DATA_DIR, MODELS_DIR, DATABASE_DIR]:
    os.makedirs(d, exist_ok=True)
