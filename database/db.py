"""
SQLite Database — Users + Interaction logging for analytics.
"""

import os
import sys
import sqlite3
from datetime import datetime
from werkzeug.security import generate_password_hash, check_password_hash

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config


def get_connection():
    """Get a database connection, creating the DB if needed."""
    os.makedirs(os.path.dirname(config.DB_PATH), exist_ok=True)
    conn = sqlite3.connect(config.DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    """Create the tables if they don't exist."""
    conn = get_connection()

    # Predictions table
    conn.execute('''
        CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT NOT NULL,
            user_id INTEGER,
            symptoms TEXT NOT NULL,
            predicted_disease TEXT NOT NULL,
            confidence REAL,
            top3_predictions TEXT,
            matched_count INTEGER,
            unmatched_symptoms TEXT,
            ip_address TEXT,
            FOREIGN KEY (user_id) REFERENCES users(id)
        )
    ''')

    # Users table
    conn.execute('''
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            email TEXT UNIQUE NOT NULL,
            password_hash TEXT NOT NULL,
            created_at TEXT NOT NULL,
            last_login TEXT
        )
    ''')

    conn.commit()
    conn.close()


# ═══════════════════════════════════════════════════════════════════════════════
# USER FUNCTIONS
# ═══════════════════════════════════════════════════════════════════════════════

def register_user(name, email, password):
    """Register a new user. Returns (success: bool, message: str)."""
    conn = get_connection()
    try:
        # Check if email already exists
        existing = conn.execute(
            'SELECT id FROM users WHERE email = ?', (email.lower().strip(),)
        ).fetchone()
        if existing:
            conn.close()
            return False, "An account with this email already exists."

        password_hash = generate_password_hash(password)
        conn.execute(
            'INSERT INTO users (name, email, password_hash, created_at) VALUES (?, ?, ?, ?)',
            (name.strip(), email.lower().strip(), password_hash, datetime.now().isoformat())
        )
        conn.commit()
        conn.close()
        return True, "Account created successfully!"
    except Exception as e:
        conn.close()
        return False, f"Registration failed: {str(e)}"


def authenticate_user(email, password):
    """Authenticate a user. Returns user dict or None."""
    conn = get_connection()
    row = conn.execute(
        'SELECT * FROM users WHERE email = ?', (email.lower().strip(),)
    ).fetchone()

    if row and check_password_hash(row['password_hash'], password):
        # Update last login
        conn.execute(
            'UPDATE users SET last_login = ? WHERE id = ?',
            (datetime.now().isoformat(), row['id'])
        )
        conn.commit()
        conn.close()
        return dict(row)

    conn.close()
    return None


def get_user_by_id(user_id):
    """Get user by ID."""
    conn = get_connection()
    row = conn.execute('SELECT * FROM users WHERE id = ?', (user_id,)).fetchone()
    conn.close()
    return dict(row) if row else None


def get_user_predictions(user_id, limit=20):
    """Get prediction history for a specific user."""
    conn = get_connection()
    rows = conn.execute(
        'SELECT * FROM predictions WHERE user_id = ? ORDER BY id DESC LIMIT ?',
        (user_id, limit)
    ).fetchall()
    conn.close()
    return [dict(row) for row in rows]


# ═══════════════════════════════════════════════════════════════════════════════
# PREDICTION FUNCTIONS
# ═══════════════════════════════════════════════════════════════════════════════

def log_prediction(symptoms, predicted_disease, confidence, top3=None,
                   matched_count=0, unmatched=None, ip_address=None, user_id=None):
    """Log a prediction to the database."""
    conn = get_connection()
    conn.execute('''
        INSERT INTO predictions
        (timestamp, user_id, symptoms, predicted_disease, confidence, top3_predictions,
         matched_count, unmatched_symptoms, ip_address)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
    ''', (
        datetime.now().isoformat(),
        user_id,
        ', '.join(symptoms) if isinstance(symptoms, list) else str(symptoms),
        predicted_disease,
        confidence,
        str(top3) if top3 else None,
        matched_count,
        ', '.join(unmatched) if isinstance(unmatched, list) else None,
        ip_address
    ))
    conn.commit()
    conn.close()


def get_recent_predictions(limit=20):
    """Get the most recent predictions."""
    conn = get_connection()
    rows = conn.execute(
        'SELECT * FROM predictions ORDER BY id DESC LIMIT ?', (limit,)
    ).fetchall()
    conn.close()
    return [dict(row) for row in rows]


def get_stats():
    """Get basic usage statistics."""
    conn = get_connection()
    total = conn.execute('SELECT COUNT(*) FROM predictions').fetchone()[0]
    diseases = conn.execute(
        'SELECT predicted_disease, COUNT(*) as cnt FROM predictions '
        'GROUP BY predicted_disease ORDER BY cnt DESC LIMIT 10'
    ).fetchall()
    users_count = conn.execute('SELECT COUNT(*) FROM users').fetchone()[0]
    conn.close()
    return {
        'total_predictions': total,
        'total_users': users_count,
        'top_diseases': [dict(d) for d in diseases]
    }


# Initialize on import
init_db()
