"""
Model Training & Evaluation Script.

Trains a Random Forest classifier, evaluates it, and saves the best model.
Selection Criteria: Macro F1-Score via 5-fold Stratified Cross-Validation.
"""

import os
import sys
import time
import warnings
import numpy as np
import joblib
import logging

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.metrics import (
    classification_report, accuracy_score, f1_score,
    confusion_matrix, precision_score, recall_score
)

warnings.filterwarnings('ignore')
logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s', datefmt='%H:%M:%S')
logger = logging.getLogger(__name__)

# Add parent to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from ml.data_pipeline import DiseasePredictionPipeline


def train_and_evaluate():
    """Full training pipeline: load data → train models → evaluate → save best."""

    # ─── Run Data Pipeline ─────────────────────────────────────────────
    logger.info("Running data pipeline...")
    pipeline = DiseasePredictionPipeline()
    pipeline.run(balance_strategy='oversample')

    X_train, X_val, X_test, y_train, y_val, y_test = pipeline.get_splits()
    metadata = pipeline.get_metadata()

    logger.info(f"\nTraining with {X_train.shape[0]} samples, {X_train.shape[1]} features, "
                f"{len(metadata['disease_names'])} diseases\n")

    # ─── Define Models (Random Forest ONLY) ──────────────────────────
    models = {
        'Random Forest (Tuned)': RandomForestClassifier(
            n_estimators=300, max_depth=None, min_samples_split=5,
            min_samples_leaf=2, max_features='sqrt',
            random_state=config.RANDOM_STATE, n_jobs=-1, class_weight='balanced'
        ),
        'Random Forest (Default)': RandomForestClassifier(
            n_estimators=200, random_state=config.RANDOM_STATE, n_jobs=-1
        ),
    }

    # ─── Train & Evaluate Each Model ───────────────────────────────────
    results = {}
    best_model = None
    best_f1 = -1
    best_name = ""

    for name, model in models.items():
        logger.info(f"{'═' * 50}")
        logger.info(f"Training: {name}")
        logger.info(f"{'═' * 50}")

        start = time.time()

        # Cross-validation on training set
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=config.RANDOM_STATE)

        try:
            cv_scores = cross_val_score(model, X_train, y_train, cv=cv, scoring='f1_macro', n_jobs=-1)
            logger.info(f"  CV F1 (5-fold): {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")
        except Exception as e:
            logger.warning(f"  ⚠ Cross-validation failed: {e}. Training without CV.")
            cv_scores = np.array([0.0])

        # Fit on full training set
        model.fit(X_train, y_train)

        # Evaluate on validation set
        y_val_pred = model.predict(X_val)
        val_accuracy = accuracy_score(y_val, y_val_pred)
        val_f1 = f1_score(y_val, y_val_pred, average='macro', zero_division=0)
        val_precision = precision_score(y_val, y_val_pred, average='macro', zero_division=0)
        val_recall = recall_score(y_val, y_val_pred, average='macro', zero_division=0)

        elapsed = time.time() - start

        logger.info(f"  Validation Accuracy:  {val_accuracy:.4f}")
        logger.info(f"  Validation F1 (macro): {val_f1:.4f}")
        logger.info(f"  Validation Precision:  {val_precision:.4f}")
        logger.info(f"  Validation Recall:     {val_recall:.4f}")
        logger.info(f"  Training time: {elapsed:.1f}s")

        results[name] = {
            'model': model,
            'cv_f1_mean': cv_scores.mean(),
            'cv_f1_std': cv_scores.std(),
            'val_accuracy': val_accuracy,
            'val_f1': val_f1,
            'val_precision': val_precision,
            'val_recall': val_recall,
            'time': elapsed
        }

        if val_f1 > best_f1:
            best_f1 = val_f1
            best_model = model
            best_name = name

    # ─── Results Summary ───────────────────────────────────────────────
    logger.info(f"\n{'█' * 60}")
    logger.info(f"  MODEL COMPARISON")
    logger.info(f"{'█' * 60}")
    logger.info(f"{'Model':<25} {'CV F1':>10} {'Val Acc':>10} {'Val F1':>10} {'Time':>8}")
    logger.info(f"{'─' * 63}")
    for name, r in results.items():
        marker = " ★" if name == best_name else ""
        logger.info(f"{name:<25} {r['cv_f1_mean']:>10.4f} {r['val_accuracy']:>10.4f} {r['val_f1']:>10.4f} {r['time']:>7.1f}s{marker}")

    # ─── Final Evaluation on Test Set  ─────────────────────────────────
    logger.info(f"\n{'█' * 60}")
    logger.info(f"  BEST MODEL: {best_name}")
    logger.info(f"{'█' * 60}")

    y_test_pred = best_model.predict(X_test)
    test_accuracy = accuracy_score(y_test, y_test_pred)
    test_f1 = f1_score(y_test, y_test_pred, average='macro', zero_division=0)

    logger.info(f"  Test Accuracy: {test_accuracy:.4f}")
    logger.info(f"  Test F1 (macro): {test_f1:.4f}")

    # Classification report (limited to first 30 classes for readability)
    target_names = metadata['label_encoder'].classes_
    unique_labels = np.unique(y_test)
    report = classification_report(
        y_test, y_test_pred,
        labels=unique_labels,
        target_names=target_names[unique_labels],
        output_dict=False,
        zero_division=0
    )
    logger.info(f"\nClassification Report (Test Set):\n{report}")

    # ─── Save Best Model ───────────────────────────────────────────────
    os.makedirs(config.MODELS_DIR, exist_ok=True)

    model_package = {
        'model': best_model,
        'model_name': best_name,
        'label_encoder': metadata['label_encoder'],
        'symptom_columns': metadata['symptom_columns'],
        'disease_names': metadata['disease_names'],
        'descriptions': metadata['descriptions'],
        'precautions': metadata['precautions'],
        'severity': metadata['severity'],
        'metrics': {
            'test_accuracy': test_accuracy,
            'test_f1': test_f1,
            'val_accuracy': results[best_name]['val_accuracy'],
            'val_f1': results[best_name]['val_f1'],
        }
    }

    joblib.dump(model_package, config.MODEL_PATH)
    logger.info(f"\n  ✓ Model saved to {config.MODEL_PATH}")
    logger.info(f"  ✓ Package size: {os.path.getsize(config.MODEL_PATH) / 1024:.1f} KB")

    return model_package


if __name__ == "__main__":
    train_and_evaluate()
