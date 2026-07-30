"""
Disease Predictor — Inference wrapper for the trained model.

Loads the serialized model and provides a clean API for prediction.
"""

import os
import sys
import joblib
import numpy as np
import pandas as pd
import logging

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

logger = logging.getLogger(__name__)


class DiseasePredictor:
    """
    Predict diseases from a list of symptom strings.

    Usage:
        predictor = DiseasePredictor()
        results = predictor.predict(["fever", "cough", "headache"])
        # Returns: [{"disease": "Influenza", "confidence": 0.87, "description": "...", "precautions": [...]}]
    """

    def __init__(self, model_path=None):
        self.model_path = model_path or config.MODEL_PATH
        self.model = None
        self.label_encoder = None
        self.symptom_columns = []
        self.disease_names = []
        self.descriptions = {}
        self.precautions = {}
        self.severity = {}
        self.is_loaded = False

    def load_model(self):
        """Load the trained model package from disk."""
        if not os.path.exists(self.model_path):
            raise FileNotFoundError(
                f"Model not found at {self.model_path}. "
                f"Run 'python ml/train_model.py' first."
            )

        package = joblib.load(self.model_path)
        self.model = package['model']
        self.label_encoder = package['label_encoder']
        self.symptom_columns = package['symptom_columns']
        self.disease_names = package['disease_names']

        # Build description lookup (normalize whitespace for matching)
        if package.get('descriptions') is not None:
            df_desc = package['descriptions']
            for _, row in df_desc.iterrows():
                disease = ' '.join(str(row.iloc[0]).strip().title().split())
                desc = str(row.iloc[1]).strip() if len(row) > 1 else ""
                self.descriptions[disease] = desc

        # Build precaution lookup (normalize whitespace for matching)
        if package.get('precautions') is not None:
            df_prec = package['precautions']
            for _, row in df_prec.iterrows():
                disease = ' '.join(str(row.iloc[0]).strip().title().split())
                precs = [str(row.iloc[i]).strip() for i in range(1, min(5, len(row)))
                         if pd.notna(row.iloc[i]) and str(row.iloc[i]).strip()]
                self.precautions[disease] = precs

        # Build severity lookup
        if package.get('severity') is not None:
            df_sev = package['severity']
            for _, row in df_sev.iterrows():
                symptom = str(row.iloc[0]).strip().lower().replace(' ', '_')
                weight = int(row.iloc[1]) if len(row) > 1 else 3
                self.severity[symptom] = weight

        self.is_loaded = True
        logger.info(f"Model loaded: {package.get('model_name', 'unknown')} "
                     f"(accuracy: {package.get('metrics', {}).get('test_accuracy', 'N/A')})")

    def _symptoms_to_vector(self, symptoms):
        """
        Convert a list of symptom strings to a binary feature vector.
        Handles: case, whitespace, underscores, and partial matching.
        """
        # Normalize input symptoms
        normalized = set()
        for s in symptoms:
            clean = s.strip().lower().replace(' ', '_').replace('-', '_')
            normalized.add(clean)

        # Build binary vector
        vector = np.zeros(len(self.symptom_columns), dtype=int)
        matched = []
        unmatched = []

        for symptom in normalized:
            if symptom in self.symptom_columns:
                idx = self.symptom_columns.index(symptom)
                vector[idx] = 1
                matched.append(symptom)
            else:
                # Try partial matching
                partial_match = None
                for col in self.symptom_columns:
                    if symptom in col or col in symptom:
                        partial_match = col
                        break
                if partial_match:
                    idx = self.symptom_columns.index(partial_match)
                    vector[idx] = 1
                    matched.append(f"{symptom} → {partial_match}")
                else:
                    unmatched.append(symptom)

        if unmatched:
            logger.warning(f"Unmatched symptoms: {unmatched}")

        return vector, matched, unmatched

    def predict(self, symptoms, top_k=None):
        """
        Predict diseases from symptom list.

        Args:
            symptoms: List of symptom strings, e.g. ["fever", "cough"]
            top_k: Number of top predictions to return (default from config)

        Returns:
            List of dicts with: disease, confidence, description, precautions
        """
        if not self.is_loaded:
            self.load_model()

        top_k = top_k or config.TOP_K_PREDICTIONS

        if not symptoms:
            return {"error": "No symptoms provided", "predictions": []}

        vector, matched, unmatched = self._symptoms_to_vector(symptoms)

        if vector.sum() == 0:
            return {
                "error": "None of the provided symptoms matched our database",
                "unmatched": unmatched,
                "predictions": []
            }

        # Predict with probability
        X = vector.reshape(1, -1)

        if hasattr(self.model, 'predict_proba'):
            proba = self.model.predict_proba(X)[0]
            top_indices = np.argsort(proba)[::-1][:top_k]
            predictions = []
            for idx in top_indices:
                disease = self.label_encoder.inverse_transform([idx])[0]
                confidence = float(proba[idx])
                predictions.append({
                    'disease': disease,
                    'confidence': round(confidence * 100, 2),
                    'description': self.descriptions.get(disease, "No description available."),
                    'precautions': self.precautions.get(disease, [])
                })
        else:
            # Fallback for models without predict_proba
            pred = self.model.predict(X)[0]
            disease = self.label_encoder.inverse_transform([pred])[0]
            predictions = [{
                'disease': disease,
                'confidence': 100.0,
                'description': self.descriptions.get(disease, "No description available."),
                'precautions': self.precautions.get(disease, [])
            }]

        return {
            'predictions': predictions,
            'matched_symptoms': matched,
            'unmatched_symptoms': unmatched,
            'total_symptoms_used': int(vector.sum())
        }

    def get_all_symptoms(self):
        """Return all known symptoms for UI autocomplete."""
        if not self.is_loaded:
            self.load_model()
        return sorted([s.replace('_', ' ').title() for s in self.symptom_columns])

    def get_symptom_severity(self, symptom):
        """Get severity weight (1-7) for a symptom."""
        clean = symptom.strip().lower().replace(' ', '_')
        return self.severity.get(clean, 3)



if __name__ == "__main__":
    predictor = DiseasePredictor()
    predictor.load_model()

    # Test predictions
    test_cases = [
        ["fever", "cough", "headache", "body_aches"],
        ["chest_pain", "shortness_of_breath", "dizziness"],
        ["jaundice", "fatigue", "dark_urine", "abdominal_pain"],
        ["joint_pain", "skin_rash", "fever"],
    ]

    for symptoms in test_cases:
        print(f"\nSymptoms: {symptoms}")
        result = predictor.predict(symptoms)
        if result.get('error'):
            print(f"  Error: {result['error']}")
        else:
            for p in result['predictions']:
                print(f"  → {p['disease']} ({p['confidence']}%)")
