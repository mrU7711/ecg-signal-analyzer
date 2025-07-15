"""Arrhythmia classification from ECG features."""

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score


class ArrhythmiaClassifier:
    """Classify ECG rhythms based on extracted features."""

    def __init__(self, model_type="random_forest"):
        if model_type == "random_forest":
            self.model = RandomForestClassifier(n_estimators=100, random_state=42)
        self.classes = ["Normal", "AFib", "VTach", "PVC"]

    def generate_training_data(self, n_samples=200):
        """Generate synthetic training data for demonstration."""
        np.random.seed(42)
        X = np.random.randn(n_samples, 7)
        X[:n_samples//4, 0] += 2
        X[n_samples//4:n_samples//2, 1] += 3
        X[n_samples//2:3*n_samples//4, 2] += 2.5
        y = np.array([0]*(n_samples//4) + [1]*(n_samples//4) +
                      [2]*(n_samples//4) + [3]*(n_samples//4))
        return X, y

    def train(self, X, y):
        """Train the classifier."""
        self.model.fit(X, y)
        scores = cross_val_score(self.model, X, y, cv=5)
        return {"accuracy": scores.mean(), "std": scores.std()}

    def predict(self, features):
        """Predict arrhythmia class."""
        if isinstance(features, dict):
            features = np.array(list(features.values())).reshape(1, -1)
        pred = self.model.predict(features)
        return self.classes[pred[0]]

    def predict_proba(self, features):
        """Get prediction probabilities."""
        if isinstance(features, dict):
            features = np.array(list(features.values())).reshape(1, -1)
        probs = self.model.predict_proba(features)
        return dict(zip(self.classes, probs[0]))
