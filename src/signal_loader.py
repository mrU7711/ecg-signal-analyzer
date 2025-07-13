"""ECG signal loading utilities."""

import numpy as np
import pandas as pd


def load_ecg_csv(filepath, time_col="timestamp", amp_col="amplitude"):
    """Load ECG signal from CSV file."""
    df = pd.read_csv(filepath)
    timestamps = df[time_col].values
    signal = df[amp_col].values
    return timestamps, signal


def generate_synthetic_ecg(duration=10, sampling_rate=360, heart_rate=72):
    """Generate a synthetic ECG signal for testing."""
    t = np.linspace(0, duration, duration * sampling_rate)
    period = 60.0 / heart_rate
    signal = np.zeros_like(t)
    for beat_time in np.arange(0, duration, period):
        # P wave
        signal += 0.2 * np.exp(-0.5 * ((t - beat_time - 0.1) / 0.04) ** 2)
        # QRS complex
        signal += -0.15 * np.exp(-0.5 * ((t - beat_time - 0.18) / 0.01) ** 2)
        signal += 1.2 * np.exp(-0.5 * ((t - beat_time - 0.2) / 0.015) ** 2)
        signal += -0.3 * np.exp(-0.5 * ((t - beat_time - 0.22) / 0.01) ** 2)
        # T wave
        signal += 0.3 * np.exp(-0.5 * ((t - beat_time - 0.35) / 0.06) ** 2)
    signal += np.random.normal(0, 0.02, len(t))
    return t, signal
