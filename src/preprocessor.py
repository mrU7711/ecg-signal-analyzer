"""ECG signal preprocessing with digital filters."""

import numpy as np
from scipy.signal import butter, filtfilt, iirnotch


class ECGPreprocessor:
    """Preprocess raw ECG signals with bandpass and notch filters."""

    def __init__(self, sampling_rate=360):
        self.sampling_rate = sampling_rate

    def bandpass_filter(self, signal, low_freq=0.5, high_freq=45.0, order=4):
        """Apply Butterworth bandpass filter."""
        nyquist = self.sampling_rate / 2.0
        low = low_freq / nyquist
        high = high_freq / nyquist
        b, a = butter(order, [low, high], btype="band")
        return filtfilt(b, a, signal)

    def notch_filter(self, signal, freq=50.0, quality=30.0):
        """Remove powerline interference with notch filter."""
        nyquist = self.sampling_rate / 2.0
        w0 = freq / nyquist
        b, a = iirnotch(w0, quality)
        return filtfilt(b, a, signal)

    def normalize(self, signal):
        """Z-score normalization."""
        return (signal - np.mean(signal)) / (np.std(signal) + 1e-8)

    def remove_baseline_wander(self, signal, cutoff=0.5):
        """Remove baseline wander using highpass filter."""
        nyquist = self.sampling_rate / 2.0
        b, a = butter(2, cutoff / nyquist, btype="high")
        return filtfilt(b, a, signal)

    def preprocess(self, signal, config=None):
        """Full preprocessing pipeline."""
        config = config or {}
        bp = config.get("bandpass", {})
        signal = self.bandpass_filter(
            signal, bp.get("low_freq", 0.5),
            bp.get("high_freq", 45.0), bp.get("order", 4)
        )
        notch = config.get("notch", {})
        if notch:
            signal = self.notch_filter(signal, notch.get("freq", 50.0), notch.get("quality", 30.0))
        return self.normalize(signal)
