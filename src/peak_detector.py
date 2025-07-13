"""R-peak detection using Pan-Tompkins algorithm."""

import numpy as np
from scipy.signal import find_peaks


class PanTompkinsDetector:
    """Detect QRS complexes using the Pan-Tompkins algorithm."""

    def __init__(self, sampling_rate=360, threshold_factor=0.6):
        self.sampling_rate = sampling_rate
        self.threshold_factor = threshold_factor

    def derivative_filter(self, signal):
        """Apply derivative filter for slope emphasis."""
        h = np.array([-1, -2, 0, 2, 1]) * (1.0 / 8)
        return np.convolve(signal, h, mode="same")

    def squaring(self, signal):
        """Square the signal to emphasize QRS."""
        return signal ** 2

    def moving_average(self, signal, window_size=None):
        """Apply moving window integration."""
        if window_size is None:
            window_size = int(0.15 * self.sampling_rate)
        kernel = np.ones(window_size) / window_size
        return np.convolve(signal, kernel, mode="same")

    def detect(self, signal):
        """Detect R-peaks in the ECG signal."""
        diff = self.derivative_filter(signal)
        squared = self.squaring(diff)
        integrated = self.moving_average(squared)
        threshold = self.threshold_factor * np.max(integrated)
        min_distance = int(0.3 * self.sampling_rate)
        peaks, properties = find_peaks(
            integrated, height=threshold, distance=min_distance
        )
        return peaks

    def compute_rr_intervals(self, peaks):
        """Compute RR intervals in seconds."""
        if len(peaks) < 2:
            return np.array([])
        rr = np.diff(peaks) / self.sampling_rate
        return rr

    def compute_heart_rate(self, rr_intervals):
        """Compute heart rate from RR intervals."""
        if len(rr_intervals) == 0:
            return 0.0
        return 60.0 / np.mean(rr_intervals)
