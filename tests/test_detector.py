"""Unit tests for peak detector."""

import pytest
import numpy as np
from src.peak_detector import PanTompkinsDetector
from src.signal_loader import generate_synthetic_ecg


class TestPanTompkinsDetector:
    def setup_method(self):
        self.detector = PanTompkinsDetector(sampling_rate=360)
        _, self.signal = generate_synthetic_ecg(duration=10, heart_rate=72)

    def test_detect_peaks(self):
        peaks = self.detector.detect(self.signal)
        assert len(peaks) > 5

    def test_rr_intervals(self):
        peaks = self.detector.detect(self.signal)
        rr = self.detector.compute_rr_intervals(peaks)
        assert len(rr) == len(peaks) - 1
        assert all(rr > 0)

    def test_heart_rate_reasonable(self):
        peaks = self.detector.detect(self.signal)
        rr = self.detector.compute_rr_intervals(peaks)
        hr = self.detector.compute_heart_rate(rr)
        assert 40 < hr < 200

    def test_empty_signal(self):
        peaks = self.detector.detect(np.zeros(100))
        assert len(peaks) == 0
