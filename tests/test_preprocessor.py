"""Unit tests for ECG preprocessor."""

import pytest
import numpy as np
from src.preprocessor import ECGPreprocessor


class TestECGPreprocessor:
    def setup_method(self):
        self.pp = ECGPreprocessor(sampling_rate=360)
        self.signal = np.random.randn(3600)

    def test_bandpass_output_length(self):
        filtered = self.pp.bandpass_filter(self.signal)
        assert len(filtered) == len(self.signal)

    def test_notch_filter(self):
        filtered = self.pp.notch_filter(self.signal)
        assert len(filtered) == len(self.signal)

    def test_normalize(self):
        normed = self.pp.normalize(self.signal)
        assert abs(np.mean(normed)) < 0.01
        assert abs(np.std(normed) - 1.0) < 0.01

    def test_preprocess_pipeline(self):
        result = self.pp.preprocess(self.signal)
        assert len(result) == len(self.signal)
        assert np.isfinite(result).all()
