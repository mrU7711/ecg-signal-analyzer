"""HRV and ECG morphology feature extraction."""

import numpy as np


class HRVFeatureExtractor:
    """Extract Heart Rate Variability features."""

    def __init__(self, sampling_rate=360):
        self.sampling_rate = sampling_rate

    def time_domain_features(self, rr_intervals):
        """Compute time-domain HRV features."""
        if len(rr_intervals) < 2:
            return {}
        rr_ms = rr_intervals * 1000
        diff_rr = np.diff(rr_ms)
        features = {
            "mean_rr": np.mean(rr_ms),
            "sdnn": np.std(rr_ms, ddof=1),
            "rmssd": np.sqrt(np.mean(diff_rr ** 2)),
            "pnn50": np.sum(np.abs(diff_rr) > 50) / len(diff_rr) * 100,
            "mean_hr": 60000 / np.mean(rr_ms),
            "std_hr": np.std(60000 / rr_ms),
            "cv_rr": np.std(rr_ms) / np.mean(rr_ms) * 100,
        }
        return features

    def frequency_domain_features(self, rr_intervals):
        """Compute frequency-domain HRV features."""
        if len(rr_intervals) < 8:
            return {}
        from scipy.signal import welch
        rr_ms = rr_intervals * 1000
        fs = 1000 / np.mean(rr_ms)
        freqs, psd = welch(rr_ms, fs=fs, nperseg=min(len(rr_ms), 256))
        vlf = np.trapz(psd[(freqs >= 0.003) & (freqs < 0.04)])
        lf = np.trapz(psd[(freqs >= 0.04) & (freqs < 0.15)])
        hf = np.trapz(psd[(freqs >= 0.15) & (freqs < 0.4)])
        return {"vlf_power": vlf, "lf_power": lf, "hf_power": hf,
                "lf_hf_ratio": lf / (hf + 1e-8)}

    def extract_all(self, rr_intervals):
        """Extract all HRV features."""
        features = {}
        features.update(self.time_domain_features(rr_intervals))
        features.update(self.frequency_domain_features(rr_intervals))
        return features
