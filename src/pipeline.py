"""Full ECG analysis pipeline."""

import yaml
from src.signal_loader import load_ecg_csv
from src.preprocessor import ECGPreprocessor
from src.peak_detector import PanTompkinsDetector
from src.feature_extractor import HRVFeatureExtractor
from src.visualizer import plot_ecg, plot_rr_intervals


def run_analysis(config_path="config/config.yaml"):
    """Run the complete ECG analysis pipeline."""
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    sr = config["signal"]["sampling_rate"]
    timestamps, raw_signal = load_ecg_csv("data/sample_ecg.csv")
    print(f"Loaded signal: {len(raw_signal)} samples at {sr} Hz")

    preprocessor = ECGPreprocessor(sampling_rate=sr)
    filtered = preprocessor.preprocess(raw_signal, config.get("preprocessing", {}))
    print("Signal preprocessed.")

    detector = PanTompkinsDetector(sampling_rate=sr)
    peaks = detector.detect(filtered)
    rr_intervals = detector.compute_rr_intervals(peaks)
    hr = detector.compute_heart_rate(rr_intervals)
    print(f"Detected {len(peaks)} R-peaks, HR: {hr:.1f} bpm")

    extractor = HRVFeatureExtractor(sampling_rate=sr)
    features = extractor.extract_all(rr_intervals)
    print(f"HRV features: SDNN={features.get('sdnn', 0):.1f}ms, "
          f"RMSSD={features.get('rmssd', 0):.1f}ms")

    plot_ecg(timestamps, filtered, peaks, save_path="output/ecg_annotated.png")
    if len(rr_intervals) > 0:
        plot_rr_intervals(rr_intervals, save_path="output/rr_tachogram.png")
    print("Analysis complete.")


if __name__ == "__main__":
    run_analysis()
