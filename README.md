# ECG Signal Analyzer

An ECG signal processing and arrhythmia detection system implementing Pan-Tompkins R-peak detection, HRV feature extraction, and rhythm classification.

## Project Structure

```
ecg-signal-analyzer/
├── src/
│   ├── signal_loader.py     # ECG signal loading
│   ├── preprocessor.py      # Bandpass/notch filtering
│   ├── peak_detector.py     # Pan-Tompkins R-peak detection
│   ├── feature_extractor.py # HRV and morphology features
│   ├── classifier.py        # Arrhythmia classification
│   ├── visualizer.py        # ECG plotting
│   └── pipeline.py          # Full analysis pipeline
├── tests/
│   ├── test_preprocessor.py
│   └── test_detector.py
├── config/
│   └── config.yaml
├── data/
│   └── sample_ecg.csv
├── requirements.txt
└── README.md
```

## Installation

```bash
git clone https://github.com/mrU7711/ecg-signal-analyzer.git
cd ecg-signal-analyzer
pip install -r requirements.txt
```

## Usage

```bash
python -m src.pipeline --config config/config.yaml
```

## Features

- Bandpass and notch filtering
- Pan-Tompkins QRS detection algorithm
- Heart Rate Variability (HRV) metrics: SDNN, RMSSD, pNN50
- Arrhythmia classification: Normal, AFib, VTach, PVC
- Signal visualization with annotations

## License

MIT License
