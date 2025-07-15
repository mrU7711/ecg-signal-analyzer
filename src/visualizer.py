"""ECG signal visualization."""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import os


def plot_ecg(timestamps, signal, peaks=None, title="ECG Signal", save_path=None):
    """Plot ECG signal with optional R-peak annotations."""
    fig, ax = plt.subplots(figsize=(14, 4))
    ax.plot(timestamps, signal, "b-", linewidth=0.8, label="ECG")
    if peaks is not None:
        ax.plot(timestamps[peaks], signal[peaks], "rv", markersize=8, label="R-peaks")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Amplitude")
    ax.set_title(title)
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150)
    plt.close()


def plot_rr_intervals(rr_intervals, save_path=None):
    """Plot RR interval tachogram."""
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(rr_intervals * 1000, "b.-")
    ax.set_xlabel("Beat Number")
    ax.set_ylabel("RR Interval (ms)")
    ax.set_title("RR Interval Tachogram")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150)
    plt.close()
