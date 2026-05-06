import numpy as np
import os

SAMPLE_RATE = 2.4e6  # 2.4 MHz
DURATION = 0.1       # 0.1 seconds per sample
NUM_SAMPLES_PER_CLASS = 200
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), '..', 'data', 'raw')

def generate_wifi(n_samples):
    """Simulate WiFi: OFDM-like multi-tone signal with noise"""
    t = np.linspace(0, DURATION, int(SAMPLE_RATE * DURATION))
    signals = []
    for _ in range(n_samples):
        freqs = np.random.choice([100e3, 200e3, 300e3, 400e3], size=4, replace=False)
        signal = sum(np.sin(2 * np.pi * f * t) for f in freqs)
        signal += np.random.normal(0, 0.3, len(t))
        signals.append(signal)
    return signals

def generate_bluetooth(n_samples):
    """Simulate Bluetooth: frequency hopping — single tone that shifts"""
    t = np.linspace(0, DURATION, int(SAMPLE_RATE * DURATION))
    signals = []
    for _ in range(n_samples):
        freq = np.random.uniform(2.402e6, 2.480e6) % 500e3 + 50e3
        signal = np.sin(2 * np.pi * freq * t)
        signal += np.random.normal(0, 0.2, len(t))
        signals.append(signal)
    return signals

def generate_noise(n_samples):
    """Pure Gaussian noise — no signal"""
    t = np.linspace(0, DURATION, int(SAMPLE_RATE * DURATION))
    signals = []
    for _ in range(n_samples):
        signal = np.random.normal(0, 1.0, len(t))
        signals.append(signal)
    return signals

def save_signals(signals, label):
    label_dir = os.path.join(OUTPUT_DIR, label)
    os.makedirs(label_dir, exist_ok=True)
    for i, sig in enumerate(signals):
        np.save(os.path.join(label_dir, f'{label}_{i}.npy'), sig)
    print(f"Saved {len(signals)} samples → data/raw/{label}/")

if __name__ == '__main__':
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    print("Generating signals...")
    save_signals(generate_wifi(NUM_SAMPLES_PER_CLASS), 'wifi')
    save_signals(generate_bluetooth(NUM_SAMPLES_PER_CLASS), 'bluetooth')
    save_signals(generate_noise(NUM_SAMPLES_PER_CLASS), 'noise')
    print("Done! All signals saved.")
