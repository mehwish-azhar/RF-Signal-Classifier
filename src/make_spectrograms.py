import numpy as np
import os
import matplotlib.pyplot as plt
from scipy import signal as scipy_signal

RAW_DIR = os.path.join(os.path.dirname(__file__), '..', 'data', 'raw')
OUT_DIR = os.path.join(os.path.dirname(__file__), '..', 'data', 'processed')
SAMPLE_RATE = 2.4e6
IMG_SIZE = (64, 64)

def save_spectrogram(sig, filepath):
    f, t, Sxx = scipy_signal.spectrogram(sig, fs=SAMPLE_RATE, nperseg=128)
    Sxx_log = 10 * np.log10(Sxx + 1e-10)  # convert to dB, avoid log(0)

    fig, ax = plt.subplots(figsize=(1, 1), dpi=64)
    ax.pcolormesh(t, f, Sxx_log, shading='gouraud', cmap='inferno')
    ax.axis('off')
    plt.tight_layout(pad=0)
    plt.savefig(filepath, bbox_inches='tight', pad_inches=0)
    plt.close()

def process_class(label):
    raw_label_dir = os.path.join(RAW_DIR, label)
    out_label_dir = os.path.join(OUT_DIR, label)
    os.makedirs(out_label_dir, exist_ok=True)

    files = [f for f in os.listdir(raw_label_dir) if f.endswith('.npy')]
    for fname in files:
        sig = np.load(os.path.join(raw_label_dir, fname))
        out_path = os.path.join(out_label_dir, fname.replace('.npy', '.png'))
        save_spectrogram(sig, out_path)

    print(f"Spectrograms saved → data/processed/{label}/ ({len(files)} images)")

if __name__ == '__main__':
    for label in ['wifi', 'bluetooth', 'noise']:
        print(f"Processing {label}...")
        process_class(label)
    print("Done! All spectrograms created.")
