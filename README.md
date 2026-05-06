# RF Signal Classifier using CNN

A machine learning project that classifies RF (Radio Frequency) signals into categories (WiFi, Bluetooth, Noise) using Convolutional Neural Networks trained on spectrogram images.

## Project Structure

```
RF_Signal_Classifier/
├── data/
│   ├── raw/            # Raw signal files (.npy)
│   └── processed/      # Spectrogram images (.png)
├── src/
│   ├── generate_signals.py     # Step 1: Generate signal data
│   ├── make_spectrograms.py    # Step 2: Convert signals to images
│   └── train_classifier.py     # Step 3: Train CNN model
├── models/             # Saved trained model
└── results/            # Accuracy graphs, confusion matrix
```

## How to Run

### 1. Install dependencies
```bash
pip install numpy matplotlib scipy pillow scikit-learn tensorflow seaborn
```

### 2. Generate signals
```bash
python src/generate_signals.py
```

### 3. Create spectrograms
```bash
python src/make_spectrograms.py
```

### 4. Train the CNN
```bash
python src/train_classifier.py
```

## Results
- Classifies 3 signal types: WiFi, Bluetooth, Noise
- CNN trained on 64x64 spectrogram images
- Outputs: accuracy curves, confusion matrix, saved model

## Tech Stack
- Python, NumPy, SciPy
- TensorFlow/Keras (CNN)
- Matplotlib, Seaborn
- GNU Radio compatible (can use real USRP signals)

## Future Work
- Connect to USRP N210 for real signal capture via GNU Radio
- Add drone signal class (2.4 GHz)
- Deploy as real-time classifier
