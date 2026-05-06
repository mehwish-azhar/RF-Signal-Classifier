# ============================================================
#  RF Signal Classifier — M. SHABAAZ
#  Dataset : RadioML 2016.10A (DeepSig — industry benchmark)
#  Model   : 1D CNN (3 conv blocks + dense layers)
#  Classes : 11 real modulation types
# ============================================================

import numpy as np
import pickle
import os
import sys
import warnings
warnings.filterwarnings('ignore')
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.preprocessing import LabelEncoder

import tensorflow as tf
from tensorflow.keras import layers, models, callbacks

# ── Paths ─────────────────────────────────────────────────────
BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
DATA_PATH   = os.path.join(BASE_DIR, 'data', 'raw', 'RML2016.10a_dict.dat')
RESULTS_DIR = os.path.join(BASE_DIR, 'results')
MODEL_DIR   = os.path.join(BASE_DIR, 'models')
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(MODEL_DIR,   exist_ok=True)

# ── Config ────────────────────────────────────────────────────
SNR_THRESHOLD = 0      # train on SNR >= 0 dB
EPOCHS        = 50
BATCH_SIZE    = 256
tf.random.set_seed(42)
np.random.seed(42)

# ── Step 1: Load Dataset ──────────────────────────────────────
print("\n" + "="*60)
print("  STEP 1: Loading RadioML 2016.10A Dataset")
print("="*60)

if not os.path.exists(DATA_PATH):
    print(f"\n  ERROR: Dataset not found at:\n  {DATA_PATH}")
    sys.exit(1)

print("  Loading...", end=' ', flush=True)
with open(DATA_PATH, 'rb') as f:
    data = pickle.load(f, encoding='latin1')
print("Done!")

all_mods = sorted(set(k[0] for k in data.keys()))
all_snrs = sorted(set(k[1] for k in data.keys()))
print(f"  Modulations ({len(all_mods)}): {all_mods}")
print(f"  SNR range  : {min(all_snrs)} dB to {max(all_snrs)} dB")
print(f"  TensorFlow : {tf.__version__}")

# ── Step 2: Prepare Data ──────────────────────────────────────
print("\n" + "="*60)
print("  STEP 2: Preparing Data")
print("="*60)

X_list, y_list, snr_list = [], [], []

for (mod, snr), samples in data.items():
    if snr < SNR_THRESHOLD:
        continue
    iq = np.transpose(samples, (0, 2, 1)).astype(np.float32)  # (1000, 128, 2)
    X_list.append(iq)
    y_list.extend([mod] * len(iq))
    snr_list.extend([snr] * len(iq))

X       = np.vstack(X_list)
snr_arr = np.array(snr_list)

le      = LabelEncoder()
y       = le.fit_transform(y_list)
CLASSES = list(le.classes_)
N_CLS   = len(CLASSES)

# Normalize
X = (X - X.mean()) / (X.std() + 1e-8)

X_train, X_test, y_train, y_test, snr_tr, snr_te = train_test_split(
    X, y, snr_arr, test_size=0.2, random_state=42, stratify=y
)
print(f"  Samples  : {len(X):,}  (SNR >= {SNR_THRESHOLD} dB)")
print(f"  Train    : {len(X_train):,}   Test: {len(X_test):,}")
print(f"  Input    : {X.shape[1:]}  (128 time steps × 2 channels I/Q)")
print(f"  Classes  : {N_CLS}  →  {CLASSES}")

# ── Step 3: Build CNN ─────────────────────────────────────────
print("\n" + "="*60)
print("  STEP 3: Building 1D CNN Model")
print("="*60)

inp = tf.keras.Input(shape=(128, 2), name='iq_input')

# Block 1
x = layers.Conv1D(64, 3, padding='same', activation='relu')(inp)
x = layers.Conv1D(64, 3, padding='same', activation='relu')(x)
x = layers.BatchNormalization()(x)
x = layers.MaxPooling1D(2)(x)
x = layers.Dropout(0.2)(x)

# Block 2
x = layers.Conv1D(128, 3, padding='same', activation='relu')(x)
x = layers.Conv1D(128, 3, padding='same', activation='relu')(x)
x = layers.BatchNormalization()(x)
x = layers.MaxPooling1D(2)(x)
x = layers.Dropout(0.2)(x)

# Block 3
x = layers.Conv1D(256, 3, padding='same', activation='relu')(x)
x = layers.BatchNormalization()(x)
x = layers.MaxPooling1D(2)(x)
x = layers.Dropout(0.3)(x)

# Classifier head
x = layers.GlobalAveragePooling1D()(x)
x = layers.Dense(256, activation='relu')(x)
x = layers.Dropout(0.5)(x)
x = layers.Dense(128, activation='relu')(x)
out = layers.Dense(N_CLS, activation='softmax', name='output')(x)

model = models.Model(inp, out, name='RF_CNN')
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)
model.summary()

total_params = model.count_params()
print(f"\n  Total parameters: {total_params:,}")

# ── Step 4: Train ─────────────────────────────────────────────
print("\n" + "="*60)
print("  STEP 4: Training CNN")
print("="*60)

cb_list = [
    callbacks.EarlyStopping(monitor='val_accuracy', patience=6,
                             restore_best_weights=True, verbose=1),
    callbacks.ReduceLROnPlateau(monitor='val_loss', patience=3,
                                 factor=0.5, min_lr=1e-6, verbose=1),
    callbacks.ModelCheckpoint(os.path.join(MODEL_DIR, 'best_model.keras'),
                               save_best_only=True, monitor='val_accuracy', verbose=0)
]

history = model.fit(
    X_train, y_train,
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    validation_split=0.15,
    callbacks=cb_list,
    verbose=1
)

# ── Step 5: Evaluate ──────────────────────────────────────────
print("\n" + "="*60)
print("  STEP 5: Evaluating Model")
print("="*60)

loss, acc = model.evaluate(X_test, y_test, verbose=0)
y_pred    = np.argmax(model.predict(X_test, verbose=0), axis=1)

print(f"\n  Test Loss    : {loss:.4f}")
print(f"  Test Accuracy: {acc*100:.2f}%")
print("\n  Per-Class Report:")
print(classification_report(y_test, y_pred, target_names=CLASSES))

# Accuracy per SNR
print("  Accuracy by SNR Level:")
snr_accs = {}
for snr in sorted(set(snr_te)):
    mask = snr_te == snr
    if mask.sum() > 0:
        a = accuracy_score(y_test[mask], y_pred[mask])
        snr_accs[snr] = a
        bar = '#' * int(a * 25)
        print(f"    SNR {snr:+3d} dB : {a*100:5.1f}%  {bar}")

# Save final model
model.save(os.path.join(MODEL_DIR, 'rf_cnn_final.keras'))
print(f"\n  Model saved → models/rf_cnn_final.keras")

# ── Step 6: Charts ────────────────────────────────────────────
print("\n" + "="*60)
print("  STEP 6: Saving Result Charts")
print("="*60)

# 1. Training curves
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
fig.suptitle('CNN Training — RadioML 2016.10A', fontsize=13, fontweight='bold')
ax1.plot(history.history['accuracy'],     label='Train',      color='royalblue', lw=2)
ax1.plot(history.history['val_accuracy'], label='Validation', color='tomato',    lw=2)
ax1.set_title('Accuracy per Epoch')
ax1.set_xlabel('Epoch'); ax1.set_ylabel('Accuracy')
ax1.legend(); ax1.grid(alpha=0.3)
ax2.plot(history.history['loss'],     label='Train',      color='royalblue', lw=2)
ax2.plot(history.history['val_loss'], label='Validation', color='tomato',    lw=2)
ax2.set_title('Loss per Epoch')
ax2.set_xlabel('Epoch'); ax2.set_ylabel('Loss')
ax2.legend(); ax2.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, 'training_curves.png'), dpi=120)
plt.close()
print("  Saved: results/training_curves.png")

# 2. Confusion matrix
cm     = confusion_matrix(y_test, y_pred)
cm_pct = cm.astype(float) / cm.sum(axis=1, keepdims=True) * 100
plt.figure(figsize=(11, 9))
sns.heatmap(cm_pct, annot=True, fmt='.0f', cmap='Blues',
            xticklabels=CLASSES, yticklabels=CLASSES,
            linewidths=0.4, vmin=0, vmax=100)
plt.title(f'Confusion Matrix (%)  —  Test Accuracy: {acc*100:.1f}%',
          fontsize=13, fontweight='bold')
plt.ylabel('Actual Modulation')
plt.xlabel('Predicted Modulation')
plt.xticks(rotation=35, ha='right')
plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, 'confusion_matrix.png'), dpi=120)
plt.close()
print("  Saved: results/confusion_matrix.png")

# 3. Accuracy vs SNR
snrs_sorted = sorted(snr_accs.keys())
plt.figure(figsize=(10, 5))
plt.plot(snrs_sorted, [snr_accs[s]*100 for s in snrs_sorted],
         marker='o', lw=2, color='steelblue', markersize=7)
plt.fill_between(snrs_sorted, [snr_accs[s]*100 for s in snrs_sorted],
                 alpha=0.15, color='steelblue')
plt.axhline(y=acc*100, color='tomato', linestyle='--', lw=1.5,
            label=f'Overall Avg: {acc*100:.1f}%')
plt.title('Classification Accuracy vs SNR Level', fontsize=13, fontweight='bold')
plt.xlabel('SNR (dB)'); plt.ylabel('Accuracy (%)')
plt.ylim(0, 105); plt.grid(alpha=0.3); plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, 'accuracy_vs_snr.png'), dpi=120)
plt.close()
print("  Saved: results/accuracy_vs_snr.png")

# 4. Sample I/Q signals
fig, axes = plt.subplots(3, 4, figsize=(16, 9))
fig.suptitle('RadioML 2016.10A — Sample I/Q Signals per Modulation',
             fontsize=13, fontweight='bold')
colors = plt.cm.tab10.colors
for idx, mod in enumerate(CLASSES):
    ax  = axes[idx // 4][idx % 4]
    enc = le.transform([mod])[0]
    sig = X_train[y_train == enc][0]
    ax.plot(sig[:, 0], label='I', lw=0.9, color=colors[idx])
    ax.plot(sig[:, 1], label='Q', lw=0.9, color=colors[idx], alpha=0.5, linestyle='--')
    ax.set_title(mod, fontweight='bold', fontsize=10)
    ax.legend(fontsize=7); ax.grid(alpha=0.2)
axes[2][3].axis('off')
plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, 'iq_signal_samples.png'), dpi=120)
plt.close()
print("  Saved: results/iq_signal_samples.png")

# ── Done ──────────────────────────────────────────────────────
print("\n" + "="*60)
print(f"  DONE!   CNN Test Accuracy: {acc*100:.2f}%")
print(f"  Charts: results/")
print(f"  Model:  models/rf_cnn_final.keras")
print("="*60 + "\n")
