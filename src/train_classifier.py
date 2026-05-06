import numpy as np
import os
import matplotlib.pyplot as plt
from PIL import Image
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
import tensorflow as tf
from tensorflow.keras import layers, models
import seaborn as sns

DATA_DIR = os.path.join(os.path.dirname(__file__), '..', 'data', 'processed')
RESULTS_DIR = os.path.join(os.path.dirname(__file__), '..', 'results')
MODEL_DIR = os.path.join(os.path.dirname(__file__), '..', 'models')
IMG_SIZE = (64, 64)
LABELS = ['wifi', 'bluetooth', 'noise']
EPOCHS = 20
BATCH_SIZE = 32

def load_data():
    X, y = [], []
    for idx, label in enumerate(LABELS):
        folder = os.path.join(DATA_DIR, label)
        for fname in os.listdir(folder):
            if fname.endswith('.png'):
                img = Image.open(os.path.join(folder, fname)).convert('RGB')
                img = img.resize(IMG_SIZE)
                X.append(np.array(img) / 255.0)
                y.append(idx)
    return np.array(X), np.array(y)

def build_cnn():
    model = models.Sequential([
        layers.Conv2D(32, (3, 3), activation='relu', input_shape=(64, 64, 3)),
        layers.MaxPooling2D(2, 2),
        layers.Conv2D(64, (3, 3), activation='relu'),
        layers.MaxPooling2D(2, 2),
        layers.Conv2D(128, (3, 3), activation='relu'),
        layers.MaxPooling2D(2, 2),
        layers.Flatten(),
        layers.Dense(128, activation='relu'),
        layers.Dropout(0.5),
        layers.Dense(len(LABELS), activation='softmax')
    ])
    model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    return model

def plot_training(history):
    os.makedirs(RESULTS_DIR, exist_ok=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    ax1.plot(history.history['accuracy'], label='Train')
    ax1.plot(history.history['val_accuracy'], label='Validation')
    ax1.set_title('Model Accuracy')
    ax1.set_xlabel('Epoch')
    ax1.legend()

    ax2.plot(history.history['loss'], label='Train')
    ax2.plot(history.history['val_loss'], label='Validation')
    ax2.set_title('Model Loss')
    ax2.set_xlabel('Epoch')
    ax2.legend()

    plt.savefig(os.path.join(RESULTS_DIR, 'training_curves.png'))
    plt.close()
    print("Saved → results/training_curves.png")

def plot_confusion(y_true, y_pred):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', xticklabels=LABELS, yticklabels=LABELS, cmap='Blues')
    plt.title('Confusion Matrix')
    plt.ylabel('Actual')
    plt.xlabel('Predicted')
    plt.savefig(os.path.join(RESULTS_DIR, 'confusion_matrix.png'))
    plt.close()
    print("Saved → results/confusion_matrix.png")

if __name__ == '__main__':
    print("Loading data...")
    X, y = load_data()
    print(f"Dataset: {X.shape[0]} samples, {len(LABELS)} classes")

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    print("Building CNN model...")
    model = build_cnn()
    model.summary()

    print("Training...")
    history = model.fit(X_train, y_train, epochs=EPOCHS, batch_size=BATCH_SIZE,
                        validation_split=0.2, verbose=1)

    print("\nEvaluating...")
    loss, acc = model.evaluate(X_test, y_test)
    print(f"Test Accuracy: {acc * 100:.2f}%")

    y_pred = np.argmax(model.predict(X_test), axis=1)
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=LABELS))

    plot_training(history)
    plot_confusion(y_test, y_pred)

    os.makedirs(MODEL_DIR, exist_ok=True)
    model.save(os.path.join(MODEL_DIR, 'rf_classifier.h5'))
    print("Model saved → models/rf_classifier.h5")
