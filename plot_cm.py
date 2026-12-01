import os
import sys
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix
import mediapipe as mp
from tensorflow.keras.models import load_model
from train import load_dataset, create_sequences

def plot_confusion_matrix(model_dir='model', dataset_dir='dataset'):
    print("Loading config...")
    config_path = os.path.join(model_dir, 'model_config.json')
    if not os.path.exists(config_path):
        print("Config not found!")
        return

    with open(config_path) as f:
        config = json.load(f)

    class_names = config['class_names']
    seq_length = config['sequence_length']

    print("Loading model...")
    model_path = os.path.join(model_dir, 'best_model.keras')
    model = load_model(model_path)

    print("Loading dataset for evaluation...")
    mp_face_mesh = mp.solutions.face_mesh
    with mp_face_mesh.FaceMesh(
        static_image_mode=True, max_num_faces=1, refine_landmarks=True, min_detection_confidence=0.3
    ) as face_mesh:
        X, y, _, _ = load_dataset(dataset_dir, face_mesh)

    print("Creating sequences...")
    X_seq, y_seq = create_sequences(X, y, seq_length)

    print("Running predictions...")
    y_pred_probs = model.predict(X_seq)
    y_pred = np.argmax(y_pred_probs, axis=1)

    print("Generating Confusion Matrix...")
    cm = confusion_matrix(y_seq, y_pred)
    
    # Normalize confusion matrix
    cm_norm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]

    plt.figure(figsize=(10, 8))
    sns.heatmap(cm_norm, annot=True, fmt='.2f', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names)
    plt.title('Normalized Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()

    out_path = os.path.join(model_dir, 'confusion_matrix.png')
    plt.savefig(out_path, dpi=150)
    print(f"Confusion Matrix saved to: {out_path}")

if __name__ == '__main__':
    plot_confusion_matrix()
