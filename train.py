"""
train_lstm.py - Training model LSTM untuk klasifikasi ekspresi wajah 8 kelas

Arsitektur: MediaPipe FaceMesh Landmarks → Sequence → LSTM → Dense → 8 class

Pipeline:
1. Load semua gambar dari dataset/
2. Ekstrak 468 landmark via MediaPipe FaceMesh per gambar
3. Flatten landmark (x,y,z) → 1404 fitur per gambar
4. Buat sequences (sliding window) untuk input LSTM
5. Train LSTM model
6. Simpan model + label encoder

CARA PAKAI:
  python train_lstm.py                                  # Default setting
  python train_lstm.py --dataset dataset --epochs 100   # Custom
  python train_lstm.py --sequence_length 5              # Panjang sequence
"""

import os
import sys
import argparse
import numpy as np
import cv2
import json
from datetime import datetime

# ============================================================
# Suppress TF warnings
# ============================================================
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'


def extract_landmarks_from_image(image_path, face_mesh):
    """
    Ekstrak landmark dari satu gambar dengan normalisasi translasi & skala.
    Returns: array (N_features,) atau None jika gagal.
    """
    img = cv2.imread(image_path)
    if img is None:
        return None
    
    # Jika grayscale, convert ke BGR dulu
    if len(img.shape) == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    
    # Resize ke ukuran yang cukup besar untuk MediaPipe
    img_resized = cv2.resize(img, (128, 128))
    
    # Convert ke RGB
    img_rgb = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)
    
    # Process
    results = face_mesh.process(img_rgb)
    
    if not results.multi_face_landmarks:
        return None
    
    landmarks = results.multi_face_landmarks[0].landmark
    
    # Hitung scale factor (jarak sudut mata luar kiri ke kanan: landmark 33 dan 263)
    p1 = np.array([landmarks[33].x, landmarks[33].y, landmarks[33].z])
    p2 = np.array([landmarks[263].x, landmarks[263].y, landmarks[263].z])
    scale = np.linalg.norm(p2 - p1)
    if scale < 1e-6:
        scale = 1e-6
        
    # Pusat hidung (landmark 4)
    nose_x = landmarks[4].x
    nose_y = landmarks[4].y
    nose_z = landmarks[4].z
    
    # Flatten (x, y, z) relatif terhadap hidung dan dibagi skala
    features = []
    for lm in landmarks:
        features.extend([
            (lm.x - nose_x) / scale,
            (lm.y - nose_y) / scale,
            (lm.z - nose_z) / scale
        ])
    
    return np.array(features, dtype=np.float32)


def load_dataset(dataset_dir, face_mesh):
    """
    Load seluruh dataset dan ekstrak landmark.
    
    Returns:
        X: array (N, 1404)
        y: array (N,)
        class_names: list of class names
        failed_files: list of files yang gagal
    """
    class_names = sorted([
        d for d in os.listdir(dataset_dir)
        if os.path.isdir(os.path.join(dataset_dir, d))
    ])
    
    print(f"  Kelas ditemukan: {class_names}")
    
    X = []
    y = []
    failed_files = []
    
    for class_idx, class_name in enumerate(class_names):
        class_dir = os.path.join(dataset_dir, class_name)
        files = [f for f in os.listdir(class_dir) 
                 if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
        
        print(f"  Memproses {class_name}: {len(files)} gambar...", end=' ')
        
        success = 0
        for filename in files:
            filepath = os.path.join(class_dir, filename)
            features = extract_landmarks_from_image(filepath, face_mesh)
            
            if features is not None:
                X.append(features)
                y.append(class_idx)
                success += 1
            else:
                failed_files.append(filepath)
        
        print(f"OK ({success}/{len(files)})")
    
    return np.array(X), np.array(y), class_names, failed_files


def augment_landmark_sequence(seq):
    """
    Augmentasi sequence landmark agar model robust terhadap variasi realtime.

    Strategi augmentasi:
    1. Gaussian noise (simulasi getaran/tremor kecil kamera)
    2. Scale jitter (simulasi jarak wajah ke kamera berbeda)
    3. Translation jitter (simulasi posisi wajah bergeser)
    4. Temporal interpolation noise (simulasi fluktuasi antar frame)

    Args:
        seq: (sequence_length, n_features) landmark sequence

    Returns:
        seq_aug: sequence yang sudah diaugmentasi
    """
    seq_aug = seq.copy()
    n_features = seq.shape[1]  # 1404 = 468 landmark * 3 (x,y,z)

    # --- 1. Gaussian noise (kuat) ---
    noise_std = np.random.uniform(0.003, 0.012)
    seq_aug += np.random.normal(0, noise_std, seq_aug.shape).astype(np.float32)

    # --- 2. Scale jitter per landmark (x,y) ---
    # Reshape ke (seq_len, 468, 3) lalu scale x,y
    n_landmarks = n_features // 3
    seq_3d = seq_aug.reshape(seq_aug.shape[0], n_landmarks, 3)
    scale = np.random.uniform(0.92, 1.08)  # ±8% scale
    # Scale relatif dari pusat (0.5, 0.5)
    seq_3d[:, :, 0] = (seq_3d[:, :, 0] - 0.5) * scale + 0.5
    seq_3d[:, :, 1] = (seq_3d[:, :, 1] - 0.5) * scale + 0.5
    seq_aug = seq_3d.reshape(seq_aug.shape[0], -1)

    # --- 3. Translation jitter (x,y) ---
    tx = np.random.uniform(-0.04, 0.04)
    ty = np.random.uniform(-0.04, 0.04)
    seq_3d = seq_aug.reshape(seq_aug.shape[0], n_landmarks, 3)
    seq_3d[:, :, 0] += tx
    seq_3d[:, :, 1] += ty
    seq_aug = seq_3d.reshape(seq_aug.shape[0], -1)

    # --- 4. Per-frame temporal noise (simulasi fluktuasi antar frame) ---
    for t in range(seq_aug.shape[0]):
        frame_noise_std = np.random.uniform(0.0, 0.006)
        seq_aug[t] += np.random.normal(0, frame_noise_std, seq_aug.shape[1]).astype(np.float32)

    return seq_aug.astype(np.float32)


def create_sequences(X, y, sequence_length=5):
    """
    Buat sequences dari data landmark untuk input LSTM.

    Strategi: Per kelas, buat sliding window dari data landmark.
    Ini mensimulasikan time-series ekspresi wajah.

    Jika data kurang dari sequence_length, gunakan padding (repeat).

    Args:
        X: (N, 1404) landmark features
        y: (N,) class labels
        sequence_length: panjang sequence

    Returns:
        X_seq: (M, sequence_length, 1404)
        y_seq: (M,)
    """
    classes = np.unique(y)
    X_seq = []
    y_seq = []

    for c in classes:
        # Ambil semua sampel kelas ini
        mask = y == c
        X_class = X[mask]

        # Shuffle untuk variasi
        indices = np.random.permutation(len(X_class))
        X_class = X_class[indices]

        if len(X_class) < sequence_length:
            # Padding dengan repeat
            repeat_times = (sequence_length // len(X_class)) + 1
            X_class = np.tile(X_class, (repeat_times, 1))[:sequence_length]

        # --- Sliding window (tanpa augmentasi = clean sequences) ---
        for i in range(len(X_class) - sequence_length + 1):
            seq = X_class[i:i + sequence_length]
            X_seq.append(seq)
            y_seq.append(c)

        # --- Augmentasi sequences ---
        # Target: minimal 200 sequences per kelas agar model tidak hafal
        n_augment = max(200, len(X_class) * 2)
        for _ in range(n_augment):
            # Ambil sequence acak (dengan replace agar bisa dari dataset kecil)
            idx = np.random.choice(len(X_class), size=sequence_length, replace=True)
            seq = X_class[idx]
            # Terapkan augmentasi multi-strategi
            seq_aug = augment_landmark_sequence(seq)
            X_seq.append(seq_aug)
            y_seq.append(c)

    return np.array(X_seq), np.array(y_seq)


def build_lstm_model(sequence_length, n_features, n_classes):
    """
    Bangun model LSTM untuk klasifikasi ekspresi.

    Arsitektur:
    Input (seq_len, n_features)
    → BatchNorm
    → BiLSTM 128 (return_sequences=True) + Dropout
    → BiLSTM 64 + Dropout
    → Dense 64 ReLU + L2 + Dropout
    → Dense n_classes Softmax (dengan label smoothing)

    Perubahan vs versi sebelumnya:
    - Ukuran LSTM dikecilkan (256→128, 128→64) untuk mengurangi kapasitas
      menghafal (overfitting) pada dataset kecil
    - L2 regularization pada Dense layer
    - Label smoothing pada loss (0.1) agar model tidak terlalu yakin
    - Dropout lebih agresif di classifier head
    """
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import (
        LSTM, Dense, Dropout, BatchNormalization,
        Bidirectional, Input
    )
    from tensorflow.keras.optimizers import Adam
    from tensorflow.keras.regularizers import l2
    from tensorflow.keras.losses import CategoricalCrossentropy

    model = Sequential([
        Input(shape=(sequence_length, n_features)),

        # Normalisasi input
        BatchNormalization(),

        # BiLSTM layer 1 — lebih kecil untuk dataset kecil
        Bidirectional(LSTM(128, return_sequences=True,
                           dropout=0.35, recurrent_dropout=0.2)),
        BatchNormalization(),

        # BiLSTM layer 2
        Bidirectional(LSTM(64, return_sequences=False,
                           dropout=0.35, recurrent_dropout=0.2)),
        BatchNormalization(),
        Dropout(0.45),

        # Dense classifier dengan L2 regularization
        Dense(64, activation='relu', kernel_regularizer=l2(1e-4)),
        BatchNormalization(),
        Dropout(0.4),

        Dense(32, activation='relu', kernel_regularizer=l2(1e-4)),
        Dropout(0.3),

        Dense(n_classes, activation='softmax')
    ])

    optimizer = Adam(learning_rate=0.001)

    # Label smoothing: model tidak akan mencapai loss=0 meski prediksi benar 100%
    # Ini mencegah overconfidence dan mendorong generalisasi
    model.compile(
        optimizer=optimizer,
        loss=CategoricalCrossentropy(label_smoothing=0.1, from_logits=False),
        metrics=['accuracy']
    )

    return model


def train(args):
    """Main training pipeline."""
    import mediapipe as mp
    
    print("=" * 60)
    print("  TRAINING LSTM - EKSPRESI WAJAH 8 KELAS")
    print("=" * 60)
    
    # --------------------------------------------------------
    # Step 1: Ekstrak Landmarks
    # --------------------------------------------------------
    print("\n[1/5] Ekstrak landmark dari dataset...")
    
    mp_face_mesh = mp.solutions.face_mesh
    
    with mp_face_mesh.FaceMesh(
        static_image_mode=True,
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.3
    ) as face_mesh:
        X, y, class_names, failed = load_dataset(args.dataset, face_mesh)
    
    print(f"\n  Total sampel berhasil: {len(X)}")
    print(f"  Total gagal: {len(failed)}")
    
    if len(X) == 0:
        print("ERROR: Tidak ada data yang berhasil diekstrak!")
        sys.exit(1)
    
    # --------------------------------------------------------
    # Step 2: Buat Sequences
    # --------------------------------------------------------
    print(f"\n[2/5] Membuat sequences (length={args.sequence_length})...")

    X_seq, y_seq = create_sequences(X, y, args.sequence_length)

    print(f"  Shape: X={X_seq.shape}, y={y_seq.shape}")

    # Distribusi kelas
    unique, counts = np.unique(y_seq, return_counts=True)
    for u, c in zip(unique, counts):
        print(f"    {class_names[u]:12s}: {c:5d} sequences")

    # --------------------------------------------------------
    # Step 3: Split Data
    # --------------------------------------------------------
    print("\n[3/5] Split train/validation...")

    from sklearn.model_selection import train_test_split
    from tensorflow.keras.utils import to_categorical
    from sklearn.utils.class_weight import compute_class_weight

    X_train, X_val, y_train_int, y_val_int = train_test_split(
        X_seq, y_seq, test_size=0.2, random_state=42, stratify=y_seq
    )

    # One-hot encoding (diperlukan oleh CategoricalCrossentropy)
    n_classes_total = len(class_names)
    y_train = to_categorical(y_train_int, num_classes=n_classes_total)
    y_val   = to_categorical(y_val_int,   num_classes=n_classes_total)

    # Hitung class weight untuk menangani ketidakseimbangan kelas
    cw_values = compute_class_weight(
        class_weight='balanced',
        classes=np.unique(y_train_int),
        y=y_train_int
    )
    class_weight = dict(enumerate(cw_values))
    print(f"  Class weights: { {class_names[k]: f'{v:.3f}' for k, v in class_weight.items()} }")

    print(f"  Train: {X_train.shape[0]}, Validation: {X_val.shape[0]}")
    
    # --------------------------------------------------------
    # Step 4: Build & Train Model
    # --------------------------------------------------------
    print("\n[4/5] Membangun model LSTM...")
    
    n_features = X_seq.shape[2]  # 1404
    n_classes  = len(class_names)
    
    model = build_lstm_model(args.sequence_length, n_features, n_classes)
    model.summary()
    
    # Callbacks
    from tensorflow.keras.callbacks import (
        EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
    )
    
    os.makedirs(args.model_dir, exist_ok=True)
    
    checkpoint_path = os.path.join(args.model_dir, 'best_model.keras')
    
    callbacks = [
        EarlyStopping(
            monitor='val_accuracy',
            patience=20,           # lebih sabar agar tidak berhenti terlalu cepat
            restore_best_weights=True,
            verbose=1
        ),
        ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=7,
            min_lr=1e-6,
            verbose=1
        ),
        ModelCheckpoint(
            filepath=checkpoint_path,
            monitor='val_accuracy',
            save_best_only=True,
            verbose=1
        )
    ]

    print(f"\n  Training {args.epochs} epochs...\n")
    print("  [INFO] Val accuracy tidak akan mencapai 100% karena label smoothing.")
    print("  [INFO] Target val accuracy: 80-95% = generalisasi bagus di realtime.\n")

    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=args.epochs,
        batch_size=args.batch_size,
        callbacks=callbacks,
        class_weight=class_weight,  # bobot kelas agar tidak bias ke kelas mayoritas
        verbose=1
    )
    
    # --------------------------------------------------------
    # Step 5: Save Model & Metadata
    # --------------------------------------------------------
    print("\n[5/5] Menyimpan model...")
    
    # Save final model
    final_path = os.path.join(args.model_dir, 'face_expression_lstm.keras')
    model.save(final_path)
    print(f"  Model: {final_path}")
    
    # Save class names & config
    config = {
        'class_names': class_names,
        'sequence_length': args.sequence_length,
        'n_features': n_features,
        'n_classes': n_classes,
        'input_shape': list(X_seq.shape[1:]),
        'train_date': datetime.now().isoformat(),
        'total_train_samples': int(X_train.shape[0]),
        'total_val_samples': int(X_val.shape[0]),
        'best_val_accuracy': float(max(history.history['val_accuracy'])),
        'best_train_accuracy': float(max(history.history['accuracy'])),
    }
    
    config_path = os.path.join(args.model_dir, 'model_config.json')
    with open(config_path, 'w') as f:
        json.dump(config, f, indent=2, ensure_ascii=False)
    print(f"  Config: {config_path}")
    
    # Save training history
    hist_path = os.path.join(args.model_dir, 'training_history.json')
    hist_data = {k: [float(v) for v in vals] for k, vals in history.history.items()}
    with open(hist_path, 'w') as f:
        json.dump(hist_data, f, indent=2)
    print(f"  History: {hist_path}")
    
    # --------------------------------------------------------
    # Summary
    # --------------------------------------------------------
    print("\n" + "=" * 60)
    print("  TRAINING SELESAI!")
    print("=" * 60)
    print(f"  Best Train Accuracy : {max(history.history['accuracy'])*100:.2f}%")
    print(f"  Best Val Accuracy   : {max(history.history['val_accuracy'])*100:.2f}%")
    print(f"  Model tersimpan di  : {os.path.abspath(args.model_dir)}")
    print("=" * 60)
    
    # Plot training curves
    try:
        y_pred_probs = model.predict(X_val)
        y_pred = np.argmax(y_pred_probs, axis=1)
        plot_training_history(history, args.model_dir, y_true=y_val, y_pred=y_pred, class_names=class_names)
    except Exception as e:
        print(f"  (Plot skip: {e})")


def plot_training_history(history, output_dir, y_true=None, y_pred=None, class_names=None):
    """Plot training & validation accuracy/loss curves and confusion matrix."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import seaborn as sns
    from sklearn.metrics import confusion_matrix
    
    # 1. Plot Curves
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    # Accuracy
    ax1.plot(history.history['accuracy'], label='Train', linewidth=2)
    ax1.plot(history.history['val_accuracy'], label='Validation', linewidth=2)
    ax1.set_title('Model Accuracy', fontsize=14, fontweight='bold')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Accuracy')
    ax1.legend(fontsize=12)
    ax1.grid(True, alpha=0.3)
    
    # Loss
    ax2.plot(history.history['loss'], label='Train', linewidth=2)
    ax2.plot(history.history['val_loss'], label='Validation', linewidth=2)
    ax2.set_title('Model Loss', fontsize=14, fontweight='bold')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Loss')
    ax2.legend(fontsize=12)
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plot_path = os.path.join(output_dir, 'training_curves.png')
    plt.savefig(plot_path, dpi=150)
    print(f"  Plot Curves: {plot_path}")
    plt.close()
    
    # 2. Plot Confusion Matrix (if provided)
    if y_true is not None and y_pred is not None and class_names is not None:
        try:
            cm = confusion_matrix(y_true, y_pred)
            cm_norm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
            
            plt.figure(figsize=(10, 8))
            sns.heatmap(cm_norm, annot=True, fmt='.2f', cmap='Blues',
                        xticklabels=class_names, yticklabels=class_names)
            plt.title('Normalized Confusion Matrix (Validation Set)', fontsize=14, fontweight='bold')
            plt.ylabel('True Label', fontsize=12)
            plt.xlabel('Predicted Label', fontsize=12)
            plt.tight_layout()
            
            cm_path = os.path.join(output_dir, 'confusion_matrix.png')
            plt.savefig(cm_path, dpi=150)
            print(f"  Plot CM: {cm_path}")
            plt.close()
        except Exception as e:
            print(f"  (Plot CM skip: {e})")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Training LSTM untuk klasifikasi ekspresi wajah'
    )
    
    parser.add_argument('--dataset', type=str, default='dataset',
                        help='Path folder dataset (default: dataset)')
    parser.add_argument('--model_dir', type=str, default='model',
                        help='Folder output model (default: model)')
    parser.add_argument('--epochs', type=int, default=80,
                        help='Jumlah epoch training (default: 80)')
    parser.add_argument('--batch_size', type=int, default=32,
                        help='Batch size (default: 32)')
    parser.add_argument('--sequence_length', type=int, default=5,
                        help='Panjang sequence LSTM (default: 5)')
    
    args = parser.parse_args()
    train(args)
