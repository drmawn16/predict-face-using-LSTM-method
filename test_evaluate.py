"""
test_evaluate.py - Program Testing & Evaluasi Komprehensif
Model LSTM Klasifikasi Ekspresi Wajah 8 Kelas

Fitur:
  - Load model LSTM & evaluasi di dataset
  - Hitung semua metrik: Accuracy, F1, Precision, Recall, RMSE
  - Visualisasi: Confusion Matrix, ROC Curve, Per-class bar chart,
                 Training History, RMSE distribution, dll.
  - Export laporan ke PNG & TXT

CARA PAKAI:
  pip install tensorflow mediapipe scikit-learn matplotlib seaborn numpy opencv-python
  python test_evaluate.py
  python test_evaluate.py --model model --dataset dataset --output test_results
"""

import os
import sys
import json
import argparse
import warnings
from datetime import datetime
from collections import defaultdict

warnings.filterwarnings('ignore')
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

# ── Fix Windows CP1252 encoding issue ──────────────────────
import io
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
else:
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

import numpy as np
import cv2

# ─────────────────────────────────────────────────────────────
# STYLE SETUP
# ─────────────────────────────────────────────────────────────
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyBboxPatch
import matplotlib.ticker as mticker
import seaborn as sns

# Palette premium
PALETTE = {
    'bg'       : '#0D1117',
    'panel'    : '#161B22',
    'border'   : '#30363D',
    'accent1'  : '#58A6FF',
    'accent2'  : '#3FB950',
    'accent3'  : '#F78166',
    'accent4'  : '#E3B341',
    'accent5'  : '#BC8CFF',
    'accent6'  : '#79C0FF',
    'text'     : '#E6EDF3',
    'subtext'  : '#8B949E',
    'grid'     : '#21262D',
    'gradient' : ['#0D1117', '#161B22', '#1F2937'],
}

CLASS_COLORS = [
    '#58A6FF', '#3FB950', '#F78166', '#E3B341',
    '#BC8CFF', '#79C0FF', '#FF9500', '#FF6B9D'
]

def set_dark_style():
    """Terapkan dark theme global."""
    plt.rcParams.update({
        'figure.facecolor'     : PALETTE['bg'],
        'axes.facecolor'       : PALETTE['panel'],
        'axes.edgecolor'       : PALETTE['border'],
        'axes.labelcolor'      : PALETTE['text'],
        'axes.titlecolor'      : PALETTE['text'],
        'xtick.color'          : PALETTE['subtext'],
        'ytick.color'          : PALETTE['subtext'],
        'text.color'           : PALETTE['text'],
        'grid.color'           : PALETTE['grid'],
        'grid.linestyle'       : '--',
        'grid.alpha'           : 0.5,
        'font.family'          : 'DejaVu Sans',
        'font.size'            : 10,
        'axes.titlesize'       : 13,
        'axes.labelsize'       : 11,
        'legend.facecolor'     : PALETTE['panel'],
        'legend.edgecolor'     : PALETTE['border'],
        'legend.labelcolor'    : PALETTE['text'],
        'figure.dpi'           : 150,
        'savefig.facecolor'    : PALETTE['bg'],
        'savefig.edgecolor'    : PALETTE['bg'],
    })


# ─────────────────────────────────────────────────────────────
# LANDMARK EXTRACTION (sama persis dengan train.py)
# ─────────────────────────────────────────────────────────────

def extract_landmarks_from_image(image_path, face_mesh):
    img = cv2.imread(image_path)
    if img is None:
        return None
    if len(img.shape) == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    img_resized = cv2.resize(img, (128, 128))
    img_rgb     = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)
    results     = face_mesh.process(img_rgb)
    if not results.multi_face_landmarks:
        return None
    landmarks = results.multi_face_landmarks[0].landmark
    
    p1 = np.array([landmarks[33].x, landmarks[33].y, landmarks[33].z])
    p2 = np.array([landmarks[263].x, landmarks[263].y, landmarks[263].z])
    scale = np.linalg.norm(p2 - p1)
    if scale < 1e-6:
        scale = 1e-6
        
    nose_x = landmarks[4].x
    nose_y = landmarks[4].y
    nose_z = landmarks[4].z
    
    features = []
    for lm in landmarks:
        features.extend([
            (lm.x - nose_x) / scale,
            (lm.y - nose_y) / scale,
            (lm.z - nose_z) / scale
        ])
    return np.array(features, dtype=np.float32)


def create_sequences_for_class(X_class, sequence_length):
    """Buat sequences sliding window dari satu kelas."""
    if len(X_class) < sequence_length:
        repeat = (sequence_length // len(X_class)) + 1
        X_class = np.tile(X_class, (repeat, 1))[:sequence_length]
    seqs = []
    for i in range(len(X_class) - sequence_length + 1):
        seqs.append(X_class[i:i + sequence_length])
    return np.array(seqs)


# ─────────────────────────────────────────────────────────────
# METRICS
# ─────────────────────────────────────────────────────────────

def compute_rmse_from_probs(y_true_indices, y_pred_probs_list, n_classes):
    if len(y_true_indices) == 0:
        return 0.0
    errors = []
    for true_idx, pred_probs in zip(y_true_indices, y_pred_probs_list):
        one_hot = np.zeros(n_classes, dtype=np.float32)
        one_hot[true_idx] = 1.0
        pred = np.array(pred_probs, dtype=np.float32)
        mse  = np.mean((one_hot - pred) ** 2)
        errors.append(mse)
    return float(np.sqrt(np.mean(errors)))


def compute_per_class_rmse(y_true_indices, y_pred_probs_list, n_classes):
    per_class = [[] for _ in range(n_classes)]
    for true_idx, pred_probs in zip(y_true_indices, y_pred_probs_list):
        one_hot = np.zeros(n_classes, dtype=np.float32)
        one_hot[true_idx] = 1.0
        pred = np.array(pred_probs, dtype=np.float32)
        mse  = np.mean((one_hot - pred) ** 2)
        per_class[true_idx].append(mse)
    result = []
    for cls_errors in per_class:
        result.append(float(np.sqrt(np.mean(cls_errors))) if cls_errors else 0.0)
    return result


# ─────────────────────────────────────────────────────────────
# LOAD DATASET & PREDICT
# ─────────────────────────────────────────────────────────────

def load_and_predict(dataset_dir, model, config):
    import mediapipe as mp

    class_names    = config['class_names']
    sequence_length = config['sequence_length']
    n_classes      = config['n_classes']

    print(f"\n{'='*60}")
    print(f"  LOADING DATASET & PREDICTING")
    print(f"{'='*60}")

    mp_face_mesh = mp.solutions.face_mesh

    y_true       = []
    y_pred       = []
    y_probs_list = []
    per_class_details = defaultdict(lambda: {'correct': 0, 'total': 0})
    failed_files = []

    with mp_face_mesh.FaceMesh(
        static_image_mode=True,
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.3
    ) as face_mesh:

        for class_idx, class_name in enumerate(class_names):
            class_dir = os.path.join(dataset_dir, class_name)
            if not os.path.isdir(class_dir):
                print(f"  [SKIP] Folder tidak ada: {class_dir}")
                continue

            files = [f for f in os.listdir(class_dir)
                     if f.lower().endswith(('.jpg', '.jpeg', '.png'))]

            print(f"\n  [{class_idx+1}/{n_classes}] {class_name}: {len(files)} gambar")

            # Ekstrak landmark semua gambar kelas ini
            X_class = []
            for filename in files:
                filepath = os.path.join(class_dir, filename)
                features = extract_landmarks_from_image(filepath, face_mesh)
                if features is not None:
                    X_class.append(features)
                else:
                    failed_files.append(filepath)

            if len(X_class) == 0:
                print(f"    ⚠ Tidak ada landmark berhasil diekstrak!")
                continue

            X_class = np.array(X_class)

            # Buat sequences
            seqs = create_sequences_for_class(X_class, sequence_length)
            if len(seqs) == 0:
                continue

            # Predict batch
            preds = model.predict(seqs, verbose=0)   # (N, n_classes)

            for pred_probs in preds:
                pred_idx = int(np.argmax(pred_probs))
                y_true.append(class_idx)
                y_pred.append(pred_idx)
                y_probs_list.append(pred_probs.tolist())

                per_class_details[class_name]['total'] += 1
                if pred_idx == class_idx:
                    per_class_details[class_name]['correct'] += 1

            acc_cls = per_class_details[class_name]['correct'] / per_class_details[class_name]['total']
            print(f"    Sequences: {len(seqs)} | Acc: {acc_cls*100:.1f}%")

    print(f"\n  Total sampel: {len(y_true)} | Gagal: {len(failed_files)}")
    return (
        np.array(y_true),
        np.array(y_pred),
        np.array(y_probs_list),
        failed_files,
        per_class_details,
    )


# ─────────────────────────────────────────────────────────────
# COMPUTE ALL METRICS
# ─────────────────────────────────────────────────────────────

def compute_all_metrics(y_true, y_pred, y_probs, class_names):
    from sklearn.metrics import (
        accuracy_score, f1_score, precision_score, recall_score,
        confusion_matrix, classification_report, roc_auc_score,
        average_precision_score
    )
    from sklearn.preprocessing import label_binarize

    n_classes = len(class_names)
    labels    = list(range(n_classes))

    acc          = accuracy_score(y_true, y_pred)
    f1_macro     = f1_score(y_true, y_pred, labels=labels, average='macro',    zero_division=0)
    f1_weighted  = f1_score(y_true, y_pred, labels=labels, average='weighted', zero_division=0)
    f1_per_class = f1_score(y_true, y_pred, labels=labels, average=None,       zero_division=0)
    prec_macro   = precision_score(y_true, y_pred, labels=labels, average='macro',    zero_division=0)
    prec_per     = precision_score(y_true, y_pred, labels=labels, average=None,       zero_division=0)
    rec_macro    = recall_score(y_true, y_pred, labels=labels, average='macro',    zero_division=0)
    rec_per      = recall_score(y_true, y_pred, labels=labels, average=None,       zero_division=0)

    rmse_global  = compute_rmse_from_probs(y_true.tolist(), y_probs.tolist(), n_classes)
    rmse_per_cls = compute_per_class_rmse(y_true.tolist(), y_probs.tolist(), n_classes)

    cm      = confusion_matrix(y_true, y_pred, labels=labels)
    cm_norm = cm.astype(float)
    rs      = cm_norm.sum(axis=1, keepdims=True)
    rs[rs == 0] = 1
    cm_norm = cm_norm / rs

    # ROC AUC (one-vs-rest)
    y_bin = label_binarize(y_true, classes=labels)
    try:
        roc_auc_macro   = roc_auc_score(y_bin, y_probs, multi_class='ovr', average='macro')
        roc_auc_per     = roc_auc_score(y_bin, y_probs, multi_class='ovr', average=None)
    except Exception:
        roc_auc_macro   = 0.0
        roc_auc_per     = [0.0] * n_classes

    report = classification_report(
        y_true, y_pred,
        target_names=class_names,
        zero_division=0
    )

    per_class = []
    for i, cn in enumerate(class_names):
        per_class.append({
            'class'    : cn,
            'f1'       : float(f1_per_class[i]),
            'precision': float(prec_per[i]),
            'recall'   : float(rec_per[i]),
            'rmse'     : rmse_per_cls[i],
            'roc_auc'  : float(roc_auc_per[i]) if not isinstance(roc_auc_per, float) else roc_auc_macro,
            'support'  : int(np.sum(y_true == i)),
        })

    return {
        'accuracy'       : float(acc),
        'f1_macro'       : float(f1_macro),
        'f1_weighted'    : float(f1_weighted),
        'precision_macro': float(prec_macro),
        'recall_macro'   : float(rec_macro),
        'rmse_global'    : float(rmse_global),
        'roc_auc_macro'  : float(roc_auc_macro),
        'per_class'      : per_class,
        'confusion_matrix'     : cm.tolist(),
        'confusion_matrix_norm': cm_norm.tolist(),
        'y_true'         : y_true.tolist(),
        'y_pred'         : y_pred.tolist(),
        'y_probs'        : y_probs.tolist(),
        'class_names'    : class_names,
        'n_classes'      : n_classes,
        'report'         : report,
    }


# ─────────────────────────────────────────────────────────────
# VISUALIZATION FUNCTIONS
# ─────────────────────────────────────────────────────────────

def plot_summary_dashboard(metrics, output_dir):
    """Grafik 1: Dashboard ringkasan semua metrik utama."""
    set_dark_style()

    fig = plt.figure(figsize=(18, 10))
    fig.patch.set_facecolor(PALETTE['bg'])

    gs = gridspec.GridSpec(2, 4, figure=fig, hspace=0.45, wspace=0.35)

    class_names = metrics['class_names']
    pc = metrics['per_class']

    # ── Big metric cards (row 0, col 0-3) ──────────────────────
    card_metrics = [
        ('Accuracy',       metrics['accuracy'],        PALETTE['accent2']),
        ('F1-Score Macro', metrics['f1_macro'],        PALETTE['accent1']),
        ('Precision Macro',metrics['precision_macro'], PALETTE['accent4']),
        ('Recall Macro',   metrics['recall_macro'],    PALETTE['accent5']),
    ]

    for col, (label, val, color) in enumerate(card_metrics):
        ax = fig.add_subplot(gs[0, col])
        ax.set_facecolor(PALETTE['panel'])
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis('off')

        # Circle gauge
        theta = np.linspace(0, 2*np.pi, 200)
        ax.plot(0.5 + 0.38*np.cos(theta), 0.5 + 0.38*np.sin(theta),
                color=PALETTE['border'], lw=4, zorder=1)

        end_angle = np.pi/2 - val * 2 * np.pi
        theta_arc = np.linspace(np.pi/2, end_angle, 200)
        ax.plot(0.5 + 0.38*np.cos(theta_arc), 0.5 + 0.38*np.sin(theta_arc),
                color=color, lw=5, zorder=2, solid_capstyle='round')

        ax.text(0.5, 0.52, f"{val*100:.1f}%",
                ha='center', va='center', fontsize=18, fontweight='bold',
                color=color, transform=ax.transAxes)
        ax.text(0.5, 0.18, label,
                ha='center', va='center', fontsize=9.5,
                color=PALETTE['subtext'], transform=ax.transAxes)
        ax.set_title('')

    # ── RMSE bar per kelas (row 1, col 0-1) ────────────────────
    ax2 = fig.add_subplot(gs[1, 0:2])
    rmse_vals = [p['rmse'] for p in pc]
    bars = ax2.bar(class_names, rmse_vals, color=CLASS_COLORS[:len(class_names)],
                   edgecolor=PALETTE['border'], linewidth=0.8, width=0.65)
    ax2.set_title('RMSE per Kelas', fontweight='bold', pad=10)
    ax2.set_ylabel('RMSE')
    ax2.set_ylim(0, max(rmse_vals) * 1.3 + 0.01)
    ax2.tick_params(axis='x', rotation=30)
    ax2.grid(axis='y')
    ax2.axhline(metrics['rmse_global'], color=PALETTE['accent3'],
                linestyle='--', lw=1.5, label=f"Global RMSE: {metrics['rmse_global']:.4f}")
    ax2.legend(fontsize=9)
    for bar, val in zip(bars, rmse_vals):
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.002,
                 f"{val:.4f}", ha='center', va='bottom', fontsize=7.5,
                 color=PALETTE['text'])

    # ── ROC AUC per kelas (row 1, col 2-3) ─────────────────────
    ax3 = fig.add_subplot(gs[1, 2:4])
    auc_vals = [p['roc_auc'] for p in pc]
    bars3 = ax3.barh(class_names, auc_vals, color=CLASS_COLORS[:len(class_names)],
                     edgecolor=PALETTE['border'], linewidth=0.8, height=0.65)
    ax3.set_title('ROC-AUC per Kelas', fontweight='bold', pad=10)
    ax3.set_xlabel('AUC Score')
    ax3.set_xlim(0, 1.05)
    ax3.grid(axis='x')
    ax3.invert_yaxis()
    for bar, val in zip(bars3, auc_vals):
        ax3.text(val + 0.005, bar.get_y() + bar.get_height()/2,
                 f"{val:.3f}", va='center', fontsize=8, color=PALETTE['text'])

    # ── Title ───────────────────────────────────────────────────
    fig.suptitle('📊  Dashboard Evaluasi Model Ekspresi Wajah',
                 fontsize=16, fontweight='bold', color=PALETTE['text'],
                 y=0.98)

    # Extra info text
    info = (f"Total Sampel: {sum(p['support'] for p in pc)}  |  "
            f"RMSE Global: {metrics['rmse_global']:.4f}  |  "
            f"ROC-AUC: {metrics['roc_auc_macro']:.3f}")
    fig.text(0.5, 0.01, info, ha='center', fontsize=9,
             color=PALETTE['subtext'])

    path = os.path.join(output_dir, '01_summary_dashboard.png')
    plt.savefig(path, bbox_inches='tight', dpi=150)
    plt.close()
    print(f"  ✓ {path}")
    return path


def plot_confusion_matrices(metrics, output_dir):
    """Grafik 2: Confusion Matrix (raw + normalized) berdampingan."""
    set_dark_style()

    cm_raw  = np.array(metrics['confusion_matrix'])
    cm_norm = np.array(metrics['confusion_matrix_norm'])
    cnames  = metrics['class_names']
    n       = len(cnames)

    fig, axes = plt.subplots(1, 2, figsize=(18, 7))
    fig.patch.set_facecolor(PALETTE['bg'])
    fig.suptitle('🔢  Confusion Matrix', fontsize=16, fontweight='bold',
                 color=PALETTE['text'], y=1.01)

    cmap_raw  = LinearSegmentedColormap.from_list(
        'dark_blue', ['#0D1117', '#003566', '#58A6FF'], N=256)
    cmap_norm = LinearSegmentedColormap.from_list(
        'dark_green', ['#0D1117', '#1a4731', '#3FB950'], N=256)

    def draw_cm(ax, cm_data, title, cmap, fmt_fn):
        im = ax.imshow(cm_data, cmap=cmap, aspect='auto',
                       vmin=0, vmax=cm_data.max())
        ax.set_xticks(range(n))
        ax.set_yticks(range(n))
        ax.set_xticklabels(cnames, rotation=35, ha='right', fontsize=9)
        ax.set_yticklabels(cnames, fontsize=9)
        ax.set_xlabel('Predicted Label', labelpad=8)
        ax.set_ylabel('True Label',      labelpad=8)
        ax.set_title(title, fontweight='bold', pad=12)

        thresh = cm_data.max() / 2.0
        for i in range(n):
            for j in range(n):
                val_str = fmt_fn(cm_data[i, j])
                color   = PALETTE['bg'] if cm_data[i, j] > thresh else PALETTE['text']
                ax.text(j, i, val_str, ha='center', va='center',
                        fontsize=8, color=color, fontweight='bold')

        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04,
                     label='Count / Rate')

    draw_cm(axes[0], cm_raw,  'Confusion Matrix (Raw Count)',
            cmap_raw,  lambda v: f"{int(v)}")
    draw_cm(axes[1], cm_norm, 'Confusion Matrix (Normalized)',
            cmap_norm, lambda v: f"{v:.2f}")

    plt.tight_layout()
    path = os.path.join(output_dir, '02_confusion_matrix.png')
    plt.savefig(path, bbox_inches='tight', dpi=150)
    plt.close()
    print(f"  ✓ {path}")
    return path


def plot_per_class_metrics(metrics, output_dir):
    """Grafik 3: F1 / Precision / Recall / RMSE per kelas (grouped bar)."""
    set_dark_style()

    cnames  = metrics['class_names']
    pc      = metrics['per_class']
    n       = len(cnames)
    x       = np.arange(n)
    width   = 0.2

    fig, axes = plt.subplots(2, 1, figsize=(14, 12))
    fig.patch.set_facecolor(PALETTE['bg'])
    fig.suptitle('📈  Metrik Per Kelas', fontsize=16, fontweight='bold',
                 color=PALETTE['text'], y=0.98)

    # ── Grouped bar: F1 / Precision / Recall ──────────────────
    ax = axes[0]
    f1s  = [p['f1']        for p in pc]
    prec = [p['precision'] for p in pc]
    rec  = [p['recall']    for p in pc]

    b1 = ax.bar(x - width,    f1s,  width, label='F1-Score',  color=PALETTE['accent1'],
                edgecolor=PALETTE['border'], linewidth=0.6)
    b2 = ax.bar(x,            prec, width, label='Precision', color=PALETTE['accent2'],
                edgecolor=PALETTE['border'], linewidth=0.6)
    b3 = ax.bar(x + width,    rec,  width, label='Recall',    color=PALETTE['accent4'],
                edgecolor=PALETTE['border'], linewidth=0.6)

    ax.set_xticks(x)
    ax.set_xticklabels(cnames, rotation=25, ha='right')
    ax.set_ylim(0, 1.15)
    ax.set_ylabel('Score')
    ax.set_title('F1-Score / Precision / Recall per Kelas', fontweight='bold', pad=10)
    ax.legend()
    ax.grid(axis='y')

    for bars in [b1, b2, b3]:
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2, h + 0.01,
                    f"{h:.2f}", ha='center', va='bottom', fontsize=7,
                    color=PALETTE['text'])

    # ── Radar / Spider (per kelas) ─────────────────────────────
    ax2 = axes[1]
    support_vals = [p['support'] for p in pc]
    rmse_vals    = [p['rmse']    for p in pc]

    # Dual axis: support (bar) + RMSE (line)
    bar_colors = [CLASS_COLORS[i % len(CLASS_COLORS)] for i in range(n)]
    bars2 = ax2.bar(x, support_vals, color=bar_colors,
                    edgecolor=PALETTE['border'], linewidth=0.8, width=0.55,
                    alpha=0.75, label='Support (jumlah sampel)')
    ax2.set_xticks(x)
    ax2.set_xticklabels(cnames, rotation=25, ha='right')
    ax2.set_ylabel('Jumlah Sampel', color=PALETTE['text'])
    ax2.set_title('Support & RMSE per Kelas', fontweight='bold', pad=10)
    ax2.grid(axis='y')

    ax2b = ax2.twinx()
    ax2b.plot(x, rmse_vals, 'o--', color=PALETTE['accent3'],
              linewidth=2, markersize=7, label='RMSE per Kelas', zorder=5)
    ax2b.set_ylabel('RMSE', color=PALETTE['accent3'])
    ax2b.tick_params(axis='y', labelcolor=PALETTE['accent3'])

    lines2, labels2 = ax2b.get_legend_handles_labels()
    bars2_handle,  bars2_label  = ax2.get_legend_handles_labels()
    ax2.legend(bars2_handle + lines2, bars2_label + labels2,
               loc='upper right', fontsize=8)

    for bar, val in zip(bars2, support_vals):
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
                 str(val), ha='center', va='bottom', fontsize=8,
                 color=PALETTE['text'])

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    path = os.path.join(output_dir, '03_per_class_metrics.png')
    plt.savefig(path, bbox_inches='tight', dpi=150)
    plt.close()
    print(f"  ✓ {path}")
    return path


def plot_roc_curves(metrics, output_dir):
    """Grafik 4: ROC Curve per kelas (one-vs-rest)."""
    from sklearn.metrics import roc_curve, auc
    from sklearn.preprocessing import label_binarize

    set_dark_style()

    cnames  = metrics['class_names']
    n       = len(cnames)
    y_true  = np.array(metrics['y_true'])
    y_probs = np.array(metrics['y_probs'])
    y_bin   = label_binarize(y_true, classes=list(range(n)))

    fig, ax = plt.subplots(figsize=(10, 8))
    fig.patch.set_facecolor(PALETTE['bg'])

    for i, cname in enumerate(cnames):
        fpr, tpr, _ = roc_curve(y_bin[:, i], y_probs[:, i])
        roc_auc     = auc(fpr, tpr)
        color       = CLASS_COLORS[i % len(CLASS_COLORS)]
        ax.plot(fpr, tpr, lw=2, color=color,
                label=f"{cname}  (AUC = {roc_auc:.3f})")

    # Diagonal reference
    ax.plot([0, 1], [0, 1], 'w--', lw=1, alpha=0.4, label='Random (AUC = 0.500)')

    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.02])
    ax.set_xlabel('False Positive Rate (1 - Specificity)')
    ax.set_ylabel('True Positive Rate (Sensitivity / Recall)')
    ax.set_title('🎯  ROC Curves — One-vs-Rest per Kelas',
                 fontsize=14, fontweight='bold', pad=12)
    ax.legend(loc='lower right', fontsize=9,
              facecolor=PALETTE['panel'], edgecolor=PALETTE['border'])
    ax.grid(True)

    # Macro AUC text
    ax.text(0.02, 0.02,
            f"Macro ROC-AUC = {metrics['roc_auc_macro']:.4f}",
            transform=ax.transAxes, fontsize=10,
            color=PALETTE['accent2'],
            bbox=dict(facecolor=PALETTE['panel'], edgecolor=PALETTE['border'],
                      boxstyle='round,pad=0.4'))

    plt.tight_layout()
    path = os.path.join(output_dir, '04_roc_curves.png')
    plt.savefig(path, bbox_inches='tight', dpi=150)
    plt.close()
    print(f"  ✓ {path}")
    return path


def plot_training_history(history_path, output_dir):
    """Grafik 5: Training history dari JSON yang tersimpan di model/."""
    if not os.path.exists(history_path):
        print(f"  [SKIP] Training history tidak ditemukan: {history_path}")
        return None

    set_dark_style()

    with open(history_path) as f:
        hist = json.load(f)

    epochs = list(range(1, len(hist['accuracy']) + 1))

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    fig.patch.set_facecolor(PALETTE['bg'])
    fig.suptitle('📉  Training History', fontsize=16, fontweight='bold',
                 color=PALETTE['text'])

    # Accuracy
    ax = axes[0]
    ax.plot(epochs, hist['accuracy'],     color=PALETTE['accent1'],
            lw=2, label='Train Accuracy')
    ax.plot(epochs, hist['val_accuracy'], color=PALETTE['accent2'],
            lw=2, linestyle='--', label='Val Accuracy')
    ax.fill_between(epochs, hist['accuracy'], hist['val_accuracy'],
                    alpha=0.08, color=PALETTE['accent1'])
    ax.set_title('Accuracy', fontweight='bold', pad=10)
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Accuracy')
    ax.legend()
    ax.grid(True)
    ax.set_ylim(0, 1.05)

    # Loss
    ax = axes[1]
    ax.plot(epochs, hist['loss'],     color=PALETTE['accent3'],
            lw=2, label='Train Loss')
    ax.plot(epochs, hist['val_loss'], color=PALETTE['accent4'],
            lw=2, linestyle='--', label='Val Loss')
    ax.fill_between(epochs, hist['loss'], hist['val_loss'],
                    alpha=0.08, color=PALETTE['accent3'])
    ax.set_title('Loss', fontweight='bold', pad=10)
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Loss')
    ax.legend()
    ax.grid(True)

    # Learning Rate
    ax = axes[2]
    if 'lr' in hist:
        ax.plot(epochs, hist['lr'], color=PALETTE['accent5'],
                lw=2, marker='o', markersize=4, label='Learning Rate')
        ax.set_title('Learning Rate Schedule', fontweight='bold', pad=10)
        ax.set_xlabel('Epoch')
        ax.set_ylabel('LR')
        ax.set_yscale('log')
        ax.legend()
        ax.grid(True)
    else:
        ax.axis('off')

    plt.tight_layout()
    path = os.path.join(output_dir, '05_training_history.png')
    plt.savefig(path, bbox_inches='tight', dpi=150)
    plt.close()
    print(f"  ✓ {path}")
    return path


def plot_probability_distribution(metrics, output_dir):
    """Grafik 6: Distribusi probabilitas prediksi per kelas (violin/box)."""
    set_dark_style()

    cnames  = metrics['class_names']
    n       = len(cnames)
    y_true  = np.array(metrics['y_true'])
    y_probs = np.array(metrics['y_probs'])

    fig, axes = plt.subplots(2, 4, figsize=(18, 9), sharey=False)
    fig.patch.set_facecolor(PALETTE['bg'])
    fig.suptitle('🎲  Distribusi Probabilitas Prediksi per Kelas',
                 fontsize=15, fontweight='bold', color=PALETTE['text'])

    for idx, (ax, cname) in enumerate(zip(axes.flat, cnames)):
        mask      = y_true == idx
        probs_cls = y_probs[mask, idx]   # probabilitas kelas ini untuk sampel yang benar

        if len(probs_cls) == 0:
            ax.axis('off')
            continue

        color = CLASS_COLORS[idx % len(CLASS_COLORS)]

        # Histogram + KDE
        ax.hist(probs_cls, bins=20, color=color, alpha=0.55, density=True,
                edgecolor=PALETTE['border'])

        # KDE overlay
        try:
            from scipy.stats import gaussian_kde
            kde_x = np.linspace(0, 1, 200)
            kde   = gaussian_kde(probs_cls, bw_method=0.15)
            ax.plot(kde_x, kde(kde_x), color=color, lw=2)
        except Exception:
            pass

        ax.axvline(probs_cls.mean(), color='white', lw=1.5,
                   linestyle='--', label=f"Mean: {probs_cls.mean():.3f}")
        ax.set_title(f"{cname}", fontweight='bold', fontsize=10, pad=6,
                     color=color)
        ax.set_xlabel('Confidence Score', fontsize=8)
        ax.set_ylabel('Density', fontsize=8)
        ax.legend(fontsize=7)
        ax.grid(True)

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    path = os.path.join(output_dir, '06_prob_distribution.png')
    plt.savefig(path, bbox_inches='tight', dpi=150)
    plt.close()
    print(f"  ✓ {path}")
    return path


def plot_error_analysis(metrics, output_dir):
    """Grafik 7: Analisis error — heatmap prediksi salah & top-misclassification."""
    set_dark_style()

    cnames  = metrics['class_names']
    n       = len(cnames)
    y_true  = np.array(metrics['y_true'])
    y_pred  = np.array(metrics['y_pred'])

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    fig.patch.set_facecolor(PALETTE['bg'])
    fig.suptitle('🔍  Analisis Error & Misclassification',
                 fontsize=15, fontweight='bold', color=PALETTE['text'])

    # ── Heatmap error count (bukan diagonal) ──────────────────
    cm_raw = np.array(metrics['confusion_matrix']).astype(float)
    np.fill_diagonal(cm_raw, 0)   # hilangkan diagonal (true positives)

    cmap_err = LinearSegmentedColormap.from_list(
        'err', ['#0D1117', '#461220', '#F78166'], N=256)
    im = axes[0].imshow(cm_raw, cmap=cmap_err, aspect='auto')
    axes[0].set_xticks(range(n))
    axes[0].set_yticks(range(n))
    axes[0].set_xticklabels(cnames, rotation=35, ha='right', fontsize=8)
    axes[0].set_yticklabels(cnames, fontsize=8)
    axes[0].set_xlabel('Predicted')
    axes[0].set_ylabel('True')
    axes[0].set_title('Error Heatmap\n(Diagonal = 0, hanya kesalahan)',
                      fontweight='bold')
    plt.colorbar(im, ax=axes[0], fraction=0.046, pad=0.04)
    for i in range(n):
        for j in range(n):
            if cm_raw[i, j] > 0:
                axes[0].text(j, i, int(cm_raw[i, j]),
                             ha='center', va='center', fontsize=8,
                             color=PALETTE['text'], fontweight='bold')

    # ── Top misclassification pairs ────────────────────────────
    errors   = []
    for i in range(n):
        for j in range(n):
            if i != j and cm_raw[i, j] > 0:
                errors.append({
                    'true' : cnames[i],
                    'pred' : cnames[j],
                    'count': int(cm_raw[i, j])
                })
    errors.sort(key=lambda x: x['count'], reverse=True)
    top_n = errors[:min(10, len(errors))]

    if top_n:
        labels_err = [f"{e['true']} → {e['pred']}" for e in top_n]
        counts_err = [e['count'] for e in top_n]
        cmap_bar   = plt.cm.get_cmap('Reds', len(top_n))
        bars = axes[1].barh(labels_err[::-1], counts_err[::-1],
                            color=[cmap_bar(i / len(top_n)) for i in range(len(top_n))],
                            edgecolor=PALETTE['border'])
        axes[1].set_xlabel('Jumlah Error')
        axes[1].set_title('Top Misclassification Pairs',
                          fontweight='bold')
        axes[1].grid(axis='x')
        for bar, count in zip(bars, counts_err[::-1]):
            axes[1].text(bar.get_width() + 0.05, bar.get_y() + bar.get_height()/2,
                         str(count), va='center', fontsize=8, color=PALETTE['text'])
    else:
        axes[1].text(0.5, 0.5, 'Tidak ada error!\nModel sempurna.',
                     ha='center', va='center', fontsize=14,
                     color=PALETTE['accent2'], transform=axes[1].transAxes)
        axes[1].axis('off')

    plt.tight_layout()
    path = os.path.join(output_dir, '07_error_analysis.png')
    plt.savefig(path, bbox_inches='tight', dpi=150)
    plt.close()
    print(f"  ✓ {path}")
    return path


def plot_radar_chart(metrics, output_dir):
    """Grafik 8: Radar chart per kelas (F1, Precision, Recall, AUC)."""
    set_dark_style()

    cnames = metrics['class_names']
    pc     = metrics['per_class']
    n_cls  = len(cnames)

    metric_keys   = ['f1', 'precision', 'recall', 'roc_auc']
    metric_labels = ['F1-Score', 'Precision', 'Recall', 'ROC-AUC']
    n_metrics     = len(metric_keys)

    angles = np.linspace(0, 2 * np.pi, n_metrics, endpoint=False).tolist()
    angles += angles[:1]

    cols = 4
    rows = (n_cls + cols - 1) // cols
    fig  = plt.figure(figsize=(16, rows * 4))
    fig.patch.set_facecolor(PALETTE['bg'])
    fig.suptitle('🕸️  Radar Chart per Kelas',
                 fontsize=15, fontweight='bold', color=PALETTE['text'])

    for i, (cn, p) in enumerate(zip(cnames, pc)):
        ax = fig.add_subplot(rows, cols, i+1, polar=True)
        ax.set_facecolor(PALETTE['panel'])
        color = CLASS_COLORS[i % len(CLASS_COLORS)]

        values = [p[k] for k in metric_keys]
        values += values[:1]

        ax.fill(angles, values, color=color, alpha=0.25)
        ax.plot(angles, values, color=color, lw=2)

        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(metric_labels, size=8, color=PALETTE['subtext'])
        ax.set_ylim(0, 1)
        ax.set_yticks([0.25, 0.5, 0.75, 1.0])
        ax.set_yticklabels(['0.25', '0.5', '0.75', '1.0'], size=6,
                           color=PALETTE['subtext'])
        ax.spines['polar'].set_color(PALETTE['border'])
        ax.grid(color=PALETTE['grid'], linestyle='--', linewidth=0.5)
        ax.set_title(cn, fontweight='bold', fontsize=10, pad=12, color=color)

        for angle, val, label in zip(angles[:-1], values[:-1], metric_labels):
            ax.text(angle, val + 0.07, f"{val:.2f}", ha='center', va='center',
                    fontsize=7, color='white')

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    path = os.path.join(output_dir, '08_radar_chart.png')
    plt.savefig(path, bbox_inches='tight', dpi=150)
    plt.close()
    print(f"  ✓ {path}")
    return path


def plot_combined_overview(metrics, output_dir):
    """Grafik 9: Overview semua metrik dalam satu tabel visual premium."""
    set_dark_style()

    cnames = metrics['class_names']
    pc     = metrics['per_class']

    fig, ax = plt.subplots(figsize=(16, 6))
    fig.patch.set_facecolor(PALETTE['bg'])
    ax.set_facecolor(PALETTE['bg'])
    ax.axis('off')

    columns = ['Kelas', 'Support', 'F1-Score', 'Precision', 'Recall', 'RMSE', 'ROC-AUC']
    rows    = []
    for p in pc:
        rows.append([
            p['class'],
            str(p['support']),
            f"{p['f1']:.4f}",
            f"{p['precision']:.4f}",
            f"{p['recall']:.4f}",
            f"{p['rmse']:.4f}",
            f"{p['roc_auc']:.4f}",
        ])
    # Summary row
    rows.append([
        'MACRO AVG',
        str(sum(p['support'] for p in pc)),
        f"{metrics['f1_macro']:.4f}",
        f"{metrics['precision_macro']:.4f}",
        f"{metrics['recall_macro']:.4f}",
        f"{metrics['rmse_global']:.4f}",
        f"{metrics['roc_auc_macro']:.4f}",
    ])

    n_rows = len(rows)
    n_cols = len(columns)

    col_widths = [0.16, 0.08, 0.12, 0.12, 0.12, 0.12, 0.12]
    x_starts   = []
    x = 0
    for w in col_widths:
        x_starts.append(x)
        x += w

    # Header
    for j, (col, xs, cw) in enumerate(zip(columns, x_starts, col_widths)):
        ax.add_patch(FancyBboxPatch((xs, 1 - 0.085), cw - 0.005, 0.07,
                                    boxstyle="round,pad=0.005",
                                    facecolor=PALETTE['accent1'], alpha=0.85,
                                    transform=ax.transAxes, clip_on=False))
        ax.text(xs + cw/2, 1 - 0.05, col, ha='center', va='center',
                fontsize=9, fontweight='bold', color='white',
                transform=ax.transAxes)

    # Data rows
    row_h   = 0.75 / n_rows
    for i, row in enumerate(rows):
        y_top = 1 - 0.085 - (i + 1) * row_h
        is_summary = (i == n_rows - 1)
        bg_color   = '#1a3a1a' if is_summary else (PALETTE['panel'] if i % 2 == 0 else '#1a1f26')
        for j, (val, xs, cw) in enumerate(zip(row, x_starts, col_widths)):
            ax.add_patch(FancyBboxPatch((xs, y_top), cw - 0.005, row_h - 0.005,
                                        boxstyle="round,pad=0.003",
                                        facecolor=bg_color, alpha=0.9,
                                        transform=ax.transAxes, clip_on=False))
            text_color = PALETTE['accent2'] if is_summary else CLASS_COLORS[i % len(CLASS_COLORS)] if j == 0 else PALETTE['text']
            ax.text(xs + cw/2, y_top + row_h/2, val, ha='center', va='center',
                    fontsize=8.5, color=text_color,
                    fontweight='bold' if (j == 0 or is_summary) else 'normal',
                    transform=ax.transAxes)

    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_title('📋  Tabel Metrik Evaluasi Lengkap',
                 fontsize=14, fontweight='bold', color=PALETTE['text'],
                 pad=20)

    path = os.path.join(output_dir, '09_metrics_table.png')
    plt.savefig(path, bbox_inches='tight', dpi=150)
    plt.close()
    print(f"  ✓ {path}")
    return path


# ─────────────────────────────────────────────────────────────
# TEXT REPORT
# ─────────────────────────────────────────────────────────────

def save_text_report(metrics, config, output_dir, failed_files):
    """Simpan laporan teks lengkap."""
    lines = []
    ts    = datetime.now().strftime('%Y-%m-%d %H:%M:%S')

    lines += [
        "=" * 70,
        "  LAPORAN EVALUASI MODEL EKSPRESI WAJAH",
        f"  Tanggal: {ts}",
        "=" * 70,
        "",
        "[ INFORMASI MODEL ]",
        f"  Class names     : {', '.join(config['class_names'])}",
        f"  Sequence length : {config['sequence_length']}",
        f"  n_features      : {config['n_features']}",
        f"  n_classes       : {config['n_classes']}",
        f"  Tanggal training: {config.get('train_date', '-')}",
        f"  Best val acc    : {config.get('best_val_accuracy', 0)*100:.2f}%",
        "",
        "[ METRIK GLOBAL ]",
        f"  Accuracy        : {metrics['accuracy']*100:.2f}%",
        f"  F1-Score Macro  : {metrics['f1_macro']:.4f}",
        f"  F1-Score Weighted: {metrics['f1_weighted']:.4f}",
        f"  Precision Macro : {metrics['precision_macro']:.4f}",
        f"  Recall Macro    : {metrics['recall_macro']:.4f}",
        f"  RMSE Global     : {metrics['rmse_global']:.4f}",
        f"  ROC-AUC Macro   : {metrics['roc_auc_macro']:.4f}",
        f"  Total Sampel    : {sum(p['support'] for p in metrics['per_class'])}",
        f"  Gagal Ekstrak   : {len(failed_files)}",
        "",
        "[ METRIK PER KELAS ]",
        f"  {'Kelas':<12} {'Support':>8} {'F1':>8} {'Prec':>8} {'Recall':>8} {'RMSE':>8} {'AUC':>8}",
        "  " + "-" * 68,
    ]

    for p in metrics['per_class']:
        lines.append(
            f"  {p['class']:<12} {p['support']:>8} "
            f"{p['f1']:>8.4f} {p['precision']:>8.4f} "
            f"{p['recall']:>8.4f} {p['rmse']:>8.4f} {p['roc_auc']:>8.4f}"
        )

    lines += [
        "  " + "-" * 68,
        f"  {'MACRO AVG':<12} {sum(p['support'] for p in metrics['per_class']):>8} "
        f"{metrics['f1_macro']:>8.4f} {metrics['precision_macro']:>8.4f} "
        f"{metrics['recall_macro']:>8.4f} {metrics['rmse_global']:>8.4f} "
        f"{metrics['roc_auc_macro']:>8.4f}",
        "",
        "[ CLASSIFICATION REPORT ]",
    ]
    lines += metrics['report'].split('\n')
    lines += [
        "",
        "[ CONFUSION MATRIX (Raw Count) ]",
        "  " + ("  ".join(f"{c:>8}" for c in metrics['class_names'])),
    ]
    for i, row in enumerate(metrics['confusion_matrix']):
        row_str = "  ".join(f"{v:>8}" for v in row)
        lines.append(f"  {metrics['class_names'][i]:<10}  {row_str}")

    lines += ["", "=" * 70, "  SELESAI", "=" * 70]

    report_path = os.path.join(output_dir, 'evaluation_report.txt')
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))
    print(f"  ✓ {report_path}")
    return report_path


def save_json_results(metrics, output_dir):
    """Simpan hasil evaluasi ke JSON."""
    data = {k: v for k, v in metrics.items()
            if k not in ('y_true', 'y_pred', 'y_probs', 'report')}
    path = os.path.join(output_dir, 'evaluation_results.json')
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    print(f"  ✓ {path}")
    return path


# ─────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description='Testing & Evaluasi Model LSTM Ekspresi Wajah'
    )
    parser.add_argument('--model',   type=str, default='model',
                        help='Folder model (default: model)')
    parser.add_argument('--dataset', type=str, default='dataset',
                        help='Folder dataset (default: dataset)')
    parser.add_argument('--output',  type=str, default='test_results',
                        help='Folder output grafik (default: test_results)')
    args = parser.parse_args()

    # ── Validasi path ────────────────────────────────────────
    if not os.path.isdir(args.model):
        print(f"ERROR: Folder model tidak ada: {args.model}")
        sys.exit(1)
    if not os.path.isdir(args.dataset):
        print(f"ERROR: Folder dataset tidak ada: {args.dataset}")
        sys.exit(1)

    os.makedirs(args.output, exist_ok=True)

    # ── Load config ──────────────────────────────────────────
    config_path = os.path.join(args.model, 'model_config.json')
    with open(config_path, encoding='utf-8') as f:
        config = json.load(f)

    print(f"\n{'='*60}")
    print(f"  TESTING & EVALUASI MODEL EKSPRESI WAJAH")
    print(f"{'='*60}")
    print(f"  Model   : {os.path.abspath(args.model)}")
    print(f"  Dataset : {os.path.abspath(args.dataset)}")
    print(f"  Output  : {os.path.abspath(args.output)}")
    print(f"  Kelas   : {config['class_names']}")

    # ── Load Keras model ──────────────────────────────────────
    print("\n[1/5] Loading model TensorFlow/Keras...")
    from tensorflow.keras.models import load_model as keras_load

    mp_path = os.path.join(args.model, 'face_expression_lstm.keras')
    if not os.path.exists(mp_path):
        mp_path = os.path.join(args.model, 'best_model.keras')
    if not os.path.exists(mp_path):
        print("ERROR: Model .keras tidak ditemukan!")
        sys.exit(1)

    model = keras_load(mp_path)
    print(f"  Model loaded: {mp_path}")

    # ── Load dataset & predict ────────────────────────────────
    print("\n[2/5] Ekstrak landmark & prediksi...")
    y_true, y_pred, y_probs, failed_files, per_class_details = load_and_predict(
        args.dataset, model, config
    )

    if len(y_true) == 0:
        print("ERROR: Tidak ada sampel berhasil diproses!")
        sys.exit(1)

    # ── Compute metrics ───────────────────────────────────────
    print("\n[3/5] Menghitung metrik evaluasi...")
    metrics = compute_all_metrics(y_true, y_pred, y_probs, config['class_names'])

    print(f"\n  +------------------------------------------+")
    print(f"  |         HASIL EVALUASI RINGKAS           |")
    print(f"  +------------------------------------------+")
    print(f"  |  Accuracy        : {metrics['accuracy']*100:>7.2f}%             |")
    print(f"  |  F1-Score Macro  : {metrics['f1_macro']:>8.4f}             |")
    print(f"  |  Precision Macro : {metrics['precision_macro']:>8.4f}             |")
    print(f"  |  Recall Macro    : {metrics['recall_macro']:>8.4f}             |")
    print(f"  |  RMSE Global     : {metrics['rmse_global']:>8.4f}             |")
    print(f"  |  ROC-AUC Macro   : {metrics['roc_auc_macro']:>8.4f}             |")
    print(f"  +------------------------------------------+")

    # ── Generate plots ────────────────────────────────────────
    print(f"\n[4/5] Membuat grafik...")

    history_path = os.path.join(args.model, 'training_history.json')

    saved_paths = []
    saved_paths.append(plot_summary_dashboard(metrics, args.output))
    saved_paths.append(plot_confusion_matrices(metrics, args.output))
    saved_paths.append(plot_per_class_metrics(metrics, args.output))
    saved_paths.append(plot_roc_curves(metrics, args.output))
    saved_paths.append(plot_training_history(history_path, args.output))
    saved_paths.append(plot_probability_distribution(metrics, args.output))
    saved_paths.append(plot_error_analysis(metrics, args.output))
    saved_paths.append(plot_radar_chart(metrics, args.output))
    saved_paths.append(plot_combined_overview(metrics, args.output))

    # ── Save reports ──────────────────────────────────────────
    print(f"\n[5/5] Menyimpan laporan...")
    save_text_report(metrics, config, args.output, failed_files)
    save_json_results(metrics, args.output)

    # ── Final summary ─────────────────────────────────────────
    print(f"\n{'='*60}")
    print(f"  SELESAI! Semua hasil tersimpan di: {os.path.abspath(args.output)}")
    print(f"{'='*60}")
    print(f"\n  Grafik yang dihasilkan:")
    for p in saved_paths:
        if p:
            print(f"    [PNG] {os.path.basename(p)}")
    print(f"    [TXT] evaluation_report.txt")
    print(f"    [JSON] evaluation_results.json")
    print()


if __name__ == '__main__':
    main()
