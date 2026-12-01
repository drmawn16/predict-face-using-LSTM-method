"""
test_model.py - TESTING Model LSTM Klasifikasi Ekspresi Wajah
=============================================================
Program ini menguji performa model LSTM deep learning pada dataset.

Metrik yang dihitung:
  - Accuracy, F1-Score (macro + weighted), Precision, Recall
  - RMSE (dari distribusi probabilitas softmax)
  - ROC-AUC per kelas (one-vs-rest)
  - Confusion Matrix (raw + normalized)

Grafik yang dihasilkan (folder --output):
  01_dashboard.png        - Ringkasan metrik utama + gauge chart
  02_confusion_matrix.png - Confusion matrix raw & normalized
  03_per_class_bar.png    - F1/Precision/Recall/RMSE per kelas
  04_roc_curves.png       - ROC Curve per kelas
  05_training_history.png - Kurva training accuracy & loss
  06_prob_dist.png        - Distribusi probabilitas confidence per kelas
  07_error_analysis.png   - Heatmap error & top misclassification
  08_radar_chart.png      - Radar chart per kelas
  09_metrics_table.png    - Tabel metrik visual premium

CARA PAKAI:
  python test_model.py
  python test_model.py --model model --dataset dataset --output test_results
"""

import os
import sys
import io
import json
import argparse
import warnings
from datetime import datetime
from collections import defaultdict

# Fix Windows CP1252 encoding
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
else:
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

warnings.filterwarnings('ignore')
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

import numpy as np
import cv2

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyBboxPatch
import seaborn as sns  # noqa


# ─────────────────────────────────────────────────────────────
# THEME
# ─────────────────────────────────────────────────────────────

PALETTE = {
    'bg'     : '#0D1117', 'panel'  : '#161B22', 'border' : '#30363D',
    'a1'     : '#58A6FF', 'a2'     : '#3FB950', 'a3'     : '#F78166',
    'a4'     : '#E3B341', 'a5'     : '#BC8CFF', 'a6'     : '#79C0FF',
    'text'   : '#E6EDF3', 'sub'    : '#8B949E', 'grid'   : '#21262D',
}
CLASS_COLORS = ['#58A6FF','#3FB950','#F78166','#E3B341',
                '#BC8CFF','#79C0FF','#FF9500','#FF6B9D']

def _dark():
    plt.rcParams.update({
        'figure.facecolor': PALETTE['bg'],  'axes.facecolor': PALETTE['panel'],
        'axes.edgecolor'  : PALETTE['border'], 'axes.labelcolor': PALETTE['text'],
        'axes.titlecolor' : PALETTE['text'],   'xtick.color'   : PALETTE['sub'],
        'ytick.color'     : PALETTE['sub'],    'text.color'    : PALETTE['text'],
        'grid.color'      : PALETTE['grid'],   'grid.linestyle': '--',
        'grid.alpha'      : 0.5,  'font.family': 'DejaVu Sans',
        'legend.facecolor': PALETTE['panel'],  'legend.edgecolor': PALETTE['border'],
        'legend.labelcolor': PALETTE['text'],  'figure.dpi': 150,
        'savefig.facecolor': PALETTE['bg'],    'savefig.edgecolor': PALETTE['bg'],
    })


# ─────────────────────────────────────────────────────────────
# LANDMARK EXTRACTION
# ─────────────────────────────────────────────────────────────

def extract_landmarks(image_path, face_mesh):
    img = cv2.imread(image_path)
    if img is None:
        return None
    if len(img.shape) == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    img = cv2.cvtColor(cv2.resize(img, (128, 128)), cv2.COLOR_BGR2RGB)
    res = face_mesh.process(img)
    if not res.multi_face_landmarks:
        return None
    landmarks = res.multi_face_landmarks[0].landmark
    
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


def make_sequences(X_cls, seq_len):
    if len(X_cls) < seq_len:
        X_cls = np.tile(X_cls, ((seq_len // len(X_cls)) + 1, 1))[:seq_len]
    return np.array([X_cls[i:i+seq_len] for i in range(len(X_cls) - seq_len + 1)])


# ─────────────────────────────────────────────────────────────
# METRICS
# ─────────────────────────────────────────────────────────────

def rmse_from_probs(y_true, y_probs, n):
    if not y_true:
        return 0.0
    errs = []
    for ti, pp in zip(y_true, y_probs):
        oh = np.zeros(n, np.float32); oh[ti] = 1.0
        errs.append(np.mean((oh - np.array(pp))**2))
    return float(np.sqrt(np.mean(errs)))

def per_class_rmse(y_true, y_probs, n):
    buckets = [[] for _ in range(n)]
    for ti, pp in zip(y_true, y_probs):
        oh = np.zeros(n, np.float32); oh[ti] = 1.0
        buckets[ti].append(np.mean((oh - np.array(pp))**2))
    return [float(np.sqrt(np.mean(b))) if b else 0.0 for b in buckets]


# ─────────────────────────────────────────────────────────────
# LOAD DATASET & PREDICT
# ─────────────────────────────────────────────────────────────

def predict_dataset(dataset_dir, model, config):
    import mediapipe as mp

    cnames  = config['class_names']
    seq_len = config['sequence_length']
    n_cls   = config['n_classes']

    print(f"\n{'='*58}")
    print(f"  PREDIKSI DATASET")
    print(f"{'='*58}")

    y_true, y_pred, y_probs = [], [], []
    failed = []

    mp_fm = mp.solutions.face_mesh
    with mp_fm.FaceMesh(static_image_mode=True, max_num_faces=1,
                        refine_landmarks=True, min_detection_confidence=0.3) as fm:
        for ci, cn in enumerate(cnames):
            cls_dir = os.path.join(dataset_dir, cn)
            if not os.path.isdir(cls_dir):
                print(f"  [SKIP] {cn} — folder tidak ada")
                continue
            files = [f for f in os.listdir(cls_dir)
                     if f.lower().endswith(('.jpg','.jpeg','.png'))]
            print(f"\n  [{ci+1}/{n_cls}] {cn}: {len(files)} gambar")

            X_cls = []
            for fn in files:
                ft = extract_landmarks(os.path.join(cls_dir, fn), fm)
                if ft is not None:
                    X_cls.append(ft)
                else:
                    failed.append(fn)

            if not X_cls:
                print(f"    SKIP — tidak ada landmark")
                continue

            seqs  = make_sequences(np.array(X_cls), seq_len)
            preds = model.predict(seqs, verbose=0)
            correct = 0
            for pp in preds:
                pi = int(np.argmax(pp))
                y_true.append(ci); y_pred.append(pi); y_probs.append(pp.tolist())
                if pi == ci: correct += 1
            print(f"    Sequences: {len(seqs)} | Acc: {correct/len(seqs)*100:.1f}%")

    print(f"\n  Total: {len(y_true)} sampel | Gagal ekstrak: {len(failed)}")
    return np.array(y_true), np.array(y_pred), np.array(y_probs), failed


# ─────────────────────────────────────────────────────────────
# COMPUTE METRICS
# ─────────────────────────────────────────────────────────────

def compute_metrics(y_true, y_pred, y_probs, cnames):
    from sklearn.metrics import (accuracy_score, f1_score, precision_score,
        recall_score, confusion_matrix, classification_report, roc_auc_score)
    from sklearn.preprocessing import label_binarize

    n  = len(cnames)
    lb = list(range(n))

    acc   = accuracy_score(y_true, y_pred)
    f1m   = f1_score(y_true, y_pred, labels=lb, average='macro',    zero_division=0)
    f1w   = f1_score(y_true, y_pred, labels=lb, average='weighted', zero_division=0)
    f1pc  = f1_score(y_true, y_pred, labels=lb, average=None,       zero_division=0)
    pm    = precision_score(y_true, y_pred, labels=lb, average='macro', zero_division=0)
    ppc   = precision_score(y_true, y_pred, labels=lb, average=None,   zero_division=0)
    rm    = recall_score(y_true, y_pred, labels=lb, average='macro',   zero_division=0)
    rpc   = recall_score(y_true, y_pred, labels=lb, average=None,      zero_division=0)

    rmse_g  = rmse_from_probs(y_true.tolist(), y_probs.tolist(), n)
    rmse_pc = per_class_rmse(y_true.tolist(), y_probs.tolist(), n)

    cm_raw  = confusion_matrix(y_true, y_pred, labels=lb)
    cm_norm = cm_raw.astype(float)
    rs = cm_norm.sum(axis=1, keepdims=True); rs[rs==0] = 1
    cm_norm = cm_norm / rs

    yb = label_binarize(y_true, classes=lb)
    try:
        auc_m  = roc_auc_score(yb, y_probs, multi_class='ovr', average='macro')
        auc_pc = roc_auc_score(yb, y_probs, multi_class='ovr', average=None)
    except Exception:
        auc_m  = 0.0
        auc_pc = [0.0]*n

    pc_list = [{
        'class': cn, 'f1': float(f1pc[i]), 'precision': float(ppc[i]),
        'recall': float(rpc[i]), 'rmse': rmse_pc[i],
        'roc_auc': float(auc_pc[i]) if not isinstance(auc_pc, float) else auc_m,
        'support': int(np.sum(y_true==i)),
    } for i, cn in enumerate(cnames)]

    return {
        'accuracy': float(acc), 'f1_macro': float(f1m), 'f1_weighted': float(f1w),
        'precision_macro': float(pm), 'recall_macro': float(rm),
        'rmse_global': float(rmse_g), 'roc_auc_macro': float(auc_m),
        'per_class': pc_list,
        'confusion_matrix': cm_raw.tolist(),
        'confusion_matrix_norm': cm_norm.tolist(),
        'y_true': y_true.tolist(), 'y_pred': y_pred.tolist(),
        'y_probs': y_probs.tolist(),
        'class_names': cnames, 'n_classes': n,
        'report': classification_report(y_true, y_pred, target_names=cnames, zero_division=0),
    }


# ─────────────────────────────────────────────────────────────
# PLOTS
# ─────────────────────────────────────────────────────────────

def save(fig, path):
    fig.savefig(path, bbox_inches='tight', dpi=150)
    plt.close(fig)
    print(f"  [OK] {os.path.basename(path)}")
    return path


def plot_dashboard(m, out):
    _dark()
    fig = plt.figure(figsize=(18, 10))
    gs  = gridspec.GridSpec(2, 4, figure=fig, hspace=0.48, wspace=0.35)
    cnames = m['class_names']; pc = m['per_class']

    # Gauge cards row 0
    cards = [('Accuracy', m['accuracy'], PALETTE['a2']),
             ('F1 Macro', m['f1_macro'], PALETTE['a1']),
             ('Precision',m['precision_macro'], PALETTE['a4']),
             ('Recall',   m['recall_macro'],    PALETTE['a5'])]
    for col, (lbl, val, col_) in enumerate(cards):
        ax = fig.add_subplot(gs[0, col])
        ax.set_facecolor(PALETTE['panel']); ax.axis('off')
        th = np.linspace(0, 2*np.pi, 200)
        ax.plot(0.5+0.38*np.cos(th), 0.5+0.38*np.sin(th), color=PALETTE['border'], lw=4)
        end = np.pi/2 - val*2*np.pi
        ta  = np.linspace(np.pi/2, end, 200)
        ax.plot(0.5+0.38*np.cos(ta), 0.5+0.38*np.sin(ta), color=col_, lw=5, solid_capstyle='round')
        ax.text(0.5, 0.52, f"{val*100:.1f}%", ha='center', va='center',
                fontsize=18, fontweight='bold', color=col_, transform=ax.transAxes)
        ax.text(0.5, 0.18, lbl, ha='center', fontsize=9.5, color=PALETTE['sub'], transform=ax.transAxes)

    # RMSE bar
    ax2 = fig.add_subplot(gs[1, 0:2])
    rv = [p['rmse'] for p in pc]
    bars = ax2.bar(cnames, rv, color=CLASS_COLORS[:len(cnames)], edgecolor=PALETTE['border'], width=0.65)
    ax2.axhline(m['rmse_global'], color=PALETTE['a3'], ls='--', lw=1.5,
                label=f"Global: {m['rmse_global']:.4f}")
    ax2.set_title('RMSE per Kelas', fontweight='bold'); ax2.set_ylabel('RMSE')
    ax2.set_ylim(0, max(rv)*1.35+0.005); ax2.tick_params(axis='x', rotation=30)
    ax2.legend(fontsize=9); ax2.grid(axis='y')
    for b, v in zip(bars, rv):
        ax2.text(b.get_x()+b.get_width()/2, b.get_height()+0.002, f"{v:.4f}",
                 ha='center', va='bottom', fontsize=7.5, color=PALETTE['text'])

    # AUC bar horizontal
    ax3 = fig.add_subplot(gs[1, 2:4])
    av  = [p['roc_auc'] for p in pc]
    bars3 = ax3.barh(cnames, av, color=CLASS_COLORS[:len(cnames)], edgecolor=PALETTE['border'], height=0.65)
    ax3.set_title('ROC-AUC per Kelas', fontweight='bold'); ax3.set_xlabel('AUC')
    ax3.set_xlim(0, 1.05); ax3.grid(axis='x'); ax3.invert_yaxis()
    for b, v in zip(bars3, av):
        ax3.text(v+0.005, b.get_y()+b.get_height()/2, f"{v:.3f}", va='center',
                 fontsize=8, color=PALETTE['text'])

    fig.suptitle('[TEST MODEL]  Dashboard Evaluasi LSTM Ekspresi Wajah',
                 fontsize=15, fontweight='bold', color=PALETTE['text'], y=0.99)
    fig.text(0.5, 0.005,
             f"Samples: {sum(p['support'] for p in pc)}  |  "
             f"RMSE: {m['rmse_global']:.4f}  |  AUC: {m['roc_auc_macro']:.3f}",
             ha='center', fontsize=9, color=PALETTE['sub'])
    return save(fig, os.path.join(out, '01_dashboard.png'))


def plot_confusion(m, out):
    _dark()
    cm_r = np.array(m['confusion_matrix'])
    cm_n = np.array(m['confusion_matrix_norm'])
    cn   = m['class_names']; n = len(cn)
    fig, axes = plt.subplots(1, 2, figsize=(18, 7))
    cmaps = [
        LinearSegmentedColormap.from_list('b', ['#0D1117','#003566','#58A6FF']),
        LinearSegmentedColormap.from_list('g', ['#0D1117','#1a4731','#3FB950']),
    ]
    for ax, cm, title, cmap, fmt in [
        (axes[0], cm_r, 'Confusion Matrix — Raw Count',  cmaps[0], lambda v: str(int(v))),
        (axes[1], cm_n, 'Confusion Matrix — Normalized', cmaps[1], lambda v: f"{v:.2f}"),
    ]:
        im = ax.imshow(cm, cmap=cmap, aspect='auto', vmin=0, vmax=cm.max())
        ax.set_xticks(range(n)); ax.set_yticks(range(n))
        ax.set_xticklabels(cn, rotation=35, ha='right', fontsize=9)
        ax.set_yticklabels(cn, fontsize=9)
        ax.set_xlabel('Predicted'); ax.set_ylabel('True')
        ax.set_title(title, fontweight='bold', pad=10)
        thr = cm.max()/2
        for i in range(n):
            for j in range(n):
                ax.text(j, i, fmt(cm[i,j]), ha='center', va='center',
                        fontsize=8, fontweight='bold',
                        color=PALETTE['bg'] if cm[i,j]>thr else PALETTE['text'])
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.suptitle('[TEST MODEL]  Confusion Matrix', fontsize=15, fontweight='bold',
                 color=PALETTE['text'])
    plt.tight_layout()
    return save(fig, os.path.join(out, '02_confusion_matrix.png'))


def plot_per_class(m, out):
    _dark()
    cn = m['class_names']; pc = m['per_class']; n = len(cn)
    x = np.arange(n); w = 0.2
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 12))
    fig.suptitle('[TEST MODEL]  Metrik Per Kelas', fontsize=15, fontweight='bold',
                 color=PALETTE['text'])

    f1s = [p['f1'] for p in pc]; pr = [p['precision'] for p in pc]
    rc  = [p['recall'] for p in pc]
    b1 = ax1.bar(x-w,   f1s, w, label='F1-Score',  color=PALETTE['a1'], edgecolor=PALETTE['border'])
    b2 = ax1.bar(x,     pr,  w, label='Precision', color=PALETTE['a2'], edgecolor=PALETTE['border'])
    b3 = ax1.bar(x+w,   rc,  w, label='Recall',    color=PALETTE['a4'], edgecolor=PALETTE['border'])
    ax1.set_xticks(x); ax1.set_xticklabels(cn, rotation=25, ha='right')
    ax1.set_ylim(0, 1.15); ax1.set_ylabel('Score')
    ax1.set_title('F1 / Precision / Recall per Kelas', fontweight='bold', pad=8)
    ax1.legend(); ax1.grid(axis='y')
    for bars in [b1, b2, b3]:
        for b in bars:
            ax1.text(b.get_x()+b.get_width()/2, b.get_height()+0.01,
                     f"{b.get_height():.2f}", ha='center', va='bottom',
                     fontsize=7, color=PALETTE['text'])

    sup = [p['support'] for p in pc]; rmv = [p['rmse'] for p in pc]
    bs = ax2.bar(x, sup, color=CLASS_COLORS[:n], edgecolor=PALETTE['border'],
                 width=0.55, alpha=0.75, label='Support')
    ax2.set_xticks(x); ax2.set_xticklabels(cn, rotation=25, ha='right')
    ax2.set_ylabel('Jumlah Sampel')
    ax2.set_title('Support & RMSE per Kelas', fontweight='bold', pad=8); ax2.grid(axis='y')
    ax2b = ax2.twinx()
    ax2b.plot(x, rmv, 'o--', color=PALETTE['a3'], lw=2, ms=7, label='RMSE')
    ax2b.set_ylabel('RMSE', color=PALETTE['a3'])
    ax2b.tick_params(axis='y', labelcolor=PALETTE['a3'])
    h1,l1 = ax2.get_legend_handles_labels(); h2,l2 = ax2b.get_legend_handles_labels()
    ax2.legend(h1+h2, l1+l2, loc='upper right', fontsize=8)
    for b, v in zip(bs, sup):
        ax2.text(b.get_x()+b.get_width()/2, b.get_height()+0.3, str(v),
                 ha='center', va='bottom', fontsize=8, color=PALETTE['text'])

    plt.tight_layout(rect=[0,0,1,0.96])
    return save(fig, os.path.join(out, '03_per_class_bar.png'))


def plot_roc(m, out):
    from sklearn.metrics import roc_curve, auc
    from sklearn.preprocessing import label_binarize
    _dark()
    cn = m['class_names']; n = len(cn)
    yt = np.array(m['y_true']); yp = np.array(m['y_probs'])
    yb = label_binarize(yt, classes=list(range(n)))
    fig, ax = plt.subplots(figsize=(10, 8))
    for i, c in enumerate(cn):
        fpr, tpr, _ = roc_curve(yb[:,i], yp[:,i])
        ax.plot(fpr, tpr, lw=2, color=CLASS_COLORS[i%len(CLASS_COLORS)],
                label=f"{c}  (AUC={auc(fpr,tpr):.3f})")
    ax.plot([0,1],[0,1],'w--',lw=1,alpha=0.4,label='Random')
    ax.set_xlim(0,1); ax.set_ylim(0,1.02)
    ax.set_xlabel('False Positive Rate'); ax.set_ylabel('True Positive Rate')
    ax.set_title('[TEST MODEL]  ROC Curves — One-vs-Rest', fontsize=14, fontweight='bold', pad=10)
    ax.legend(loc='lower right', fontsize=9)
    ax.grid(True)
    ax.text(0.02,0.02, f"Macro AUC = {m['roc_auc_macro']:.4f}", transform=ax.transAxes,
            fontsize=10, color=PALETTE['a2'],
            bbox=dict(facecolor=PALETTE['panel'], edgecolor=PALETTE['border'], boxstyle='round,pad=0.4'))
    plt.tight_layout()
    return save(fig, os.path.join(out, '04_roc_curves.png'))


def plot_history(hist_path, out):
    if not os.path.exists(hist_path):
        print(f"  [SKIP] training_history.json tidak ditemukan")
        return None
    _dark()
    with open(hist_path) as f:
        h = json.load(f)
    ep = list(range(1, len(h['accuracy'])+1))
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    fig.suptitle('[TEST MODEL]  Training History', fontsize=15, fontweight='bold', color=PALETTE['text'])

    axes[0].plot(ep, h['accuracy'],     color=PALETTE['a1'], lw=2, label='Train')
    axes[0].plot(ep, h['val_accuracy'], color=PALETTE['a2'], lw=2, ls='--', label='Val')
    axes[0].fill_between(ep, h['accuracy'], h['val_accuracy'], alpha=0.08, color=PALETTE['a1'])
    axes[0].set_title('Accuracy', fontweight='bold'); axes[0].set_ylim(0,1.05)
    axes[0].set_xlabel('Epoch'); axes[0].legend(); axes[0].grid(True)

    axes[1].plot(ep, h['loss'],     color=PALETTE['a3'], lw=2, label='Train')
    axes[1].plot(ep, h['val_loss'], color=PALETTE['a4'], lw=2, ls='--', label='Val')
    axes[1].fill_between(ep, h['loss'], h['val_loss'], alpha=0.08, color=PALETTE['a3'])
    axes[1].set_title('Loss', fontweight='bold')
    axes[1].set_xlabel('Epoch'); axes[1].legend(); axes[1].grid(True)

    if 'lr' in h:
        axes[2].plot(ep, h['lr'], color=PALETTE['a5'], lw=2, marker='o', ms=4)
        axes[2].set_title('Learning Rate', fontweight='bold'); axes[2].set_yscale('log')
        axes[2].set_xlabel('Epoch'); axes[2].grid(True)
    else:
        axes[2].axis('off')

    plt.tight_layout()
    return save(fig, os.path.join(out, '05_training_history.png'))


def plot_prob_dist(m, out):
    _dark()
    cn = m['class_names']; n = len(cn)
    yt = np.array(m['y_true']); yp = np.array(m['y_probs'])
    rows = (n+3)//4
    fig, axes = plt.subplots(rows, 4, figsize=(18, rows*4), squeeze=False)
    fig.suptitle('[TEST MODEL]  Distribusi Confidence Score per Kelas',
                 fontsize=14, fontweight='bold', color=PALETTE['text'])
    for i, (ax, c) in enumerate(zip(axes.flat, cn)):
        mask = yt == i; probs = yp[mask, i]
        if not len(probs): ax.axis('off'); continue
        col = CLASS_COLORS[i%len(CLASS_COLORS)]
        ax.hist(probs, bins=20, color=col, alpha=0.55, density=True, edgecolor=PALETTE['border'])
        try:
            from scipy.stats import gaussian_kde
            kx = np.linspace(0,1,200); ax.plot(kx, gaussian_kde(probs, 0.15)(kx), color=col, lw=2)
        except Exception:
            pass
        ax.axvline(probs.mean(), color='white', lw=1.5, ls='--', label=f"Mean:{probs.mean():.3f}")
        ax.set_title(c, fontweight='bold', fontsize=10, color=col)
        ax.set_xlabel('Confidence'); ax.set_ylabel('Density')
        ax.legend(fontsize=7); ax.grid(True)
    for ax in axes.flat[n:]: ax.axis('off')
    plt.tight_layout(rect=[0,0,1,0.96])
    return save(fig, os.path.join(out, '06_prob_dist.png'))


def plot_errors(m, out):
    _dark()
    cn = m['class_names']; n = len(cn)
    cm_raw = np.array(m['confusion_matrix'], dtype=float)
    np.fill_diagonal(cm_raw, 0)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    fig.suptitle('[TEST MODEL]  Analisis Error & Misclassification',
                 fontsize=14, fontweight='bold', color=PALETTE['text'])

    cmap_e = LinearSegmentedColormap.from_list('err', ['#0D1117','#461220','#F78166'])
    im = ax1.imshow(cm_raw, cmap=cmap_e, aspect='auto')
    ax1.set_xticks(range(n)); ax1.set_yticks(range(n))
    ax1.set_xticklabels(cn, rotation=35, ha='right', fontsize=8)
    ax1.set_yticklabels(cn, fontsize=8)
    ax1.set_xlabel('Predicted'); ax1.set_ylabel('True')
    ax1.set_title('Error Heatmap (diagonal = 0)', fontweight='bold')
    plt.colorbar(im, ax=ax1, fraction=0.046, pad=0.04)
    for i in range(n):
        for j in range(n):
            if cm_raw[i,j]>0:
                ax1.text(j,i,int(cm_raw[i,j]),ha='center',va='center',
                         fontsize=8,fontweight='bold',color=PALETTE['text'])

    errs = sorted([{'true':cn[i],'pred':cn[j],'cnt':int(cm_raw[i,j])}
                   for i in range(n) for j in range(n) if i!=j and cm_raw[i,j]>0],
                  key=lambda x:-x['cnt'])[:10]
    if errs:
        lbs = [f"{e['true']} -> {e['pred']}" for e in errs][::-1]
        cts = [e['cnt'] for e in errs][::-1]
        cmap_b = plt.cm.get_cmap('Reds', len(errs))
        bars = ax2.barh(lbs, cts,
                        color=[cmap_b(i/max(len(errs),1)) for i in range(len(errs))],
                        edgecolor=PALETTE['border'])
        ax2.set_xlabel('Jumlah Error')
        ax2.set_title('Top Misclassification Pairs', fontweight='bold')
        ax2.grid(axis='x')
        for b, c in zip(bars, cts):
            ax2.text(b.get_width()+0.05, b.get_y()+b.get_height()/2,
                     str(c), va='center', fontsize=8, color=PALETTE['text'])
    else:
        ax2.text(0.5,0.5,'Tidak ada error!\nAkurasi 100%',
                 ha='center',va='center',fontsize=14,color=PALETTE['a2'],transform=ax2.transAxes)
        ax2.axis('off')
    plt.tight_layout()
    return save(fig, os.path.join(out, '07_error_analysis.png'))


def plot_radar(m, out):
    _dark()
    cn = m['class_names']; pc = m['per_class']
    keys   = ['f1','precision','recall','roc_auc']
    labels = ['F1','Precision','Recall','AUC']
    nk     = len(keys)
    ang    = np.linspace(0,2*np.pi,nk,endpoint=False).tolist(); ang += ang[:1]
    cols   = (len(cn)+3)//4
    rows   = (len(cn)+cols-1)//cols
    fig    = plt.figure(figsize=(16, rows*4))
    fig.suptitle('[TEST MODEL]  Radar Chart per Kelas', fontsize=15, fontweight='bold',
                 color=PALETTE['text'])
    for i,(c,p) in enumerate(zip(cn,pc)):
        ax  = fig.add_subplot(rows,cols,i+1,polar=True)
        ax.set_facecolor(PALETTE['panel'])
        col = CLASS_COLORS[i%len(CLASS_COLORS)]
        vals = [p[k] for k in keys]; vals += vals[:1]
        ax.fill(ang,vals,color=col,alpha=0.25); ax.plot(ang,vals,color=col,lw=2)
        ax.set_xticks(ang[:-1]); ax.set_xticklabels(labels,size=8,color=PALETTE['sub'])
        ax.set_ylim(0,1); ax.set_yticks([0.25,0.5,0.75,1.0])
        ax.set_yticklabels(['0.25','0.5','0.75','1.0'],size=6,color=PALETTE['sub'])
        ax.spines['polar'].set_color(PALETTE['border'])
        ax.grid(color=PALETTE['grid'],ls='--',lw=0.5)
        ax.set_title(c,fontweight='bold',fontsize=10,pad=12,color=col)
        for a,v in zip(ang[:-1],vals[:-1]):
            ax.text(a,v+0.07,f"{v:.2f}",ha='center',va='center',fontsize=7,color='white')
    plt.tight_layout(rect=[0,0,1,0.96])
    return save(fig, os.path.join(out, '08_radar_chart.png'))


def plot_table(m, out):
    _dark()
    cn = m['class_names']; pc = m['per_class']
    fig, ax = plt.subplots(figsize=(16, 6))
    fig.patch.set_facecolor(PALETTE['bg']); ax.set_facecolor(PALETTE['bg']); ax.axis('off')

    cols    = ['Kelas','Support','F1-Score','Precision','Recall','RMSE','ROC-AUC']
    cw      = [0.16,0.08,0.12,0.12,0.12,0.12,0.12]
    xs      = []
    xc = 0
    for w in cw: xs.append(xc); xc += w

    # Header
    for lbl,x,w in zip(cols,xs,cw):
        ax.add_patch(FancyBboxPatch((x,1-0.085),w-0.005,0.07,
                     boxstyle="round,pad=0.005",facecolor=PALETTE['a1'],alpha=0.85,
                     transform=ax.transAxes,clip_on=False))
        ax.text(x+w/2,1-0.05,lbl,ha='center',va='center',fontsize=9,
                fontweight='bold',color='white',transform=ax.transAxes)

    rows_data = [[p['class'],str(p['support']),f"{p['f1']:.4f}",
                  f"{p['precision']:.4f}",f"{p['recall']:.4f}",
                  f"{p['rmse']:.4f}",f"{p['roc_auc']:.4f}"] for p in pc]
    rows_data.append(['MACRO AVG',str(sum(p['support'] for p in pc)),
                      f"{m['f1_macro']:.4f}",f"{m['precision_macro']:.4f}",
                      f"{m['recall_macro']:.4f}",f"{m['rmse_global']:.4f}",
                      f"{m['roc_auc_macro']:.4f}"])

    nr = len(rows_data); rh = 0.75/nr
    for i,row in enumerate(rows_data):
        yt = 1 - 0.085 - (i+1)*rh
        is_sum = (i == nr-1)
        bg = '#1a3a1a' if is_sum else (PALETTE['panel'] if i%2==0 else '#1a1f26')
        for j,(val,x,w) in enumerate(zip(row,xs,cw)):
            ax.add_patch(FancyBboxPatch((x,yt),w-0.005,rh-0.005,
                         boxstyle="round,pad=0.003",facecolor=bg,alpha=0.9,
                         transform=ax.transAxes,clip_on=False))
            tc = PALETTE['a2'] if is_sum else (CLASS_COLORS[i%len(CLASS_COLORS)] if j==0 else PALETTE['text'])
            ax.text(x+w/2,yt+rh/2,val,ha='center',va='center',fontsize=8.5,
                    color=tc,fontweight='bold' if (j==0 or is_sum) else 'normal',
                    transform=ax.transAxes)

    ax.set_xlim(0,1); ax.set_ylim(0,1)
    ax.set_title('[TEST MODEL]  Tabel Metrik Evaluasi Lengkap',
                 fontsize=14,fontweight='bold',color=PALETTE['text'],pad=20)
    return save(fig, os.path.join(out, '09_metrics_table.png'))


# ─────────────────────────────────────────────────────────────
# REPORT
# ─────────────────────────────────────────────────────────────

def save_report(m, config, out, failed):
    ts = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    lines = [
        '='*68, '  LAPORAN TESTING MODEL LSTM — EKSPRESI WAJAH', f'  Tanggal : {ts}', '='*68,'',
        '[ MODEL ]',
        f"  Kelas         : {', '.join(config['class_names'])}",
        f"  Seq length    : {config['sequence_length']}",
        f"  n_features    : {config['n_features']}",
        f"  n_classes     : {config['n_classes']}",
        f"  Train date    : {config.get('train_date','-')}",
        f"  Best val acc  : {config.get('best_val_accuracy',0)*100:.2f}%",
        '',
        '[ METRIK GLOBAL ]',
        f"  Accuracy       : {m['accuracy']*100:.2f}%",
        f"  F1 Macro       : {m['f1_macro']:.4f}",
        f"  F1 Weighted    : {m['f1_weighted']:.4f}",
        f"  Precision Macro: {m['precision_macro']:.4f}",
        f"  Recall Macro   : {m['recall_macro']:.4f}",
        f"  RMSE Global    : {m['rmse_global']:.4f}",
        f"  ROC-AUC Macro  : {m['roc_auc_macro']:.4f}",
        f"  Total Sampel   : {sum(p['support'] for p in m['per_class'])}",
        f"  Gagal Ekstrak  : {len(failed)}",
        '',
        '[ PER KELAS ]',
        f"  {'Kelas':<12} {'Support':>8} {'F1':>8} {'Prec':>8} {'Recall':>8} {'RMSE':>8} {'AUC':>8}",
        '  '+'-'*66,
    ]
    for p in m['per_class']:
        lines.append(f"  {p['class']:<12} {p['support']:>8} {p['f1']:>8.4f} "
                     f"{p['precision']:>8.4f} {p['recall']:>8.4f} "
                     f"{p['rmse']:>8.4f} {p['roc_auc']:>8.4f}")
    lines += ['', '[ CLASSIFICATION REPORT ]'] + m['report'].split('\n')
    lines += ['', '[ CONFUSION MATRIX (Raw) ]',
              '  '+'  '.join(f"{c:>10}" for c in m['class_names'])]
    for i,row in enumerate(m['confusion_matrix']):
        lines.append(f"  {m['class_names'][i]:<10}  "+'  '.join(f"{v:>10}" for v in row))
    lines += ['', '='*68, '  SELESAI', '='*68]

    path = os.path.join(out, 'test_report.txt')
    with open(path,'w',encoding='utf-8') as f: f.write('\n'.join(lines))
    print(f"  [OK] test_report.txt")

    jpath = os.path.join(out, 'test_results.json')
    with open(jpath,'w',encoding='utf-8') as f:
        json.dump({k:v for k,v in m.items() if k not in ('y_true','y_pred','y_probs','report')},
                  f, indent=2, ensure_ascii=False)
    print(f"  [OK] test_results.json")


# ─────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description='Testing Model LSTM Ekspresi Wajah')
    parser.add_argument('--model',   default='model',        help='Folder model')
    parser.add_argument('--dataset', default='dataset',      help='Folder dataset')
    parser.add_argument('--output',  default='test_results', help='Folder output')
    args = parser.parse_args()

    for p,name in [(args.model,'model'),(args.dataset,'dataset')]:
        if not os.path.isdir(p):
            print(f"ERROR: Folder {name} tidak ada: {p}"); sys.exit(1)
    os.makedirs(args.output, exist_ok=True)

    cfg_path = os.path.join(args.model, 'model_config.json')
    with open(cfg_path, encoding='utf-8') as f:
        config = json.load(f)

    print(f"\n{'='*58}")
    print(f"  TEST MODEL LSTM — EKSPRESI WAJAH")
    print(f"{'='*58}")
    print(f"  Model  : {os.path.abspath(args.model)}")
    print(f"  Dataset: {os.path.abspath(args.dataset)}")
    print(f"  Output : {os.path.abspath(args.output)}")
    print(f"  Kelas  : {config['class_names']}")

    # Load model
    print("\n[1/5] Memuat model...")
    from tensorflow.keras.models import load_model as kload
    mp_path = os.path.join(args.model, 'face_expression_lstm.keras')
    if not os.path.exists(mp_path):
        mp_path = os.path.join(args.model, 'best_model.keras')
    model = kload(mp_path)
    print(f"  Model: {mp_path}")

    # Predict
    print("\n[2/5] Prediksi dataset...")
    y_true, y_pred, y_probs, failed = predict_dataset(args.dataset, model, config)
    if not len(y_true):
        print("ERROR: Tidak ada sampel!"); sys.exit(1)

    # Metrics
    print("\n[3/5] Menghitung metrik...")
    m = compute_metrics(y_true, y_pred, y_probs, config['class_names'])
    print(f"\n  +------------------------------------------+")
    print(f"  |         HASIL TESTING MODEL              |")
    print(f"  +------------------------------------------+")
    print(f"  |  Accuracy        : {m['accuracy']*100:>7.2f}%             |")
    print(f"  |  F1-Score Macro  : {m['f1_macro']:>8.4f}             |")
    print(f"  |  Precision Macro : {m['precision_macro']:>8.4f}             |")
    print(f"  |  Recall Macro    : {m['recall_macro']:>8.4f}             |")
    print(f"  |  RMSE Global     : {m['rmse_global']:>8.4f}             |")
    print(f"  |  ROC-AUC Macro   : {m['roc_auc_macro']:>8.4f}             |")
    print(f"  +------------------------------------------+")

    # Plots
    print("\n[4/5] Membuat grafik...")
    hist_path = os.path.join(args.model, 'training_history.json')
    plot_dashboard(m, args.output)
    plot_confusion(m, args.output)
    plot_per_class(m, args.output)
    plot_roc(m, args.output)
    plot_history(hist_path, args.output)
    plot_prob_dist(m, args.output)
    plot_errors(m, args.output)
    plot_radar(m, args.output)
    plot_table(m, args.output)

    # Save report
    print("\n[5/5] Menyimpan laporan...")
    save_report(m, config, args.output, failed)

    print(f"\n{'='*58}")
    print(f"  SELESAI! Output: {os.path.abspath(args.output)}")
    print(f"{'='*58}\n")


if __name__ == '__main__':
    main()
