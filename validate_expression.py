"""
validate_expression.py - VALIDASI Geometris Ekspresi Wajah
===========================================================
Program ini memvalidasi ekspresi wajah menggunakan aturan geometri
landmark MediaPipe (rule-based), bukan model deep learning.

Validator mengecek:
  - EOR  (Eye Opening Ratio)     - bukaan mata
  - MAR  (Mouth Aspect Ratio)    - bukaan mulut
  - MWR  (Mouth Width Ratio)     - lebar senyum
  - Roll angle                   - kemiringan kepala
  - Brow ratio                   - posisi alis

Grafik yang dihasilkan (folder --output):
  V01_validation_summary.png   - Ringkasan pass/fail per kelas
  V02_feature_distribution.png - Distribusi fitur geometris per kelas
  V03_threshold_analysis.png   - Perbandingan nilai fitur vs threshold
  V04_class_heatmap.png        - Heatmap rata-rata fitur geometris
  V05_pass_rate_gauge.png      - Gauge pass-rate per kelas

Laporan: validation_report.txt, validation_results.json

CARA PAKAI:
  python validate_expression.py
  python validate_expression.py --dataset dataset --output validation_results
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
from matplotlib.patches import FancyBboxPatch, Wedge
import seaborn as sns  # noqa


# ─────────────────────────────────────────────────────────────
# THEME
# ─────────────────────────────────────────────────────────────

PALETTE = {
    'bg'   : '#0D1117', 'panel' : '#161B22', 'border': '#30363D',
    'pass' : '#3FB950', 'fail'  : '#F78166', 'warn'  : '#E3B341',
    'a1'   : '#58A6FF', 'a2'    : '#3FB950', 'a3'    : '#F78166',
    'a4'   : '#E3B341', 'a5'    : '#BC8CFF', 'a6'    : '#79C0FF',
    'text' : '#E6EDF3', 'sub'   : '#8B949E', 'grid'  : '#21262D',
}
CLASS_COLORS = ['#58A6FF','#3FB950','#F78166','#E3B341',
                '#BC8CFF','#79C0FF','#FF9500','#FF6B9D']

def _dark():
    plt.rcParams.update({
        'figure.facecolor': PALETTE['bg'],   'axes.facecolor'  : PALETTE['panel'],
        'axes.edgecolor'  : PALETTE['border'],'axes.labelcolor' : PALETTE['text'],
        'axes.titlecolor' : PALETTE['text'],  'xtick.color'     : PALETTE['sub'],
        'ytick.color'     : PALETTE['sub'],   'text.color'      : PALETTE['text'],
        'grid.color'      : PALETTE['grid'],  'grid.linestyle'  : '--',
        'grid.alpha'      : 0.5, 'font.family': 'DejaVu Sans',
        'legend.facecolor': PALETTE['panel'], 'legend.edgecolor': PALETTE['border'],
        'legend.labelcolor':PALETTE['text'],  'figure.dpi'      : 150,
        'savefig.facecolor':PALETTE['bg'],    'savefig.edgecolor':PALETTE['bg'],
    })


# ─────────────────────────────────────────────────────────────
# VALIDATOR (ambil dari validator.py project)
# ─────────────────────────────────────────────────────────────

from validator import validate_expression, THRESHOLDS
from utils import (
    eye_opening_ratio, mouth_open_ratio, mouth_width_ratio,
    head_roll_angle, brow_eye_distance_ratio, get_face_width
)


# ─────────────────────────────────────────────────────────────
# FEATURE EXTRACTION PER GAMBAR
# ─────────────────────────────────────────────────────────────

def extract_features_from_image(image_path, face_mesh):
    """
    Ekstrak fitur geometris (EOR, MAR, MWR, Roll, Brow) dari satu gambar.
    Returns: (landmarks, features_dict, w, h) atau None jika gagal.
    """
    img = cv2.imread(image_path)
    if img is None:
        return None

    if len(img.shape) == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)

    h, w = img.shape[:2]
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    res = face_mesh.process(img_rgb)

    if not res.multi_face_landmarks:
        return None

    lm = res.multi_face_landmarks[0].landmark

    # Hitung semua fitur geometris
    eor_l  = eye_opening_ratio(lm, 'left',  w, h)
    eor_r  = eye_opening_ratio(lm, 'right', w, h)
    mar    = mouth_open_ratio(lm, w, h)
    fw     = get_face_width(lm, w, h)
    mwr    = mouth_width_ratio(lm, fw, w, h)
    roll   = head_roll_angle(lm, w, h)
    brow   = brow_eye_distance_ratio(lm, w, h)

    feats = {
        'eor_left'  : float(eor_l),
        'eor_right' : float(eor_r),
        'eor_avg'   : float((eor_l + eor_r) / 2),
        'mar'       : float(mar),
        'mwr'       : float(mwr),
        'roll_angle': float(roll),
        'brow_ratio': float(brow),
    }

    return lm, feats, w, h


# ─────────────────────────────────────────────────────────────
# RUN VALIDATION PER KELAS
# ─────────────────────────────────────────────────────────────

def run_validation(dataset_dir, class_names):
    """
    Jalankan validasi geometris pada seluruh dataset.
    Returns: dict per kelas dengan statistik pass/fail + fitur.
    """
    import mediapipe as mp

    print(f"\n{'='*58}")
    print(f"  VALIDASI GEOMETRIS EKSPRESI WAJAH")
    print(f"{'='*58}")

    mp_fm  = mp.solutions.face_mesh
    results = {}

    with mp_fm.FaceMesh(
        static_image_mode=True,
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.3
    ) as fm:

        for ci, cn in enumerate(class_names):
            cls_dir = os.path.join(dataset_dir, cn)
            if not os.path.isdir(cls_dir):
                print(f"  [SKIP] {cn} — folder tidak ada")
                continue

            files = [f for f in os.listdir(cls_dir)
                     if f.lower().endswith(('.jpg', '.jpeg', '.png'))]

            print(f"\n  [{ci+1}/{len(class_names)}] {cn}: {len(files)} gambar")

            n_pass    = 0
            n_fail    = 0
            n_no_face = 0
            fail_reasons = defaultdict(int)
            all_feats = []   # list of feature dicts

            for fn in files:
                fp  = os.path.join(cls_dir, fn)
                res = extract_features_from_image(fp, fm)

                if res is None:
                    n_no_face += 1
                    continue

                lm, feats, w, h = res
                all_feats.append(feats)

                # Jalankan validator rule-based
                is_valid, msg, _ = validate_expression(cn, lm, w, h)

                if is_valid:
                    n_pass += 1
                else:
                    n_fail += 1
                    fail_reasons[msg] += 1

            total_faces = n_pass + n_fail
            pass_rate   = n_pass / total_faces * 100 if total_faces > 0 else 0
            print(f"    Pass: {n_pass} | Fail: {n_fail} | No Face: {n_no_face} | "
                  f"Pass Rate: {pass_rate:.1f}%")

            # Statistik fitur per kelas
            feat_stats = {}
            if all_feats:
                feat_keys = all_feats[0].keys()
                for k in feat_keys:
                    vals = [d[k] for d in all_feats]
                    feat_stats[k] = {
                        'mean': float(np.mean(vals)),
                        'std' : float(np.std(vals)),
                        'min' : float(np.min(vals)),
                        'max' : float(np.max(vals)),
                        'vals': vals,
                    }

            results[cn] = {
                'class'       : cn,
                'total_images': len(files),
                'total_faces' : total_faces,
                'n_pass'      : n_pass,
                'n_fail'      : n_fail,
                'n_no_face'   : n_no_face,
                'pass_rate'   : float(pass_rate),
                'fail_reasons': dict(fail_reasons),
                'feat_stats'  : feat_stats,
                'threshold'   : THRESHOLDS.get(cn, {}),
            }

    return results


# ─────────────────────────────────────────────────────────────
# PLOTS
# ─────────────────────────────────────────────────────────────

def savefig(fig, path):
    fig.savefig(path, bbox_inches='tight', dpi=150)
    plt.close(fig)
    print(f"  [OK] {os.path.basename(path)}")
    return path


def plot_validation_summary(results, out):
    """Grafik V01: Ringkasan pass/fail per kelas (stacked bar + pass rate line)."""
    _dark()
    cnames = list(results.keys())
    n      = len(cnames)

    passes    = [results[c]['n_pass']     for c in cnames]
    fails     = [results[c]['n_fail']     for c in cnames]
    no_faces  = [results[c]['n_no_face']  for c in cnames]
    pass_rate = [results[c]['pass_rate']  for c in cnames]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 11))
    fig.patch.set_facecolor(PALETTE['bg'])
    fig.suptitle('[VALIDASI]  Ringkasan Validasi Geometris per Kelas',
                 fontsize=15, fontweight='bold', color=PALETTE['text'])

    # Stacked bar
    x = np.arange(n)
    b1 = ax1.bar(x, passes,   color=PALETTE['pass'], label='Pass (Valid)',
                 edgecolor=PALETTE['border'], linewidth=0.7)
    b2 = ax1.bar(x, fails,    bottom=passes, color=PALETTE['fail'],
                 label='Fail (Invalid)', edgecolor=PALETTE['border'], linewidth=0.7)
    b3 = ax1.bar(x, no_faces, bottom=[p+f for p,f in zip(passes,fails)],
                 color=PALETTE['warn'], label='No Face Detected',
                 edgecolor=PALETTE['border'], linewidth=0.7, alpha=0.7)

    ax1.set_xticks(x); ax1.set_xticklabels(cnames, rotation=20, ha='right')
    ax1.set_ylabel('Jumlah Gambar'); ax1.legend(loc='upper right', fontsize=9)
    ax1.set_title('Distribusi Pass / Fail / No Face per Kelas', fontweight='bold', pad=8)
    ax1.grid(axis='y')

    for b,p,f,nf in zip(x, passes, fails, no_faces):
        tot = p+f+nf
        if tot > 0:
            ax1.text(b, tot+5, str(tot), ha='center', va='bottom',
                     fontsize=8, color=PALETTE['text'])

    # Pass rate bar + target line
    colors_pr = [PALETTE['pass'] if r >= 70 else PALETTE['warn'] if r >= 40 else PALETTE['fail']
                 for r in pass_rate]
    bars2 = ax2.bar(x, pass_rate, color=colors_pr,
                    edgecolor=PALETTE['border'], linewidth=0.8, width=0.6)
    ax2.axhline(70, color=PALETTE['warn'], ls='--', lw=1.5, label='Target 70%')
    ax2.axhline(50, color=PALETTE['fail'], ls=':', lw=1.2, label='Min 50%')
    ax2.set_xticks(x); ax2.set_xticklabels(cnames, rotation=20, ha='right')
    ax2.set_ylabel('Pass Rate (%)'); ax2.set_ylim(0, 115)
    ax2.set_title('Pass Rate per Kelas', fontweight='bold', pad=8)
    ax2.legend(fontsize=9); ax2.grid(axis='y')

    for b, r in zip(bars2, pass_rate):
        ax2.text(b.get_x()+b.get_width()/2, r+1.5, f"{r:.1f}%",
                 ha='center', va='bottom', fontsize=9,
                 fontweight='bold', color=PALETTE['text'])

    plt.tight_layout(rect=[0,0,1,0.96])
    return savefig(fig, os.path.join(out, 'V01_validation_summary.png'))


def plot_feature_distribution(results, out):
    """Grafik V02: Distribusi fitur geometris per kelas."""
    _dark()
    cnames   = list(results.keys())
    features = ['eor_avg', 'mar', 'mwr', 'roll_angle', 'brow_ratio']
    f_labels = ['EOR (Eye Opening)', 'MAR (Mouth Open)', 'MWR (Mouth Width)',
                'Roll Angle (deg)', 'Brow-Eye Ratio']

    fig, axes = plt.subplots(len(features), 1, figsize=(16, 4*len(features)))
    fig.patch.set_facecolor(PALETTE['bg'])
    fig.suptitle('[VALIDASI]  Distribusi Fitur Geometris per Kelas',
                 fontsize=15, fontweight='bold', color=PALETTE['text'])

    for ax, feat, flabel in zip(axes, features, f_labels):
        data   = []
        labels = []
        for ci, cn in enumerate(cnames):
            fs = results[cn].get('feat_stats', {})
            if feat in fs and fs[feat]['vals']:
                data.append(fs[feat]['vals'])
                labels.append(cn)

        if not data:
            ax.axis('off')
            continue

        # Violin plot
        parts = ax.violinplot(data, positions=range(len(labels)), showmedians=True,
                              showextrema=True)
        for i, pc_v in enumerate(parts['bodies']):
            pc_v.set_facecolor(CLASS_COLORS[i % len(CLASS_COLORS)])
            pc_v.set_alpha(0.7)
        parts['cmedians'].set_color('white')
        parts['cbars'].set_color(PALETTE['border'])
        parts['cmaxes'].set_color(PALETTE['border'])
        parts['cmins'].set_color(PALETTE['border'])

        # Mean dots
        for i, (d, cn) in enumerate(zip(data, labels)):
            ax.scatter(i, np.mean(d), color='white', s=40, zorder=5)

        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels, rotation=20, ha='right')
        ax.set_ylabel(flabel); ax.set_title(flabel, fontweight='bold', pad=6)
        ax.grid(axis='y')

        # Threshold lines dari THRESHOLDS
        for ci, cn in enumerate(cnames):
            th = THRESHOLDS.get(cn, {})
            for tk, tval in th.items():
                feat_map = {
                    'min_eor': ('eor_avg', 'min'), 'max_eor': ('eor_avg', 'max'),
                    'min_mouth_open': ('mar', 'min'), 'max_mouth_open': ('mar', 'max'),
                    'min_mouth_width': ('mwr', 'min'), 'max_mouth_width': ('mwr', 'max'),
                    'min_roll_angle': ('roll_angle', 'min'), 'max_roll_angle': ('roll_angle', 'max'),
                    'min_brow_ratio': ('brow_ratio', 'min'), 'max_brow_ratio': ('brow_ratio', 'max'),
                }
                if tk in feat_map and feat_map[tk][0] == feat:
                    if cn in labels:
                        ci_pos = labels.index(cn)
                        color_ = PALETTE['a2'] if feat_map[tk][1]=='min' else PALETTE['a3']
                        ax.hlines(tval, ci_pos-0.4, ci_pos+0.4,
                                  colors=color_, lw=2, linestyles='--', zorder=6)

    plt.tight_layout(rect=[0,0,1,0.97])
    return savefig(fig, os.path.join(out, 'V02_feature_distribution.png'))


def plot_threshold_analysis(results, out):
    """Grafik V03: Nilai rata-rata fitur vs threshold per kelas."""
    _dark()
    cnames   = list(results.keys())
    n        = len(cnames)

    feat_map_display = [
        ('eor_avg',   'Eye Opening Ratio (avg)', 'min_eor',       'max_eor'),
        ('mar',       'Mouth Open Ratio (MAR)',  'min_mouth_open','max_mouth_open'),
        ('mwr',       'Mouth Width Ratio (MWR)', 'min_mouth_width','max_mouth_width'),
        ('roll_angle','Head Roll Angle (deg)',   'min_roll_angle', 'max_roll_angle'),
        ('brow_ratio','Brow-Eye Ratio',          'min_brow_ratio', 'max_brow_ratio'),
    ]

    fig, axes = plt.subplots(len(feat_map_display), 1,
                             figsize=(16, 4*len(feat_map_display)))
    fig.patch.set_facecolor(PALETTE['bg'])
    fig.suptitle('[VALIDASI]  Rata-rata Fitur vs Threshold per Kelas',
                 fontsize=15, fontweight='bold', color=PALETTE['text'])

    for ax, (fkey, flabel, th_min_key, th_max_key) in zip(axes, feat_map_display):
        means  = []
        stds   = []
        t_mins = []
        t_maxs = []

        for cn in cnames:
            fs = results[cn].get('feat_stats', {})
            th = THRESHOLDS.get(cn, {})
            means.append(fs.get(fkey, {}).get('mean', 0))
            stds.append(fs.get(fkey, {}).get('std', 0))
            t_mins.append(th.get(th_min_key, None))
            t_maxs.append(th.get(th_max_key, None))

        x = np.arange(n)
        bars = ax.bar(x, means, color=CLASS_COLORS[:n], edgecolor=PALETTE['border'],
                      width=0.6, alpha=0.8, label='Mean')
        ax.errorbar(x, means, yerr=stds, fmt='none', color='white',
                    capsize=5, capthick=1.5, elinewidth=1.5, zorder=5)

        # Threshold markers
        for i, (tmin, tmax) in enumerate(zip(t_mins, t_maxs)):
            if tmin is not None:
                ax.plot(i, tmin, 'v', color=PALETTE['a2'], ms=10, zorder=6,
                        label='Min Threshold' if i==0 else '')
                ax.hlines(tmin, i-0.35, i+0.35, colors=PALETTE['a2'], lw=1.5, ls='--')
            if tmax is not None:
                ax.plot(i, tmax, '^', color=PALETTE['a3'], ms=10, zorder=6,
                        label='Max Threshold' if i==0 else '')
                ax.hlines(tmax, i-0.35, i+0.35, colors=PALETTE['a3'], lw=1.5, ls='--')

        ax.set_xticks(x); ax.set_xticklabels(cnames, rotation=20, ha='right')
        ax.set_ylabel(flabel); ax.set_title(flabel, fontweight='bold', pad=6)
        ax.legend(loc='upper right', fontsize=8); ax.grid(axis='y')

        for b, m, s in zip(bars, means, stds):
            ax.text(b.get_x()+b.get_width()/2, m+s+0.005,
                    f"{m:.3f}", ha='center', va='bottom',
                    fontsize=7.5, color=PALETTE['text'])

    plt.tight_layout(rect=[0,0,1,0.97])
    return savefig(fig, os.path.join(out, 'V03_threshold_analysis.png'))


def plot_feature_heatmap(results, out):
    """Grafik V04: Heatmap rata-rata fitur geometris semua kelas."""
    _dark()
    cnames   = list(results.keys())
    fkeys    = ['eor_avg', 'mar', 'mwr', 'roll_angle', 'brow_ratio']
    flabels  = ['EOR avg', 'MAR', 'MWR', 'Roll angle', 'Brow ratio']

    matrix = np.zeros((len(cnames), len(fkeys)))
    for ci, cn in enumerate(cnames):
        fs = results[cn].get('feat_stats', {})
        for fi, fk in enumerate(fkeys):
            matrix[ci, fi] = fs.get(fk, {}).get('mean', 0)

    # Normalize each column (feature) to 0-1
    matrix_norm = matrix.copy()
    for fi in range(len(fkeys)):
        col = matrix_norm[:, fi]
        mn, mx = col.min(), col.max()
        if mx > mn:
            matrix_norm[:, fi] = (col - mn) / (mx - mn)

    fig, axes = plt.subplots(1, 2, figsize=(18, 6))
    fig.patch.set_facecolor(PALETTE['bg'])
    fig.suptitle('[VALIDASI]  Heatmap Fitur Geometris per Kelas',
                 fontsize=15, fontweight='bold', color=PALETTE['text'])

    cmap1 = LinearSegmentedColormap.from_list('hm1', ['#0D1117','#003566','#58A6FF','#E3B341'])
    cmap2 = LinearSegmentedColormap.from_list('hm2', ['#0D1117','#1a3a1a','#3FB950'])

    for ax, mat, title, cmap in [
        (axes[0], matrix,      'Nilai Asli (Raw Values)',     cmap1),
        (axes[1], matrix_norm, 'Normalized [0, 1] per Fitur', cmap2),
    ]:
        im = ax.imshow(mat, cmap=cmap, aspect='auto')
        ax.set_xticks(range(len(fkeys))); ax.set_xticklabels(flabels, rotation=20, ha='right')
        ax.set_yticks(range(len(cnames))); ax.set_yticklabels(cnames)
        ax.set_title(title, fontweight='bold', pad=10)
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        for ci in range(len(cnames)):
            for fi in range(len(fkeys)):
                v = mat[ci, fi]
                ax.text(fi, ci, f"{v:.3f}", ha='center', va='center',
                        fontsize=8, fontweight='bold',
                        color=PALETTE['bg'] if v > mat.max()*0.6 else PALETTE['text'])

    plt.tight_layout()
    return savefig(fig, os.path.join(out, 'V04_class_heatmap.png'))


def plot_pass_rate_gauges(results, out):
    """Grafik V05: Gauge chart pass-rate per kelas."""
    _dark()
    cnames = list(results.keys())
    n      = len(cnames)

    cols = 4; rows = (n + cols - 1) // cols
    fig  = plt.figure(figsize=(16, rows * 4))
    fig.patch.set_facecolor(PALETTE['bg'])
    fig.suptitle('[VALIDASI]  Pass Rate per Kelas — Gauge Chart',
                 fontsize=15, fontweight='bold', color=PALETTE['text'])

    for i, cn in enumerate(cnames):
        ax = fig.add_subplot(rows, cols, i+1)
        ax.set_facecolor(PALETTE['panel'])
        ax.axis('off')
        ax.set_xlim(0, 1); ax.set_ylim(0, 1)

        rate    = results[cn]['pass_rate'] / 100.0
        n_pass  = results[cn]['n_pass']
        n_fail  = results[cn]['n_fail']
        n_total = results[cn]['total_faces']

        # Color based on pass rate
        if rate >= 0.7:
            col = PALETTE['pass']
        elif rate >= 0.4:
            col = PALETTE['warn']
        else:
            col = PALETTE['fail']

        # Background arc
        th_bg = np.linspace(0, 2*np.pi, 200)
        ax.plot(0.5+0.38*np.cos(th_bg), 0.5+0.38*np.sin(th_bg),
                color=PALETTE['border'], lw=5, transform=ax.transAxes)

        # Progress arc (start from top = pi/2)
        end_a = np.pi/2 - rate * 2*np.pi
        th_pr = np.linspace(np.pi/2, end_a, 200)
        ax.plot(0.5+0.38*np.cos(th_pr), 0.5+0.38*np.sin(th_pr),
                color=col, lw=6, solid_capstyle='round', transform=ax.transAxes)

        # Text
        ax.text(0.5, 0.58, f"{rate*100:.1f}%",
                ha='center', va='center', fontsize=20, fontweight='bold',
                color=col, transform=ax.transAxes)
        ax.text(0.5, 0.38, cn,
                ha='center', va='center', fontsize=10, fontweight='bold',
                color=PALETTE['text'], transform=ax.transAxes)
        ax.text(0.5, 0.22,
                f"Pass: {n_pass} / {n_total}",
                ha='center', va='center', fontsize=8,
                color=PALETTE['sub'], transform=ax.transAxes)

        # Badge
        badge = 'BAIK' if rate>=0.7 else ('CUKUP' if rate>=0.4 else 'PERLU PERBAIKAN')
        ax.text(0.5, 0.08, badge,
                ha='center', va='center', fontsize=8, fontweight='bold',
                color=col, transform=ax.transAxes,
                bbox=dict(facecolor=PALETTE['panel'], edgecolor=col,
                          boxstyle='round,pad=0.3'))

    plt.tight_layout(rect=[0,0,1,0.96])
    return savefig(fig, os.path.join(out, 'V05_pass_rate_gauge.png'))


def plot_fail_reasons(results, out):
    """Grafik V06: Analisis alasan kegagalan validasi per kelas."""
    _dark()
    cnames = list(results.keys())

    # Filter kelas yang punya fail reasons
    has_fail = {cn: results[cn]['fail_reasons']
                for cn in cnames if results[cn]['fail_reasons']}

    if not has_fail:
        print("  [SKIP] Tidak ada kegagalan validasi — semua VALID!")
        return None

    n = len(has_fail)
    cols = min(n, 2); rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(cols*9, rows*5), squeeze=False)
    fig.patch.set_facecolor(PALETTE['bg'])
    fig.suptitle('[VALIDASI]  Alasan Kegagalan per Kelas',
                 fontsize=15, fontweight='bold', color=PALETTE['text'])

    ax_list = axes.flat
    for i, (cn, reasons) in enumerate(has_fail.items()):
        ax = next(ax_list)
        sorted_r = sorted(reasons.items(), key=lambda x: -x[1])
        labels   = [r[0] for r in sorted_r]
        counts   = [r[1] for r in sorted_r]
        col_fail = [PALETTE['a3']] * len(labels)

        bars = ax.barh(labels[::-1], counts[::-1],
                       color=col_fail, edgecolor=PALETTE['border'])
        ax.set_title(f"{cn.upper()} — Top Fail Reasons",
                     fontweight='bold', color=CLASS_COLORS[list(has_fail.keys()).index(cn)])
        ax.set_xlabel('Jumlah Gambar'); ax.grid(axis='x')
        for b, c in zip(bars, counts[::-1]):
            ax.text(b.get_width()+0.5, b.get_y()+b.get_height()/2,
                    str(c), va='center', fontsize=8.5, color=PALETTE['text'])

    # Hide unused axes
    for ax in ax_list:
        ax.axis('off')

    plt.tight_layout(rect=[0,0,1,0.96])
    return savefig(fig, os.path.join(out, 'V06_fail_reasons.png'))


# ─────────────────────────────────────────────────────────────
# TEXT REPORT
# ─────────────────────────────────────────────────────────────

def save_report(results, out):
    ts = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    lines = [
        '='*68,
        '  LAPORAN VALIDASI GEOMETRIS EKSPRESI WAJAH',
        f'  Tanggal: {ts}',
        '='*68, '',
        '[ RINGKASAN VALIDASI PER KELAS ]',
        f"  {'Kelas':<12} {'Total':>8} {'Pass':>8} {'Fail':>8} {'NoFace':>8} {'PassRate':>10}",
        '  ' + '-'*58,
    ]

    total_pass = total_fail = total_nf = total_imgs = 0
    for cn, r in results.items():
        lines.append(
            f"  {cn:<12} {r['total_images']:>8} {r['n_pass']:>8} "
            f"{r['n_fail']:>8} {r['n_no_face']:>8} {r['pass_rate']:>9.1f}%"
        )
        total_imgs += r['total_images']
        total_pass += r['n_pass']
        total_fail += r['n_fail']
        total_nf   += r['n_no_face']
    total_faces = total_pass + total_fail
    overall_pr  = total_pass / total_faces * 100 if total_faces > 0 else 0
    lines += [
        '  ' + '-'*58,
        f"  {'TOTAL':<12} {total_imgs:>8} {total_pass:>8} "
        f"{total_fail:>8} {total_nf:>8} {overall_pr:>9.1f}%",
        '',
    ]

    lines += ['[ RATA-RATA FITUR GEOMETRIS PER KELAS ]',
              f"  {'Kelas':<12} {'EOR avg':>9} {'MAR':>9} {'MWR':>9} "
              f"{'Roll':>9} {'Brow':>9}",
              '  '+'-'*56]
    for cn, r in results.items():
        fs = r.get('feat_stats', {})
        def gm(k): return fs[k]['mean'] if k in fs else 0.0
        lines.append(
            f"  {cn:<12} {gm('eor_avg'):>9.4f} {gm('mar'):>9.4f} "
            f"{gm('mwr'):>9.4f} {gm('roll_angle'):>9.2f} {gm('brow_ratio'):>9.4f}"
        )

    lines += ['', '[ THRESHOLD VALIDASI ]']
    for cn, th in THRESHOLDS.items():
        lines.append(f"  {cn}:")
        for k, v in th.items():
            lines.append(f"    {k:<24}: {v}")

    lines += ['', '[ ALASAN KEGAGALAN ]']
    for cn, r in results.items():
        if r['fail_reasons']:
            lines.append(f"\n  [{cn}]")
            for reason, count in sorted(r['fail_reasons'].items(), key=lambda x: -x[1]):
                lines.append(f"    - {count:>5}x  {reason}")

    lines += ['', '='*68, '  SELESAI', '='*68]

    path = os.path.join(out, 'validation_report.txt')
    with open(path, 'w', encoding='utf-8') as f: f.write('\n'.join(lines))
    print(f"  [OK] validation_report.txt")

    # JSON
    json_data = {}
    for cn, r in results.items():
        d = {k:v for k,v in r.items() if k != 'feat_stats'}
        d['feat_means'] = {k: r['feat_stats'][k]['mean']
                           for k in r['feat_stats']} if r['feat_stats'] else {}
        json_data[cn] = d
    jpath = os.path.join(out, 'validation_results.json')
    with open(jpath, 'w', encoding='utf-8') as f:
        json.dump(json_data, f, indent=2, ensure_ascii=False)
    print(f"  [OK] validation_results.json")


# ─────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description='Validasi Geometris Ekspresi Wajah (Rule-Based)'
    )
    parser.add_argument('--dataset', default='dataset',
                        help='Folder dataset (default: dataset)')
    parser.add_argument('--output',  default='validation_results',
                        help='Folder output (default: validation_results)')
    parser.add_argument('--classes', nargs='+',
                        default=['bingung','marah','melotot','mengejek',
                                 'netral','senang','terkejut','tidur'],
                        help='Daftar kelas yang divalidasi')
    args = parser.parse_args()

    if not os.path.isdir(args.dataset):
        print(f"ERROR: Folder dataset tidak ada: {args.dataset}")
        sys.exit(1)
    os.makedirs(args.output, exist_ok=True)

    print(f"\n{'='*58}")
    print(f"  VALIDASI GEOMETRIS EKSPRESI WAJAH")
    print(f"{'='*58}")
    print(f"  Dataset: {os.path.abspath(args.dataset)}")
    print(f"  Output : {os.path.abspath(args.output)}")
    print(f"  Kelas  : {args.classes}")

    # Run validation
    print("\n[1/3] Menjalankan validasi geometris...")
    results = run_validation(args.dataset, args.classes)

    if not results:
        print("ERROR: Tidak ada hasil validasi!"); sys.exit(1)

    # Summary print
    print(f"\n{'='*58}")
    print(f"  HASIL VALIDASI GEOMETRIS")
    print(f"{'='*58}")
    total_p = total_f = 0
    for cn, r in results.items():
        bar_len = 20
        filled  = int(bar_len * r['pass_rate'] / 100)
        bar     = '#'*filled + '-'*(bar_len-filled)
        label   = 'BAIK' if r['pass_rate']>=70 else ('CUKUP' if r['pass_rate']>=40 else 'RENDAH')
        print(f"  {cn:<10} [{bar}] {r['pass_rate']:5.1f}%  ({label})")
        total_p += r['n_pass']; total_f += r['n_fail']
    total_all = total_p + total_f
    overall   = total_p / total_all * 100 if total_all > 0 else 0
    print(f"{'='*58}")
    print(f"  OVERALL PASS RATE: {overall:.1f}%  ({total_p}/{total_all})")
    print(f"{'='*58}")

    # Plots
    print("\n[2/3] Membuat grafik...")
    plot_validation_summary(results, args.output)
    plot_feature_distribution(results, args.output)
    plot_threshold_analysis(results, args.output)
    plot_feature_heatmap(results, args.output)
    plot_pass_rate_gauges(results, args.output)
    plot_fail_reasons(results, args.output)

    # Reports
    print("\n[3/3] Menyimpan laporan...")
    save_report(results, args.output)

    print(f"\n{'='*58}")
    print(f"  SELESAI! Output: {os.path.abspath(args.output)}")
    print(f"{'='*58}\n")


if __name__ == '__main__':
    main()
