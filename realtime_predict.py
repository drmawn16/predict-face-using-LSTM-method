"""
realtime_predict.py - Realtime LSTM Facial Expression Tracker (EXPERT EDITION)
Fitur: Multi-Face, Soundboard, Metrics Auto-Generate (.png), Excel Error Log + RMSE

CARA PAKAI:
  python realtime_predict.py                        # Default setting
  python realtime_predict.py --model model           # Custom folder model
  python realtime_predict.py --camera 0              # Kamera lain
"""

import os
import sys
import json
import argparse
import numpy as np
import cv2
from collections import deque
import math
import time
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
os.environ['PYGAME_HIDE_SUPPORT_PROMPT'] = "hide"

import mediapipe as mp
import pygame

# =========================================================
# FUNGSI-FUNGSI DRAWING HUD (INTERFACE UTAMA)
# =========================================================

def extract_landmarks_realtime(face_landmarks):
    landmarks = face_landmarks.landmark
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

def draw_corner_bracket(img, x1, y1, x2, y2, color, thickness=2, length_ratio=0.18):
    w, h = x2 - x1, y2 - y1
    lx, ly = int(w * length_ratio), int(h * length_ratio)
    pts = [
        ((x1, y1 + ly), (x1, y1), (x1 + lx, y1)),
        ((x2 - lx, y1), (x2, y1), (x2, y1 + ly)),
        ((x1, y2 - ly), (x1, y2), (x1 + lx, y2)),
        ((x2 - lx, y2), (x2, y2), (x2, y2 - ly)),
    ]
    for p1, corner, p2 in pts:
        cv2.line(img, p1, corner, color, thickness, cv2.LINE_AA)
        cv2.line(img, corner, p2, color, thickness, cv2.LINE_AA)

def draw_scan_line(img, x1, y1, x2, y2, color, t):
    period = 1.5
    progress = (t % period) / period
    scan_x = int(x1 + (x2 - x1) * progress)
    alpha_scan = max(0, 1.0 - abs(progress - 0.5) * 3)
    scan_color = tuple(int(c * alpha_scan) for c in color)
    cv2.line(img, (scan_x, y1), (scan_x, y2), scan_color, 1, cv2.LINE_AA)

def draw_dashed_rect(img, x1, y1, x2, y2, color, gap=8, seg=6):
    pts = []
    for x in range(x1, x2, gap + seg): pts.append(((x, y1), (min(x + seg, x2), y1)))
    for x in range(x1, x2, gap + seg): pts.append(((x, y2), (min(x + seg, x2), y2)))
    for y in range(y1, y2, gap + seg): pts.append(((x1, y), (x1, min(y + seg, y2))))
    for y in range(y1, y2, gap + seg): pts.append(((x2, y), (x2, min(y + seg, y2))))
    for p1, p2 in pts: cv2.line(img, p1, p2, color, 1, cv2.LINE_AA)

def draw_hex_marker(img, cx, cy, r, color, thickness=1):
    pts = []
    for i in range(6):
        angle = math.radians(60 * i - 30)
        pts.append((int(cx + r * math.cos(angle)), int(cy + r * math.sin(angle))))
    for i in range(6): cv2.line(img, pts[i], pts[(i + 1) % 6], color, thickness, cv2.LINE_AA)

def draw_rounded_rect(img, x1, y1, x2, y2, color, radius=8, thickness=-1, alpha=0.75):
    overlay = img.copy()
    cv2.rectangle(overlay, (x1 + radius, y1), (x2 - radius, y2), color, -1)
    cv2.rectangle(overlay, (x1, y1 + radius), (x2, y2 - radius), color, -1)
    cv2.ellipse(overlay, (x1 + radius, y1 + radius), (radius, radius), 180, 0, 90, color, -1)
    cv2.ellipse(overlay, (x2 - radius, y1 + radius), (radius, radius), 270, 0, 90, color, -1)
    cv2.ellipse(overlay, (x1 + radius, y2 - radius), (radius, radius), 90, 0, 90, color, -1)
    cv2.ellipse(overlay, (x2 - radius, y2 - radius), (radius, radius), 0, 0, 90, color, -1)
    cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0, img)

def draw_glow_text(img, text, pos, font, scale, color, thickness=1, glow_spread=2):
    glow_color = tuple(min(255, int(c * 0.4)) for c in color)
    for d in range(glow_spread, 0, -1):
        cv2.putText(img, text, (pos[0] - d, pos[1] - d), font, scale, glow_color, thickness + d, cv2.LINE_AA)
        cv2.putText(img, text, (pos[0] + d, pos[1] + d), font, scale, glow_color, thickness + d, cv2.LINE_AA)
    cv2.putText(img, text, pos, font, scale, color, thickness, cv2.LINE_AA)

def draw_animated_ring(img, cx, cy, radius, color, t, thickness=2):
    angle = int((t * 180) % 360)
    cv2.ellipse(img, (cx, cy), (radius, radius), angle, 0, 220, color, thickness, cv2.LINE_AA)
    cv2.ellipse(img, (cx, cy), (radius, radius), angle + 180, 0, 80, tuple(c // 3 for c in color), 1, cv2.LINE_AA)

def draw_confidence_bar_panel(img, x, y, w_panel, class_names, smooth_pred, class_colors, active_idx, face_id):
    bar_h = 22
    padding = 10
    total_h = len(class_names) * (bar_h + 6) + padding * 2 + 20
    draw_rounded_rect(img, x, y, x + w_panel, y + total_h, (8, 12, 20), radius=6, alpha=0.82)
    
    cv2.putText(img, f"TGT_{face_id} CONFIDENCE", (x + padding, y + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (80, 200, 255), 1, cv2.LINE_AA)
    cv2.line(img, (x + padding, y + 20), (x + w_panel - padding, y + 20), (40, 80, 120), 1)

    by = y + padding + 24
    for i, (cn, conf) in enumerate(zip(class_names, smooth_pred)):
        c = class_colors.get(cn, (180, 180, 180))
        is_active = (i == active_idx)
        if is_active:
            draw_rounded_rect(img, x + 6, by - 4, x + w_panel - 6, by + bar_h - 2, (20, 40, 70), radius=4, alpha=0.9)

        name_color = c if is_active else (120, 130, 150)
        cv2.putText(img, cn.upper()[:5], (x + padding, by + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.36, name_color, 1, cv2.LINE_AA)

        bar_x, bar_w_max = x + 58, w_panel - 58 - padding - 30
        cv2.rectangle(img, (bar_x, by + 4), (bar_x + bar_w_max, by + 14), (20, 30, 45), -1)
        
        bw = int(conf * bar_w_max)
        if bw > 0:
            bar_fill_color = c if is_active else tuple(c_v // 2 for c_v in c)
            cv2.rectangle(img, (bar_x, by + 4), (bar_x + bw, by + 14), bar_fill_color, -1)

        pct_color = c if is_active else (80, 90, 110)
        cv2.putText(img, f"{conf*100:.0f}%", (bar_x + bar_w_max + 3, by + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.33, pct_color, 1, cv2.LINE_AA)
        by += bar_h + 6

def draw_top_bar(img, w, h, t):
    overlay = img.copy()
    cv2.rectangle(overlay, (0, 0), (w, 32), (5, 8, 16), -1)
    cv2.addWeighted(overlay, 0.88, img, 0.12, 0, img)
    cv2.line(img, (0, 32), (w, 32), (20, 80, 160), 1)

    pts = np.array([[0, 0], [160, 0], [140, 32], [0, 32]], np.int32)
    ov2 = img.copy()
    cv2.fillPoly(ov2, [pts], (10, 30, 60))
    cv2.addWeighted(ov2, 0.7, img, 0.3, 0, img)

    draw_glow_text(img, "EXPERT VISION NODE", (12, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 230, 180), 1, glow_spread=1)

    pulse = int(127 + 127 * math.sin(t * 3))
    pulse_color = (0, pulse, 80)
    cv2.circle(img, (w - 130, 16), 5, pulse_color, -1, cv2.LINE_AA)
    cv2.putText(img, "SYSTEM: ONLINE", (w - 120, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (200, 220, 100), 1, cv2.LINE_AA)

def draw_bottom_bar(img, w, h, fps, tracked_faces):
    overlay = img.copy()
    cv2.rectangle(overlay, (0, h - 30), (w, h), (5, 8, 16), -1)
    cv2.addWeighted(overlay, 0.88, img, 0.12, 0, img)
    cv2.line(img, (0, h - 30), (w, h - 30), (20, 80, 160), 1)

    cv2.putText(img, f"[ ESC ] ABORT  |  TRACKING {tracked_faces} TARGETS", (10, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (80, 100, 160), 1, cv2.LINE_AA)
    fps_color = (0, 230, 100) if fps > 20 else (0, 80, 255)
    cv2.putText(img, f"FPS: {fps:.0f}", (w - 80, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.38, fps_color, 1, cv2.LINE_AA)

def draw_crosshair(img, cx, cy, color, size=12, gap=4, thickness=1):
    cv2.line(img, (cx - size, cy), (cx - gap, cy), color, thickness, cv2.LINE_AA)
    cv2.line(img, (cx + gap, cy), (cx + size, cy), color, thickness, cv2.LINE_AA)
    cv2.line(img, (cx, cy - size), (cx, cy - gap), color, thickness, cv2.LINE_AA)
    cv2.line(img, (cx, cy + gap), (cx, cy + size), color, thickness, cv2.LINE_AA)
    cv2.circle(img, (cx, cy), 2, color, -1, cv2.LINE_AA)


# =========================================================
# KELAS MANAGERS & TRACKERS
# =========================================================

class SoundManager:
    def __init__(self, class_names):
        pygame.mixer.init()
        self.channel = pygame.mixer.Channel(0) 
        self.sounds = {}
        self.last_expression = ""
        
        for cn in class_names:
            path = os.path.join('sounds', f'{cn}.wav')
            if os.path.exists(path):
                try:
                    self.sounds[cn] = pygame.mixer.Sound(path)
                except pygame.error as e:
                    print(f"[ERROR AUDIO] Gagal membaca {path} (Pastikan WAV asli): {e}")
            else:
                print(f"[WARNING] File audio tidak ditemukan: {path}")

    def play(self, expression, confidence):
        if expression != self.last_expression and confidence > 0.65:
            if expression in self.sounds:
                self.channel.stop() 
                self.channel.play(self.sounds[expression])
            self.last_expression = expression

    def reset(self):
        self.channel.stop()
        self.last_expression = ""

class FaceTracker:
    def __init__(self, face_id, seq_length):
        self.face_id = face_id
        self.seq_buffer = deque(maxlen=seq_length)
        self.pred_buffer = deque(maxlen=5)
        self.centroid = (0, 0)
        self.missed_frames = 0
        self.last_class_name = None
        self.last_confidence = 0.0

# =========================================================
# DATA ANALYSIS & REPORT GENERATION METHOD
# =========================================================

def generate_report(log_data, class_names):
    """Menghitung metrik stabilitas sistem (F1-score, Precision, Recall, RMSE) ke PNG & Excel."""
    if not log_data:
        print("\n[INFO] Tidak ada data log yang terekam untuk dianalisis.")
        return

    print("\n[PROCESSING] Mengompilasi matriks telemetri dan menghitung deviasi...")
    df = pd.DataFrame(log_data)
    
    # Ekstrak proxy evaluasi stabilitas
    y_true = df['Smoothed_Prediction'].tolist()
    y_pred = df['Raw_Prediction'].tolist()
    
    # Hitung classification metrics via scikit-learn
    report_dict = classification_report(y_true, y_pred, output_dict=True, zero_division=0)
    
    # 1. GENERATE GRAPH (evaluation_metrics.png)
    classes_found = [c for c in class_names if c in report_dict]
    if classes_found:
        precisions = [report_dict[c]['precision'] for c in classes_found]
        recalls = [report_dict[c]['recall'] for c in classes_found]
        f1_scores = [report_dict[c]['f1-score'] for c in classes_found]

        x = np.arange(len(classes_found))
        width = 0.25

        fig, ax = plt.subplots(figsize=(11, 6))
        fig.patch.set_facecolor('#0a0f1c')
        ax.set_facecolor('#111827')

        ax.bar(x - width, precisions, width, label='Precision', color='#00e5ff')
        ax.bar(x, recalls, width, label='Recall', color='#b388ff')
        ax.bar(x + width, f1_scores, width, label='F1-Score', color='#00e676')

        ax.set_ylabel('Score (0.0 - 1.0)', color='#9ca3af', fontname='Courier New', fontsize=11)
        ax.set_title('FACIAL EXPRESSION MODEL STABILITY METRICS', color='white', fontname='Courier New', fontsize=14, fontweight='bold', pad=20)
        ax.set_xticks(x)
        ax.set_xticklabels([c.upper() for c in classes_found], color='#e5e7eb', fontname='Courier New', fontsize=10)
        ax.tick_params(colors='#9ca3af')
        ax.legend(facecolor='#0a0f1c', edgecolor='#1f2937', labelcolor='white')
        ax.grid(color='#1f2937', linestyle='--', linewidth=0.5, axis='y')
        
        # Tambahkan ringkasan global di sudut kiri grafik
        avg_rmse = df['RMSE'].mean()
        global_acc = report_dict['accuracy']
        metrics_text = f"Global Accuracy : {global_acc*100:.1f}%\nAvg Frame RMSE  : {avg_rmse:.4f}"
        
        ax.text(0.02, 0.05, metrics_text, transform=ax.transAxes, color='white', 
                bbox=dict(facecolor='#0a0f1c', edgecolor='#00e5ff', boxstyle='round,pad=0.5'),
                fontname='Courier New', fontsize=9)

        plt.tight_layout()
        plt.savefig('evaluation_metrics.png', facecolor=fig.get_facecolor(), dpi=150)
        plt.close()
        print(">> Grafik metrik stabilitas berhasil disimpan: evaluation_metrics.png")

    # 2. GENERATE EXCEL REPORT (session_evaluation_report.xlsx)
    try:
        with pd.ExcelWriter('session_evaluation_report.xlsx', engine='openpyxl') as writer:
            # Sheet 1: Ringkasan Metrik Utama
            global_metrics = {
                "Global Performance Metric": ["Accuracy Stability", "Macro Precision", "Macro Recall", "Macro F1-Score", "Weighted F1-Score", "Average Session RMSE Volatility"],
                "Value Score": [
                    report_dict['accuracy'],
                    report_dict['macro avg']['precision'],
                    report_dict['macro avg']['recall'],
                    report_dict['macro avg']['f1-score'],
                    report_dict['weighted avg']['f1-score'],
                    df['RMSE'].mean()
                ]
            }
            summary_df = pd.DataFrame(global_metrics)
            summary_df.to_excel(writer, sheet_name='Global Summary', index=False)

            # Sheet 2: Per-Class Performance
            per_class_data = []
            for c in classes_found:
                per_class_data.append({
                    "Class Target": c.upper(),
                    "Precision Score": report_dict[c]['precision'],
                    "Recall Score": report_dict[c]['recall'],
                    "F1-Score Metric": report_dict[c]['f1-score'],
                    "Support (Total Frames)": report_dict[c]['support']
                })
            per_class_df = pd.DataFrame(per_class_data)
            per_class_df.to_excel(writer, sheet_name='Per-Class Metrics', index=False)

            # Sheet 3: Log Detail Error & Fluktuasi Per Frame
            df.to_excel(writer, sheet_name='Detailed Error & Volatility Log', index=False)

        print(">> Laporan analisis data Excel berhasil disimpan: session_evaluation_report.xlsx")
    except Exception as e:
        print(f"[ERROR EXCEL] Gagal menulis laporan Excel: {e}")


# =========================================================
# MAIN EXECUTION ENGINE
# =========================================================

def main(args):
    config_path = os.path.join(args.model, 'model_config.json')
    if not os.path.exists(config_path):
        print(f"ERROR: Config tidak ditemukan: {config_path}")
        sys.exit(1)

    with open(config_path, 'r') as f: config = json.load(f)

    class_names = config['class_names']
    seq_length  = config['sequence_length']
    
    from tensorflow.keras.models import load_model
    model_path = os.path.join(args.model, 'face_expression_lstm.keras')
    if not os.path.exists(model_path): model_path = os.path.join(args.model, 'best_model.keras')
    model = load_model(model_path)
    
    cap = cv2.VideoCapture(args.camera)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))

    CLASS_COLORS = {
        'bingung': (0, 220, 255), 'melotot': (60, 80, 255), 'senang': (50, 255, 160),
        'mengejek': (200, 80, 255), 'terkejut': (0, 200, 255), 'tidur': (160, 160, 200),
        'netral': (200, 210, 230), 'marah': (40, 60, 255),
    }

    mp_face_mesh = mp.solutions.face_mesh
    fps_counter = deque(maxlen=30)
    prev_time = time.time()

    sound_manager = SoundManager(class_names)
    
    MAX_FACES = 3
    trackers = {} 
    next_face_id = 1
    session_log = [] # Wadah penampung data untuk analisis metrik

    with mp_face_mesh.FaceMesh(max_num_faces=MAX_FACES, refine_landmarks=True, min_detection_confidence=0.5, min_tracking_confidence=0.5) as face_mesh, \
         mp_face_mesh.FaceMesh(max_num_faces=1, refine_landmarks=True, min_detection_confidence=0.5, min_tracking_confidence=0.5) as face_mesh_crop:

        print("\n=== ENGINE SYSTEM ACTIVE ===")
        print("Arahkan kamera ke wajah. Tekan [ESC] untuk menghentikan dan mengompilasi laporan metrik.\n")

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret: break

            now = time.time()
            fps_counter.append(1.0 / max(now - prev_time, 1e-6))
            prev_time = now
            fps = np.mean(fps_counter)

            frame = cv2.flip(frame, 1)
            h, w = frame.shape[:2]

            lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
            l, a, b = cv2.split(lab)
            l_clahe = clahe.apply(l)
            frame_norm = cv2.cvtColor(cv2.merge([l_clahe, a, b]), cv2.COLOR_LAB2BGR)
            frame_rgb = cv2.cvtColor(frame_norm, cv2.COLOR_BGR2RGB)

            results = face_mesh.process(frame_rgb)
            display = frame_norm.copy()

            # Vignette HUD Shader Effect
            vignette = np.zeros((h, w), dtype=np.float32)
            Y, X = np.ogrid[:h, :w]
            dist = np.sqrt((X - w//2)**2 + (Y - h//2)**2)
            vignette = 1.0 - np.clip(dist / np.sqrt((w//2)**2 + (h//2)**2) * 1.2, 0, 0.55)
            display = np.clip(display.astype(np.float32) * np.stack([vignette]*3, axis=2), 0, 255).astype(np.uint8)

            current_tracked_ids = []

            if results.multi_face_landmarks:
                current_faces = []
                from utils import get_face_bbox
                from preprocessor import crop_and_preprocess_face

                for lm in results.multi_face_landmarks:
                    bbox = get_face_bbox(lm.landmark, w, h, padding=0.25)
                    cx, cy = (bbox[0] + bbox[2]) // 2, (bbox[1] + bbox[3]) // 2
                    current_faces.append({"bbox": bbox, "centroid": (cx, cy), "lm": lm})

                for face in current_faces:
                    cx, cy = face["centroid"]
                    best_match_id = None
                    min_dist = 100 

                    for t_id, tracker in trackers.items():
                        tcx, tcy = tracker.centroid
                        dist = math.hypot(cx - tcx, cy - tcy)
                        if dist < min_dist and t_id not in current_tracked_ids:
                            min_dist = dist
                            best_match_id = t_id

                    if best_match_id is None:
                        best_match_id = next_face_id
                        trackers[best_match_id] = FaceTracker(best_match_id, seq_length)
                        next_face_id += 1

                    current_tracked_ids.append(best_match_id)
                    tracker = trackers[best_match_id]
                    tracker.centroid = (cx, cy)
                    tracker.missed_frames = 0
                    
                    x1, y1, x2, y2 = face["bbox"]

                    face_gray = crop_and_preprocess_face(frame_norm, face["bbox"])
                    if face_gray is not None:
                        face_bgr = cv2.cvtColor(face_gray, cv2.COLOR_GRAY2BGR)
                        res_crop = face_mesh_crop.process(cv2.cvtColor(cv2.resize(face_bgr, (128, 128)), cv2.COLOR_BGR2RGB))
                        if res_crop.multi_face_landmarks:
                            features = extract_landmarks_realtime(res_crop.multi_face_landmarks[0])
                            tracker.seq_buffer.append(features)
                        else: tracker.seq_buffer.clear()
                    else: tracker.seq_buffer.clear()

                    if len(tracker.seq_buffer) >= seq_length:
                        seq = np.expand_dims(np.array(list(tracker.seq_buffer)), axis=0)
                        raw_pred_array = model.predict(seq, verbose=0)[0]
                        raw_class_idx = np.argmax(raw_pred_array)
                        raw_class_name = class_names[raw_class_idx]

                        tracker.pred_buffer.append(raw_pred_array)
                        smooth_pred = np.mean(tracker.pred_buffer, axis=0)
                        
                        class_idx = np.argmax(smooth_pred)
                        confidence = smooth_pred[class_idx]
                        class_name = class_names[class_idx]

                        tracker.last_class_name = class_name
                        tracker.last_confidence = confidence

                        # ---- KALKULASI METODE RMSE PER-FRAME ----
                        # Menghitung Root Mean Squared Error dari probabilitas
                        rmse_val = math.sqrt(np.mean((raw_pred_array - smooth_pred) ** 2))

                        # Log data telemetri komprehensif ke database session
                        session_log.append({
                            "Timestamp": time.strftime("%H:%M:%S"),
                            "Face_ID": best_match_id,
                            "Raw_Prediction": raw_class_name,
                            "Smoothed_Prediction": class_name,
                            "Confidence": float(confidence),
                            "RMSE": float(rmse_val)
                        })

                        if best_match_id == min(current_tracked_ids):
                            sound_manager.play(class_name, confidence)

                        # Render HUD Graphics
                        color = CLASS_COLORS.get(class_name, (0, 230, 200))
                        inner_overlay = display.copy()
                        cv2.rectangle(inner_overlay, (x1, y1), (x2, y2), tuple(c // 6 for c in color), -1)
                        cv2.addWeighted(inner_overlay, 0.18, display, 0.82, 0, display)
                        draw_dashed_rect(display, x1, y1, x2, y2, tuple(c // 2 for c in color), gap=10, seg=5)
                        draw_corner_bracket(display, x1, y1, x2, y2, color, thickness=2, length_ratio=0.15)
                        draw_scan_line(display, x1, y1, x2, y2, color, now)
                        draw_crosshair(display, cx, cy, color, size=14, gap=5)
                        draw_animated_ring(display, x2 + 18, y1 - 18, 12, color, now, thickness=2)

                        # Teks Labeling HUD
                        total_lbl_w = 120
                        lx1, ly1 = x1, max(0, y1 - 35)
                        draw_rounded_rect(display, lx1, ly1, lx1 + total_lbl_w, y1 - 2, (6, 10, 22), radius=5, alpha=0.88)
                        cv2.rectangle(display, (lx1, ly1), (lx1 + 3, y1 - 2), color, -1)
                        draw_glow_text(display, f"TGT_{best_match_id} {class_name.upper()}", (lx1 + 10, y1 - 18), cv2.FONT_HERSHEY_DUPLEX, 0.45, (230, 240, 255), 1, glow_spread=1)
                        draw_glow_text(display, f"{confidence*100:.1f}% | R:{rmse_val:.3f}", (lx1 + 10, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.35, color, 1, glow_spread=1)

                        panel_y = max(35, y1)
                        panel_x = x2 + 15 if (x2 + 180 < w) else x1 - 180
                        draw_confidence_bar_panel(display, panel_x, panel_y, 160, class_names, smooth_pred, CLASS_COLORS, class_idx, best_match_id)

                    else:
                        pct = int((len(tracker.seq_buffer) / seq_length) * 100)
                        draw_dashed_rect(display, x1, y1, x2, y2, (0, 230, 200), gap=8, seg=6)
                        draw_animated_ring(display, cx, cy, 22, (0, 230, 200), now, thickness=2)
                        draw_glow_text(display, f"BUF {pct}%", (cx - 20, cy + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 230, 200), 1, glow_spread=1)

            ids_to_delete = []
            for t_id, tracker in trackers.items():
                if t_id not in current_tracked_ids:
                    tracker.missed_frames += 1
                    if tracker.missed_frames > 15: ids_to_delete.append(t_id)
            for t_id in ids_to_delete: del trackers[t_id]
            
            if not current_tracked_ids: sound_manager.reset()

            draw_top_bar(display, w, h, now)
            draw_bottom_bar(display, w, h, fps, len(current_tracked_ids))

            cv2.imshow('Ekspresi Wajah - Realtime', display)
            if cv2.waitKey(1) & 0xFF == 27: break

    cap.release()
    cv2.destroyAllWindows()
    
    # Trigger analisis kompilasi data pasca penutupan aplikasi
    generate_report(session_log, class_names)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=str, default='model')
    parser.add_argument('--camera', type=int, default=0)
    args = parser.parse_args()
    main(args)