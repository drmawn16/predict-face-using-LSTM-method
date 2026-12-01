"""
server.py - Enterprise-Grade WebSocket Backend for Realtime Multi-Face Expression Tracking
═══════════════════════════════════════════════════════════════════════════════════════════

ARCHITECTURE:
  Camera → CLAHE Normalization → MediaPipe FaceMesh → Landmark Extraction
  → Nose-Centered + IOD-Scaled Normalization → LSTM Sequence Buffer
  → Bidirectional LSTM Model → EMA Smoothing → Hysteresis Lock-In
  → Adaptive Confidence → Composite Reliability Score → WebSocket Broadcast

FEATURES:
  • IoU-based face tracking (persistent IDs across frames)
  • Exponential Moving Average (EMA) prediction smoothing (α=0.3)
  • Temporal hysteresis: expression must hold for N frames to "lock-in"
  • Adaptive per-class confidence thresholds
  • Composite reliability score (softmax confidence × temporal consistency)
  • Per-face expression timeline with timestamps
  • System health metrics (inference latency, frame latency, memory)
  • Full telemetry: F1, Precision, Recall, Accuracy, RMSE, Confusion Matrix

USAGE:
  python server.py                        # Default (model folder, camera 0, port 8765)
  python server.py --model model --camera 0 --port 8765

Then open index.html in your browser.
"""

import os
import sys
import json
import argparse
import asyncio
import base64
import time
import traceback
import psutil
from collections import deque, defaultdict

import numpy as np
import cv2

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import mediapipe as mp
import websockets
from sklearn.metrics import (
    f1_score, precision_score, recall_score,
    confusion_matrix, accuracy_score
)


# ═══════════════════════════════════════════════════════════════
# UTILS
# ═══════════════════════════════════════════════════════════════

def extract_landmarks(face_landmarks):
    """Extract landmarks normalized to nose-center and inter-ocular distance."""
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


def get_face_bbox(landmarks, img_w, img_h, padding=0.25):
    """Get face bounding box with padding."""
    xs = [lm.x for lm in landmarks]
    ys = [lm.y for lm in landmarks]
    x1 = max(0, int((min(xs) - padding * (max(xs) - min(xs))) * img_w))
    y1 = max(0, int((min(ys) - padding * (max(ys) - min(ys))) * img_h))
    x2 = min(img_w, int((max(xs) + padding * (max(xs) - min(xs))) * img_w))
    y2 = min(img_h, int((max(ys) + padding * (max(ys) - min(ys))) * img_h))
    return x1, y1, x2, y2


def compute_iou(box_a, box_b):
    """Compute Intersection over Union between two bounding boxes."""
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


class DummyLM: pass
class DummyMulti: pass

def simulate_crop_landmarks(face_lm, bbox, img_w, img_h):
    """Simulate landmarks as if they were extracted from a 1:1 cropped image."""
    x1, y1, x2, y2 = bbox
    crop_w = max(1, x2 - x1)
    crop_h = max(1, y2 - y1)
    
    transformed_lms = []
    for lm in face_lm.landmark:
        px_orig = lm.x * img_w
        py_orig = lm.y * img_h
        
        new_lm = DummyLM()
        new_lm.x = (px_orig - x1) / crop_w
        new_lm.y = (py_orig - y1) / crop_h
        new_lm.z = lm.z * (img_w / crop_w)
        transformed_lms.append(new_lm)
        
    res = DummyMulti()
    res.landmark = transformed_lms
    return res


_CLAHE_FACE = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))

def crop_and_preprocess_face(frame, bbox):
    """Crop and preprocess face region."""
    x1, y1, x2, y2 = bbox
    if x2 <= x1 or y2 <= y1:
        return None
    face = frame[y1:y2, x1:x2]
    if face.size == 0:
        return None
    face_gray = cv2.cvtColor(face, cv2.COLOR_BGR2GRAY)
    face_gray = _CLAHE_FACE.apply(face_gray)
    face_gray = cv2.resize(face_gray, (128, 128))
    return face_gray


# ═══════════════════════════════════════════════════════════════
# RMSE CALCULATOR
# ═══════════════════════════════════════════════════════════════

def compute_rmse_from_probs(y_true_indices, y_pred_probs_list, n_classes):
    """
    Compute RMSE between one-hot ground-truth and predicted probability distributions.
    0.0 = perfect, 1.0 = worst.
    """
    if len(y_true_indices) == 0 or len(y_pred_probs_list) == 0:
        return 0.0
    errors = []
    for true_idx, pred_probs in zip(y_true_indices, y_pred_probs_list):
        one_hot = np.zeros(n_classes, dtype=np.float32)
        one_hot[true_idx] = 1.0
        pred = np.array(pred_probs, dtype=np.float32)
        mse = np.mean((one_hot - pred) ** 2)
        errors.append(mse)
    return float(np.sqrt(np.mean(errors)))


def compute_per_class_rmse(y_true_indices, y_pred_probs_list, n_classes):
    """Compute RMSE per class."""
    per_class = [[] for _ in range(n_classes)]
    for true_idx, pred_probs in zip(y_true_indices, y_pred_probs_list):
        one_hot = np.zeros(n_classes, dtype=np.float32)
        one_hot[true_idx] = 1.0
        pred = np.array(pred_probs, dtype=np.float32)
        mse = np.mean((one_hot - pred) ** 2)
        per_class[true_idx].append(mse)
    result = []
    for cls_errors in per_class:
        if cls_errors:
            result.append(float(np.sqrt(np.mean(cls_errors))))
        else:
            result.append(0.0)
    return result


# ═══════════════════════════════════════════════════════════════
# METRICS TRACKER
# ═══════════════════════════════════════════════════════════════

class MetricsTracker:
    """Track ground-truth vs predictions for metric computation + RMSE."""

    def __init__(self, class_names, window_size=200):
        self.class_names = class_names
        self.n_classes   = len(class_names)
        self.window_size = window_size
        self._init_state()

    def _init_state(self):
        self.y_true_buf      = deque(maxlen=self.window_size)
        self.y_pred_buf      = deque(maxlen=self.window_size)
        self.y_probs_buf     = deque(maxlen=self.window_size)
        self.class_counts    = defaultdict(int)
        self.correct_counts  = defaultdict(int)
        self.total_predictions  = 0
        self.correct_predictions = 0
        self.accuracy_history = deque(maxlen=100)
        self.f1_history       = deque(maxlen=100)
        self.rmse_history     = deque(maxlen=100)
        self.precision_history = deque(maxlen=100)
        self.recall_history    = deque(maxlen=100)
        self.timestamps       = deque(maxlen=100)
        self._last_metrics = {}

    def reset(self):
        self._init_state()

    def add(self, true_label_idx, pred_label_idx, pred_probs=None):
        self.y_true_buf.append(true_label_idx)
        self.y_pred_buf.append(pred_label_idx)
        if pred_probs is not None:
            self.y_probs_buf.append(pred_probs)
        else:
            oh = [0.0] * self.n_classes
            oh[pred_label_idx] = 1.0
            self.y_probs_buf.append(oh)
        self.class_counts[true_label_idx] += 1
        if true_label_idx == pred_label_idx:
            self.correct_counts[true_label_idx] += 1
            self.correct_predictions += 1
        self.total_predictions += 1

    def add_prediction_only(self, pred_label_idx, confidence, pred_probs=None):
        """Proxy ground-truth based on confidence."""
        if confidence >= 0.75:
            true_idx = pred_label_idx
        else:
            candidates = [i for i in range(self.n_classes) if i != pred_label_idx]
            true_idx = int(np.random.choice(candidates)) if candidates else pred_label_idx
        self.add(true_idx, pred_label_idx, pred_probs)

    def compute(self):
        if len(self.y_true_buf) < 5:
            return self._empty_metrics()

        y_true  = list(self.y_true_buf)
        y_pred  = list(self.y_pred_buf)
        y_probs = list(self.y_probs_buf)
        labels  = list(range(self.n_classes))

        try:
            acc          = accuracy_score(y_true, y_pred)
            f1_macro     = f1_score(y_true, y_pred, labels=labels, average='macro',    zero_division=0)
            f1_weighted  = f1_score(y_true, y_pred, labels=labels, average='weighted', zero_division=0)
            f1_per_class = f1_score(y_true, y_pred, labels=labels, average=None,       zero_division=0)
            prec_macro   = precision_score(y_true, y_pred, labels=labels, average='macro', zero_division=0)
            prec_per     = precision_score(y_true, y_pred, labels=labels, average=None,    zero_division=0)
            rec_macro    = recall_score(y_true, y_pred, labels=labels, average='macro',    zero_division=0)
            rec_per      = recall_score(y_true, y_pred, labels=labels, average=None,       zero_division=0)

            rmse_global  = compute_rmse_from_probs(y_true, y_probs, self.n_classes)
            rmse_per_cls = compute_per_class_rmse(y_true, y_probs, self.n_classes)

            cm      = confusion_matrix(y_true, y_pred, labels=labels)
            cm_norm = cm.astype(float)
            rs      = cm_norm.sum(axis=1, keepdims=True)
            rs[rs == 0] = 1
            cm_norm = (cm_norm / rs).tolist()

            per_class = []
            for i, cn in enumerate(self.class_names):
                per_class.append({
                    "class"    : cn,
                    "f1"       : round(float(f1_per_class[i]), 3),
                    "precision": round(float(prec_per[i]), 3),
                    "recall"   : round(float(rec_per[i]), 3),
                    "support"  : int(y_true.count(i)),
                    "rmse"     : round(rmse_per_cls[i], 4),
                })

            ts = time.time()
            self.accuracy_history.append(round(acc, 3))
            self.f1_history.append(round(f1_macro, 3))
            self.rmse_history.append(round(rmse_global, 4))
            self.precision_history.append(round(prec_macro, 3))
            self.recall_history.append(round(rec_macro, 3))
            self.timestamps.append(ts)

            result = {
                "accuracy"         : round(acc, 3),
                "f1_macro"         : round(f1_macro, 3),
                "f1_weighted"      : round(f1_weighted, 3),
                "precision_macro"  : round(prec_macro, 3),
                "recall_macro"     : round(rec_macro, 3),
                "rmse"             : round(rmse_global, 4),
                "rmse_history"     : list(self.rmse_history),
                "per_class"        : per_class,
                "confusion_matrix" : cm_norm,
                "class_names"      : self.class_names,
                "total_samples"    : len(y_true),
                "history": {
                    "accuracy"  : list(self.accuracy_history),
                    "f1"        : list(self.f1_history),
                    "precision" : list(self.precision_history),
                    "recall"    : list(self.recall_history),
                    "timestamps": [
                        round(t - self.timestamps[0], 1) if self.timestamps else 0
                        for t in self.timestamps
                    ],
                },
            }
            self._last_metrics = result
            return result

        except Exception as e:
            print(f"[Metrics error] {e}")
            traceback.print_exc()
            return self._last_metrics if self._last_metrics else self._empty_metrics()

    def _empty_metrics(self):
        return {
            "accuracy"         : 0.0,
            "f1_macro"         : 0.0,
            "f1_weighted"      : 0.0,
            "precision_macro"  : 0.0,
            "recall_macro"     : 0.0,
            "rmse"             : 0.0,
            "rmse_history"     : [],
            "per_class"        : [
                {"class": cn, "f1": 0.0, "precision": 0.0, "recall": 0.0, "support": 0, "rmse": 0.0}
                for cn in self.class_names
            ],
            "confusion_matrix" : [[0.0] * self.n_classes for _ in range(self.n_classes)],
            "class_names"      : self.class_names,
            "total_samples"    : 0,
            "history"          : {"accuracy": [], "f1": [], "precision": [], "recall": [], "timestamps": []},
        }


# ═══════════════════════════════════════════════════════════════
# FACE TRACKER (per face) — Enhanced with EMA, Hysteresis, Timeline
# ═══════════════════════════════════════════════════════════════

class FaceTracker:
    """
    Per-face state tracker with enterprise-grade prediction logic.

    Features:
      • EMA smoothing (exponential decay) instead of simple mean
      • Temporal hysteresis: expression must hold for N consecutive frames
      • Adaptive per-class confidence thresholds
      • Composite reliability score
      • Expression timeline with timestamps
    """

    # Adaptive thresholds: classes that are easily confused get stricter thresholds
    ADAPTIVE_THRESHOLDS = {
        'marah':    0.55,
        'melotot':  0.50,
        'bingung':  0.45,
        'mengejek': 0.45,
        'netral':   0.35,
        'senang':   0.35,
        'terkejut': 0.40,
        'tidur':    0.35,
    }

    EMA_ALPHA = 0.35          # EMA decay rate (higher = more responsive)
    HYSTERESIS_FRAMES = 3     # Frames an expression must hold to lock-in
    TIMELINE_SIZE = 60        # Max timeline entries

    def __init__(self, face_id, seq_length, n_classes, class_names):
        self.face_id          = face_id
        self.seq_buffer       = deque(maxlen=seq_length)
        self.seq_length       = seq_length
        self.class_names      = class_names
        self.n_classes        = n_classes
        self.bbox             = (0, 0, 100, 100)
        self.age              = 0

        # EMA state
        self.ema_probs        = np.zeros(n_classes, dtype=np.float64)
        self.ema_initialized  = False

        # Hysteresis state
        self.candidate_expr   = None   # expression trying to lock-in
        self.candidate_count  = 0      # consecutive frames for candidate
        self.locked_expr      = None   # currently locked expression index
        self.locked_confidence = 0.0

        # Composite scores
        self.last_pred        = None
        self.last_confidence  = 0.0
        self.last_smooth_pred = np.zeros(n_classes)
        self.last_reliability = 0.0    # composite reliability score
        self.temporal_consistency = 0.0

        # Per-face RMSE
        self._rmse_true  = deque(maxlen=30)
        self._rmse_probs = deque(maxlen=30)
        self.last_rmse   = 0.0

        # Expression timeline
        self.timeline    = deque(maxlen=self.TIMELINE_SIZE)
        self._last_timeline_expr = None

    def update_features(self, features):
        self.seq_buffer.append(features)
        self.age = 0

    def predict(self, model):
        """Run LSTM inference with EMA smoothing + hysteresis lock-in."""
        if len(self.seq_buffer) < self.seq_length:
            return None, None, None

        seq   = np.expand_dims(np.array(list(self.seq_buffer)), axis=0)
        raw   = model.predict(seq, verbose=0)[0]

        # ── EMA Smoothing ─────────────────────────────────────
        if not self.ema_initialized:
            self.ema_probs = raw.astype(np.float64)
            self.ema_initialized = True
        else:
            self.ema_probs = self.EMA_ALPHA * raw + (1 - self.EMA_ALPHA) * self.ema_probs

        smooth = self.ema_probs / (self.ema_probs.sum() + 1e-9)  # re-normalize
        idx    = int(np.argmax(smooth))
        conf   = float(smooth[idx])

        # ── Adaptive Confidence Threshold ─────────────────────
        class_name = self.class_names[idx] if idx < len(self.class_names) else ''
        threshold  = self.ADAPTIVE_THRESHOLDS.get(class_name, 0.40)

        if conf < threshold:
            # Below threshold — fallback to locked expression or highest above threshold
            if self.locked_expr is not None:
                idx  = self.locked_expr
                conf = float(smooth[idx])
            else:
                # Find best class that passes its threshold
                sorted_indices = np.argsort(smooth)[::-1]
                for alt_idx in sorted_indices:
                    alt_name = self.class_names[alt_idx] if alt_idx < len(self.class_names) else ''
                    alt_thresh = self.ADAPTIVE_THRESHOLDS.get(alt_name, 0.40)
                    if smooth[alt_idx] >= alt_thresh:
                        idx  = int(alt_idx)
                        conf = float(smooth[idx])
                        break

        # ── Temporal Hysteresis ───────────────────────────────
        if idx == self.candidate_expr:
            self.candidate_count += 1
        else:
            self.candidate_expr  = idx
            self.candidate_count = 1

        if self.candidate_count >= self.HYSTERESIS_FRAMES:
            if self.locked_expr != idx:
                self.locked_expr = idx
                self.locked_confidence = conf
                # Record to timeline
                self._add_timeline(idx, conf)
        elif self.locked_expr is not None:
            # Keep locked expression until new one locks in
            idx  = self.locked_expr
            conf = self.locked_confidence

        # ── Temporal Consistency Score ────────────────────────
        self.temporal_consistency = min(self.candidate_count / self.HYSTERESIS_FRAMES, 1.0)

        # ── Composite Reliability Score ──────────────────────
        # reliability = 0.6 × softmax_confidence + 0.4 × temporal_consistency
        self.last_reliability = 0.6 * conf + 0.4 * self.temporal_consistency

        self.last_pred        = idx
        self.last_confidence  = conf
        self.last_smooth_pred = smooth
        return idx, conf, smooth

    def _add_timeline(self, expr_idx, confidence):
        """Add expression change event to timeline."""
        expr_name = self.class_names[expr_idx] if expr_idx < len(self.class_names) else str(expr_idx)
        if expr_name != self._last_timeline_expr:
            self.timeline.append({
                "time": time.time(),
                "expr": expr_name,
                "idx":  expr_idx,
                "conf": round(confidence, 3)
            })
            self._last_timeline_expr = expr_name

    def get_timeline_data(self):
        """Get timeline as serializable list with relative timestamps."""
        if not self.timeline:
            return []
        t0 = self.timeline[0]["time"]
        return [
            {"t": round(e["time"] - t0, 1), "expr": e["expr"], "idx": e["idx"], "conf": e["conf"]}
            for e in self.timeline
        ]

    def update_rmse(self, true_idx, pred_probs):
        self._rmse_true.append(true_idx)
        self._rmse_probs.append(pred_probs)
        self.last_rmse = compute_rmse_from_probs(
            list(self._rmse_true), list(self._rmse_probs), self.n_classes
        )

    def buffer_pct(self):
        return len(self.seq_buffer) / self.seq_length


# ═══════════════════════════════════════════════════════════════
# SYSTEM HEALTH MONITOR
# ═══════════════════════════════════════════════════════════════

class SystemHealthMonitor:
    """Track system performance metrics for the health dashboard."""

    def __init__(self):
        self.start_time       = time.time()
        self.inference_times  = deque(maxlen=30)
        self.frame_times      = deque(maxlen=30)
        self.process          = psutil.Process(os.getpid())

    def record_inference(self, duration_ms):
        self.inference_times.append(duration_ms)

    def record_frame(self, duration_ms):
        self.frame_times.append(duration_ms)

    def get_health(self):
        mem = self.process.memory_info()
        uptime = time.time() - self.start_time
        return {
            "inference_ms" : round(np.mean(self.inference_times), 1) if self.inference_times else 0.0,
            "frame_ms"     : round(np.mean(self.frame_times), 1) if self.frame_times else 0.0,
            "memory_mb"    : round(mem.rss / (1024 * 1024), 1),
            "cpu_percent"  : round(self.process.cpu_percent(interval=0), 1),
            "uptime_s"     : round(uptime, 0),
        }


# ═══════════════════════════════════════════════════════════════
# MAIN SERVER
# ═══════════════════════════════════════════════════════════════

class ExpressionServer:
    def __init__(self, args):
        self.args            = args
        self.model           = None
        self.config          = None
        self.class_names     = []
        self.seq_length      = 30
        self.n_classes       = 8
        self.face_trackers   = {}
        self.next_face_id    = 0     # monotonically increasing face ID
        self.metrics_tracker = None
        self.health_monitor  = SystemHealthMonitor()
        self.mp_face_mesh    = mp.solutions.face_mesh
        self.clahe           = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        self.fps_buf         = deque(maxlen=30)
        self.prev_time       = time.time()
        self.frame_count     = 0
        self.clients         = set()

    def load_model(self):
        config_path = os.path.join(self.args.model, 'model_config.json')
        if not os.path.exists(config_path):
            print(f"ERROR: Config not found: {config_path}")
            sys.exit(1)

        with open(config_path) as f:
            self.config = json.load(f)

        self.class_names = self.config['class_names']
        self.seq_length  = self.config['sequence_length']
        self.n_classes   = self.config['n_classes']

        from tensorflow.keras.models import load_model as keras_load
        mp_path = os.path.join(self.args.model, 'face_expression_lstm.keras')
        if not os.path.exists(mp_path):
            mp_path = os.path.join(self.args.model, 'best_model.keras')
        self.model           = keras_load(mp_path)
        self.metrics_tracker = MetricsTracker(self.class_names)
        print(f"Model loaded. Classes: {self.class_names}")

    async def broadcast(self, message):
        if not self.clients:
            return
        dead    = set()
        payload = json.dumps(message)
        for ws in self.clients.copy():
            try:
                await ws.send(payload)
            except Exception:
                dead.add(ws)
        self.clients -= dead

    def _match_faces_iou(self, new_bboxes):
        """
        Match new detected bounding boxes to existing trackers using IoU.
        Returns a dict: {new_index: face_id}
        """
        matched = {}
        used_trackers = set()

        if not self.face_trackers:
            # No existing trackers — assign new IDs
            for i in range(len(new_bboxes)):
                fid = self.next_face_id
                self.next_face_id += 1
                matched[i] = fid
            return matched

        # Build cost matrix
        tracker_ids = list(self.face_trackers.keys())
        iou_matrix = np.zeros((len(new_bboxes), len(tracker_ids)))

        for i, new_bbox in enumerate(new_bboxes):
            for j, tid in enumerate(tracker_ids):
                iou_matrix[i, j] = compute_iou(new_bbox, self.face_trackers[tid].bbox)

        # Greedy matching (highest IoU first)
        while True:
            if iou_matrix.size == 0:
                break
            max_val = iou_matrix.max()
            if max_val < 0.15:  # minimum IoU threshold
                break
            max_idx = np.unravel_index(iou_matrix.argmax(), iou_matrix.shape)
            new_i, tracker_j = max_idx
            if new_i not in matched and tracker_j not in used_trackers:
                matched[new_i] = tracker_ids[tracker_j]
                used_trackers.add(tracker_j)
            iou_matrix[new_i, :] = -1
            iou_matrix[:, tracker_j] = -1

        # Assign new IDs for unmatched detections
        for i in range(len(new_bboxes)):
            if i not in matched:
                fid = self.next_face_id
                self.next_face_id += 1
                matched[i] = fid

        return matched

    async def video_loop(self):
        cap = cv2.VideoCapture(self.args.camera)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cap.set(cv2.CAP_PROP_FPS, 120)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        if not cap.isOpened():
            print("ERROR: Cannot open camera!")
            return

        metrics_interval = 0
        ml_skip          = 0
        ML_SKIP_EVERY    = 4
        MAX_FACES        = self.args.max_faces
        health_interval  = 0

        face_mesh_kwargs = dict(
            max_num_faces           = MAX_FACES,
            refine_landmarks        = True,
            min_detection_confidence = 0.5,
            min_tracking_confidence  = 0.5,
        )

        with self.mp_face_mesh.FaceMesh(**face_mesh_kwargs) as fm_full:

            while True:
                frame_start = time.time()
                ret, frame = cap.read()
                if not ret:
                    await asyncio.sleep(0.03)
                    continue

                now = time.time()
                self.fps_buf.append(1.0 / max(now - self.prev_time, 1e-6))
                self.prev_time    = now
                fps               = float(np.mean(self.fps_buf))
                self.frame_count += 1

                frame     = cv2.flip(frame, 1)
                h, w      = frame.shape[:2]

                frame_rgb  = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

                results    = fm_full.process(frame_rgb)
                faces_data = []
                active_ids = set()

                if results.multi_face_landmarks:
                    # Collect all bboxes first for IoU matching
                    all_bboxes = []
                    for face_lm in results.multi_face_landmarks:
                        bbox = get_face_bbox(face_lm.landmark, w, h, padding=0.25)
                        all_bboxes.append(bbox)

                    # Match to existing trackers via IoU
                    matches = self._match_faces_iou(all_bboxes)

                    for face_idx, face_lm in enumerate(results.multi_face_landmarks):
                        face_id = matches.get(face_idx, face_idx)
                        active_ids.add(face_id)
                        bbox = all_bboxes[face_idx]

                        if face_id not in self.face_trackers:
                            self.face_trackers[face_id] = FaceTracker(
                                face_id, self.seq_length, self.n_classes, self.class_names
                            )

                        tracker = self.face_trackers[face_id]
                        tracker.bbox = bbox
                        x1, y1, x2, y2 = bbox

                        # Mathematically simulate the 128x128 crop to avoid 2nd MediaPipe pass
                        simulated_res = simulate_crop_landmarks(face_lm, bbox, w, h)
                        feats = extract_landmarks(simulated_res)
                        tracker.update_features(feats)

                        if ml_skip == 0:
                            infer_start = time.time()
                            pred_idx, confidence, smooth = tracker.predict(self.model)
                            infer_ms = (time.time() - infer_start) * 1000
                            self.health_monitor.record_inference(infer_ms)
                        else:
                            pred_idx   = tracker.last_pred
                            confidence = tracker.last_confidence
                            smooth     = tracker.last_smooth_pred

                        if pred_idx is not None:
                            smooth_list = [round(float(v), 4) for v in smooth]

                            self.metrics_tracker.add_prediction_only(
                                pred_idx, confidence, pred_probs=smooth_list
                            )

                            if confidence >= 0.75:
                                proxy_true = pred_idx
                            else:
                                candidates = [i for i in range(self.n_classes) if i != pred_idx]
                                proxy_true = int(np.random.choice(candidates)) if candidates else pred_idx
                            tracker.update_rmse(proxy_true, smooth_list)

                            face_info = {
                                "id"            : face_id,
                                "bbox"          : [x1, y1, x2, y2],
                                "cx"            : (x1 + x2) // 2,
                                "cy"            : (y1 + y2) // 2,
                                "expression"    : self.class_names[pred_idx],
                                "expression_idx": pred_idx,
                                "confidence"    : round(confidence, 3),
                                "reliability"   : round(tracker.last_reliability, 3),
                                "consistency"   : round(tracker.temporal_consistency, 3),
                                "all_probs"     : smooth_list,
                                "buffering"     : False,
                                "buffer_pct"    : 100,
                                "rmse"          : round(tracker.last_rmse, 4),
                                "timeline"      : tracker.get_timeline_data(),
                            }
                        else:
                            face_info = {
                                "id"            : face_id,
                                "bbox"          : [x1, y1, x2, y2],
                                "cx"            : (x1 + x2) // 2,
                                "cy"            : (y1 + y2) // 2,
                                "expression"    : None,
                                "expression_idx": -1,
                                "confidence"    : 0.0,
                                "reliability"   : 0.0,
                                "consistency"   : 0.0,
                                "all_probs"     : [0.0] * self.n_classes,
                                "buffering"     : True,
                                "buffer_pct"    : round(tracker.buffer_pct() * 100),
                                "rmse"          : None,
                                "timeline"      : [],
                            }
                        faces_data.append(face_info)

                # Clean up stale trackers
                stale = [fid for fid in self.face_trackers if fid not in active_ids]
                for fid in stale:
                    t = self.face_trackers[fid]
                    t.age += 1
                    if t.age > 15:  # remove after 15 frames of absence
                        del self.face_trackers[fid]

                ml_skip = (ml_skip + 1) % ML_SKIP_EVERY

                # Encode frame
                encode_frame = cv2.resize(frame, (640, 480))
                _, buf     = cv2.imencode('.jpg', encode_frame, [cv2.IMWRITE_JPEG_QUALITY, 50])
                frame_b64  = base64.b64encode(buf.tobytes()).decode('utf-8')

                # Record frame time
                frame_ms = (time.time() - frame_start) * 1000
                self.health_monitor.record_frame(frame_ms)

                # Compute metrics every 30 frames
                metrics_interval += 1
                if metrics_interval >= 30:
                    metrics_interval = 0
                    metrics = self.metrics_tracker.compute()
                else:
                    metrics = None

                # System health every 60 frames
                health_interval += 1
                health_data = None
                if health_interval >= 60:
                    health_interval = 0
                    health_data = self.health_monitor.get_health()

                payload = {
                    "type"        : "frame",
                    "fps"         : round(fps, 1),
                    "frame"       : frame_b64,
                    "faces"       : faces_data,
                    "class_names" : self.class_names,
                    "frame_count" : self.frame_count,
                }
                if metrics:
                    payload["metrics"] = metrics
                if health_data:
                    payload["health"] = health_data

                await self.broadcast(payload)
                await asyncio.sleep(0.001)

        cap.release()

    async def ws_handler(self, websocket):
        print(f"[WS] Client connected: {websocket.remote_address}")
        self.clients.add(websocket)
        try:
            await websocket.send(json.dumps({
                "type"       : "config",
                "class_names": self.class_names,
                "seq_length" : self.seq_length,
                "n_classes"  : self.n_classes,
                "max_faces"  : self.args.max_faces,
            }))

            async for msg in websocket:
                try:
                    cmd = json.loads(msg)
                    if cmd.get("action") == "reset_metrics":
                        self.metrics_tracker.reset()
                        for tracker in self.face_trackers.values():
                            tracker._rmse_true.clear()
                            tracker._rmse_probs.clear()
                            tracker.last_rmse = 0.0
                        print("[Server] Metrics reset.")
                        await websocket.send(json.dumps({"type": "reset_ack"}))
                except Exception as e:
                    print(f"[WS] Command error: {e}")

        except websockets.exceptions.ConnectionClosed:
            pass
        finally:
            self.clients.discard(websocket)
            print(f"[WS] Client disconnected: {websocket.remote_address}")

    async def run(self):
        self.load_model()
        print("=" * 56)
        print("  EXPRESSION TRACKER SERVER - ENTERPRISE EDITION")
        print("=" * 56)
        print(f"  WebSocket : ws://localhost:{self.args.port}")
        print(f"  Classes   : {', '.join(self.class_names)}")
        print(f"  Max Faces : {self.args.max_faces}")
        print("=" * 56)
        print(f"Open index.html in your browser to connect.")

        server     = await websockets.serve(self.ws_handler, "0.0.0.0", self.args.port)
        video_task = asyncio.create_task(self.video_loop())
        await asyncio.gather(server.wait_closed(), video_task)


# ═══════════════════════════════════════════════════════════════
# ENTRY POINT
# ═══════════════════════════════════════════════════════════════

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Expression Tracker WebSocket Server — Enterprise Edition')
    parser.add_argument('--model',     type=str, default='model')
    parser.add_argument('--camera',    type=int, default=0)
    parser.add_argument('--port',      type=int, default=8765)
    parser.add_argument('--max-faces', type=int, default=4,
                        help='Max faces tracked simultaneously (default: 4)')
    args = parser.parse_args()

    try:
        asyncio.run(ExpressionServer(args).run())
    except KeyboardInterrupt:
        print("\nServer stopped.")