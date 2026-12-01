"""
utils.py - Helper functions: landmark indices & ratio calculators
"""

import numpy as np
import cv2

# ============================================================
# MediaPipe FaceMesh landmark indices (468 points)
# ============================================================

# Mata kiri (dari sudut pandang kamera = kanan wajah)
LEFT_EYE_TOP    = [386, 387, 388, 390, 373, 374]
LEFT_EYE_BOTTOM = [374, 380, 381, 382, 384, 385]
LEFT_EYE_LEFT   = 362
LEFT_EYE_RIGHT  = 263
LEFT_EYE_CENTER = [386, 374]  # vertikal

# Mata kanan (dari sudut pandang kamera = kiri wajah)
RIGHT_EYE_TOP    = [159, 160, 161, 163, 144, 145]
RIGHT_EYE_BOTTOM = [144, 153, 154, 155, 157, 158]
RIGHT_EYE_LEFT   = 133
RIGHT_EYE_RIGHT  = 33
RIGHT_EYE_CENTER = [159, 145]  # vertikal

# Simplified eye opening (4 point model)
# Left eye
L_EYE_TOP_PT    = 386
L_EYE_BOTTOM_PT = 374
L_EYE_LEFT_PT   = 362
L_EYE_RIGHT_PT  = 263

# Right eye
R_EYE_TOP_PT    = 159
R_EYE_BOTTOM_PT = 145
R_EYE_LEFT_PT   = 133
R_EYE_RIGHT_PT  = 33

# Mulut
MOUTH_TOP    = 13    # bibir atas tengah
MOUTH_BOTTOM = 14    # bibir bawah tengah
MOUTH_LEFT   = 78    # sudut kiri
MOUTH_RIGHT  = 308   # sudut kanan
MOUTH_TOP_2  = 0     # titik tertinggi bibir atas
MOUTH_BOT_2  = 17    # titik terbawah bibir bawah

# Alis kiri (kiri kamera = kanan wajah)
LEFT_BROW_TOP    = [285, 295, 282, 283, 276]
LEFT_BROW_BOTTOM = [336, 296, 334, 293, 300]
LEFT_BROW_CENTER = 285

# Alis kanan
RIGHT_BROW_TOP    = [70, 63, 105, 66, 107]
RIGHT_BROW_BOTTOM = [46, 53, 52, 65, 55]
RIGHT_BROW_CENTER = 55

# Titik referensi wajah untuk head pose
NOSE_TIP    = 1
CHIN        = 152
LEFT_EYE_L  = 33
RIGHT_EYE_R = 263
LEFT_MOUTH  = 61
RIGHT_MOUTH = 291

# Landmark untuk pose (6-point)
POSE_LANDMARKS = [NOSE_TIP, CHIN, LEFT_EYE_L, RIGHT_EYE_R, LEFT_MOUTH, RIGHT_MOUTH]

# Indeks Iris (hanya tersedia jika refine_landmarks=True)
LEFT_IRIS_CENTER  = 468
RIGHT_IRIS_CENTER = 473

# Titik lidah (landmark 13 = dalam mulut, digunakan untuk deteksi mulut terbuka dalam)
TONGUE_APPROX = 14  # Titik terbawah interior mulut


# ============================================================
# Ratio Calculators
# ============================================================

def get_point(landmarks, idx, w, h):
    """Ambil koordinat piksel dari landmark index."""
    lm = landmarks[idx]
    return np.array([lm.x * w, lm.y * h])


def eye_opening_ratio(landmarks, eye='left', w=1, h=1):
    """
    EOR = jarak vertikal mata / jarak horizontal mata
    Nilai normal: ~0.2-0.30
    Tertutup: < 0.15
    Terbuka lebar: > 0.35
    """
    if eye == 'left':
        top    = get_point(landmarks, L_EYE_TOP_PT,    w, h)
        bottom = get_point(landmarks, L_EYE_BOTTOM_PT, w, h)
        left   = get_point(landmarks, L_EYE_LEFT_PT,   w, h)
        right  = get_point(landmarks, L_EYE_RIGHT_PT,  w, h)
    else:
        top    = get_point(landmarks, R_EYE_TOP_PT,    w, h)
        bottom = get_point(landmarks, R_EYE_BOTTOM_PT, w, h)
        left   = get_point(landmarks, R_EYE_LEFT_PT,   w, h)
        right  = get_point(landmarks, R_EYE_RIGHT_PT,  w, h)

    vert = np.linalg.norm(top - bottom)
    horiz = np.linalg.norm(left - right)
    if horiz < 1e-6:
        return 0.0
    return vert / horiz


def mouth_open_ratio(landmarks, w=1, h=1):
    """
    MAR (Mouth Aspect Ratio) = jarak vertikal / lebar mulut
    Tertutup: < 0.15
    Terbuka sedang: 0.2 - 0.35
    Terbuka lebar: > 0.45
    """
    top    = get_point(landmarks, MOUTH_TOP,    w, h)
    bottom = get_point(landmarks, MOUTH_BOTTOM, w, h)
    left   = get_point(landmarks, MOUTH_LEFT,   w, h)
    right  = get_point(landmarks, MOUTH_RIGHT,  w, h)

    vert  = np.linalg.norm(top - bottom)
    horiz = np.linalg.norm(left - right)
    if horiz < 1e-6:
        return 0.0
    return vert / horiz


def mouth_width_ratio(landmarks, face_width, w=1, h=1):
    """
    Lebar mulut relatif terhadap lebar wajah.
    Tersenyum lebar: > 0.45
    """
    left  = get_point(landmarks, MOUTH_LEFT,  w, h)
    right = get_point(landmarks, MOUTH_RIGHT, w, h)
    mouth_w = np.linalg.norm(left - right)
    if face_width < 1e-6:
        return 0.0
    return mouth_w / face_width


def head_roll_angle(landmarks, w=1, h=1):
    """
    Sudut kemiringan kepala (roll) dalam derajat.
    Hitung dari garis antara kedua sudut mata luar.
    Normal: < 5°
    Miring (bingung): > 8°
    """
    left_eye_pt  = get_point(landmarks, 263, w, h) # outer corner of left eye (kanan di gambar)
    right_eye_pt = get_point(landmarks, 33, w, h)  # outer corner of right eye (kiri di gambar)
    
    # Delta X harus dari x besar - x kecil agar positif saat lurus
    delta_y = left_eye_pt[1] - right_eye_pt[1]
    delta_x = left_eye_pt[0] - right_eye_pt[0]
    
    angle = np.degrees(np.arctan2(delta_y, delta_x))
    return abs(angle)


def brow_eye_distance_ratio(landmarks, w=1, h=1):
    """
    Rasio jarak alis ke mata terhadap tinggi mata.
    Marah: alis turun → ratio kecil / negatif relatif ke baseline
    
    Menghitung: (y_brow - y_eye_top) / eye_height
    Makin negatif = alis makin turun ke mata = marah
    """
    # Kiri
    l_brow = get_point(landmarks, LEFT_BROW_CENTER,  w, h)
    l_eye_top = get_point(landmarks, L_EYE_TOP_PT,   w, h)
    l_eye_bot = get_point(landmarks, L_EYE_BOTTOM_PT,w, h)
    l_eye_h = abs(l_eye_bot[1] - l_eye_top[1])

    # Kanan
    r_brow = get_point(landmarks, RIGHT_BROW_CENTER, w, h)
    r_eye_top = get_point(landmarks, R_EYE_TOP_PT,   w, h)
    r_eye_bot = get_point(landmarks, R_EYE_BOTTOM_PT,w, h)
    r_eye_h = abs(r_eye_bot[1] - r_eye_top[1])

    if l_eye_h < 1e-6 or r_eye_h < 1e-6:
        return 0.5

    # Jarak alis ke kelopak atas (nilai positif = alis di atas mata)
    l_dist = (l_eye_top[1] - l_brow[1]) / l_eye_h
    r_dist = (r_eye_top[1] - r_brow[1]) / r_eye_h

    return (l_dist + r_dist) / 2.0


def get_face_bbox(landmarks, w, h, padding=0.2):
    """Ambil bounding box wajah dari semua landmark."""
    xs = [lm.x * w for lm in landmarks]
    ys = [lm.y * h for lm in landmarks]
    x_min, x_max = min(xs), max(xs)
    y_min, y_max = min(ys), max(ys)

    pw = (x_max - x_min) * padding
    ph = (y_max - y_min) * padding

    x1 = max(0, int(x_min - pw))
    y1 = max(0, int(y_min - ph))
    x2 = min(w, int(x_max + pw))
    y2 = min(h, int(y_max + ph))
    return x1, y1, x2, y2


def get_face_width(landmarks, w, h):
    """Lebar wajah dari cheekbone kiri ke kanan."""
    left  = get_point(landmarks, 234, w, h)   # left cheek
    right = get_point(landmarks, 454, w, h)   # right cheek
    return np.linalg.norm(left - right)


def extract_robust_features(landmarks, w=1, h=1):
    """
    Ekstrak fitur kebal skala dan posisi.
    Menggunakan hidung (landmark 1) sebagai pusat (0,0,0).
    Jarak dinormalisasi terhadap lebar wajah.
    Menambahkan fitur geometris eksklusif di awal array.
    """
    # Pusat hidung
    nose = get_point(landmarks, 1, w, h)
    nose_z = landmarks[1].z
    
    # Lebar wajah
    face_width = get_face_width(landmarks, w, h)
    if face_width < 1e-6:
        face_width = 1.0
        
    # 1. Fitur Geometris Eksklusif
    eor_l = eye_opening_ratio(landmarks, 'left', w, h)
    eor_r = eye_opening_ratio(landmarks, 'right', w, h)
    mar = mouth_open_ratio(landmarks, w, h)
    mwr = mouth_width_ratio(landmarks, face_width, w, h)
    roll = head_roll_angle(landmarks, w, h) / 90.0  # Normalize
    brow_ratio = brow_eye_distance_ratio(landmarks, w, h)
    
    # Padding hingga 10 fitur eksklusif
    geom_features = [eor_l, eor_r, mar, mwr, roll, brow_ratio, 0.0, 0.0, 0.0, 0.0]
    
    # 2. Koordinat Relatif Normalisasi (468 * 3 = 1404 fitur)
    norm_coords = []
    for lm in landmarks:
        nx = (lm.x * w - nose[0]) / face_width
        ny = (lm.y * h - nose[1]) / face_width
        nz = (lm.z - nose_z) # Z dari mediapipe sudah diskalakan kasar
        norm_coords.extend([nx, ny, nz])
        
    # Total fitur = 1414
    features = geom_features + norm_coords
    return np.array(features, dtype=np.float32)


# ============================================================
# Visualizer
# ============================================================

COLORS = {
    'valid'    : (0, 255, 100),
    'invalid'  : (0, 60, 255),
    'warning'  : (0, 200, 255),
    'text_bg'  : (20, 20, 20),
    'white'    : (255, 255, 255),
    'highlight': (255, 200, 0),
}

CLASS_LABELS = {
    1: 'bingung',
    2: 'melotot',
    3: 'senang',
    4: 'mengejek',
    5: 'terkejut',
    6: 'tidur',
    7: 'netral',
    8: 'marah',
}

CLASS_DESCRIPTIONS = {
    'bingung'  : 'Miringkan kepala >8 derajat, mulut mingkem',
    'melotot'  : 'Buka mata selebar mungkin',
    'senang'   : 'Senyum lebar, tunjukkan gigi',
    'mengejek' : 'Mulut mengap + julurkan lidah',
    'terkejut' : 'Buka mulut selebar mungkin',
    'tidur'    : 'Tutup mata serapat mungkin',
    'netral'   : 'Ekspresi datar, tatap kamera',
    'marah'    : 'Turunkan alis, wajah tegang',
}


def draw_overlay(frame, class_name, count, target, is_valid, message, metrics=None):
    """Gambar overlay informasi di frame."""
    h, w = frame.shape[:2]

    # Background panel atas
    panel_h = 90
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, panel_h), COLORS['text_bg'], -1)
    cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)

    # Nama kelas
    color = COLORS['valid'] if is_valid else COLORS['invalid']
    cv2.putText(frame, f"KELAS: {class_name.upper()}", (10, 25),
                cv2.FONT_HERSHEY_DUPLEX, 0.7, color, 2)

    # Progress
    prog_text = f"Gambar: {count}/{target}"
    cv2.putText(frame, prog_text, (10, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLORS['white'], 1)

    # Progress bar
    bar_w = w - 20
    filled = int(bar_w * min(count / max(target, 1), 1.0))
    cv2.rectangle(frame, (10, 60), (10 + bar_w, 75), (50, 50, 50), -1)
    cv2.rectangle(frame, (10, 60), (10 + filled, 75), color, -1)

    # Status validasi
    status_text = f"STATUS: {'✓ VALID - CAPTURE!' if is_valid else '✗ ' + message}"
    cv2.putText(frame, status_text, (10, h - 45),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1)

    # Instruksi
    desc = CLASS_DESCRIPTIONS.get(class_name, '')
    cv2.putText(frame, desc, (10, h - 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, COLORS['warning'], 1)

    # Metrics debug (pojok kanan atas)
    if metrics:
        y_off = 15
        for k, v in metrics.items():
            txt = f"{k}: {v:.3f}"
            cv2.putText(frame, txt, (w - 200, y_off),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, COLORS['highlight'], 1)
            y_off += 18

    return frame


def draw_face_box(frame, bbox, is_valid):
    """Gambar kotak wajah."""
    x1, y1, x2, y2 = bbox
    color = COLORS['valid'] if is_valid else COLORS['invalid']
    thickness = 3 if is_valid else 2
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)

    # Corner decorations
    corner_len = 20
    for (cx, cy, dx, dy) in [
        (x1, y1, 1, 1), (x2, y1, -1, 1),
        (x1, y2, 1, -1), (x2, y2, -1, -1)
    ]:
        cv2.line(frame, (cx, cy), (cx + dx * corner_len, cy), color, 3)
        cv2.line(frame, (cx, cy), (cx, cy + dy * corner_len), color, 3)
