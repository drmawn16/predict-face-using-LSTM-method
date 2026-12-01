"""
validator.py - Validasi ekspresi wajah berbasis landmark MediaPipe
8 Kelas: bingung, melotot, senang, mengejek, terkejut, tidur, netral, marah
"""

from utils import (
    eye_opening_ratio, mouth_open_ratio, mouth_width_ratio,
    head_roll_angle, brow_eye_distance_ratio, get_face_width
)


# ============================================================
# THRESHOLD KONFIGURASI (tuning disini)
# ============================================================
THRESHOLDS = {
    'bingung': {
        'min_roll_angle': 8.0,     # derajat kemiringan kepala minimum
        'max_mouth_open': 0.18,    # mulut harus relatif tertutup (mingkem)
    },
    'melotot': {
        'min_eor': 0.32,           # mata harus terbuka SANGAT lebar
        'max_mouth_open': 0.40,    # mulut boleh sedikit terbuka
    },
    'senang': {
        'min_mouth_open': 0.28,    # mulut terbuka (kelihatan gigi)
        'min_mouth_width': 0.38,   # mulut melebar (senyum)
    },
    'mengejek': {
        'min_mouth_open': 0.22,    # mulut mengap cukup
        'max_mouth_width': 0.80,   # tidak terlalu senyum lebar
    },
    'terkejut': {
        'min_mouth_open': 0.42,    # mulut SANGAT terbuka
        'min_eor': 0.25,           # mata juga agak terbuka
    },
    'tidur': {
        'max_eor': 0.17,           # mata TERTUTUP
    },
    'netral': {
        'min_eor': 0.14,           # mata normal (diperlonggar dari 0.18)
        'max_eor': 0.40,           # mata normal (diperlonggar dari 0.35)
        'max_mouth_open': 0.25,    # mulut tertutup/sedikit terbuka (diperlonggar dari 0.20)
        'max_roll_angle': 12.0,    # kepala sedikit miring diperbolehkan (diperlonggar dari 6.0)
        'min_brow_ratio': 0.5,     # alis tidak terlalu turun (diperlonggar dari 1.0)
    },
    'marah': {
        # brow_eye_distance_ratio: nilai KECIL = alis dekat ke mata = alis merengut
        # Nilai normal/netral biasanya 0.9-1.3, marah sungguhan < 0.80
        'max_brow_ratio': 0.78,    # alis HARUS turun cukup signifikan (lebih ketat dari 1.2)
        'min_eor': 0.15,           # mata tidak tertutup
        'max_mouth_open': 0.35,    # mulut tidak terlalu terbuka (bukan terkejut)
    },
}


# ============================================================
# VALIDATOR FUNCTIONS
# ============================================================

def validate_bingung(landmarks, w, h):
    """
    Bingung: kepala miring + mulut mingkem (tertutup)
    """
    roll  = head_roll_angle(landmarks, w, h)
    mar   = mouth_open_ratio(landmarks, w, h)
    t     = THRESHOLDS['bingung']

    metrics = {'roll_angle': roll, 'mouth_open': mar}

    if roll < t['min_roll_angle']:
        return False, f"Miringkan kepala lebih ({roll:.1f}° < {t['min_roll_angle']}°)", metrics
    if mar > t['max_mouth_open']:
        return False, f"Tutup mulut (mingkem) ({mar:.2f} > {t['max_mouth_open']})", metrics

    return True, "VALID", metrics


def validate_melotot(landmarks, w, h):
    """
    Melotot: kedua mata terbuka sangat lebar
    """
    eor_l = eye_opening_ratio(landmarks, 'left',  w, h)
    eor_r = eye_opening_ratio(landmarks, 'right', w, h)
    t     = THRESHOLDS['melotot']

    metrics = {'eor_left': eor_l, 'eor_right': eor_r}

    if eor_l < t['min_eor']:
        return False, f"Buka mata kiri lebih lebar ({eor_l:.3f} < {t['min_eor']})", metrics
    if eor_r < t['min_eor']:
        return False, f"Buka mata kanan lebih lebar ({eor_r:.3f} < {t['min_eor']})", metrics

    return True, "VALID", metrics


def validate_senang(landmarks, w, h):
    """
    Senang: mulut terbuka + melebar (kelihatan gigi)
    """
    mar    = mouth_open_ratio(landmarks, w, h)
    fw     = get_face_width(landmarks, w, h)
    mwr    = mouth_width_ratio(landmarks, fw, w, h)
    t      = THRESHOLDS['senang']

    metrics = {'mouth_open': mar, 'mouth_width': mwr}

    if mar < t['min_mouth_open']:
        return False, f"Buka mulut lebih (tunjukkan gigi) ({mar:.2f} < {t['min_mouth_open']})", metrics
    if mwr < t['min_mouth_width']:
        return False, f"Senyum lebih lebar ({mwr:.2f} < {t['min_mouth_width']})", metrics

    return True, "VALID", metrics


def validate_mengejek(landmarks, w, h):
    """
    Mengejek: mulut mengap + lidah keluar
    Karena lidah sulit dideteksi geometris murni, kita pakai
    mouth_open_ratio tinggi dengan deteksi warna merah di ROI mulut.
    """
    mar = mouth_open_ratio(landmarks, w, h)
    t   = THRESHOLDS['mengejek']

    metrics = {'mouth_open': mar}

    if mar < t['min_mouth_open']:
        return False, f"Buka mulut & julurkan lidah ({mar:.2f} < {t['min_mouth_open']})", metrics

    return True, "VALID", metrics


def validate_mengejek_with_tongue(landmarks, w, h, frame_bgr):
    """
    Validasi mengejek DENGAN deteksi warna lidah (merah/pink) di ROI mulut.
    Dipanggil setelah validate_mengejek lulus.
    """
    from utils import get_point, MOUTH_LEFT, MOUTH_RIGHT, MOUTH_TOP, MOUTH_BOTTOM
    import numpy as np
    import cv2

    # Ambil ROI area mulut
    ml = get_point(landmarks, MOUTH_LEFT,   w, h).astype(int)
    mr = get_point(landmarks, MOUTH_RIGHT,  w, h).astype(int)
    mt = get_point(landmarks, MOUTH_TOP,    w, h).astype(int)
    mb = get_point(landmarks, MOUTH_BOTTOM, w, h).astype(int)

    x1 = max(0, ml[0] - 5)
    x2 = min(w, mr[0] + 5)
    y1 = max(0, mt[1] - 5)
    y2 = min(h, mb[1] + 5)

    if x2 <= x1 or y2 <= y1:
        return True  # skip jika ROI tidak valid

    mouth_roi = frame_bgr[y1:y2, x1:x2]

    # Deteksi warna merah/pink (lidah) di HSV
    hsv = cv2.cvtColor(mouth_roi, cv2.COLOR_BGR2HSV)

    # Range merah-pink di HSV
    lower1 = np.array([0,   40, 60])
    upper1 = np.array([15, 255, 255])
    lower2 = np.array([160, 40, 60])
    upper2 = np.array([180, 255, 255])

    mask1 = cv2.inRange(hsv, lower1, upper1)
    mask2 = cv2.inRange(hsv, lower2, upper2)
    mask  = cv2.bitwise_or(mask1, mask2)

    tongue_pixels = cv2.countNonZero(mask)
    total_pixels  = mouth_roi.shape[0] * mouth_roi.shape[1]

    if total_pixels == 0:
        return True

    ratio = tongue_pixels / total_pixels
    return ratio > 0.08   # minimal 8% piksel mulut berwarna merah/pink


def validate_terkejut(landmarks, w, h):
    """
    Terkejut: mulut terbuka SANGAT lebar + mata agak terbuka
    """
    mar   = mouth_open_ratio(landmarks, w, h)
    eor_l = eye_opening_ratio(landmarks, 'left',  w, h)
    eor_r = eye_opening_ratio(landmarks, 'right', w, h)
    eor   = (eor_l + eor_r) / 2.0
    t     = THRESHOLDS['terkejut']

    metrics = {'mouth_open': mar, 'eor_avg': eor}

    if mar < t['min_mouth_open']:
        return False, f"Buka mulut lebih lebar lagi ({mar:.2f} < {t['min_mouth_open']})", metrics
    if eor < t['min_eor']:
        return False, f"Buka mata lebih ({eor:.3f} < {t['min_eor']})", metrics

    return True, "VALID", metrics


def validate_tidur(landmarks, w, h):
    """
    Tidur: kedua mata tertutup rapat
    """
    eor_l = eye_opening_ratio(landmarks, 'left',  w, h)
    eor_r = eye_opening_ratio(landmarks, 'right', w, h)
    t     = THRESHOLDS['tidur']

    metrics = {'eor_left': eor_l, 'eor_right': eor_r}

    if eor_l > t['max_eor']:
        return False, f"Tutup mata kiri ({eor_l:.3f} > {t['max_eor']})", metrics
    if eor_r > t['max_eor']:
        return False, f"Tutup mata kanan ({eor_r:.3f} > {t['max_eor']})", metrics

    return True, "VALID", metrics


def validate_netral(landmarks, w, h):
    """
    Netral: ekspresi datar, mata normal, mulut tertutup, kepala tegak
    """
    eor_l = eye_opening_ratio(landmarks, 'left',  w, h)
    eor_r = eye_opening_ratio(landmarks, 'right', w, h)
    mar   = mouth_open_ratio(landmarks, w, h)
    roll  = head_roll_angle(landmarks, w, h)
    brow  = brow_eye_distance_ratio(landmarks, w, h)
    t     = THRESHOLDS['netral']

    metrics = {'eor_l': eor_l, 'eor_r': eor_r, 'mouth_open': mar,
               'roll_angle': roll, 'brow_ratio': brow}

    if eor_l < t['min_eor'] or eor_r < t['min_eor']:
        return False, "Buka mata normal (jangan tertutup)", metrics
    if eor_l > t['max_eor'] or eor_r > t['max_eor']:
        return False, "Ekspresi terlalu melotot", metrics
    if mar > t['max_mouth_open']:
        return False, "Tutup mulut", metrics
    if roll > t['max_roll_angle']:
        return False, "Kepala harus tegak lurus", metrics
    if brow < t['min_brow_ratio']:
        return False, "Rilekskan alis (jangan marah)", metrics

    return True, "VALID", metrics


def validate_marah(landmarks, w, h):
    """
    Marah: alis turun ke bawah (mendekati mata) + mulut tidak terlalu terbuka.

    Catatan: brow_eye_distance_ratio yang KECIL = alis lebih dekat ke mata = marah.
    Threshold 0.78 cukup ketat sehingga hanya alis yang benar-benar merengut yang lolos.
    """
    brow  = brow_eye_distance_ratio(landmarks, w, h)
    eor_l = eye_opening_ratio(landmarks, 'left',  w, h)
    eor_r = eye_opening_ratio(landmarks, 'right', w, h)
    mar   = mouth_open_ratio(landmarks, w, h)
    t     = THRESHOLDS['marah']

    metrics = {'brow_ratio': brow, 'eor_left': eor_l, 'eor_right': eor_r, 'mouth_open': mar}

    if brow > t['max_brow_ratio']:
        return False, f"Kerutkan alis lebih dalam ({brow:.3f} > {t['max_brow_ratio']})", metrics
    if eor_l < t['min_eor'] or eor_r < t['min_eor']:
        return False, "Buka mata (jangan tertutup)", metrics
    if mar > t['max_mouth_open']:
        return False, f"Tutup mulut lebih ({mar:.2f} > {t['max_mouth_open']})", metrics

    return True, "VALID", metrics


# ============================================================
# DISPATCHER
# ============================================================

VALIDATORS = {
    'bingung'  : validate_bingung,
    'melotot'  : validate_melotot,
    'senang'   : validate_senang,
    'mengejek' : validate_mengejek,
    'terkejut' : validate_terkejut,
    'tidur'    : validate_tidur,
    'netral'   : validate_netral,
    'marah'    : validate_marah,
}


def validate_expression(class_name, landmarks, w, h, frame_bgr=None):
    """
    Validasi ekspresi wajah berdasarkan nama kelas.
    
    Returns:
        is_valid (bool), message (str), metrics (dict)
    """
    validator = VALIDATORS.get(class_name)
    if validator is None:
        return False, f"Kelas '{class_name}' tidak dikenal", {}

    is_valid, message, metrics = validator(landmarks, w, h)

    # Extra: validasi lidah untuk mengejek
    if is_valid and class_name == 'mengejek' and frame_bgr is not None:
        has_tongue = validate_mengejek_with_tongue(landmarks, w, h, frame_bgr)
        if not has_tongue:
            is_valid = False
            message  = "Julurkan lidah lebih!"

    return is_valid, message, metrics
