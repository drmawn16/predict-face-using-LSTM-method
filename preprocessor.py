"""
preprocessor.py - Normalisasi gambar & preprocessing dataset
Robust terhadap kondisi terang/gelap menggunakan CLAHE
"""

import cv2
import numpy as np


# ============================================================
# CLAHE Configuration
# ============================================================
CLAHE = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))

# Output size sesuai referensi dataset
OUTPUT_SIZE = (64, 64)


def normalize_frame(frame_bgr):
    """
    Normalisasi frame kamera agar robust di terang/gelap.
    
    Pipeline:
    1. Konversi ke LAB color space
    2. Terapkan CLAHE hanya ke channel L (luminance)
    3. Konversi kembali ke BGR
    4. Terapkan slight bilateral filter untuk noise reduction
    
    Args:
        frame_bgr: Frame BGR dari kamera
    
    Returns:
        frame_normalized: Frame BGR yang telah dinormalisasi
    """
    # Convert ke LAB
    lab = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2LAB)
    
    # Split channels
    l, a, b = cv2.split(lab)
    
    # CLAHE pada L channel
    l_clahe = CLAHE.apply(l)
    
    # Merge kembali
    lab_clahe = cv2.merge([l_clahe, a, b])
    
    # Convert kembali ke BGR
    frame_normalized = cv2.cvtColor(lab_clahe, cv2.COLOR_LAB2BGR)
    
    # Soft bilateral filter untuk smoothing noise (sigma kecil agar tidak blur fitur wajah)
    frame_normalized = cv2.bilateralFilter(frame_normalized, d=5, sigmaColor=30, sigmaSpace=30)
    
    return frame_normalized


def crop_and_preprocess_face(frame_bgr, bbox, output_size=OUTPUT_SIZE):
    """
    Crop wajah dari frame, lalu preprocess untuk dataset.
    
    Pipeline:
    1. Crop wajah sesuai bbox
    2. Konversi ke grayscale
    3. Resize ke output_size (64x64)
    4. Terapkan CLAHE untuk normalisasi kontras final
    5. Gaussian blur ringan (anti-aliasing)
    
    Args:
        frame_bgr: Frame BGR original (sudah dinormalisasi)
        bbox: (x1, y1, x2, y2) bounding box wajah
        output_size: Tuple (w, h) ukuran output
    
    Returns:
        face_gray: Grayscale face image 64x64
    """
    x1, y1, x2, y2 = bbox
    
    # Pastikan bbox valid
    h, w = frame_bgr.shape[:2]
    x1 = max(0, x1)
    y1 = max(0, y1)
    x2 = min(w, x2)
    y2 = min(h, y2)
    
    if x2 <= x1 or y2 <= y1:
        return None
    
    # Crop
    face = frame_bgr[y1:y2, x1:x2]
    
    # Konversi ke grayscale
    face_gray = cv2.cvtColor(face, cv2.COLOR_BGR2GRAY)
    
    # Resize ke target size
    face_resized = cv2.resize(face_gray, output_size, interpolation=cv2.INTER_AREA)
    
    # CLAHE final untuk normalisasi kontras
    face_final = CLAHE.apply(face_resized)
    
    return face_final


def check_brightness(frame_bgr, roi=None):
    """
    Periksa kecerahan frame. Returns (level, warning_message).
    level: 'dark', 'normal', 'bright'
    """
    if roi is not None:
        x1, y1, x2, y2 = roi
        region = frame_bgr[y1:y2, x1:x2]
    else:
        region = frame_bgr

    gray = cv2.cvtColor(region, cv2.COLOR_BGR2GRAY)
    mean_brightness = np.mean(gray)
    
    if mean_brightness < 50:
        return 'dark', f'Cahaya kurang ({mean_brightness:.0f}). CLAHE aktif.'
    elif mean_brightness > 200:
        return 'bright', f'Terlalu terang ({mean_brightness:.0f}). Geser dari cahaya.'
    else:
        return 'normal', ''


def check_blur(face_gray):
    """
    Deteksi gambar blur menggunakan Laplacian variance.
    Returns True jika gambar cukup tajam.
    """
    lap_var = cv2.Laplacian(face_gray, cv2.CV_64F).var()
    return lap_var > 40.0, lap_var  # threshold 40


def preprocess_for_mediapipe(frame_bgr):
    """
    Preprocessing frame sebelum dimasukkan ke MediaPipe.
    MediaPipe memerlukan RGB.
    Normalisasi CLAHE untuk meningkatkan akurasi di kondisi gelap.
    """
    # Normalisasi dengan CLAHE
    frame_norm = normalize_frame(frame_bgr)
    
    # Convert ke RGB untuk MediaPipe
    frame_rgb = cv2.cvtColor(frame_norm, cv2.COLOR_BGR2RGB)
    
    return frame_rgb, frame_norm
