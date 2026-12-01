"""
collector.py - Kamera capture loop + MediaPipe FaceMesh + auto-capture
"""

import cv2
import mediapipe as mp
import numpy as np
import os
import time
import uuid
from datetime import datetime

from validator import validate_expression
from preprocessor import (
    preprocess_for_mediapipe, crop_and_preprocess_face,
    check_brightness, check_blur
)
from utils import (
    get_face_bbox, draw_overlay, draw_face_box,
    CLASS_LABELS, CLASS_DESCRIPTIONS
)


# ============================================================
# MediaPipe FaceMesh Setup
# ============================================================
mp_face_mesh = mp.solutions.face_mesh
mp_drawing   = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles

# Drawing spec untuk landmark (warna hijau tipis)
LANDMARK_SPEC = mp_drawing.DrawingSpec(
    color=(0, 255, 128), thickness=1, circle_radius=1
)
CONNECT_SPEC = mp_drawing.DrawingSpec(
    color=(0, 180, 80), thickness=1
)


# ============================================================
# Collector Class
# ============================================================

class DatasetCollector:
    def __init__(self, dataset_dir='datasett', target_per_class=1000, camera_id=0):
        """
        Args:
            dataset_dir: Folder output dataset
            target_per_class: Jumlah gambar target per kelas
            camera_id: ID kamera (0 = default)
        """
        self.dataset_dir     = dataset_dir
        self.target_per_class = target_per_class
        self.camera_id       = camera_id
        
        # Capture settings
        self.cooldown_sec    = 0.4      # jeda minimum antar capture
        self.valid_streak    = 3        # harus valid N frame berturut-turut
        self.auto_capture    = True     # auto capture saat valid
        self.show_landmarks  = True     # tampilkan landmark di preview
        
        # State
        self.last_capture_time = 0
        self.consecutive_valid = 0
        
        # Buat folder dataset
        self._create_dataset_folders()
    
    def _create_dataset_folders(self):
        """Buat folder untuk setiap kelas."""
        for class_name in CLASS_LABELS.values():
            folder = os.path.join(self.dataset_dir, class_name)
            os.makedirs(folder, exist_ok=True)
    
    def _count_images(self, class_name):
        """Hitung jumlah gambar yang sudah ada di folder kelas."""
        folder = os.path.join(self.dataset_dir, class_name)
        if not os.path.exists(folder):
            return 0
        return len([f for f in os.listdir(folder) 
                    if f.lower().endswith(('.jpg', '.jpeg', '.png'))])
    
    def _save_image(self, face_img, class_name):
        """Simpan gambar wajah ke folder kelas."""
        folder = os.path.join(self.dataset_dir, class_name)
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        uid = str(uuid.uuid4())[:6]
        filename = f"{class_name}_{timestamp}_{uid}.jpg"
        filepath = os.path.join(folder, filename)
        
        cv2.imwrite(filepath, face_img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        return filepath
    
    def _draw_menu(self, frame):
        """Gambar menu pilihan kelas di frame."""
        h, w = frame.shape[:2]
        
        # Background overlay gelap
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (w, h), (15, 15, 25), -1)
        cv2.addWeighted(overlay, 0.85, frame, 0.15, 0, frame)
        
        # Title
        cv2.putText(frame, "DATASET EKSPRESI WAJAH", (w//2 - 220, 50),
                    cv2.FONT_HERSHEY_DUPLEX, 1.0, (0, 255, 200), 2)
        cv2.putText(frame, "Pilih kelas untuk mulai capture:", (w//2 - 200, 85),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
        
        # Menu items
        y_start = 120
        for key, class_name in CLASS_LABELS.items():
            count = self._count_images(class_name)
            is_complete = count >= self.target_per_class
            
            color = (0, 200, 100) if is_complete else (255, 255, 255)
            status = "DONE" if is_complete else f"{count}/{self.target_per_class}"
            
            desc = CLASS_DESCRIPTIONS[class_name]
            text = f"[{key}] {class_name.upper():10s} - {desc}"
            
            cv2.putText(frame, text, (30, y_start),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
            cv2.putText(frame, status, (w - 120, y_start),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
            
            y_start += 35
        
        # Footer
        cv2.putText(frame, "Tekan angka 1-8 untuk memilih | A: Auto-capture ON/OFF",
                    (30, h - 60), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (150, 150, 150), 1)
        cv2.putText(frame, "L: Landmark ON/OFF | T: Set target | ESC/Q: Keluar",
                    (30, h - 35), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (150, 150, 150), 1)
        
        return frame
    
    def _draw_key_landmarks(self, frame, face_landmarks, w, h):
        """Gambar landmark kunci di frame (mata, mulut, alis)."""
        lm = face_landmarks.landmark
        
        # Fungsi helper untuk gambar titik
        def draw_pt(idx, color=(0, 255, 200), radius=2):
            x = int(lm[idx].x * w)
            y = int(lm[idx].y * h)
            cv2.circle(frame, (x, y), radius, color, -1)
        
        # Mata kiri (hijau)
        for idx in [386, 374, 362, 263]:
            draw_pt(idx, (0, 255, 100), 2)
        
        # Mata kanan (hijau)
        for idx in [159, 145, 133, 33]:
            draw_pt(idx, (0, 255, 100), 2)
        
        # Mulut (biru muda)
        for idx in [13, 14, 78, 308]:
            draw_pt(idx, (255, 200, 0), 2)
        
        # Alis (kuning)
        for idx in [285, 55]:
            draw_pt(idx, (0, 255, 255), 2)
        
        # Hidung (merah)
        draw_pt(1, (0, 0, 255), 3)
        
        return frame
    
    def collect_class(self, class_name, cap):
        """
        Loop capture untuk satu kelas ekspresi.
        
        Args:
            class_name: Nama kelas ekspresi
            cap: cv2.VideoCapture object
        
        Returns:
            'menu' untuk kembali ke menu, 'quit' untuk keluar
        """
        self.consecutive_valid = 0
        self.last_capture_time = 0
        
        # FaceMesh
        with mp_face_mesh.FaceMesh(
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        ) as face_mesh:
            
            while cap.isOpened():
                ret, frame_raw = cap.read()
                if not ret:
                    break
                
                # Mirror
                frame_raw = cv2.flip(frame_raw, 1)
                h, w = frame_raw.shape[:2]
                
                # Preprocess untuk MediaPipe (CLAHE + RGB)
                frame_rgb, frame_norm = preprocess_for_mediapipe(frame_raw)
                
                # Frame tampilan (pakai yang sudah dinormalisasi)
                display = frame_norm.copy()
                
                # Cek brightness
                brightness_level, brightness_msg = check_brightness(frame_raw)
                if brightness_msg:
                    cv2.putText(display, brightness_msg, (10, h - 70),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 200, 255), 1)
                
                # Deteksi wajah
                results = face_mesh.process(frame_rgb)
                
                count = self._count_images(class_name)
                is_valid = False
                message = "Tidak ada wajah terdeteksi"
                metrics = {}
                
                if results.multi_face_landmarks:
                    face_landmarks = results.multi_face_landmarks[0]
                    landmarks = face_landmarks.landmark
                    
                    # Gambar landmark
                    if self.show_landmarks:
                        display = self._draw_key_landmarks(display, face_landmarks, w, h)
                    
                    # Bounding box
                    bbox = get_face_bbox(landmarks, w, h, padding=0.25)
                    
                    # Validasi ekspresi
                    is_valid, message, metrics = validate_expression(
                        class_name, landmarks, w, h, frame_norm
                    )
                    
                    # Gambar face box
                    draw_face_box(display, bbox, is_valid)
                    
                    # Logic auto-capture
                    if is_valid:
                        self.consecutive_valid += 1
                    else:
                        self.consecutive_valid = 0
                    
                    # Auto capture
                    now = time.time()
                    can_capture = (now - self.last_capture_time) >= self.cooldown_sec
                    streak_ok   = self.consecutive_valid >= self.valid_streak
                    
                    if is_valid and can_capture and streak_ok and self.auto_capture:
                        if count < self.target_per_class:
                            # Crop & preprocess wajah
                            face_img = crop_and_preprocess_face(frame_norm, bbox)

                            if face_img is not None:
                                # Cek blur
                                is_sharp, blur_val = check_blur(face_img)

                                if is_sharp:
                                    filepath = self._save_image(face_img, class_name)
                                    count += 1
                                    self.last_capture_time = now
                                    self.consecutive_valid = 0

                                    # Flash effect
                                    cv2.rectangle(display, (0, 0), (w, h),
                                                  (200, 255, 200), 8)

                                    print(f"  [CAPTURE] {filepath} (blur: {blur_val:.1f})")

                                    # Pengingat variasi setiap 50 gambar
                                    if count % 50 == 0 and count < self.target_per_class:
                                        print(f"\n  *** [{count} gambar] VARIASI DISARANKAN! ***")
                                        print(f"  Coba ubah: sudut kepala, jarak ke kamera, atau pencahayaan.")
                                        print(f"  Sisa: {self.target_per_class - count} gambar lagi.\n")
                                else:
                                    message = f"Gambar blur ({blur_val:.0f}). Diam sebentar."
                                    is_valid = False
                else:
                    self.consecutive_valid = 0
                
                # Overlay informasi
                auto_text = " [AUTO]" if self.auto_capture else " [MANUAL]"
                draw_overlay(display, class_name + auto_text, count,
                            self.target_per_class, is_valid, message, metrics)
                
                # Tampil jumlah streak
                if self.consecutive_valid > 0 and self.consecutive_valid < self.valid_streak:
                    streak_text = f"Streak: {self.consecutive_valid}/{self.valid_streak}"
                    cv2.putText(display, streak_text, (w - 180, h - 70),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 200), 1)
                
                # Notif jika target tercapai
                if count >= self.target_per_class:
                    cv2.putText(display, "TARGET TERCAPAI! Tekan ESC", (w//2 - 180, h//2),
                                cv2.FONT_HERSHEY_DUPLEX, 0.8, (0, 255, 100), 2)
                
                cv2.imshow('Dataset Collector', display)
                
                # Keyboard handling
                key = cv2.waitKey(1) & 0xFF
                
                if key == 27 or key == ord('q'):  # ESC atau Q
                    return 'menu'
                
                elif key == ord(' '):  # SPACE = manual capture
                    if is_valid and count < self.target_per_class:
                        if results.multi_face_landmarks:
                            face_landmarks = results.multi_face_landmarks[0]
                            landmarks = face_landmarks.landmark
                            bbox = get_face_bbox(landmarks, w, h, padding=0.25)
                            face_img = crop_and_preprocess_face(frame_norm, bbox)
                            if face_img is not None:
                                filepath = self._save_image(face_img, class_name)
                                count += 1
                                self.last_capture_time = time.time()
                                print(f"  [MANUAL] {filepath}")
                    elif not is_valid:
                        print(f"  [SKIP] Ekspresi belum valid: {message}")
                
                elif key == ord('a'):  # Toggle auto-capture
                    self.auto_capture = not self.auto_capture
                    print(f"  Auto-capture: {'ON' if self.auto_capture else 'OFF'}")
                
                elif key == ord('l'):  # Toggle landmarks
                    self.show_landmarks = not self.show_landmarks
                    print(f"  Landmarks: {'ON' if self.show_landmarks else 'OFF'}")
        
        return 'menu'
    
    def run(self):
        """Main loop: menu → pilih kelas → capture → kembali ke menu."""
        
        cap = cv2.VideoCapture(self.camera_id)
        if not cap.isOpened():
            print("ERROR: Tidak bisa membuka kamera!")
            print("Pastikan kamera terhubung dan tidak digunakan aplikasi lain.")
            return
        
        # Set resolusi kamera
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cap.set(cv2.CAP_PROP_FPS, 30)
        
        print("=" * 60)
        print("  DATASET COLLECTOR - EKSPRESI WAJAH 8 KELAS")
        print("=" * 60)
        print(f"  Target per kelas: {self.target_per_class}")
        print(f"  Output: {os.path.abspath(self.dataset_dir)}")
        print(f"  Auto-capture: {'ON' if self.auto_capture else 'OFF'}")
        print("=" * 60)
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            frame = cv2.flip(frame, 1)
            display = self._draw_menu(frame)
            cv2.imshow('Dataset Collector', display)
            
            key = cv2.waitKey(1) & 0xFF
            
            if key == 27 or key == ord('q'):  # Keluar
                break
            
            elif key == ord('t'):  # Set target
                print("\n  Masukkan target baru per kelas (di terminal): ", end='')
                try:
                    new_target = int(input())
                    if new_target > 0:
                        self.target_per_class = new_target
                        print(f"  Target diubah ke {new_target}")
                except (ValueError, EOFError):
                    print("  Input tidak valid, target tetap", self.target_per_class)
            
            elif key == ord('a'):
                self.auto_capture = not self.auto_capture
                print(f"  Auto-capture: {'ON' if self.auto_capture else 'OFF'}")
            
            elif key == ord('l'):
                self.show_landmarks = not self.show_landmarks
                print(f"  Landmarks: {'ON' if self.show_landmarks else 'OFF'}")
            
            elif key in [ord(str(i)) for i in range(1, 9)]:
                class_num = key - ord('0')
                class_name = CLASS_LABELS[class_num]
                
                print(f"\n{'='*40}")
                print(f"  MODE: {class_name.upper()}")
                print(f"  {CLASS_DESCRIPTIONS[class_name]}")
                print(f"{'='*40}")
                
                result = self.collect_class(class_name, cap)
                
                if result == 'quit':
                    break
        
        cap.release()
        cv2.destroyAllWindows()
        
        # Print summary
        print("\n" + "=" * 60)
        print("  SUMMARY DATASET")
        print("=" * 60)
        total = 0
        for class_name in CLASS_LABELS.values():
            count = self._count_images(class_name)
            total += count
            status = "OK" if count >= self.target_per_class else "--"
            print(f"  [{status}] {class_name:10s}: {count:4d} gambar")
        print(f"  {'':10s}  -----")
        print(f"  {'TOTAL':10s}: {total:4d} gambar")
        print("=" * 60)
