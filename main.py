import argparse
import os
import sys

def main():
    parser = argparse.ArgumentParser(
        description='Pengambilan Dataset Ekspresi Wajah 8 Kelas',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
8 Kelas Ekspresi:
  1. bingung  - Kepala miring, mulut mingkem
  2. melotot  - Mata terbuka lebar
  3. senang   - Mulut terbuka, terlihat gigi
  4. mengejek - Mulut mengap, lidah keluar
  5. terkejut - Mulut terbuka lebar
  6. tidur    - Mata tertutup
  7. netral   - Ekspresi datar
  8. marah    - Alis turun ke bawah
        """
    )
    
    parser.add_argument('--target', type=int, default=1000,
                        help='Jumlah gambar target per kelas (default: 1000)')
    parser.add_argument('--camera', type=int, default=0,
                        help='ID kamera (default: 0)')
    parser.add_argument('--output', type=str, default='dataset',
                        help='Folder output dataset (default: dataset)')
    
    args = parser.parse_args()
    
    # Pastikan folder output ada
    os.makedirs(args.output, exist_ok=True)
    
    print("""
    ===================================================
      DATASET COLLECTOR - EKSPRESI WAJAH 8 KELAS
      MediaPipe FaceMesh + CLAHE + Auto-Capture
    ===================================================
    """)
    
    # Import collector (import di sini agar argparse --help cepat)
    from collector import DatasetCollector
    
    collector = DatasetCollector(
        dataset_dir=args.output,
        target_per_class=args.target,
        camera_id=args.camera
    )
    
    collector.run()
    
    print("\nProgram selesai. Dataset tersimpan di:", os.path.abspath(args.output))


if __name__ == '__main__':
    main()
