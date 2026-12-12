"""download_models.py - Tải 2 mô hình ONNX nhận diện mặt từ kho chính thức opencv_zoo.

Cách dùng:  python download_models.py
Lưu vào thư mục models/ (không đưa lên git vì file lớn).
"""
import urllib.request
from pathlib import Path

BASE = "https://github.com/opencv/opencv_zoo/raw/main/models/"
MODELS = {
    "face_detection_yunet_2023mar.onnx": "face_detection_yunet/face_detection_yunet_2023mar.onnx",
    "face_recognition_sface_2021dec.onnx": "face_recognition_sface/face_recognition_sface_2021dec.onnx",
}

model_dir = Path(__file__).resolve().parent / "models"
model_dir.mkdir(exist_ok=True)
for name, rel in MODELS.items():
    dest = model_dir / name
    if dest.is_file():
        print("Da co", name)
        continue
    print("Dang tai", name, "...")
    urllib.request.urlretrieve(BASE + rel, dest)
    print("  xong,", dest.stat().st_size // 1024, "KB")
