"""face_core.py - Nhận diện khuôn mặt bằng YuNet + SFace (OpenCV, không cần dlib).

Thay cho Haar Cascade + face_recognition/dlib cũ. Giữ nguyên tên và cách gọi các hàm mà
main.py đang dùng: load_team_members(), detect_face_locations_fast(), recognize_single_face().

Hai mô hình ONNX của OpenCV (opencv_zoo), tải bằng: python download_models.py
  - YuNet : tìm khuôn mặt, trả về khung + 5 điểm mốc (2 mắt, mũi, 2 khóe miệng)
  - SFace : biến 1 khuôn mặt đã căn chỉnh thành vector đặc trưng 128 số (embedding)
Hai mặt của cùng một người cho 2 vector có độ tương đồng cosine cao.
"""
import logging
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

LOGGER = logging.getLogger("FaceCore")

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"
YUNET_PATH = MODEL_DIR / "face_detection_yunet_2023mar.onnx"
SFACE_PATH = MODEL_DIR / "face_recognition_sface_2021dec.onnx"
FACE_DIR = BASE_DIR / "face"                 # mỗi thư mục con là 1 người: face/<ten>/*.jpg
EMB_PATH = BASE_DIR / "embeddings.npz"       # kết quả của dang_ky.py
CAMERA_URL_FILE = BASE_DIR / "camera_url.txt"

COSINE_THRESHOLD = 0.363     # ngưỡng tác giả SFace đề xuất: cosine >= 0.363 là cùng người
DETECT_SCORE = 0.8           # YuNet: chỉ giữ khung có độ tin cậy >= 0.8

Box = Tuple[int, int, int, int]   # (top, right, bottom, left), cùng quy ước với face_recognition


def get_camera_url() -> str:
    """Lấy URL RTSP từ biến môi trường CAMERA_URL hoặc file camera_url.txt (đã gitignore).

    Không ghi mật khẩu camera vào code vì repo để công khai.
    """
    url = os.environ.get("CAMERA_URL", "").strip()
    if not url and CAMERA_URL_FILE.is_file():
        url = CAMERA_URL_FILE.read_text(encoding="utf-8").strip()
    if not url:
        raise SystemExit(
            "Chua co URL camera. Tao file camera_url.txt chua dong\n"
            "  rtsp://admin:<ma_xac_minh>@<ip_cam>:554/ch1/sub\n"
            "hoac dat bien moi truong CAMERA_URL."
        )
    return url


def _check_models():
    for p in (YUNET_PATH, SFACE_PATH):
        if not p.is_file():
            raise FileNotFoundError(f"Thieu mo hinh {p.name}. Chay: python download_models.py")


_check_models()
# Tạo 2 mô hình một lần, dùng lại cho mọi khung hình
_DETECTOR = cv2.FaceDetectorYN.create(str(YUNET_PATH), "", (320, 320), DETECT_SCORE, 0.3, 5000)
_RECOGNIZER = cv2.FaceRecognizerSF.create(str(SFACE_PATH), "")

# Lưu dữ liệu YuNet (có 5 điểm mốc) của lần detect gần nhất, để recognize_single_face
# chỉ cần nhận khung (top, right, bottom, left) như code cũ mà vẫn căn chỉnh được mặt.
_LAST_ROWS: Dict[Box, np.ndarray] = {}


def detect_faces(image: np.ndarray) -> np.ndarray:
    """Chạy YuNet, trả về mảng N x 15: x, y, w, h, 10 tọa độ điểm mốc, điểm tin cậy."""
    h, w = image.shape[:2]
    _DETECTOR.setInputSize((w, h))
    _, faces = _DETECTOR.detect(image)
    return faces if faces is not None else np.empty((0, 15), dtype=np.float32)


def face_embedding(image: np.ndarray, face_row: np.ndarray) -> np.ndarray:
    """Căn chỉnh mặt theo 5 điểm mốc, qua SFace, trả về vector 128 số đã chuẩn hóa độ dài 1."""
    aligned = _RECOGNIZER.alignCrop(image, face_row)   # xoay + cắt về ảnh chuẩn 112x112
    feat = _RECOGNIZER.feature(aligned).flatten()
    return feat / np.linalg.norm(feat)                 # để tích vô hướng chính là cosine


def detect_face_locations_fast(frame: np.ndarray, scale: float = 1.0):
    """Tìm khuôn mặt (có thể trên ảnh thu nhỏ theo scale để chạy nhanh hơn trên Pi).

    Trả về (None, [(box_full, face_row_full), ...]) giống bản cũ: phần tử đầu của mỗi cặp là
    khung (top, right, bottom, left) trên ảnh gốc.
    """
    small = frame if scale == 1.0 else cv2.resize(
        frame, (0, 0), fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR
    )
    faces = detect_faces(small)
    sx = frame.shape[1] / small.shape[1]
    sy = frame.shape[0] / small.shape[0]

    _LAST_ROWS.clear()
    results = []
    for f in faces:
        row = f.copy()
        row[0:14:2] *= sx          # các tọa độ x (khung + điểm mốc) về ảnh gốc
        row[1:14:2] *= sy          # các tọa độ y
        x, y, w, h = row[:4]
        box = (round(y), round(x + w), round(y + h), round(x))
        _LAST_ROWS[box] = row
        results.append((box, row))
    return None, results


def _row_for_box(frame: np.ndarray, box: Box) -> Optional[np.ndarray]:
    """Tìm dữ liệu YuNet ứng với khung; nếu không có thì chạy lại YuNet quanh khung đó."""
    if box in _LAST_ROWS:
        return _LAST_ROWS[box]
    top, right, bottom, left = box
    fh, fw = frame.shape[:2]
    pw, ph = int((right - left) * 0.5), int((bottom - top) * 0.5)
    x0, y0 = max(0, left - pw), max(0, top - ph)
    x1, y1 = min(fw, right + pw), min(fh, bottom + ph)
    crop = frame[y0:y1, x0:x1]
    if crop.size == 0:
        return None
    faces = detect_faces(crop)
    if len(faces) == 0:
        return None
    row = max(faces, key=lambda f: f[2] * f[3]).copy()
    row[0:14:2] += x0
    row[1:14:2] += y0
    return row


def load_team_members(path: Path = EMB_PATH) -> Tuple[np.ndarray, List[str]]:
    """Đọc embeddings.npz (tạo bởi dang_ky.py): ma trận vector (mỗi hàng 1 người) và danh sách tên."""
    if not Path(path).is_file():
        raise FileNotFoundError(f"Chua co {Path(path).name}. Chay: python dang_ky.py")
    data = np.load(path)
    names = [str(n) for n in data["names"]]
    for n in names:
        LOGGER.info("Da nap thanh vien: '%s'", n)
    return data["feats"], names


def recognize_single_face(
    bgr_frame: np.ndarray,
    full_box: Box,
    known_encodings: np.ndarray,
    threshold: float = COSINE_THRESHOLD,
) -> Optional[int]:
    """Nhận diện 1 khuôn mặt: trả về chỉ số người khớp nhất, hoặc None nếu là người lạ."""
    idx, score = recognize_with_score(bgr_frame, full_box, known_encodings, threshold)
    return idx


def recognize_with_score(
    bgr_frame: np.ndarray,
    full_box: Box,
    known_encodings: np.ndarray,
    threshold: float = COSINE_THRESHOLD,
) -> Tuple[Optional[int], float]:
    """Như recognize_single_face nhưng trả thêm độ tương đồng cosine để hiển thị."""
    row = _row_for_box(bgr_frame, full_box)
    if row is None:
        return None, 0.0
    emb = face_embedding(bgr_frame, row)
    scores = np.asarray(known_encodings) @ emb      # cosine với từng người đã đăng ký
    best = int(np.argmax(scores))
    score = float(scores[best])
    LOGGER.debug("Face cosine: %.3f (nguong >= %.3f)", score, threshold)
    return (best if score >= threshold else None), score
