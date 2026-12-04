"""
hand_gesture.py - Nhận dạng cử chỉ tay bằng MediaPipe HandLandmarker (Tasks API).

Luồng xử lý:
    frame -> 21 landmark của bàn tay -> nhãn thô (mỗi frame)
          -> bỏ phiếu trên N frame gần nhất -> nhãn ổn định -> chuỗi byte gửi SPI

Yêu cầu:
    pip install mediapipe opencv-python
    Tải model 'hand_landmarker.task' (xem MODEL_PATH) và đặt cạnh file này.
"""
import math
import time
from collections import Counter, deque
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

MODEL_PATH = str(Path(__file__).resolve().parent / "hand_landmarker.task")

# --- Cấu hình cử chỉ (CẬP NHẬT theo bảng ký hiệu và chuỗi byte của thầy) ---------

# Trạng thái 4 ngón (trỏ, giữa, áp út, út); 1 = duỗi, 0 = co. Bỏ qua ngón cái vì
# rất khó đo ổn định bằng heuristic đơn giản.
FINGER_PATTERNS = {
    (1, 0, 0, 0): "TIEN",
    (1, 1, 0, 0): "LUI",
    (1, 1, 1, 1): "DUNG",
}

# Nhãn cử chỉ -> chuỗi byte gửi sang Blue Pill
GESTURE_TO_BYTES = {
    "TIEN": bytes([0x01]),
    "LUI": bytes([0x02]),
    "DUNG": bytes([0x00]),
}

# --- Tham số (cần chỉnh theo dữ liệu thật của nhóm) -------------------------------

EXTEND_RATIO = 1.1     # ngón duỗi nếu |cổ tay-đầu ngón| > ratio * |cổ tay-khớp PIP|
MIN_HAND_SIZE = 0.08   # |cổ tay-gốc ngón giữa| tối thiểu, tính theo chiều cao khung hình
VOTE_WINDOW = 8        # số frame gần nhất dùng để bỏ phiếu
MIN_VOTES = 6          # số phiếu tối thiểu để chấp nhận một cử chỉ

# (chỉ số khớp PIP, chỉ số đầu ngón) của ngón trỏ, giữa, áp út, út
_FINGERS = ((6, 8), (10, 12), (14, 16), (18, 20))

HAND_CONNECTIONS = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20), (0, 17),
)


def _dist(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def classify(points, min_size):
    """Phân loại một bàn tay từ 21 điểm (x, y) tính theo pixel.

    So sánh khoảng cách từ cổ tay nên không phụ thuộc hướng bàn tay (xoay,
    nghiêng) và không phụ thuộc tay trái/phải. Trả về None nếu tay quá nhỏ hoặc
    tổ hợp ngón không nằm trong bảng.
    """
    wrist = points[0]
    if _dist(wrist, points[9]) < min_size:
        return None
    pattern = tuple(
        int(_dist(wrist, points[tip]) > EXTEND_RATIO * _dist(wrist, points[pip]))
        for pip, tip in _FINGERS
    )
    return FINGER_PATTERNS.get(pattern)


@dataclass
class GestureResult:
    hand_found: bool
    raw: Optional[str]        # nhãn thô của frame hiện tại
    gesture: Optional[str]    # nhãn ổn định, None nếu chưa đủ chắc chắn
    payload: Optional[bytes]  # chuỗi byte gửi SPI, None nếu không có lệnh


class GestureRecognizer:
    """Một đối tượng cho mỗi luồng camera. Không dùng chung giữa nhiều thread."""

    def __init__(self, model_path=MODEL_PATH, max_hands=1):
        options = vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=model_path),
            running_mode=vision.RunningMode.VIDEO,  # có theo dõi giữa các frame
            num_hands=max_hands,
            min_hand_detection_confidence=0.7,
            min_hand_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self._landmarker = vision.HandLandmarker.create_from_options(options)
        self._history = deque(maxlen=VOTE_WINDOW)
        self._last_ts_ms = -1

    def process(self, frame, draw=False, roi=None):
        """Xử lý một frame BGR. roi = (x0, y0, x1, y1) theo pixel để chỉ xét vùng
        quanh người đã xác thực (dùng cho bài toán nhiều người)."""
        if frame is None or frame.size == 0:
            self._history.append(None)
            return GestureResult(False, None, None, None)

        view = frame if roi is None else frame[roi[1]:roi[3], roi[0]:roi[2]]
        h, w = view.shape[:2]
        rgb = cv2.cvtColor(view, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        # Timestamp của chế độ VIDEO bắt buộc tăng dần
        ts_ms = max(int(time.monotonic() * 1000), self._last_ts_ms + 1)
        self._last_ts_ms = ts_ms
        result = self._landmarker.detect_for_video(mp_image, ts_ms)

        raw = None
        found = bool(result.hand_landmarks)
        if found:
            pts = [(p.x * w, p.y * h) for p in result.hand_landmarks[0]]
            raw = classify(pts, MIN_HAND_SIZE * h)
            if draw:
                self._draw(view, pts)

        self._history.append(raw)
        gesture = self._stable()
        return GestureResult(found, raw, gesture, GESTURE_TO_BYTES.get(gesture))

    def reset(self):
        """Xóa lịch sử bỏ phiếu, gọi khi mất quyền hoặc người dùng rời khung hình."""
        self._history.clear()

    def close(self):
        self._landmarker.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def _stable(self):
        if len(self._history) < MIN_VOTES:
            return None
        label, votes = Counter(self._history).most_common(1)[0]
        return label if label is not None and votes >= MIN_VOTES else None

    @staticmethod
    def _draw(img, pts):
        ipts = [(int(x), int(y)) for x, y in pts]
        for a, b in HAND_CONNECTIONS:
            cv2.line(img, ipts[a], ipts[b], (0, 255, 0), 2)
        for p in ipts:
            cv2.circle(img, p, 3, (0, 0, 255), -1)


# --- Shim tương thích: process_gesture(frame) -> (frame, command) ------------------
# Dùng cho script/test nhanh không cần quản lý vòng đời GestureRecognizer riêng.
# Trong main.py, KHÔNG dùng hàm này - hãy tạo và quản lý GestureRecognizer trực tiếp
# (xem main.py) để có thể gọi .reset() và .close() đúng lúc.

_default = None


def process_gesture(frame):
    global _default
    if _default is None:
        _default = GestureRecognizer()
    result = _default.process(frame, draw=True)
    return frame, result.gesture


if __name__ == "__main__":
    # Chạy riêng để thử cử chỉ bằng webcam, nhấn 'q' để thoát
    cap = cv2.VideoCapture(0)
    with GestureRecognizer() as rec:
        while True:
            ok, img = cap.read()
            if not ok:
                break
            res = rec.process(img, draw=True)
            text = f"raw={res.raw} stable={res.gesture} payload={res.payload}"
            cv2.putText(img, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            cv2.imshow("hand_gesture test", img)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    cap.release()
    cv2.destroyAllWindows()
