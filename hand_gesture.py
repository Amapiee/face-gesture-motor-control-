"""
hand_gesture.py - Nhận dạng cử chỉ tay offline trên Raspberry Pi 4B (ARM64)
sử dụng OpenCV DNN + ONNX (không phụ thuộc tập lệnh AES của MediaPipe Tasks).

Luồng xử lý:
    frame -> Palm Detection (ONNX 192x192) -> Căn chỉnh xoay vùng bàn tay
          -> Hand Landmark (ONNX 224x224) -> 21 landmark chuẩn MediaPipe (0..20)
          -> Tracking vùng bàn tay ở frame kế tiếp (giảm tải CPU cho Pi 4)
          -> Phân loại 4 ngón -> Bỏ phiếu N frame -> Chuỗi byte gửi SPI

Yêu cầu offline (đặt cùng thư mục với file này):
    - palm_detection_mediapipe_2023feb.onnx
    - handpose_estimation_mediapipe_2023feb.onnx
"""
import math
from collections import Counter, deque
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np

BASE_DIR = Path(__file__).resolve().parent
PALM_MODEL_PATH = str(BASE_DIR / "palm_detection_mediapipe_2023feb.onnx")
LANDMARK_MODEL_PATH = str(BASE_DIR / "handpose_estimation_mediapipe_2023feb.onnx")

# --- Cấu hình cử chỉ (Giữ nguyên theo bảng ký hiệu và chuỗi byte của hệ thống) ---

# Trạng thái 4 ngón (trỏ, giữa, áp út, út); 1 = duỗi, 0 = co.
FINGER_PATTERNS = {
    (1, 0, 0, 0): "TIEN",
    (1, 1, 0, 0): "LUI",
    (1, 1, 1, 1): "DUNG",
}

# Nhãn cử chỉ -> chuỗi byte gửi sang STM32 Blue Pill
GESTURE_TO_BYTES = {
    "TIEN": bytes([0x01]),
    "LUI": bytes([0x02]),
    "DUNG": bytes([0x00]),
}

# --- Tham số nhận dạng & chống nhiễu ----------------------------------------------

EXTEND_RATIO = 1.1     # ngón duỗi nếu |cổ tay-đầu ngón| > ratio * |cổ tay-khớp PIP|
MIN_HAND_SIZE = 0.08   # |cổ tay-gốc ngón giữa| tối thiểu, tính theo chiều cao khung hình
VOTE_WINDOW = 8        # số frame gần nhất dùng để bỏ phiếu
MIN_VOTES = 6          # số phiếu tối thiểu để chấp nhận một cử chỉ

PALM_SCORE_THRESH = 0.60   # ngưỡng tin cậy phát hiện lòng bàn tay
HAND_PRESENCE_THRESH = 0.50  # ngưỡng tin cậy có bàn tay trong ROI

# (chỉ số khớp PIP, chỉ số đầu ngón) của ngón trỏ, giữa, áp út, út
_FINGERS = ((6, 8), (10, 12), (14, 16), (18, 20))

HAND_CONNECTIONS = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20), (0, 17),
)


def _dist(a, b) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def classify(points, min_size: float) -> Optional[str]:
    """Phân loại một bàn tay từ 21 điểm (x, y) tính theo pixel."""
    wrist = points[0]
    if _dist(wrist, points[9]) < min_size:
        return None
    pattern = tuple(
        int(_dist(wrist, points[tip]) > EXTEND_RATIO * _dist(wrist, points[pip]))
        for pip, tip in _FINGERS
    )
    return FINGER_PATTERNS.get(pattern)


# --- Bộ suy luận ONNX 2 giai đoạn (Palm Detection -> Hand Landmark) --------------

def _generate_palm_anchors(input_size: int = 192) -> np.ndarray:
    """Sinh 2016 SSD anchors chuẩn MediaPipe cho đầu vào 192x192 (stride 8 & 16)."""
    strides = (8, 16)
    anchors_per_cell = (2, 6)
    anchors = []
    for stride, num_anchors in zip(strides, anchors_per_cell):
        grid = input_size // stride
        for y in range(grid):
            cy = (y + 0.5) / grid
            for x in range(grid):
                cx = (x + 0.5) / grid
                for _ in range(num_anchors):
                    anchors.append((cx, cy))
    return np.asarray(anchors, dtype=np.float32)


class _OnnxHandTracker:
    """Chạy Palm Detection + Hand Landmark 21 điểm bằng cv2.dnn trên CPU ARM64."""

    PALM_SIZE = 192
    LANDMARK_SIZE = 224

    def __init__(self, palm_model_path: str, landmark_model_path: str):
        if not Path(palm_model_path).is_file():
            raise FileNotFoundError(f"Khong tim thay model Palm Detection: {palm_model_path}")
        if not Path(landmark_model_path).is_file():
            raise FileNotFoundError(f"Khong tim thay model Hand Landmark: {landmark_model_path}")

        self._palm_net = cv2.dnn.readNetFromONNX(palm_model_path)
        self._palm_net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
        self._palm_net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
        self._palm_out_names = self._palm_net.getUnconnectedOutLayersNames()

        self._lm_net = cv2.dnn.readNetFromONNX(landmark_model_path)
        self._lm_net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
        self._lm_net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
        self._lm_out_names = self._lm_net.getUnconnectedOutLayersNames()

        self._anchors = _generate_palm_anchors(self.PALM_SIZE)
        # Lưu vùng ROI xoay từ frame trước: (cx, cy, box_size, rotation_rad)
        self._tracked_roi: Optional[Tuple[float, float, float, float]] = None

    def reset(self):
        self._tracked_roi = None

    def infer(self, bgr_frame: np.ndarray) -> Optional[np.ndarray]:
        """Trả về mảng (21, 2) tọa độ pixel (x, y) trên bgr_frame hoặc None."""
        roi = self._tracked_roi
        if roi is None:
            roi = self._detect_palm_roi(bgr_frame)
            if roi is None:
                return None

        pts, score = self._predict_landmarks(bgr_frame, roi)
        if pts is None or score < HAND_PRESENCE_THRESH:
            # Mất dấu tay khi đang tracking -> thử tìm lại bằng Palm Detection ngay trong frame này
            if self._tracked_roi is not None:
                self._tracked_roi = None
                roi = self._detect_palm_roi(bgr_frame)
                if roi is not None:
                    pts, score = self._predict_landmarks(bgr_frame, roi)

        if pts is None or score < HAND_PRESENCE_THRESH:
            self._tracked_roi = None
            return None

        # Cập nhật ROI cho frame kế tiếp từ chính 21 điểm vừa tìm được
        self._tracked_roi = self._roi_from_landmarks(pts)
        return pts

    def _detect_palm_roi(self, bgr_frame: np.ndarray) -> Optional[Tuple[float, float, float, float]]:
        h, w = bgr_frame.shape[:2]
        size = self.PALM_SIZE

        # Letterbox giữ nguyên tỷ lệ khung hình về 192x192
        scale = min(size / w, size / h)
        nw, nh = int(round(w * scale)), int(round(h * scale))
        resized = cv2.resize(bgr_frame, (nw, nh), interpolation=cv2.INTER_LINEAR)

        pad_x = (size - nw) // 2
        pad_y = (size - nh) // 2
        canvas = np.zeros((size, size, 3), dtype=np.uint8)
        canvas[pad_y:pad_y + nh, pad_x:pad_x + nw] = resized

        # RGB chuẩn hóa [-1.0, 1.0] theo đúng chuẩn OpenCV Zoo mp_palmdet
        rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).astype(np.float32)
        rgb = (rgb / 127.5) - 1.0
        blob = np.transpose(rgb, (2, 0, 1))[np.newaxis, ...]  # (1, 3, 192, 192)

        self._palm_net.setInput(blob)
        outputs = self._palm_net.forward(self._palm_out_names)

        # Phân tách tensor regressors (1, 2016, 18) và classificators (1, 2016, 1)
        boxes_raw = None
        scores_raw = None
        for out in outputs:
            arr = out.reshape(-1, out.shape[-1])
            if arr.shape[-1] == 18:
                boxes_raw = arr
            elif arr.shape[-1] == 1:
                scores_raw = arr[:, 0]

        if boxes_raw is None or scores_raw is None:
            return None

        # Sigmoid ổn định số học
        clipped = np.clip(scores_raw, -30.0, 30.0)
        scores = 1.0 / (1.0 + np.exp(-clipped))
        best_idx = int(np.argmax(scores))
        if float(scores[best_idx]) < PALM_SCORE_THRESH:
            return None

        anchor = self._anchors[best_idx]
        reg = boxes_raw[best_idx]

        # Giải mã tọa độ tâm, kích thước và 7 keypoint lòng bàn tay trên không gian [0, 1] của canvas 192x192
        cx = reg[0] / size + anchor[0]
        cy = reg[1] / size + anchor[1]
        bw = reg[2] / size
        bh = reg[3] / size

        # Keypoint 0: cổ tay (wrist), Keypoint 2: gốc ngón giữa (middle finger MCP)
        kp0_x = reg[4] / size + anchor[0]
        kp0_y = reg[5] / size + anchor[1]
        kp2_x = reg[8] / size + anchor[0]
        kp2_y = reg[9] / size + anchor[1]

        # Quy đổi ngược từ canvas 192x192 (có letterbox) về tọa độ pixel trên ảnh gốc (w, h)
        def to_img_xy(nx: float, ny: float) -> Tuple[float, float]:
            px = (nx * size - pad_x) / scale
            py = (ny * size - pad_y) / scale
            return px, py

        wrist_x, wrist_y = to_img_xy(kp0_x, kp0_y)
        mid_x, mid_y = to_img_xy(kp2_x, kp2_y)
        box_cx, box_cy = to_img_xy(cx, cy)
        box_size = max(bw, bh) * size / scale

        # Góc xoay đưa trục (wrist -> middle MCP) hướng thẳng lên trên (-pi/2)
        angle = math.atan2(mid_y - wrist_y, mid_x - wrist_x)
        rotation = angle - (-math.pi / 2.0)

        # Dịch tâm khung dọc theo trục bàn tay và mở rộng 2.6 lần để bao trọn các đầu ngón
        shift_y = -0.5 * box_size
        rot_cx = box_cx - shift_y * math.sin(rotation)
        rot_cy = box_cy + shift_y * math.cos(rotation)
        roi_size = box_size * 2.6

        return (rot_cx, rot_cy, roi_size, rotation)

    def _predict_landmarks(
        self, bgr_frame: np.ndarray, roi: Tuple[float, float, float, float]
    ) -> Tuple[Optional[np.ndarray], float]:
        cx, cy, roi_size, rotation = roi
        if roi_size < 16.0:
            return None, 0.0

        out_size = self.LANDMARK_SIZE
        angle_deg = math.degrees(rotation)

        # Biến đổi affine cắt và xoay vùng bàn tay về vuông 224x224 thẳng đứng
        rot_mat = cv2.getRotationMatrix2D((cx, cy), angle_deg, 1.0)
        rot_mat[0, 2] += (out_size * 0.5) - cx
        rot_mat[1, 2] += (out_size * 0.5) - cy
        scale = out_size / roi_size
        rot_mat[0, :] *= scale
        rot_mat[1, :] *= scale

        crop = cv2.warpAffine(
            bgr_frame,
            rot_mat,
            (out_size, out_size),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
        )

        # RGB chuẩn hóa [0.0, 1.0] theo đúng chuẩn OpenCV Zoo mp_handpose
        rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        blob = np.transpose(rgb, (2, 0, 1))[np.newaxis, ...]  # (1, 3, 224, 224)

        self._lm_net.setInput(blob)
        outputs = self._lm_net.forward(self._lm_out_names)

        lm_raw = None
        conf = 0.0
        for out in outputs:
            flat = out.reshape(-1)
            if flat.size == 63:
                lm_raw = flat.reshape(21, 3)
            elif flat.size == 1:
                conf = float(flat[0])

        if lm_raw is None:
            return None, 0.0

        # Ánh xạ ngược 21 điểm từ không gian crop 224x224 về tọa độ pixel ảnh gốc
        inv_mat = cv2.invertAffineTransform(rot_mat)
        ones = np.ones((21, 1), dtype=np.float32)
        pts_hom = np.hstack([lm_raw[:, :2], ones])  # (21, 3)
        pts_img = pts_hom @ inv_mat.T               # (21, 2)
        return pts_img, conf

    @staticmethod
    def _roi_from_landmarks(pts: np.ndarray) -> Tuple[float, float, float, float]:
        """Tính ROI xoay cho frame kế tiếp từ 21 điểm vừa nhận diện."""
        wrist = pts[0]
        mid_mcp = pts[9]
        angle = math.atan2(float(mid_mcp[1] - wrist[1]), float(mid_mcp[0] - wrist[0]))
        rotation = angle - (-math.pi / 2.0)

        # Xoay các điểm về hệ quy chiếu thẳng đứng để lấy bounding box chặt nhất
        cos_a = math.cos(-rotation)
        sin_a = math.sin(-rotation)
        centered = pts - wrist
        rx = centered[:, 0] * cos_a - centered[:, 1] * sin_a
        ry = centered[:, 0] * sin_a + centered[:, 1] * cos_a

        min_x, max_x = float(rx.min()), float(rx.max())
        min_y, max_y = float(ry.min()), float(ry.max())
        box_w = max_x - min_x
        box_h = max_y - min_y
        roi_size = max(box_w, box_h) * 2.0

        local_cx = 0.5 * (min_x + max_x)
        local_cy = 0.5 * (min_y + max_y)
        # Xoay tâm trở lại hệ tọa độ ảnh gốc
        cos_p = math.cos(rotation)
        sin_p = math.sin(rotation)
        cx = float(wrist[0]) + local_cx * cos_p - local_cy * sin_p
        cy = float(wrist[1]) + local_cx * sin_p + local_cy * cos_p

        return (cx, cy, roi_size, rotation)


# --- Giao diện công khai tương thích 100% với main.py ------------------------------

@dataclass
class GestureResult:
    hand_found: bool
    raw: Optional[str]        # nhãn thô của frame hiện tại
    gesture: Optional[str]    # nhãn ổn định, None nếu chưa đủ chắc chắn
    payload: Optional[bytes]  # chuỗi byte gửi SPI, None nếu không có lệnh


class GestureRecognizer:
    """Một đối tượng cho mỗi luồng camera. Không dùng chung giữa nhiều thread."""

    def __init__(
        self,
        palm_model_path: str = PALM_MODEL_PATH,
        landmark_model_path: str = LANDMARK_MODEL_PATH,
    ):
        self._tracker = _OnnxHandTracker(palm_model_path, landmark_model_path)
        self._history = deque(maxlen=VOTE_WINDOW)

    def process(self, frame, draw: bool = False, roi=None) -> GestureResult:
        """Xử lý một frame BGR. roi = (x0, y0, x1, y1) theo pixel nếu cần giới hạn vùng."""
        if frame is None or frame.size == 0:
            self._history.append(None)
            return GestureResult(False, None, None, None)

        view = frame if roi is None else frame[roi[1]:roi[3], roi[0]:roi[2]]
        h = view.shape[0]

        pts_arr = self._tracker.infer(view)
        raw = None
        found = pts_arr is not None
        if found:
            pts = [(float(x), float(y)) for x, y in pts_arr]
            raw = classify(pts, MIN_HAND_SIZE * h)
            if draw:
                self._draw(view, pts)

        self._history.append(raw)
        gesture = self._stable()
        return GestureResult(found, raw, gesture, GESTURE_TO_BYTES.get(gesture))

    def reset(self):
        """Xóa lịch sử bỏ phiếu và trạng thái tracking khi mất quyền hoặc người dùng rời khung hình."""
        self._history.clear()
        self._tracker.reset()

    def close(self):
        """Giải phóng tài nguyên bộ nhận dạng."""
        self._history.clear()
        self._tracker.reset()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def _stable(self) -> Optional[str]:
        if len(self._history) < MIN_VOTES:
            return None
        label, votes = Counter(self._history).most_common(1)[0]
        return label if label is not None and votes >= MIN_VOTES else None

    @staticmethod
    def _draw(img, pts):
        ipts = [(int(round(x)), int(round(y))) for x, y in pts]
        for a, b in HAND_CONNECTIONS:
            cv2.line(img, ipts[a], ipts[b], (0, 255, 0), 2)
        for p in ipts:
            cv2.circle(img, p, 3, (0, 0, 255), -1)


# --- Shim tương thích: process_gesture(frame) -> (frame, command) ------------------
_default = None


def process_gesture(frame):
    global _default
    if _default is None:
        _default = GestureRecognizer()
    result = _default.process(frame, draw=True)
    return frame, result.gesture


if __name__ == "__main__":
    # Bước kiểm thử độc lập module nhận dạng cử chỉ trước khi tích hợp main.py
    cap = cv2.VideoCapture(0)
    with GestureRecognizer() as rec:
        while True:
            ok, img = cap.read()
            if not ok:
                break
            res = rec.process(img, draw=True)
            text = f"found={res.hand_found} raw={res.raw} stable={res.gesture} payload={res.payload}"
            cv2.putText(img, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)
            cv2.imshow("hand_gesture ONNX test", img)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    cap.release()
    cv2.destroyAllWindows()