"""main.py - Phiên bản bất đồng bộ tối ưu cho Raspberry Pi 4B (RTSP Camera + AI).

Kiến trúc 3 luồng tách biệt:
1. CameraStream Thread: Đọc luồng RTSP liên tục, loại bỏ trễ tích lũy.
2. AsyncAIWorker Thread: Chạy nhận diện khuôn mặt + cử chỉ tay ONNX độc lập ở nền.
3. Main Loop (30 FPS): Cập nhật giao diện mượt mà, xử lý phím bấm và điều tiết nhịp khung hình.
"""

import argparse
import logging
import os
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import face_recognition
import numpy as np

from camera_stream import CameraStream
from hand_gesture import GestureRecognizer

# Dành 2 nhân cho OpenCV, chừa tài nguyên cho ONNX Runtime, luồng RTSP và hệ điều hành
cv2.setNumThreads(2)

LOGGER = logging.getLogger("FaceHandController")
BASE_DIR = Path(__file__).resolve().parent

# --- CẤU HÌNH HỆ THỐNG ------------------------------------------------------------
TEAM_MEMBERS = [
    ("Team Member", "team_member_1.jpg"),
    ("Team Member", "team_member_2.jpg"),
]
DEFAULT_CAMERA_SOURCE = "rtsp://admin:VZBRIC@192.168.0.105:554/ch1/sub"

# Nhịp khung hình mục tiêu: tách riêng vòng lặp hiển thị và vòng lặp AI để tránh quá nhiệt Pi 4B
TARGET_FPS = 20
AI_TARGET_FPS = 12

# Tối ưu hóa nhận diện khuôn mặt cho luồng /ch1/sub (640x360)
FACE_SCALE = 0.5         # 640x360 -> 320x180 px
FACE_TOLERANCE = 0.53    # Ngưỡng khoảng cách 128D phù hợp với camera IP

# Thời gian và tần suất (giây)
TRACK_INTERVAL_AUTH = 0.35     # Tần suất quét vị trí mặt khi ĐÃ CẤP QUYỀN
DETECT_INTERVAL_LOCKED = 0.30  # Tần suất quét mặt khi đang KHÓA
REVERIFY_INTERVAL_AUTH = 3.0   # Tần suất tái xác thực vector 128D khi ĐÃ CẤP QUYỀN
FACE_LOST_GRACE_PERIOD = 1.0   # Cho phép mất mặt tối đa 1.0s trước khi khóa
AUTH_CONFIRM_CHECKS = 2        # Số lần khớp mặt liên tiếp để mở khóa
AUTH_TIMEOUT_SECONDS = 30.0    # Thời hạn tối đa một phiên điều khiển
REAUTH_DELAY_SECONDS = 1.0     # Thời gian chờ trước khi quét lại sau khi khóa

WINDOW_NAME = "Pi4 Face & Hand Gesture Controller"

# Haar Cascade nhanh hơn dlib HOG 5x-10x trên Pi 4B; fallback về dlib HOG nếu thiếu file XML
_CASCADE_PATH = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
_FACE_CASCADE = cv2.CascadeClassifier(str(_CASCADE_PATH)) if _CASCADE_PATH.is_file() else None

def load_team_members() -> Tuple[List[np.ndarray], List[str]]:
    """Tải và tính toán trước đặc trưng (128D embeddings) cho các thành viên nhóm."""
    encodings, names = [], []
    for name, filename in TEAM_MEMBERS:
        image_path = BASE_DIR / filename
        if not image_path.is_file():
            raise FileNotFoundError(f"Khong tim thay anh mau thanh vien: {image_path}")
        image = face_recognition.load_image_file(str(image_path))
        locations = face_recognition.face_locations(image)
        if len(locations) != 1:
            raise ValueError(
                f"Anh {filename} phai co dung 1 khuon mat (tim thay {len(locations)})."
            )
        encoded = face_recognition.face_encodings(image, locations)
        if not encoded:
            raise ValueError(f"Khong trich xuat duoc dac trung mat tu: {filename}")
        encodings.append(encoded[0])
        names.append(name)
        LOGGER.info("Da nap thanh vien hop le: '%s' tu file %s", name, filename)
    return encodings, names


def detect_face_locations_fast(frame: np.ndarray, scale: float = FACE_SCALE):
    """Tìm nhanh vị trí các khuôn mặt trên ảnh thu nhỏ (ưu tiên Haar Cascade, fallback HOG)."""
    small = cv2.resize(frame, (0, 0), fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR)
    if _FACE_CASCADE is not None and not _FACE_CASCADE.empty():
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        rects = _FACE_CASCADE.detectMultiScale(
            gray, scaleFactor=1.15, minNeighbors=5, minSize=(36, 36)
        )
        locations = [(y, x + w, y + h, x) for (x, y, w, h) in rects]
    else:
        rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
        locations = face_recognition.face_locations(rgb)

    scale_y = frame.shape[0] / small.shape[0]
    scale_x = frame.shape[1] / small.shape[1]

    upscaled_boxes = []
    for top, right, bottom, left in locations:
        box = (
            round(top * scale_y),
            round(right * scale_x),
            round(bottom * scale_y),
            round(left * scale_x),
        )
        upscaled_boxes.append((box, (top, right, bottom, left)))
    return None, upscaled_boxes


def recognize_single_face(
    bgr_frame: np.ndarray,
    full_box: Tuple[int, int, int, int],
    known_encodings: List[np.ndarray],
) -> Optional[int]:
    """Trích xuất 128D chỉ trên vùng crop quanh khuôn mặt để tránh convert RGB toàn khung hình."""
    fh, fw = bgr_frame.shape[:2]
    top, right, bottom, left = full_box
    pad_w = int((right - left) * 0.25)
    pad_h = int((bottom - top) * 0.25)
    x0 = max(0, left - pad_w)
    y0 = max(0, top - pad_h)
    x1 = min(fw, right + pad_w)
    y1 = min(fh, bottom + pad_h)

    crop_bgr = bgr_frame[y0:y1, x0:x1]
    if crop_bgr.size == 0:
        return None
    rgb_crop = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
    local_box = (top - y0, right - x0, bottom - y0, left - x0)
    encodings = face_recognition.face_encodings(rgb_crop, [local_box])
    if not encodings:
        return None
    distances = face_recognition.face_distance(known_encodings, encodings[0])
    best_idx = int(np.argmin(distances))
    best_dist = float(distances[best_idx])
    LOGGER.info("Face distance: %.3f (nguong <= %.2f)", best_dist, FACE_TOLERANCE)
    if best_dist <= FACE_TOLERANCE:
        return best_idx
    return None


@dataclass
class AuthorizationManager:
    """Máy trạng thái xác thực tối ưu cho tài nguyên nhúng Pi 4B."""

    member_idx: Optional[int] = None
    candidate_idx: Optional[int] = None
    confirm_count: int = 0
    expires_at: float = 0.0
    retry_at: float = 0.0
    last_face_seen: float = 0.0
    last_reverify: float = 0.0
    status: str = "LOCKED: Scanning for face..."

    def lock(self, now: float, reason: str):
        self.member_idx = None
        self.candidate_idx = None
        self.confirm_count = 0
        self.expires_at = 0.0
        self.retry_at = now + REAUTH_DELAY_SECONDS
        self.status = reason

    @property
    def is_authorized(self) -> bool:
        return self.member_idx is not None


@dataclass
class GestureFilter:
    """Bộ lọc chống rung cử chỉ (debounce) và giới hạn tần suất gửi lệnh."""

    candidate: Optional[str] = None
    since: float = 0.0
    last_sent: float = float("-inf")
    hold_seconds: float = 0.4         # Giữ cử chỉ ổn định trong 0.4s
    interval_seconds: float = 0.8     # Khoảng cách tối thiểu giữa 2 lần gửi lệnh cùng loại

    def update(self, command: Optional[str], now: float) -> Optional[str]:
        if command != self.candidate:
            self.candidate = command
            self.since = now

        if command is None:
            return None

        if (now - self.since >= self.hold_seconds
                and now - self.last_sent >= self.interval_seconds):
            self.last_sent = now
            return command
        return None


# --- KHU VỰC GIAO TIẾP STM32 / BLUE PILL QUA UART (TODO) ----------------------------
def dispatch_command(command: str, payload: Optional[bytes]):
    """Gửi 2 byte mã lệnh cử chỉ hợp lệ (E/F/G/H) tới STM32 Blue Pill qua UART."""
    hex_str = payload.hex(" ").upper() if payload else "--"
    LOGGER.info(">>> GUI LENH DIEU KHIEN: %s (payload=%s)", command, hex_str)
    # TODO: ser.write(payload) - Nhóm phát triển phần cứng sẽ điền tại đây


def request_stop(reason: str):
    """Gửi lệnh dừng/trạng thái an toàn tới động cơ qua UART khi mất quyền hoặc mất dấu tay."""
    LOGGER.info("--- DUNG DONG CO: %s", reason)
    # TODO: Gửi frame/lệnh dừng an toàn qua UART tới Blue Pill


# ----------------------------------------------------------------------------------


class AsyncAIWorker:
    """Chạy nhận diện mặt và cử chỉ ở thread riêng để không làm nghẽn vòng lặp 30 FPS."""

    def __init__(
        self,
        known_encodings: List[np.ndarray],
        known_names: List[str],
        gesture_recognizer: GestureRecognizer,
    ):
        self.known_encodings = known_encodings
        self.known_names = known_names
        self.gesture_recognizer = gesture_recognizer

        self._frame_lock = threading.Lock()
        self._state_lock = threading.Lock()
        self._latest_frame: Optional[np.ndarray] = None
        self._stopped = False

        # Trạng thái nội bộ do worker quản lý
        self._auth = AuthorizationManager()
        self._gesture_filter = GestureFilter()
        self._hand_active = False
        self._manual_lock_reason: Optional[str] = None

        # Snapshot chia sẻ an toàn sang luồng hiển thị chính
        self._faces_boxes: List[Tuple[Tuple[int, int, int, int], Optional[str]]] = []
        self._command: Optional[str] = None
        self._status: str = self._auth.status
        self._is_authorized: bool = False
        self._expires_at: float = 0.0
        self._ai_fps: float = 0.0

        self._thread = threading.Thread(target=self._run, name="AIWorker", daemon=True)

    def start(self) -> "AsyncAIWorker":
        self._thread.start()
        return self

    def submit_frame(self, frame: np.ndarray):
        """Ghi đè frame mới nhất cho AI xử lý (luôn bỏ qua frame cũ chưa kịp xử lý)."""
        with self._frame_lock:
            self._latest_frame = frame

    def request_manual_lock(self, reason: str = "LOCKED: Khoa chu dong bang phim 'r'"):
        """Yêu cầu khóa hệ thống an toàn từ luồng giao diện."""
        with self._state_lock:
            self._manual_lock_reason = reason

    def get_snapshot(self):
        """Lấy bản sao nhanh trạng thái hiện tại để vẽ HUD ở 30 FPS."""
        with self._state_lock:
            return (
                self._is_authorized,
                self._status,
                self._expires_at,
                self._command,
                list(self._faces_boxes),
                self._ai_fps,
            )

    def stop(self):
        self._stopped = True
        if self._thread.is_alive():
            self._thread.join(timeout=1.5)

    def _reset_control_state(self, now: float, reason: str):
        self._auth.lock(now, reason)
        request_stop(reason)
        self._gesture_filter = GestureFilter()
        self.gesture_recognizer.reset()
        self._hand_active = False

    def _run(self):
        last_scan_time = 0.0
        last_track_time = 0.0
        previous_status = None
        local_boxes: List[Tuple[Tuple[int, int, int, int], Optional[str]]] = []

        ai_count = 0
        ai_fps_start = time.monotonic()
        ai_fps = 0.0
        ai_budget = 1.0 / AI_TARGET_FPS

        while not self._stopped:
            with self._frame_lock:
                frame = self._latest_frame
                self._latest_frame = None

            if frame is None:
                time.sleep(0.005)
                continue

            now = time.monotonic()
            ai_count += 1
            if now - ai_fps_start >= 1.0:
                ai_fps = ai_count / (now - ai_fps_start)
                ai_count = 0
                ai_fps_start = now

            # Kiểm tra yêu cầu khóa thủ công từ phím 'r'
            with self._state_lock:
                manual_reason = self._manual_lock_reason
                self._manual_lock_reason = None
            if manual_reason is not None:
                self._reset_control_state(now, manual_reason)
                local_boxes = []

            # ------------------------------------------------------------------
            # GIAI ĐOẠN 1: QUẢN LÝ XÁC THỰC KHUÔN MẶT
            # ------------------------------------------------------------------
            if not self._auth.is_authorized:
                if now >= self._auth.retry_at and (now - last_scan_time >= DETECT_INTERVAL_LOCKED):
                    last_scan_time = now
                    _, boxes = detect_face_locations_fast(frame, FACE_SCALE)

                    local_boxes = []
                    if len(boxes) == 0:
                        self._auth.candidate_idx = None
                        self._auth.confirm_count = 0
                        self._auth.status = "LOCKED: Khong thay khuon mat"
                    elif len(boxes) > 1:
                        self._auth.candidate_idx = None
                        self._auth.confirm_count = 0
                        self._auth.status = "LOCKED: Phat hien nhieu nguoi (>1)"
                        for box, _ in boxes:
                            local_boxes.append((box, "Canh bao: Nhieu mat"))
                    else:
                        box, _ = boxes[0]
                        matched_idx = recognize_single_face(frame, box, self.known_encodings)
                        if matched_idx is not None:
                            name = self.known_names[matched_idx]
                            local_boxes.append((box, name))
                            if matched_idx != self._auth.candidate_idx:
                                self._auth.candidate_idx = matched_idx
                                self._auth.confirm_count = 0

                            self._auth.confirm_count += 1
                            self._auth.status = (
                                f"VERIFYING: {name} ({self._auth.confirm_count}/{AUTH_CONFIRM_CHECKS})"
                            )

                            if self._auth.confirm_count >= AUTH_CONFIRM_CHECKS:
                                self._auth.member_idx = matched_idx
                                self._auth.expires_at = now + AUTH_TIMEOUT_SECONDS
                                self._auth.last_face_seen = now
                                self._auth.last_reverify = now
                                self._auth.status = f"AUTHORIZED: {name}"
                                LOGGER.info(">>> XAC THUC THANH CONG: %s duoc phep dieu khien!", name)
                        else:
                            self._auth.candidate_idx = None
                            self._auth.confirm_count = 0
                            self._auth.status = "LOCKED: Nguoi la (Khong co quyen)"
                            local_boxes.append((box, "Unknown"))
            else:
                if now >= self._auth.expires_at:
                    self._reset_control_state(now, "LOCKED: Het gio cap quyen (Timeout)")
                    local_boxes = []
                elif now - last_track_time >= TRACK_INTERVAL_AUTH:
                    last_track_time = now
                    _, boxes = detect_face_locations_fast(frame, FACE_SCALE)

                    if len(boxes) == 0:
                        if now - self._auth.last_face_seen > FACE_LOST_GRACE_PERIOD:
                            self._reset_control_state(now, "LOCKED: Mat dau khuon mat")
                            local_boxes = []
                    elif len(boxes) > 1:
                        self._reset_control_state(now, "LOCKED: Phat hien nhieu nguoi xen vao")
                        local_boxes = []
                    else:
                        self._auth.last_face_seen = now
                        box, _ = boxes[0]
                        member_idx = self._auth.member_idx
                        if member_idx is not None:
                            local_boxes = [(box, self.known_names[member_idx])]

                            if now - self._auth.last_reverify >= REVERIFY_INTERVAL_AUTH:
                                self._auth.last_reverify = now
                                matched_idx = recognize_single_face(frame, box, self.known_encodings)
                                if matched_idx != member_idx:
                                    self._reset_control_state(
                                        now, "LOCKED: Phat hien doi nguoi dieu khien"
                                    )
                                    local_boxes = []

            if self._auth.status != previous_status:
                LOGGER.info("Trang thai: %s", self._auth.status)
                previous_status = self._auth.status

            # ------------------------------------------------------------------
            # GIAI ĐOẠN 2: NHẬN DẠNG CỬ CHỈ TAY (CHỈ KHI ĐÃ CẤP QUYỀN)
            # ------------------------------------------------------------------
            command = None
            if self._auth.is_authorized:
                hand_roi = None
                if local_boxes:
                    (top, right, bottom, left), _ = local_boxes[0]
                    fh, fw = frame.shape[:2]
                    face_w = right - left
                    face_h = bottom - top
                    x0 = max(0, int(left - 2.5 * face_w))
                    y0 = max(0, int(top - 0.5 * face_h))
                    x1 = min(fw, int(right + 2.5 * face_w))
                    y1 = min(fh, int(bottom + 3.0 * face_h))
                    if (x1 - x0) > 80 and (y1 - y0) > 80:
                        hand_roi = (x0, y0, x1, y1)

                res = self.gesture_recognizer.process(frame, draw=False, roi=hand_roi)
                command = res.gesture
                payload = res.payload

                if self._hand_active and command is None:
                    request_stop("Khong con cu chi hop le")
                self._hand_active = command is not None

                accepted_command = self._gesture_filter.update(command, now)
                if accepted_command is not None:
                    dispatch_command(accepted_command, payload)

            # Cập nhật snapshot cho luồng hiển thị chính
            with self._state_lock:
                self._is_authorized = self._auth.is_authorized
                self._status = self._auth.status
                self._expires_at = self._auth.expires_at
                self._command = command
                self._faces_boxes = list(local_boxes)
                self._ai_fps = ai_fps

            # Điều tiết nhịp AI để CPU không bão hòa 100% gây quá nhiệt (thermal throttling)
            cycle_elapsed = time.monotonic() - now
            ai_sleep = ai_budget - cycle_elapsed
            if ai_sleep > 0:
                time.sleep(ai_sleep)


def main():
    parser = argparse.ArgumentParser(description="Pi 4B Async Face & Gesture Controller")
    parser.add_argument(
        "--camera",
        default=str(DEFAULT_CAMERA_SOURCE),
        help="Nguồn camera: 0 (webcam) hoặc URL RTSP của IP camera",
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Chạy ở chế độ không màn hình (bỏ qua cv2.imshow, thích hợp khi chạy qua SSH)",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
    )

    show_gui = not args.headless
    if os.name != "nt" and not os.environ.get("DISPLAY"):
        LOGGER.info("Phat hien moi truong khong co man hinh (DISPLAY khong ton tai). Tu dong bat --headless.")
        show_gui = False

    camera_src = int(args.camera) if args.camera.isdigit() else args.camera

    known_encodings, known_names = load_team_members()
    gesture_recognizer = GestureRecognizer()

    camera = CameraStream(src=camera_src, name="Pi4Camera").start()
    ai_worker = AsyncAIWorker(known_encodings, known_names, gesture_recognizer).start()

    last_frame_id = -1
    display_frame: Optional[np.ndarray] = None

    frame_budget = 1.0 / TARGET_FPS
    frame_count = 0
    fps_start_time = time.monotonic()
    current_fps = 0.0

    LOGGER.info("He thong bat dong bo da khoi dong! Target FPS: %d | GUI: %s", TARGET_FPS, "BAT" if show_gui else "TAT")
    LOGGER.info("Nhan 'q' de thoat, 'r' de khoa va xac thuc lai.")

    try:
        while camera.is_running():
            grabbed, new_frame, new_id = camera.read(last_frame_id)
            if not grabbed or new_frame is None:
                # Chưa có frame mới từ camera: chỉ xử lý phím bấm nhẹ và nhường CPU
                if show_gui:
                    key = cv2.waitKey(1) & 0xFF
                    if key == ord("q"):
                        break
                    if key == ord("r"):
                        ai_worker.request_manual_lock("LOCKED: Khoa chu dong bang phim 'r'")
                time.sleep(0.005)
                continue

            # Chỉ chạy tiếp khi có khung hình MỚI thực sự từ camera
            last_frame_id = new_id
            ai_worker.submit_frame(new_frame.copy() if show_gui else new_frame)

            now = time.monotonic()
            frame_count += 1
            if now - fps_start_time >= 1.0:
                current_fps = frame_count / (now - fps_start_time)
                frame_count = 0
                fps_start_time = now

            if show_gui:
                canvas = new_frame
                is_auth, status, expires_at, command, faces_boxes, ai_fps = ai_worker.get_snapshot()

                for (top, right, bottom, left), label in faces_boxes:
                    color = (0, 255, 0) if is_auth else (0, 0, 255)
                    cv2.rectangle(canvas, (left, top), (right, bottom), color, 2)
                    if label:
                        cv2.putText(
                            canvas, label, (left, max(20, top - 8)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2,
                        )

                color_hud = (0, 255, 0) if is_auth else (0, 0, 255)
                time_remain = max(0.0, expires_at - now) if is_auth else 0.0
                info_line1 = f"{status}" + (f" | Con: {time_remain:.1f}s" if is_auth else "")
                info_line2 = f"Lenh: {command or '--'} | Cam: {current_fps:.1f} FPS | AI: {ai_fps:.1f} FPS"

                cv2.putText(canvas, info_line1, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color_hud, 2)
                cv2.putText(canvas, info_line2, (10, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
                cv2.putText(canvas, "q: Thoat | r: Khoa thu cong", (10, 78), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

                cv2.imshow(WINDOW_NAME, canvas)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                if key == ord("r"):
                    ai_worker.request_manual_lock("LOCKED: Khoa chu dong bang phim 'r'")

                if cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
                    break

            # Điều tiết thời gian ngủ để giữ ổn định nhịp TARGET_FPS
            elapsed = time.monotonic() - now
            sleep_time = frame_budget - elapsed
            if sleep_time > 0:
                time.sleep(sleep_time)

    except KeyboardInterrupt:
        LOGGER.info("Nhan tin hieu dung tu ban phim (Ctrl+C).")
    except Exception:
        LOGGER.exception("Chuong trinh dung do ngoai le he thong")
    finally:
        ai_worker.stop()
        request_stop("Chuong trinh ket thuc")
        camera.stop()
        gesture_recognizer.close()
        if show_gui:
            cv2.destroyAllWindows()
        LOGGER.info("Da don dep tai nguyen va thoat an toan.")


if __name__ == "__main__":
    main()