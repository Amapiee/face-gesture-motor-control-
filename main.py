"""main.py - Phiên bản tối ưu hóa cho Raspberry Pi 4B (RTSP Camera + AI).

Các tối ưu hóa chuyên sâu cho Pi 4B:
1. Threaded Camera: Đọc camera IP (RTSP) trong luồng riêng (camera_stream.py), chống trễ tích lũy.
2. Dual-tier Face Tracking:
   - Khi LOCKED: Chỉ chạy nhận diện mặt định kỳ (3-4 lần/giây), không chiếm dụng 100% CPU.
   - Khi AUTHORIZED: Chỉ dùng face_locations nhanh (scale 0.25, ~40ms) để theo dõi sự hiện diện.
   - Chỉ tái xác thực vector 128D định kỳ (mỗi 3 giây) hoặc khi có người lạ/nhiều người.
3. Grace Period chống chớp mắt/rung: Cho phép mất mặt tạm thời 1.0s trước khi khóa hoàn toàn.
4. Tự động hỗ trợ Headless (SSH không màn hình): Bỏ qua cv2.imshow khi chạy không có GUI.
5. Hiển thị FPS thực tế để kiểm chứng hiệu năng trên Pi 4.
"""

import argparse
import logging
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import face_recognition
import numpy as np

from camera_stream import CameraStream
from hand_gesture import GestureRecognizer

cv2.setNumThreads(3)

LOGGER = logging.getLogger("FaceHandController")
BASE_DIR = Path(__file__).resolve().parent

# --- CẤU HÌNH HỆ THỐNG ------------------------------------------------------------
TEAM_MEMBERS = [("Team Member", "team_member_1.jpg"), ("Team Member", "team_member_2.jpg")]
DEFAULT_CAMERA_SOURCE = "rtsp://admin:VZBRIC@192.168.0.105:554/ch1/sub"

# Tối ưu hóa xử lý ảnh trên Pi 4B
FACE_SCALE = 0.25  # Thu nhỏ về 25% (vd: 640x480 -> 160x120) giúp tìm khuôn mặt siêu nhanh
FACE_TOLERANCE = 0.45  # Ngưỡng khoảng cách nhận dạng (càng nhỏ càng nghiêm ngặt)

# Thời gian và tần suất (giây)
TRACK_INTERVAL_AUTH = 0.15 # Tần suất quét mặt khi ĐÃ CẤP QUYỀN (6-7 lần/giây)
DETECT_INTERVAL_LOCKED = 0.2  # Tần suất quét mặt khi đang KHÓA (5 lần/giây)
REVERIFY_INTERVAL_AUTH = 3.0   # Tần suất xác thực lại danh tính 128D khi ĐÃ CẤP QUYỀN
FACE_LOST_GRACE_PERIOD = 1.0   # Cho phép mất mặt tối đa 1.0s (tránh nháy khóa do chớp mắt/quay đầu nhẹ)
AUTH_CONFIRM_CHECKS = 2        # Số lần nhận dạng đúng liên tiếp trước khi cấp quyền
AUTH_TIMEOUT_SECONDS = 30.0    # Thời hạn tối đa của một phiên điều khiển
REAUTH_DELAY_SECONDS = 1.0     # Thời gian chờ trước khi cho phép quét lại sau khi bị khóa

WINDOW_NAME = "Pi4 Face & Hand Gesture Controller"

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
        LOGGER.info("Da nạp thanh vien hop le: '%s' tu file %s", name, filename)
    return encodings, names


def detect_face_locations_fast(frame: np.ndarray, scale: float = FACE_SCALE):
    """Tìm nhanh vị trí các khuôn mặt trên ảnh thu nhỏ (HOG detector)."""
    small = cv2.resize(frame, (0, 0), fx=scale, fy=scale)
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
    return rgb, upscaled_boxes


def recognize_single_face(
    bgr_frame: np.ndarray,
    full_box: Tuple[int, int, int, int],
    known_encodings: List[np.ndarray],
) -> Optional[int]:
    """Trích xuất 128D trên khung hình gốc tại đúng vùng mặt đã phát hiện."""
    rgb_full = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
    encodings = face_recognition.face_encodings(rgb_full, [full_box])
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


# --- KHU VỰC GIAO TIẾP STM32 / BLUE PILL (TODO) -----------------------------------
def dispatch_command(command: str, payload: Optional[bytes]):
    """Gửi chuỗi byte cử chỉ hợp lệ tới STM32 Blue Pill qua SPI."""
    LOGGER.info(">>> GUI LENH DIEU KHIEN: %s (payload=%s)", command, payload)
    # TODO: spi.xfer2(list(payload)) - Nhóm phát triển phần cứng sẽ điền tại đây


def request_stop(reason: str):
    """Gửi lệnh dừng khẩn cấp/an toàn tới động cơ khi mất quyền hoặc mất dấu tay."""
    LOGGER.info("--- DUNG DONG CO: %s", reason)
    # TODO: Gửi byte dừng (vd: 0x00) qua SPI tới Blue Pill


# ----------------------------------------------------------------------------------


def main():
    parser = argparse.ArgumentParser(description="Pi 4B Face & Gesture Controller")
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

    # Tự động phát hiện headless trên Linux nếu không có biến môi trường DISPLAY
    show_gui = not args.headless
    if os.name != "nt" and not os.environ.get("DISPLAY"):
        LOGGER.info("Phat hien moi truong khong co man hinh (DISPLAY khong ton tai). Tu dong bat che do --headless.")
        show_gui = False

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
    )

    # Chuyển đổi nguồn camera
    camera_src = int(args.camera) if args.camera.isdigit() else args.camera

    known_encodings, known_names = load_team_members()
    gesture_recognizer = GestureRecognizer()
    auth = AuthorizationManager()
    gesture_filter = GestureFilter()

    # Khởi động luồng đọc camera chuyên dụng chống delay
    camera = CameraStream(src=camera_src, name="Pi4Camera")
    camera.start()

    last_track_time = 0.0
    last_scan_time = 0.0
    last_frame_id = -1
    previous_status = None
    hand_active = False

    # Đo lường hiệu năng FPS
    frame_count = 0
    fps_start_time = time.monotonic()
    current_fps = 0.0

    current_faces_boxes: List[Tuple[Tuple[int, int, int, int], Optional[str]]] = []

    LOGGER.info("He thong da khoi dong xong! Che do GUI: %s", "BAT" if show_gui else "TAT (Headless)")
    LOGGER.info("Nhan 'q' de thoat, 'r' de khoa va xac thuc lai.")

    try:
        while camera.is_running():
            grabbed, frame, last_frame_id = camera.read(last_frame_id)
            if not grabbed or frame is None:
                time.sleep(0.01)
                continue

            now = time.monotonic()
            frame_count += 1

            # Cập nhật FPS mỗi giây
            if now - fps_start_time >= 1.0:
                current_fps = frame_count / (now - fps_start_time)
                frame_count = 0
                fps_start_time = now

            # ----------------------------------------------------------------------
            # GIAI ĐOẠN 1: QUẢN LÝ XÁC THỰC KHUÔN MẶT
            # ----------------------------------------------------------------------
            if not auth.is_authorized:
                # Trạng thái KHÓA: Quét định kỳ để tiết kiệm CPU cho Pi 4B
                if now >= auth.retry_at and (now - last_scan_time >= DETECT_INTERVAL_LOCKED):
                    last_scan_time = now
                    rgb_small, boxes = detect_face_locations_fast(frame, FACE_SCALE)

                    current_faces_boxes = []
                    if len(boxes) == 0:
                        auth.candidate_idx = None
                        auth.confirm_count = 0
                        auth.status = "LOCKED: Khong thay khuon mat"
                    elif len(boxes) > 1:
                        auth.candidate_idx = None
                        auth.confirm_count = 0
                        auth.status = "LOCKED: Phat hien nhieu nguoi (>1)"
                        for box, _ in boxes:
                            current_faces_boxes.append((box, "Canh bao: Nhieu mat"))
                    else:
                        # Có đúng 1 khuôn mặt: tiến hành so khớp danh tính
                        box, small_loc = boxes[0]
                        matched_idx = recognize_single_face(frame, box, known_encodings)
                        if matched_idx is not None:
                            name = known_names[matched_idx]
                            current_faces_boxes.append((box, name))
                            if matched_idx != auth.candidate_idx:
                                auth.candidate_idx = matched_idx
                                auth.confirm_count = 0

                            auth.confirm_count += 1
                            auth.status = f"VERIFYING: {name} ({auth.confirm_count}/{AUTH_CONFIRM_CHECKS})"

                            if auth.confirm_count >= AUTH_CONFIRM_CHECKS:
                                auth.member_idx = matched_idx
                                auth.expires_at = now + AUTH_TIMEOUT_SECONDS
                                auth.last_face_seen = now
                                auth.last_reverify = now
                                auth.status = f"AUTHORIZED: {name}"
                                LOGGER.info(">>> XAC THUC THANH CONG: %s duoc phep dieu khien!", name)
                        else:
                            auth.candidate_idx = None
                            auth.confirm_count = 0
                            auth.status = "LOCKED: Nguoi la (Khong co quyen)"
                            current_faces_boxes.append((box, "Unknown"))

            else:
                # Trạng thái ĐÃ CẤP QUYỀN: Tối ưu tối đa cho Pi 4B
                # 1. Kiểm tra timeout tổng thể
                if now >= auth.expires_at:
                    auth.lock(now, "LOCKED: Het gio cap quyen (Timeout)")
                    request_stop(auth.status)
                    gesture_filter = GestureFilter()
                    gesture_recognizer.reset()
                    hand_active = False

                elif now - last_track_time >= TRACK_INTERVAL_AUTH:
                    # 2. Theo dõi mặt nhanh (chỉ kiểm tra vị trí/số lượng mặt)
                    last_track_time = now
                    rgb_small, boxes = detect_face_locations_fast(frame, FACE_SCALE)

                    if len(boxes) == 0:
                        # Nếu mất mặt, chờ hết thời gian grace period mới khóa
                        if now - auth.last_face_seen > FACE_LOST_GRACE_PERIOD:
                            auth.lock(now, "LOCKED: Mat dau khuon mat")
                            request_stop(auth.status)
                            gesture_filter = GestureFilter()
                            gesture_recognizer.reset()
                            hand_active = False
                    elif len(boxes) > 1:
                        # Xuất hiện người thứ 2 xen vào: khóa ngay lập tức vì an toàn
                        auth.lock(now, "LOCKED: Phat hien nhieu nguoi xen vao")
                        request_stop(auth.status)
                        gesture_filter = GestureFilter()
                        gesture_recognizer.reset()
                        hand_active = False
                    else:
                        # Đúng 1 mặt: Cập nhật thời điểm nhìn thấy
                        auth.last_face_seen = now
                        box, small_loc = boxes[0]
                        member_idx = auth.member_idx
                        if member_idx is None:
                            continue
                        current_faces_boxes = [(box, known_names[member_idx])]

                        # Tái xác thực danh tính định kỳ (mỗi 3s)
                        if now - auth.last_reverify >= REVERIFY_INTERVAL_AUTH:
                            auth.last_reverify = now
                            matched_idx = recognize_single_face(frame, box, known_encodings)
                            if matched_idx != member_idx:
                                auth.lock(now, "LOCKED: Phat hien doi nguoi dieu khien")
                                request_stop(auth.status)
                                gesture_filter = GestureFilter()
                                gesture_recognizer.reset()
                                hand_active = False
                                
            # In log khi trạng thái hệ thống thay đổi
            if auth.status != previous_status:
                LOGGER.info("Trang thai: %s", auth.status)
                previous_status = auth.status

            # ----------------------------------------------------------------------
            # GIAI ĐOẠN 2: NHẬN DẠNG CỬ CHỈ TAY (CHỈ KHI ĐÃ CẤP QUYỀN)
            # ----------------------------------------------------------------------
            command = None
            if auth.is_authorized:
                hand_roi = None
                if current_faces_boxes:
                    (top, right, bottom, left), _ = current_faces_boxes[0]
                    fh, fw = frame.shape[:2]
                    face_w = right - left
                    face_h = bottom - top
                    # Mở rộng vùng quanh người: ngang ±2.5x chiều rộng mặt, dọc từ trên đầu xuống 3.5x chiều cao mặt
                    x0 = max(0, int(left - 2.5 * face_w))
                    y0 = max(0, int(top - 0.5 * face_h))
                    x1 = min(fw, int(right + 2.5 * face_w))
                    y1 = min(fh, int(bottom + 3.0 * face_h))
                    if (x1 - x0) > 80 and (y1 - y0) > 80:
                        hand_roi = (x0, y0, x1, y1)

                # Xử lý MediaPipe bàn tay (chỉ vẽ lên ảnh khi bật GUI để tiết kiệm CPU)
                res = gesture_recognizer.process(frame, draw=show_gui)
                command = res.gesture
                payload = res.payload

                if hand_active and command is None:
                    request_stop("Khong con cu chi hop le")
                hand_active = command is not None

                accepted_command = gesture_filter.update(command, now)
                if accepted_command is not None:
                    dispatch_command(accepted_command, payload)

            # ----------------------------------------------------------------------
            # GIAI ĐOẠN 3: HIỂN THỊ GUI / HEADLESS HANDLING
            # ----------------------------------------------------------------------
            if show_gui:
                # Vẽ bounding box khuôn mặt
                for (top, right, bottom, left), label in current_faces_boxes:
                    color = (0, 255, 0) if auth.is_authorized else (0, 0, 255)
                    cv2.rectangle(frame, (left, top), (right, bottom), color, 2)
                    cv2.putText(
                        frame, label, (left, max(20, top - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2
                    )

                # Vẽ thanh thông tin trạng thái & FPS
                color_hud = (0, 255, 0) if auth.is_authorized else (0, 0, 255)
                time_remain = max(0.0, auth.expires_at - now) if auth.is_authorized else 0.0
                info_line1 = f"{auth.status}" + (f" | Con: {time_remain:.1f}s" if auth.is_authorized else "")
                info_line2 = f"Lenh: {command or '--'} | FPS Pi: {current_fps:.1f}"

                cv2.putText(frame, info_line1, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color_hud, 2)
                cv2.putText(frame, info_line2, (10, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
                cv2.putText(frame, "q: Thoat | r: Khoa thu cong", (10, 78), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

                cv2.imshow(WINDOW_NAME, frame)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                if key == ord("r"):
                    auth.lock(now, "LOCKED: Khoa chu dong bang phim 'r'")
                    request_stop(auth.status)
                    gesture_filter = GestureFilter()
                    gesture_recognizer.reset()
                    hand_active = False

                if cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
                    break
            else:
                # Chế độ Headless: Nhường CPU nhẹ
                time.sleep(0.002)

    except KeyboardInterrupt:
        LOGGER.info("Nhan tin hieu dung tu ban phim (Ctrl+C).")
    except Exception:
        LOGGER.exception("Chuong trinh dung do ngoai le he thong")
    finally:
        request_stop("Chuong trinh ket thuc")
        camera.stop()
        gesture_recognizer.close()
        if show_gui:
            cv2.destroyAllWindows()
        LOGGER.info("Da don dep tai nguyen va thoat an toan.")


if __name__ == "__main__":
    main()
