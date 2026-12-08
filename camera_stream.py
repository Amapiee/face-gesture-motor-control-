"""camera_stream.py - Threaded RTSP & Webcam Video Stream cho Raspberry Pi 4B.

Khắc phục triệt để vấn đề:
1. Độ trễ tích lũy (Latency accumulation) do bộ đệm hàng đợi (buffer) của OpenCV khi xử lý chậm.
2. Tự động kết nối lại (auto-reconnect) nếu luồng RTSP camera IP bị ngắt kết nối.
3. Chạy độc lập trên một worker thread ngầm, luôn trả về khung hình mới nhất (latest frame).
"""

import logging
import os
import threading
import time
from typing import Optional, Tuple, Union

import cv2
import numpy as np

LOGGER = logging.getLogger(__name__)

# Cấu hình tối ưu độ trễ cho OpenCV FFMPEG khi đọc luồng RTSP
os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp|fflags;nobuffer|max_delay;500000"


class CameraStream:
    """Đọc video đa luồng, loại bỏ hoàn toàn hiện tượng delay tích lũy."""

    def __init__(
        self,
        src: Union[int, str] = 0,
        reconnect_delay: float = 2.0,
        name: str = "CameraStreamThread",
    ):
        self.src = src
        self.reconnect_delay = reconnect_delay
        self.name = name

        self._capture: Optional[cv2.VideoCapture] = None
        self._frame: Optional[np.ndarray] = None
        self._grabbed: bool = False
        self._stopped: bool = False
        self._lock = threading.Lock()
        self._thread: Optional[threading.Thread] = None
        self._frame_id: int = 0

        self._init_capture()

    def _init_capture(self) -> bool:
        """Khởi tạo hoặc kết nối lại VideoCapture."""
        if self._capture is not None:
            try:
                self._capture.release()
            except Exception:
                pass

        LOGGER.info("[%s] Dang ket noi toi nguon camera: %s", self.name, self.src)
        self._capture = cv2.VideoCapture(self.src)

        if isinstance(self.src, int):
            # Với USB Webcam: ép độ phân giải tối ưu cho Pi 4 (640x480 để giữ FPS cao)
            self._capture.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            self._capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            self._capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        if not self._capture.isOpened():
            LOGGER.warning("[%s] Chua the mo camera: %s", self.name, self.src)
            return False

        LOGGER.info("[%s] Ket noi camera thanh cong!", self.name)
        return True

    def start(self) -> "CameraStream":
        """Bắt đầu worker thread đọc frame ngầm."""
        self._stopped = False
        self._thread = threading.Thread(target=self._update, name=self.name, daemon=True)
        self._thread.start()
        return self

    def _update(self):
        """Vòng lặp ngầm liên tục fetch frame mới nhất."""
        while not self._stopped:
            if self._capture is None or not self._capture.isOpened():
                LOGGER.warning("[%s] Mat ket noi, thu lai sau %.1fs...", self.name, self.reconnect_delay)
                time.sleep(self.reconnect_delay)
                self._init_capture()
                continue

            grabbed, frame = self._capture.read()
            if not grabbed or frame is None:
                LOGGER.warning("[%s] Khong doc duoc frame tu camera, dang thu ket noi lai...", self.name)
                time.sleep(self.reconnect_delay)
                self._init_capture()
                continue

            with self._lock:
                self._grabbed = grabbed
                self._frame = frame
                self._frame_id += 1

            # Nhường CPU một khoảng cực nhỏ để các thread khác không bị đói tài nguyên
            time.sleep(0.005)

    # Thêm tham số last_id vào read():
    def read(self, last_id: int = -1) -> Tuple[bool, Optional[np.ndarray], int]:
        with self._lock:
            if not self._grabbed or self._frame is None or self._frame_id == last_id:
                return False, None, self._frame_id
            return True, self._frame.copy(), self._frame_id

    def is_running(self) -> bool:
        return not self._stopped

    def stop(self):
        """Dừng thread và giải phóng camera."""
        self._stopped = True
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.0)
        if self._capture is not None:
            self._capture.release()
        LOGGER.info("[%s] Da dung luong camera va giai phong tai nguyen.", self.name)

    def __enter__(self):
        return self.start()

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.stop()
