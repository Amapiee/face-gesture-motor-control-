# Điều khiển động cơ bằng cử chỉ + nhận dạng khuôn mặt

**IP Camera + Raspberry Pi + Blue Pill (STM32F103)**

Bài tập lớn kết hợp môn **AI** (xử lý ảnh, nhận dạng) và môn **Vi xử lý** (SPI, điều khiển động cơ).

---

## 1. Mô tả bài toán

1. Thành viên nhóm đứng trước camera. Hệ thống **nhận dạng khuôn mặt**:
   - Đúng thành viên → cấp quyền điều khiển.
   - Người lạ → cảnh báo, **không** cho điều khiển động cơ.
2. Sau khi xác thực, người dùng làm các **ký hiệu bằng tay** trên không. Raspberry Pi phân tích chuỗi hình ảnh để nhận ra cử chỉ.
3. Nếu cử chỉ khớp với bảng ký hiệu do thầy cho, Raspberry Pi gửi **chuỗi byte tương ứng** sang **Blue Pill qua SPI**. Blue Pill nhận lệnh và điều khiển động cơ.

### Phân công theo môn

| Phần | Môn | Nội dung |
|---   |---  |---       |
| Nhận dạng khuôn mặt, chống giả mạo, nhận dạng cử chỉ, xử lý nhiều người | **AI** | Chạy trên Raspberry Pi (Python) |
| Truyền SPI, firmware Blue Pill, driver động cơ, cơ chế an toàn | **VXL** | Raspberry Pi (master) → Blue Pill (slave) |

### Thang điểm và mức độ hoàn thành

| Mức | Yêu cầu | Điểm | Trạng thái |
|---|---|---|---|
| 1 | Đủ pipeline: mặt → cử chỉ → đẩy đúng chuỗi byte ra đúng chân SPI | 8 | Đang làm |
| 2 | Xử lý face anti-spoofing | 9 | Chưa làm |
| 3 | Xử lý nhiều người trong khung hình cùng làm cử chỉ | 10 | Chưa làm |

---

## 2. Kiến trúc hệ thống

```
IP camera ──Ethernet (RTSP)──► Raspberry Pi ──SPI (Pi = master)──► Blue Pill (slave) ──► Driver ──► Động cơ
(qua switch/router)            │ nhận diện mặt                       │ nhận frame, kiểm tra              ▲
                               │ anti-spoofing                       │ timeout an toàn                   │
                               │ nhận dạng cử chỉ, đa người          │                          Nguồn động cơ RIÊNG
                               └──────────────── GND chung ──────────┘
```

### Máy trạng thái (cần cài đặt đúng như sơ đồ này)

```
        ┌───────────────────────── hết timeout / mất mặt / sai mặt ─────────────────────────┐
        ▼                                                                                   │
   [KHÓA] ──thấy mặt──► [XÁC THỰC MẶT] ──đúng thành viên──► [ĐÃ CẤP QUYỀN] ──► [NHẬN CỬ CHỈ] ──► [GỬI SPI]
                              │                                  (có timeout)                     │
                              └── sai người ──► cảnh báo, ở lại [KHÓA]                            └──► quay lại [NHẬN CỬ CHỈ]
```

---

## 3. Phần cứng

### Danh sách linh kiện

| Linh kiện | Ghi chú |
|---|---|
| Raspberry Pi 4 (RAM 4 GB trở lên) hoặc Pi 5 | Nên dùng bản 64-bit của Raspberry Pi OS; Pi 3 hoặc RAM thấp sẽ rất chậm |
| IP camera (RTSP) | Nối bằng dây mạng, đặt IP tĩnh |
| Blue Pill (STM32F103C8T6) + ST-Link V2 | ST-Link dùng để nạp và debug firmware |
| Driver động cơ | DC: TB6612FNG hoặc DRV8833 (tốt hơn L298N). Bước: A4988 hoặc DRV8825 |
| Động cơ + nguồn riêng | **Tách nguồn khỏi Pi và Blue Pill**, chỉ chung GND |
| Logic analyzer 24 MHz (khuyến nghị) | Chụp waveform SPI để đưa vào báo cáo (yêu cầu mức 8 điểm) |
| Tụ 470 đến 1000 µF | Đặt gần driver để chống sụt áp và nhiễu |

### Sơ đồ nối SPI (Raspberry Pi SPI0 ↔ Blue Pill SPI1)

| Tín hiệu | Raspberry Pi | Blue Pill |
|---|---|---|
| MOSI | GPIO10 (chân 19) | PA7 |
| MISO | GPIO9 (chân 21) | PA6 |
| SCLK | GPIO11 (chân 23) | PA5 |
| CS (CE0) | GPIO8 (chân 24) | PA4 (NSS) |
| GND | Chân 25 (hoặc bất kỳ chân GND) | GND |

Lưu ý:
- Cả hai bên đều dùng logic **3.3 V**, nối thẳng được. Không cấp 5 V vào chân tín hiệu.
- Raspberry Pi là **master**, Blue Pill là **slave**, **SPI mode 0**. Bắt đầu với tốc độ thấp (500 kHz đến 1 MHz), ổn định rồi mới tăng.
- Slave không tự gửi dữ liệu được. Nếu cần Blue Pill phản hồi (ACK), master phải gửi thêm byte giả để đọc lại.

### An toàn động cơ (bắt buộc làm trên Blue Pill)

- **Timeout:** quá một khoảng thời gian không nhận lệnh hợp lệ thì tự dừng động cơ.
- **Watchdog (IWDG)** để firmware tự khởi động lại nếu bị treo.
- **Nút dừng khẩn cấp** cắt nguồn động cơ.
- Lệnh sai (byte lạ, sai độ dài) thì bỏ qua, không điều khiển.

---

## 4. Cấu trúc thư mục

```
.
├── main.py                                   # Kiến trúc 3 luồng bất đồng bộ: CameraStream + AsyncAIWorker + Main Loop
├── hand_gesture.py                           # Nhận dạng cử chỉ tay offline bằng OpenCV DNN + ONNX (21 landmarks)
├── camera_stream.py                          # Threaded Video Stream chuyên dụng chống delay tích lũy cho RTSP/Pi 4B
├── palm_detection_mediapipe_2023feb.onnx     # Model ONNX phát hiện bàn tay (192x192)
├── handpose_estimation_mediapipe_2023feb.onnx# Model ONNX ước lượng 21 điểm khớp bàn tay (224x224)
├── hand_landmarker.task                      # Model MediaPipe Tasks cũ (không dùng trên Pi 4B do lỗi thiếu tập lệnh AES)
├── team_member_1.jpg / team_member_2.jpg     # Ảnh chân dung thành viên (KHÔNG đưa lên GitHub công khai)
├── requirements.txt                          # Danh sách thư viện Python của dự án
├── readme_raspberrypi.md                     # Ghi chú chi tiết về phần cứng, ARM64, lỗi AES & UART trên Pi 4B
└── test/
    └── test_uart.py                          # Script kiểm thử giao tiếp UART
```

Nếu đưa mã nguồn lên GitHub, hãy thêm ảnh khuôn mặt vào `.gitignore` vì đây là dữ liệu cá nhân.

---

## 5. Cài đặt

### 5.1 Chạy thử nghiệm

```bash
python -m venv venv
# Windows: venv\Scripts\activate      Linux/macOS: source venv/bin/activate
pip install -r requirements.txt

# Chạy với luồng RTSP mặc định (cấu hình trong main.py)
python main.py

# Chạy với webcam máy tính (có giao diện GUI)
python main.py --camera 0

# Chạy với IP camera (luồng RTSP tùy chọn)
python main.py --camera "rtsp://user:password@192.168.1.64:554/stream2"

# Chạy chế độ không màn hình (Headless qua SSH trên Pi)
python main.py --camera 0 --headless
```

### 5.2 Trên Raspberry Pi

> Xem chi tiết kiểm tra phần cứng ARM64, xử lý lỗi `Illegal instruction (AES)` của MediaPipe và cấu hình UART tại [readme_raspberrypi.md](readme_raspberrypi.md).

**Chuẩn bị hệ điều hành**

1. Cài **Raspberry Pi OS 64-bit (ARM64)**.
2. Bật giao tiếp phần cứng (`SPI` hoặc `UART` tùy phương án kết nối STM32) bằng `sudo raspi-config` → *Interface Options*, rồi khởi động lại.

**Cài thư viện**

```bash
sudo apt update
sudo apt install -y build-essential cmake libopenblas-dev liblapack-dev python3-venv

python3 -m venv venv
source venv/bin/activate
pip install --upgrade pip
pip install numpy opencv-python pillow pyserial spidev
pip install dlib face_recognition   # biên dịch dlib từ mã nguồn, mất nhiều thời gian
```

> **Lưu ý:** `hand_gesture.py` hiện tại đã chuyển sang chạy **OpenCV DNN + ONNX** (`palm_detection_mediapipe_2023feb.onnx` và `handpose_estimation_mediapipe_2023feb.onnx`), **không còn phụ thuộc MediaPipe Tasks** khi chạy trên Raspberry Pi 4B (do CPU Cortex-A72 thiếu tập lệnh `AES`).

Lưu ý:
- **Cài `dlib` mất nhiều thời gian** (có thể hàng chục phút) và có thể hết RAM nếu Pi ít bộ nhớ. Nếu bị lỗi, tăng swap tạm thời.
- Raspberry Pi OS mới có thể chặn `pip` cài toàn cục (lỗi *externally-managed-environment*), nên luôn dùng virtual environment như trên.
- Nếu `pip install opencv-python` có vấn đề, thử `sudo apt install python3-opencv` và tạo venv với `--system-site-packages`.

---

## 6. Dùng IP camera thay cho webcam

Code hiện tại dùng `cv2.VideoCapture(0)` (webcam). Với IP camera, đổi sang địa chỉ RTSP:

```python
import os
os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp"   # ổn định hơn UDP
cap = cv2.VideoCapture("rtsp://user:password@192.168.1.64:554/stream2")   # dùng sub-stream
```

Khuyến nghị:
- Dùng **sub-stream** (độ phân giải thấp, 15 đến 25 fps) để Raspberry Pi đỡ nặng.
- Đọc frame trong **một thread riêng**, luôn giữ frame mới nhất. Nếu không, xử lý chậm sẽ làm hàng đợi frame đầy và hình bị trễ dần.
- Raspberry Pi không có GPU tăng tốc cho `dlib` và MediaPipe bản Python, nên cần **đo FPS thực tế**. Có thể chạy nhận diện mặt cách vài frame một lần thay vì mọi frame.

---

## 7. Gửi chuỗi byte qua SPI (Raspberry Pi → Blue Pill)

Dùng thư viện `spidev`:

```python
import spidev

spi = spidev.SpiDev()
spi.open(0, 0)               # bus 0, CE0
spi.max_speed_hz = 500_000
spi.mode = 0b00              # SPI mode 0

def send_command(payload):
    spi.xfer2(list(payload))
```

**Kiểm tra SPI trước khi ghép với AI** (nên làm trước tiên):

```python
# Nối tắt MOSI (chân 19) với MISO (chân 21), chưa cần Blue Pill
print(spi.xfer2([0x01, 0xAA]))   # kỳ vọng nhận lại [1, 170]
```

Sau đó mới nối Blue Pill (cho Blue Pill nhận và bật LED hoặc gửi lại byte), cuối cùng mới gắn driver và động cơ. Dùng logic analyzer để chụp waveform đưa vào báo cáo.

### Bảng cử chỉ → chuỗi byte (trong `hand_gesture.py`, gửi qua UART)

| Cử chỉ (số ngón duỗi) | Lệnh | Ý nghĩa | Chuỗi byte (HEX) |
|---|---|---|---|
| 1 ngón (Trỏ) | `E` | Động cơ quay thuận | `E0 34` |
| 2 ngón (Trỏ + Giữa) | `F` | Động cơ quay ngược | `FA 59` |
| 3 ngón (Trỏ + Giữa + Áp út) | `G` | Động cơ tăng tốc | `14 DB` |
| 4 ngón (Trỏ → Út) | `H` | Động cơ giảm tốc | `2A 33` |

---

## 8. Hiện trạng code và các vấn đề hiệu năng trên Raspberry Pi 4B

Hệ thống đã được tái cấu trúc theo **kiến trúc 3 luồng bất đồng bộ** (`CameraStream` → `AsyncAIWorker` → `Main Loop`):

| # | Hạng mục | Trạng thái & Ghi chú hiện tại |
|---|---|---|
| 1 | Xác thực khuôn mặt | **ĐÃ TỐI ƯU**: Dùng OpenCV Haar Cascade để tìm vị trí mặt nhanh (fallback `dlib` HOG), crop đúng vùng mặt trước khi convert RGB trích xuất 128D. Khi `LOCKED` quét mỗi `0.30s`; khi `AUTHORIZED` quét vị trí mỗi `0.35s` và tái xác thực 128D mỗi `3.0s`. |
| 2 | Đọc RTSP bất đồng bộ | **ĐÃ CÓ**: `camera_stream.py` chạy thread ngầm, luôn trả về khung hình mới nhất và tự động reconnect. |
| 3 | Nhận dạng cử chỉ tay offline | **ĐÃ TỐI ƯU**: `hand_gesture.py` ưu tiên `onnxruntime` (fallback `cv2.dnn`) + 2 model `.onnx` (tránh lỗi `AES` của MediaPipe Tasks), ánh xạ sang 4 lệnh `E`, `F`, `G`, `H`. |
| 4 | Hỗ trợ chạy không màn hình | **ĐÃ CÓ**: Cờ `--headless` và tự động tắt GUI khi không có `$DISPLAY`. |
| 5 | Giao tiếp phần cứng STM32 | **CHƯA TÍCH HỢP**: `dispatch_command()` và `request_stop()` trong `main.py` đang ở trạng thái placeholder (`TODO`) cho UART. |
| 6 | Điều tiết CPU & nhiệt độ Pi 4B | **ĐÃ TỐI ƯU**: Giới hạn `AI_TARGET_FPS = 12`, `TARGET_FPS = 20`, `cv2.setNumThreads(2)` và bỏ copy frame thừa để tránh bão hòa CPU gây *thermal throttling*. |

---

## 9. Lộ trình các bước tiếp theo

1. **Sửa các lỗi ở mục 8** và cài máy trạng thái ở mục 2 (làm trên máy tính trước).
2. **Làm phần cứng độc lập với AI:** loopback SPI → Pi ↔ Blue Pill → driver → động cơ. Nhóm VXL làm song song, không cần chờ phần AI.
3. **Chuyển lên Raspberry Pi:** cài đặt theo mục 5.2, đổi sang RTSP theo mục 6, đo FPS thực tế.
4. **Tích hợp đầy đủ (mức 8 điểm):** mặt → cử chỉ → đúng chuỗi byte → SPI → động cơ. Quay video demo.
5. **Chống giả mạo (mức 9 điểm):**
   - Kết hợp model chống giả mạo thụ động (ví dụ MiniFASNet từ dự án Silent-Face-Anti-Spoofing) với **thử thách ngẫu nhiên** (chớp mắt, quay đầu trái/phải) dựa trên landmark khuôn mặt.
   - Kiểm thử bằng ảnh in, ảnh và video trên màn hình điện thoại; ghi lại tỉ lệ bị lừa.
   - Camera IP thông thường không có độ sâu, nên cần kết hợp nhiều lớp phòng vệ.
6. **Nhiều người (mức 10 điểm):**
   - Dùng tracker để gán ID cho từng người, **khóa ID của người đã xác thực**.
   - Gán tay với đúng người (ví dụ bằng pose estimation hoặc vị trí tay so với khuôn mặt và thân người). Chỉ nhận cử chỉ từ người đã được cấp quyền.
   - Quy định trước các tình huống: hai thành viên hợp lệ cùng làm cử chỉ, người đã xác thực rời khung hình, hai người đi chéo nhau làm ID bị tráo (xác thực lại mặt định kỳ).
7. **Đánh giá và báo cáo:** đo FAR/FRR của nhận diện mặt, ma trận nhầm lẫn của cử chỉ, tỉ lệ vượt qua các kiểu tấn công giả mạo, độ trễ từ cử chỉ đến lúc động cơ chạy, FPS trên Raspberry Pi, ảnh waveform SPI.

---

## 10. Gỡ lỗi thường gặp

| Triệu chứng | Nguyên nhân có thể | Cách xử lý |
|---|---|---|
| Không có `/dev/spidev0.0` | Chưa bật SPI | `raspi-config` → bật SPI → khởi động lại |
| `PermissionError` khi mở SPI | Tài khoản không thuộc nhóm `spi` | `sudo usermod -aG spi $USER`, đăng nhập lại |
| Loopback không nhận lại đúng byte | Dây MOSI–MISO lỏng, sai chân | Kiểm tra lại chân 19 và 21 |
| Blue Pill nhận sai byte | Tốc độ SPI quá cao, sai mode, thiếu GND chung | Giảm tốc độ, đặt mode 0, nối GND |
| Hình RTSP bị trễ dần | Xử lý chậm hơn tốc độ camera, hàng đợi đầy | Đọc frame ở thread riêng, giảm độ phân giải |
| `dlib` báo hết bộ nhớ khi cài | RAM thấp | Tăng swap tạm thời, đóng ứng dụng khác |
| Động cơ chạy làm Pi hoặc Blue Pill khởi động lại | Dùng chung nguồn, sụt áp | Tách nguồn động cơ, thêm tụ lọc |
