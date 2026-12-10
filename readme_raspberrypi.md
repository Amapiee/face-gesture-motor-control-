# README Raspberry Pi -- Cấu hình môi trường và lưu ý phát triển

> Tài liệu ghi lại cấu hình Raspberry Pi hiện tại của dự án Face
> Recognition + Hand Gesture + Motor Control.\
> Mục đích: làm căn cứ lựa chọn thư viện, mô hình AI và cách viết code
> tương thích với phần cứng đang sử dụng.

## 1. Phạm vi và nguyên tắc

-   Thiết bị đích: **Raspberry Pi 4 Model B**.
-   Ưu tiên chạy **hoàn toàn offline** sau khi đã cài đặt thư viện và
    tải các model cần thiết.
-   Giữ nguyên các phần đang hoạt động nếu không bắt buộc phải thay đổi.
-   Không giả định Raspberry Pi 4 có các tập lệnh CPU mà thực tế không
    hỗ trợ.
-   Trước khi thêm thư viện native hoặc model AI, phải kiểm tra khả năng
    tương thích với ARM64, CPU Cortex-A72 và phiên bản Python đang dùng.
-   Phân biệt rõ:
    -   *Đã xác nhận*: thông tin đã được kiểm tra trong quá trình làm
        việc.
    -   *Cần kiểm tra lại*: thông tin có thể thay đổi hoặc chưa được xác
        nhận đầy đủ.

## 2. Phần cứng và hệ điều hành

  -----------------------------------------------------------------------
  Hạng mục                Cấu hình hiện tại       Trạng thái
  ----------------------- ----------------------- -----------------------
  Board                   Raspberry Pi 4 Model B  Đã xác nhận

  CPU                     Broadcom Cortex-A72, 4  Đã xác nhận
                          lõi                     

  Kiến trúc CPU/kernel    `aarch64`               Đã xác nhận

  Kiến trúc user space    `arm64`                 Đã xác nhận

  Độ rộng hệ điều hành    64-bit                  Đã xác nhận
                          (`getconf LONG_BIT` =   
                          `64`)                   

  Hệ điều hành            Raspberry Pi OS 64-bit  Đã xác nhận theo các
                                                  lệnh kiểm tra trước

  Camera                  Camera EZVIZ; cách kết  Một phần đã xác nhận
                          nối/luồng camera cần    
                          kiểm tra theo model     

  Vi điều khiển ngoại vi  STM32 Blue Pill,        Đã xác nhận
                          STM32F103C8T6           

  Kết nối Pi--STM32       Đã thống nhất dùng UART Đã thống nhất, chưa xác
                          TTL 3.3 V               nhận kiểm thử thực tế
  -----------------------------------------------------------------------

### Lệnh kiểm tra nhanh

``` bash
uname -m
getconf LONG_BIT
dpkg --print-architecture
lscpu
grep '^Features' /proc/cpuinfo | head -n 1
```

Kết quả đã ghi nhận trước đây:

``` text
uname -m                    -> aarch64
getconf LONG_BIT            -> 64
dpkg --print-architecture   -> arm64
CPU                         -> Cortex-A72
```

Danh sách CPU features từng hiển thị:

``` text
fp asimd evtstrm crc32 cpuid
```

**Lưu ý đặc biệt về AES:** danh sách features trên không có `aes`. Không
được chọn binary/native library bắt buộc CPU AES. Một binary được biên
dịch với yêu cầu AES có thể gây `Illegal instruction` khi chạy, dù
Python import package thành công.

## 3. Python và môi trường ảo

  Hạng mục              Giá trị
  --------------------- ---------------------------------
  Python                3.13
  Virtual environment   `venv/` trong thư mục dự án
  Thư mục dự án         `~/face-gesture-motor-control-`
  Cách kích hoạt        `source venv/bin/activate`

Kiểm tra môi trường trước khi cài package:

``` bash
cd ~/face-gesture-motor-control-
source venv/bin/activate

which python
python --version
python -m pip --version
python -c "import platform, struct; print(platform.machine()); print(struct.calcsize('P') * 8)"
```

Khi cài package, ưu tiên:

``` bash
python -m pip install <ten-package>
```

Không dùng `sudo pip install` trong virtual environment. Không cài
package vào Python hệ thống nếu dự án đang chạy bằng `venv`.

## 4. Các package đã được kiểm tra

Các phiên bản được ghi nhận trong `venv` ở lần kiểm tra gần nhất:

  ------------------------------------------------------------------------
  Package                                  Phiên bản Kiểm tra import
  --------------------- ---------------------------- ---------------------
  OpenCV                                      4.11.0 Thành công

  dlib                                        20.0.1 Thành công

  face-recognition                             1.3.0 Thành công

  MediaPipe                                    1.3.0 Import thành công,
                                                     nhưng khởi tạo
                                                     HandLandmarker bị
                                                     crash

  NumPy                                       1.26.4 Đã cài

  SoundDevice                                  0.5.6 Thành công sau khi
                                                     cài PortAudio

  PySerial                   Chưa xác nhận phiên bản Cần kiểm tra trước
                                                     khi dùng UART

  onnxruntime                `>=1.16.0` (mục tiêu)   Cần kiểm tra wheel
                                                     ARM64 trong `venv`
  ------------------------------------------------------------------------

Lưu ý: môi trường từng có nhiều distribution OpenCV cùng tồn tại
(`opencv`, `opencv-python`, `opencv-contrib-python`). Không nên tiếp tục
cài chồng thêm các biến thể OpenCV. Trước khi thay đổi OpenCV, cần kiểm
tra:

``` bash
python -m pip list | grep -i opencv
python -c "import cv2; print(cv2.__version__); print(cv2.__file__)"
```

Để xem đầy đủ package đã cài:

``` bash
python -m pip freeze > requirements-current.txt
```

`requirements-current.txt` là bản chụp môi trường tại thời điểm chạy
lệnh; cần cập nhật lại sau khi thay đổi có chủ đích.

## 5. Lỗi tương thích MediaPipe đã xác định

Chạy chương trình:

``` bash
PYTHONFAULTHANDLER=1 python3 -u main.py --camera 0
```

Chương trình đã nạp được thành viên hợp lệ từ `team_member_1.jpg`, sau
đó dừng với:

``` text
This binary was compiled with aes enabled,
but this feature is not available on this processor
Fatal Python error: Illegal instruction
```

Traceback chỉ tới đường khởi tạo:

``` text
mediapipe/tasks/python/core/mediapipe_c_bindings.py
mediapipe/tasks/python/vision/hand_landmarker.py
hand_gesture.py, line 103, in __init__
main.py, line 207, in main
```

### Kết luận thực hành

-   `import mediapipe` thành công **không chứng minh** MediaPipe Tasks
    chạy được.
-   Lỗi xảy ra khi `HandLandmarker` nạp thư viện native, không phải tại
    bước import Python thông thường.
-   Không tiếp tục dùng đường khởi tạo MediaPipe Tasks hiện tại trên cấu
    hình này.
-   **Đã chuyển đổi:** `hand_gesture.py` hiện chạy 2 model ONNX offline
    (`palm_detection_mediapipe_2023feb.onnx` và
    `handpose_estimation_mediapipe_2023feb.onnx`), ưu tiên
    **`onnxruntime`** trên CPU ARM64 và tự động fallback sang `cv2.dnn`
    nếu chưa cài `onnxruntime`.

## 6. Nguyên tắc chọn thư viện và model AI

Trước khi cài một thư viện, kiểm tra tất cả các mục sau:

1.  Có hỗ trợ Linux ARM64/aarch64 không?
2.  Có wheel phù hợp với **CPython 3.13, ARM64** không, hay phải tự biên
    dịch?
3.  Binary có yêu cầu CPU instruction set như AES, AVX hoặc NEON cụ thể
    không?
4.  Có thể chạy offline sau khi cài đặt và tải model không?
5.  Model có giấy phép sử dụng phù hợp với dự án không?
6.  Có thể chạy thử độc lập trên Raspberry Pi 4 trước khi sửa code chính
    không?
7.  RAM, CPU và tốc độ xử lý có đáp ứng yêu cầu thực tế không?

### Đối với ONNX/OpenCV DNN

-   Kiểm tra model ONNX thực sự tương thích với OpenCV DNN 4.11.0.
-   Xác nhận đúng preprocessing: kích thước input, RGB/BGR, chuẩn hóa
    pixel, thứ tự tensor.
-   Xác nhận đúng output tensor và cách giải mã kết quả.
-   Đo tốc độ trên Pi 4; không suy luận hiệu năng chỉ từ kết quả chạy
    trên laptop.
-   Lưu model cục bộ trong dự án, ví dụ `models/`; khi chạy không tải
    model từ Internet.
-   Ghi rõ nguồn tải, phiên bản và checksum của model trong tài liệu dự
    án.

Không được mặc định mọi model ONNX đều chạy được bằng OpenCV DNN. Phải
kiểm thử model cụ thể.

## 7. Cấu trúc dự án và các phần cần bảo toàn

Các file đã được nhắc tới:

``` text
face-gesture-motor-control-/
├── main.py
├── camera_stream.py
├── hand_gesture.py
├── palm_detection_mediapipe_2023feb.onnx
├── handpose_estimation_mediapipe_2023feb.onnx
├── team_member_1.jpg
├── team_member_2.jpg
├── requirements.txt
├── test/
│   └── test_uart.py
├── venv/
└── ...
```

Vai trò các thành phần chính:

-   `main.py`: điều phối 3 luồng bất đồng bộ (`CameraStream`,
    `AsyncAIWorker`, vòng lặp hiển thị/headless), xác thực khuôn mặt và
    quản lý timeout/an toàn.
-   `camera_stream.py`: cung cấp luồng hình ảnh RTSP/Webcam đa luồng,
    chống trễ tích lũy.
-   `hand_gesture.py`: module nhận diện 21 điểm khớp bàn tay bằng ONNX
    (`onnxruntime` ưu tiên, fallback `cv2.dnn`) và ánh xạ sang 4 lệnh
    `E`, `F`, `G`, `H`.
-   `team_member_1.jpg`, `team_member_2.jpg`: ảnh thành viên hợp lệ.

Khi thay module nhận diện bàn tay:

-   Giữ nguyên giao diện class/phương thức của `GestureRecognizer` nếu
    có thể.
-   Không tự ý đổi định dạng ảnh BGR/RGB mà `main.py` truyền vào.
-   Không tự ý đổi kiểu dữ liệu trả về, tên cử chỉ hoặc cách ánh xạ cử
    chỉ.
-   Chỉ sửa `main.py` hoặc `camera_stream.py` nếu có lý do kỹ thuật cụ
    thể.
-   Giữ nguyên logic xác thực thành viên; người chưa được xác thực không
    được phát lệnh điều khiển.
-   Kiểm tra riêng từng module trước khi chạy toàn bộ chương trình.

## 8. Kết nối Raspberry Pi 4 với STM32 Blue Pill qua UART

Đã thống nhất sử dụng UART TTL mức logic 3.3 V, chưa ghi nhận kết quả
kiểm thử phần cứng thành công.

### Cấu hình UART dự kiến

  Thông số            Giá trị
  ------------------- -------------------------
  Raspberry Pi UART   `/dev/serial0`
  Raspberry Pi TX     GPIO14, physical pin 8
  Raspberry Pi RX     GPIO15, physical pin 10
  STM32 USART         USART1
  STM32 TX            PA9
  STM32 RX            PA10
  Baud rate           115200
  Data                8 bits
  Parity              None
  Stop bits           1
  Flow control        None
  Logic level         TTL 3.3 V

### Nối dây chéo

  Raspberry Pi 4          STM32 Blue Pill
  ----------------------- ------------------
  GPIO14 / TXD (pin 8)    PA10 / USART1_RX
  GPIO15 / RXD (pin 10)   PA9 / USART1_TX
  GND (pin 6)             GND

**An toàn điện:**

-   TX phải nối RX và RX phải nối TX.
-   Bắt buộc nối chung GND.
-   GPIO Raspberry Pi chỉ chịu mức logic 3.3 V; không đưa tín hiệu 5 V
    vào GPIO.
-   Không cấp nguồn động cơ từ chân 5 V/3.3 V của Raspberry Pi.
-   Dùng driver động cơ phù hợp; không nối động cơ trực tiếp vào GPIO
    hoặc chân STM32.
-   Kiểm tra mức điện áp TX của board STM32 trước khi nối.
-   Không đấu dây khi hệ thống đang cấp nguồn nếu chưa có quy trình an
    toàn phù hợp.

### Bốn mã lệnh hiện tại

  Class   Mã HEX 16-bit   Hai byte truyền
  ------- --------------- -----------------
  E       `E034`          `E0 34`
  F       `FA59`          `FA 59`
  G       `14DB`          `14 DB`
  H       `2A33`          `2A 33`

Ý nghĩa đã thống nhất:

-   E: động cơ quay thuận.
-   F: động cơ quay ngược.
-   G: động cơ tăng tốc.
-   H: động cơ giảm tốc.

Có thể dùng PySerial trên Raspberry Pi và HAL UART trên STM32. Trước khi
tích hợp vào AI, cần kiểm thử gửi/nhận UART độc lập.

### Khuyến nghị về giao thức

Không nên dùng lâu dài giao thức chỉ gồm hai byte lệnh mà không có cơ
chế đồng bộ. Khi hoàn thiện, thiết kế frame có byte bắt đầu, mã lệnh,
checksum và phản hồi ACK, ví dụ:

``` text
[START] [CMD_H] [CMD_L] [CHECKSUM]
```

Byte bắt đầu/checksum ở ví dụ này chỉ là cấu trúc đề xuất, chưa phải
giao thức đã chốt. Cần thống nhất cùng firmware hai phía trước khi triển
khai.

Phải có trạng thái an toàn: lệnh không hợp lệ, mất kết nối, timeout hoặc
mất quyền điều khiển thì động cơ phải chuyển về trạng thái an toàn đã
thiết kế. Không để một lệnh quay/tăng tốc cũ tiếp tục tác động vô thời
hạn.

## 9. UART trên Raspberry Pi: các bước kiểm tra

Bật UART bằng:

``` bash
sudo raspi-config
```

Trong Interface Options → Serial Port:

-   Login shell over serial: No.
-   Enable serial port hardware: Yes.

Khởi động lại và kiểm tra:

``` bash
ls -l /dev/serial0
```

Cài PySerial trong virtual environment:

``` bash
source venv/bin/activate
python -m pip install pyserial
python -c "import serial; print(serial.__version__)"
```

Cần kiểm tra `/dev/serial0` có tồn tại và UART không bị dịch vụ console
chiếm dụng trước khi chạy ứng dụng.

## 10. Quy trình kiểm thử bắt buộc trước khi tích hợp

Thực hiện theo thứ tự, không gộp tất cả vào một lần:

1.  Kiểm tra OS, CPU, Python và virtual environment.
2.  Import từng thư viện trong một tiến trình riêng.
3.  Kiểm tra camera độc lập.
4.  Kiểm tra nhận diện khuôn mặt độc lập.
5.  Kiểm tra model bàn tay độc lập trên ảnh mẫu.
6.  Kiểm tra model bàn tay trên luồng camera thực tế.
7.  Kiểm tra UART Pi ↔ STM32 bằng dữ liệu thử, chưa nối động cơ.
8.  Kiểm tra STM32 giải mã đúng bốn mã lệnh.
9.  Kiểm tra xác thực thành viên có quyền chặn lệnh hay không.
10. Chỉ sau đó mới kết nối logic cử chỉ với UART và thử driver/động cơ
    trong điều kiện an toàn.

Khi lỗi xảy ra, chạy:

``` bash
PYTHONFAULTHANDLER=1 python -u main.py --camera 0
```

Và ghi lại toàn bộ traceback. Nếu gặp `Illegal instruction`, xác định
đúng native module/hàm đang được gọi; không kết luận chỉ dựa trên việc
`import` package thành công.

## 11. Thông tin cần cập nhật khi cấu hình thay đổi

Cập nhật README này nếu có thay đổi:

-   Raspberry Pi OS, kernel hoặc kiến trúc.
-   Python hoặc virtual environment.
-   Phiên bản OpenCV, dlib, face-recognition, NumPy, PySerial.
-   Mô hình AI, nguồn model và checksum.
-   Camera, cách lấy stream và độ phân giải.
-   UART device, baud rate hoặc chân kết nối.
-   Firmware STM32 và giao thức lệnh.
-   Kết quả đo FPS, CPU, RAM, nhiệt độ (`vcgencmd measure_temp`) và
    trạng thái throttling (`vcgencmd get_throttled`).

## 12. Các thông tin chưa được xác nhận

Không tự suy đoán các mục sau; cần đo/kiểm tra trên thiết bị:

-   Tên chính xác và phiên bản Raspberry Pi OS/kernel hiện tại.
-   Dung lượng RAM chính xác của board.
-   Model camera EZVIZ và URL thực tế (code `main.py` đang cấu hình
    `/ch1/sub`, cần xác nhận đúng IP/tài khoản khi chạy).
-   Độ phân giải/FPS camera thực tế từ luồng RTSP.
-   Phiên bản firmware STM32 và trạng thái USART1.
-   UART đã được bật trong `raspi-config` hay chưa.
-   `PySerial` và `onnxruntime` đã được cài trong đúng `venv` hay chưa.
-   Driver động cơ, loại động cơ, nguồn và chân điều khiển.
-   Kết quả kiểm thử UART vật lý.

------------------------------------------------------------------------

**Nguyên tắc cuối cùng:** README này là bản ghi cấu hình và các quyết
định đã có. Những mục ghi "dự kiến", "chưa xác nhận" hoặc "cần kiểm tra"
không được xem là phần cứng/phần mềm đã triển khai thành công.
