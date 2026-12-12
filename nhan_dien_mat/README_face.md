# Nhận diện khuôn mặt: YuNet + SFace

Thư mục này thay phần nhận diện mặt cũ (Haar Cascade + face_recognition/dlib) bằng 2 mô hình ONNX
của OpenCV. Chỉ cần `opencv-python` và `numpy`, không phải biên dịch dlib nên cài trên Raspberry Pi nhanh.

## Nguyên lý

1. **YuNet** tìm khung mặt và 5 điểm mốc (2 mắt, mũi, 2 khóe miệng).
2. Dựa vào 5 điểm mốc, xoay và cắt mặt về ảnh chuẩn 112x112 (căn chỉnh), rồi **SFace** biến mặt thành vector 128 số.
3. So vector với dữ liệu đã đăng ký bằng **độ tương đồng cosine**: `>= 0.363` là thành viên, thấp hơn là người lạ (`Unknown`).

Mỗi người chụp khoảng 15-25 ảnh (thẳng, nghiêng, ngẩng/cúi, gần/xa). `dang_ky.py` lấy trung bình vector các ảnh
để ra 1 vector đại diện cho người đó.

## File

| File | Việc |
|---|---|
| `face_core.py` | Phần lõi: `load_team_members()`, `detect_face_locations_fast()`, `recognize_single_face()` (cùng tên và cách gọi với `main.py`) |
| `download_models.py` | Tải 2 model từ opencv_zoo vào `models/` |
| `chup_anh.py` | Chụp ảnh mẫu từ camera: `python chup_anh.py <ten>`, bấm S chụp, Q thoát |
| `dang_ky.py` | Đọc `face/<ten>/*.jpg`, tạo `embeddings.npz` |
| `nhan_dien.py` | Thử nhận diện realtime, khung xanh có tên hoặc khung đỏ `Unknown` |

## Chạy

```bash
cd nhan_dien_mat
python download_models.py
echo rtsp://admin:<ma_xac_minh>@<ip_cam>:554/ch1/sub > camera_url.txt   # hoặc đặt biến môi trường CAMERA_URL
python chup_anh.py huong
python dang_ky.py
python nhan_dien.py
```

Ảnh mặt (`face/`), `embeddings.npz`, file `.onnx` và `camera_url.txt` đã được `.gitignore` trong thư mục này.

## Ghép vào main.py

`face_core.py` giữ nguyên tên hàm và kiểu trả về như bản cũ trong `main.py`, nên chỉ cần thay phần import:

```python
from nhan_dien_mat.face_core import detect_face_locations_fast, load_team_members, recognize_single_face
```

rồi xóa các hàm cũ cùng tên và dòng `import face_recognition` trong `main.py`. `known_encodings` giờ là ma trận vector SFace,
`recognize_single_face()` vẫn trả về chỉ số thành viên hoặc `None`.
