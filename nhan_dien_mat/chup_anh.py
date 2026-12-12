"""chup_anh.py - Chụp ảnh khuôn mặt từ camera để đăng ký.

Cách dùng:  python chup_anh.py <ten>      (ví dụ: python chup_anh.py huong)
  - Bấm S: lưu khung hình vào face/<ten>/<ten>_NN.jpg (đánh số tiếp, không ghi đè)
  - Bấm Q: thoát
Nên chụp khoảng 15-25 tấm: nhìn thẳng, nghiêng trái/phải, ngẩng/cúi, đứng gần và xa.
"""
import sys

import cv2

import face_core as fc

sys.stdout.reconfigure(encoding="utf-8")

if len(sys.argv) < 2:
    raise SystemExit("Cach dung: python chup_anh.py <ten>")
name = sys.argv[1]

save_dir = fc.FACE_DIR / name
save_dir.mkdir(parents=True, exist_ok=True)

# Tìm số thứ tự tiếp theo để không ghi đè ảnh cũ
nums = [int(p.stem.rsplit("_", 1)[1]) for p in save_dir.glob(f"{name}_*.jpg")
        if p.stem.rsplit("_", 1)[1].isdigit()]
count = max(nums) + 1 if nums else 1

cap = cv2.VideoCapture(fc.get_camera_url(), cv2.CAP_FFMPEG)   # mở luồng RTSP
if not cap.isOpened():
    raise SystemExit("Khong mo duoc camera. Kiem tra URL va cong 554.")
print("Luu anh vao:", save_dir, "| S: chup, Q: thoat")

while True:
    ok, frame = cap.read()
    if not ok:
        print("Mat khung hinh tu camera.")
        break
    view = frame.copy()                                         # bản để vẽ chữ, ảnh lưu giữ nguyên
    cv2.putText(view, f"{name}: da chup {count - 1} anh | S: chup  Q: thoat",
                (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    cv2.imshow("Chup anh khuon mat", view)
    key = cv2.waitKey(1) & 0xFF
    if key in (ord("s"), ord("S")):
        path = save_dir / f"{name}_{count:02d}.jpg"
        cv2.imwrite(str(path), frame)
        print("Da luu", path)
        count += 1
    elif key in (ord("q"), ord("Q")):
        break

cap.release()
cv2.destroyAllWindows()
