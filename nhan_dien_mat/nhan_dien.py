"""nhan_dien.py - Thử nhận diện khuôn mặt thời gian thực (độc lập với main.py).

Cách dùng:  python nhan_dien.py      (chạy dang_ky.py trước). Bấm Q để thoát.
Khung xanh + tên: thành viên đã đăng ký. Khung đỏ + Unknown: người lạ (cosine < 0.363).
"""
import cv2

import face_core as fc

known_feats, known_names = fc.load_team_members()
print("Da nap:", ", ".join(known_names))

cap = cv2.VideoCapture(fc.get_camera_url(), cv2.CAP_FFMPEG)
if not cap.isOpened():
    raise SystemExit("Khong mo duoc camera. Kiem tra URL va cong 554.")

tick = cv2.TickMeter()                                    # đo tốc độ xử lý
while True:
    ok, frame = cap.read()
    if not ok:
        print("Mat khung hinh tu camera.")
        break

    tick.start()
    _, faces = fc.detect_face_locations_fast(frame)       # YuNet tìm mặt
    for box, _row in faces:
        idx, score = fc.recognize_with_score(frame, box, known_feats)   # SFace + cosine
        name = known_names[idx] if idx is not None else "Unknown"
        color = (0, 200, 0) if idx is not None else (0, 0, 255)
        top, right, bottom, left = box
        cv2.rectangle(frame, (left, top), (right, bottom), color, 2)
        cv2.putText(frame, f"{name} {score:.2f}", (left, max(top - 8, 15)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    tick.stop()

    cv2.putText(frame, f"FPS xu ly: {tick.getFPS():.1f}", (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
    cv2.imshow("Nhan dien khuon mat", frame)
    if cv2.waitKey(1) & 0xFF in (ord("q"), ord("Q")):
        break

cap.release()
cv2.destroyAllWindows()
