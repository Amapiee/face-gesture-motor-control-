"""dang_ky.py - Đăng ký khuôn mặt thành viên.

Đọc ảnh trong face/<ten>/*.jpg, mỗi ảnh: YuNet tìm mặt -> căn chỉnh -> SFace lấy vector 128 số.
Lấy trung bình các vector của mỗi người rồi lưu vào embeddings.npz (main.py và nhan_dien.py đọc file này).
Thêm người mới hoặc thêm ảnh thì chạy lại:  python dang_ky.py
"""
import sys

import cv2
import numpy as np

import face_core as fc

sys.stdout.reconfigure(encoding="utf-8")  # in tiếng Việt ra cửa sổ lệnh Windows

if not fc.FACE_DIR.is_dir():
    raise SystemExit(f"Chua co thu muc {fc.FACE_DIR}. Chup anh bang: python chup_anh.py <ten>")

names, feats = [], []
for person_dir in sorted(p for p in fc.FACE_DIR.iterdir() if p.is_dir()):   # mỗi thư mục = 1 người
    embs = []
    for img_path in sorted(person_dir.iterdir()):
        if img_path.suffix.lower() not in (".jpg", ".jpeg", ".png"):
            continue
        img = cv2.imread(str(img_path))
        if img is None:
            print(f"  [bo] {img_path.name}: khong doc duoc anh")
            continue
        faces = fc.detect_faces(img)                       # tìm mặt bằng YuNet
        if len(faces) == 0:
            print(f"  [bo] {img_path.name}: khong thay khuon mat")
            continue
        face = max(faces, key=lambda f: f[2] * f[3])       # nhiều mặt thì lấy mặt to nhất
        embs.append(fc.face_embedding(img, face))          # căn chỉnh + SFace -> vector 128 số
        print(f"  [ok] {img_path.name}: mat {int(face[2])}x{int(face[3])} px, tin cay {face[14]:.2f}")

    if not embs:
        print(f"{person_dir.name}: khong co anh dung duoc, bo qua")
        continue
    mean = np.mean(embs, axis=0)                           # vector trung bình của người đó
    mean /= np.linalg.norm(mean)                           # chuẩn hóa lại độ dài 1
    names.append(person_dir.name)
    feats.append(mean)
    print(f"{person_dir.name}: dung {len(embs)} anh")

if not names:
    raise SystemExit("Chua dang ky duoc ai.")

np.savez(fc.EMB_PATH, names=np.array(names), feats=np.array(feats, dtype=np.float32))
print(f"Da luu {fc.EMB_PATH.name} voi {len(names)} nguoi: {', '.join(names)}")
