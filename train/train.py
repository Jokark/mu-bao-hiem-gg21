"""Huấn luyện mô hình phát hiện đầu có mũ / không mũ từ dữ liệu camera trực tiếp.

    python train/train.py            # cần đã chạy pseudo_label.py (và sửa nhãn nếu có)
Kết quả: models/head-helmet.pt
"""
import os, shutil, sys
from ultralytics import YOLO

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

if __name__ == "__main__":
    epochs = int(sys.argv[1]) if len(sys.argv) > 1 else 60
    m = YOLO(os.path.join(ROOT, "models", "yolov8s.pt"))  # YOLOv8s đã huấn luyện sẵn trên COCO (Ultralytics)
    m.train(data=os.path.join(HERE, "data.yaml"), epochs=epochs, imgsz=960, batch=4, device=0, workers=2,
            project=os.path.join(HERE, "runs"), name="head", exist_ok=True, patience=20, seed=0, plots=True,
            close_mosaic=10, verbose=False)
    best = os.path.join(HERE, "runs", "head", "weights", "best.pt")
    shutil.copy(best, os.path.join(ROOT, "models", "head-helmet.pt"))
    print("đã lưu models/head-helmet.pt")
