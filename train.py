from pathlib import Path
from ultralytics import YOLO

data = Path("data/data.yaml").resolve()
model = YOLO("yolov8n.pt")
model.train(data=str(data), epochs=30, imgsz=640, batch=16)