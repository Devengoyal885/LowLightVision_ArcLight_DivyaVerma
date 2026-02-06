from ultralytics import YOLO

model = YOLO("yolov8n.pt")  # pretrained

def detect_objects(image):
    results = model(image)
    detections = []

    for r in results:
        for box in r.boxes:
            cls = int(box.cls)
            conf = float(box.conf)
            label = "fish" if cls == 0 else "other"
            detections.append((label, conf))

    return detections
