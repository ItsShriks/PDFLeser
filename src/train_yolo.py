from ultralytics import YOLO

# Load a pre-trained YOLOv11 model (nano version for fast training; use yolo11s.pt or yolo11l.pt for better accuracy)
model = YOLO("yolo11n.pt")  # or "yolo11s.pt", "yolo11l.pt", etc.

# Train the model using custom dataset
results = model.train(
    data="/Users/shrikar/Padh_Lo/dataset/dataset/Project.yaml",
    epochs=10,           # Number of epochs (increase for better results)
    imgsz=640,           # Image size to train on
    batch=4,             # Batch size (adjust to available GPU memory)
    name="template_v11"
)

# Validate the model (optional, for evaluation report)
metrics = model.val()
print(metrics)

model.export(format='tf')  # 'tf' for TensorFlow SavedModel (.pb)
