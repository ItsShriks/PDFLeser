import argparse
from ultralytics import YOLO

def main():
    parser = argparse.ArgumentParser(description="Train YOLOv11 model",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)

    # Your original defaults
    parser.add_argument('--data', type=str, default='dataset/Project.yaml', help="Path to dataset YAML file")
    parser.add_argument('--weights', type=str, default='Models/yolo11n.pt', help="Pretrained weights")
    parser.add_argument('--epochs', type=int, default=10, help="Number of training epochs") # Best: 150/150-200
    parser.add_argument('--batch_size', type=int, default=4, help="Batch size") # Best: 32/32-64
    parser.add_argument('--imgsz', type=int, default=640, help="Image size for training") # Best:3520
    parser.add_argument('--project', type=str, default='output/runs/detect', help="Directory to save training runs")

    args = parser.parse_args()

    model = YOLO(args.weights)

    results = model.train(
        data=args.data,
        epochs=args.epochs,
        batch=args.batch_size,
        imgsz=args.imgsz,
        name="template_v11",
        project=args.project,
        #optimizer='SGD',
        #lr0=0.01,
        #weight_decay=0.0005,
        #augment=True,
        #patience=100,
        #cache=True,
        #half=True  # Enable only if system supports maxed out precision
    )

    metrics = model.val()
    print(metrics)

    model.export(format='onnx')  # Export to ONNX

if __name__ == "__main__":
    main()
