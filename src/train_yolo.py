import argparse
from ultralytics import YOLO

def main():
    parser = argparse.ArgumentParser(description="Train YOLOv11 model",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)

    parser.add_argument('--data', type=str,default='../dataset/dataset/Project.yaml', help="Path to dataset YAML file")
    parser.add_argument('--weights', type=str, default='yolo11n.pt', help="Pretrained weights")
    parser.add_argument('--epochs', type=int, default=10, help="Number of training epochs")
    parser.add_argument('--batch_size', type=int, default=4, help="Batch size")
    parser.add_argument('--imgsz', type=int, default=640, help="Image size for training")
    parser.add_argument('--project', type=str, default='../output/runs/detect', help="Directory to save training runs")

    args = parser.parse_args()

    model = YOLO(args.weights)

    results = model.train(
        data=args.data,
        epochs=args.epochs,
        batch=args.batch_size,
        imgsz=args.imgsz,
        name="template_v11",
        project=args.project
    )

    metrics = model.val()
    print(metrics)

    model.export(format='onnx')  # Export to TensorFlow SavedModel (.pb)

if __name__ == "__main__":
    main()
