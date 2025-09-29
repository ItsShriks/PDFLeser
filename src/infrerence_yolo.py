import argparse
from ultralytics import YOLO

def main():
    parser = argparse.ArgumentParser(description="YOLOv11 Inference Script", formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument(
        '--model', type=str, default='/Users/shrikar/Padh_Lo/output/runs/detect/template_v1/weights/best.pt',
        help="Path to trained YOLO model weights (.pt/.pb)"
    )
    parser.add_argument(
        '--image', type=str, default='dataset/navy-invoice-template-centered-en.jpg',
        help="Path to input image for inference"
    )
    parser.add_argument(
        '--save', action='store_true', default=False,
        help="Flag to save output image with detections"
    )

    args = parser.parse_args()

    model = YOLO(args.model)
    results = model.predict(source=args.image, conf=0.25)

    # Show detection result for the first image (assuming single image input)
    results[0].show()

    # Save output image if flag is set
    if args.save:
        results[0].save()

if __name__ == "__main__":
    main()
