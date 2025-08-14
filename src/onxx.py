import torch
import torch.onnx
import argparse
import sys
from pathlib import Path

def export_to_onnx(model, dummy_input, output_path, opset=17):
    model.eval()
    torch.onnx.export(
        model,
        dummy_input,
        output_path,
        export_params=True,
        opset_version=opset,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["output"],
        dynamic_axes={
            "input": {0: "batch_size"},
            "output": {0: "batch_size"}
        }
    )
    print(f"✅ Model successfully exported to {output_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Convert PyTorch model to ONNX format",
        usage="python %(prog)s --weights model.pth --output model.onnx --input_size 1 3 224 224"
    )
    parser.add_argument("--weights", type=str, required=True, help="Path to model weights (.pth/.pt)")
    parser.add_argument("--output", type=str, required=True, help="Output ONNX file path")
    parser.add_argument("--input_size", type=int, nargs="+", required=True, help="Model input size, e.g., --input_size 1 3 224 224")

    if len(sys.argv) == 1:
        parser.print_help()
        print("\nExample:")
        print("  python convert_to_onnx.py --weights resnet18.pth --output resnet18.onnx --input_size 1 3 224 224")
        sys.exit(1)

    args = parser.parse_args()

    from torchvision import models
    model = models.resnet18()
    model.load_state_dict(torch.load(args.weights, map_location="cpu", weights_only=False))

    dummy_input = torch.randn(*args.input_size)
    export_to_onnx(model, dummy_input, args.output)
