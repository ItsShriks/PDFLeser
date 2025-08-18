#!/usr/bin/env python3
"""
export_easyocr_to_onnx.py

Export EasyOCR models (detector and/or recognizer) to ONNX.

Requirements:
  pip install easyocr torch onnx

Examples:
  # Export English recognizer to recognizer.onnx
  python export_easyocr_to_onnx.py --langs en --part rec --out recognizer.onnx

  # Export detector to detector.onnx
  python export_easyocr_to_onnx.py --part det --out detector.onnx

  # Export both (will create detector.onnx and recognizer.onnx)
  python export_easyocr_to_onnx.py --langs en --part both
"""

import argparse
import os
import sys
from pathlib import Path

import torch

def _ensure_cpu_float(model: torch.nn.Module) -> torch.nn.Module:
    model.eval()
    return model.to(torch.device("cpu")).float()

def export_recognizer(reader, output_path: Path, opset: int, verify: bool):
    """
    EasyOCR recognizer expects grayscale input of shape [N, 1, 32, W] with variable width.
    We'll export with dynamic axes for batch and width.
    """
    model = _ensure_cpu_float(reader.recognizer)

    # Dummy input (H=32 is fixed; width can vary). Use a reasonable width for tracing.
    dummy = torch.randn(1, 1, 32, 160, dtype=torch.float32)

    input_names = ["input"]
    output_names = ["logits"]  # sequence logits: [N, T, C] (T = time steps / sequence length)

    dynamic_axes = {
        "input": {0: "batch", 3: "width"},
        "logits": {0: "batch", 1: "time"},  # time dimension varies with width
    }

    output_path = Path(output_path)
    if output_path.suffix.lower() != ".onnx":
        output_path = output_path.with_name(output_path.stem + "_recognizer.onnx")

    with torch.no_grad():
        torch.onnx.export(
            model,
            dummy,
            f=str(output_path),
            input_names=input_names,
            output_names=output_names,
            dynamic_axes=dynamic_axes,
            opset_version=opset,
            do_constant_folding=True,
        )

    if verify:
        try:
            import onnx
            onnx_model = onnx.load(str(output_path))
            onnx.checker.check_model(onnx_model)
            print(f"[OK] Recognizer exported and verified: {output_path}")
        except Exception as e:
            print(f"[WARN] Recognizer exported but verification failed: {e}")
    else:
        print(f"[OK] Recognizer exported: {output_path}")

def export_detector(reader, output_path: Path, opset: int, verify: bool):
    """
    EasyOCR detector (CRAFT) expects RGB input [N, 3, H, W].
    We'll export with dynamic H and W so you can pass different image sizes.
    """
    model = _ensure_cpu_float(reader.detector)

    # Use a square dummy for tracing; H and W will be dynamic in the ONNX graph.
    dummy = torch.randn(1, 3, 640, 640, dtype=torch.float32)

    input_names = ["input"]
    output_names = ["score_maps"]  # typically shape [N, 2, H, W] (region + affinity)

    dynamic_axes = {
        "input": {0: "batch", 2: "height", 3: "width"},
        "score_maps": {0: "batch", 2: "height", 3: "width"},
    }

    output_path = Path(output_path)
    if output_path.suffix.lower() != ".onnx":
        output_path = output_path.with_name(output_path.stem + "_detector.onnx")

    with torch.no_grad():
        torch.onnx.export(
            model,
            dummy,
            f=str(output_path),
            input_names=input_names,
            output_names=output_names,
            dynamic_axes=dynamic_axes,
            opset_version=opset,
            do_constant_folding=True,
        )

    if verify:
        try:
            import onnx
            onnx_model = onnx.load(str(output_path))
            onnx.checker.check_model(onnx_model)
            print(f"[OK] Detector exported and verified: {output_path}")
        except Exception as e:
            print(f"[WARN] Detector exported but verification failed: {e}")
    else:
        print(f"[OK] Detector exported: {output_path}")

def main():
    parser = argparse.ArgumentParser(description="Export EasyOCR models to ONNX.")
    parser.add_argument(
        "--langs",
        nargs="+",
        default=["en"],
        help="Language list for the recognizer (e.g., en, de, en en_g2, etc.). Only needed if exporting recognizer.",
    )
    parser.add_argument(
        "--part",
        choices=["rec", "det", "both"],
        default="rec",
        help="Which model to export: recognizer (rec), detector (det), or both.",
    )
    parser.add_argument(
        "--out",
        default="easyocr.onnx",
        help="Output ONNX path or base name. If --part=both, will create *_detector.onnx and *_recognizer.onnx.",
    )
    parser.add_argument(
        "--opset",
        type=int,
        default=17,
        help="ONNX opset version (recommended: 16–19).",
    )
    parser.add_argument(
        "--model-dir",
        default=None,
        help="Optional EasyOCR model storage directory. Defaults to EasyOCR's cache (~/.EasyOCR).",
    )
    parser.add_argument(
        "--no-verify",
        action="store_true",
        help="Skip ONNX checker verification.",
    )
    args = parser.parse_args()

    try:
        import easyocr
    except ImportError:
        print("ERROR: easyocr is not installed. Run: pip install easyocr", file=sys.stderr)
        sys.exit(1)

    # Build the Reader only once. For detector-only export, langs don't matter.
    # gpu=False to ensure exportable CPU weights.
    reader = easyocr.Reader(
        args.langs if args.part in ("rec", "both") else ["en"],
        gpu=False,
        model_storage_directory=args.model_dir
    )

    out_path = Path(args.out)
    verify = not args.no_verify

    if args.part in ("det", "both"):
        det_out = out_path if args.part == "det" else out_path.with_suffix(".onnx")
        export_detector(reader, det_out, opset=args.opset, verify=verify)

    if args.part in ("rec", "both"):
        rec_out = out_path if args.part == "rec" else out_path.with_suffix(".onnx")
        export_recognizer(reader, rec_out, opset=args.opset, verify=verify)

    print("[DONE]")

if __name__ == "__main__":
    main()
