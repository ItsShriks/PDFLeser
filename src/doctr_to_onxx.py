import torch
from doctr.models.detection import db_resnet50
from doctr.models.recognition import crnn_vgg16_bn

# ---------------- Detection ----------------
det_model = db_resnet50(pretrained=True).eval()
dummy_det_input = torch.randn(1, 3, 1024, 1024)
torch.onnx.export(
    det_model,
    dummy_det_input,
    "doctr_det.onnx",
    input_names=["input"],
    output_names=["output"],
    opset_version=14,
    dynamic_axes={"input": {0: "batch"}, "output": {0: "batch"}},
)
print("✅ Detection model exported to doctr_det.onnx")

# ---------------- Recognition ----------------
rec_model = crnn_vgg16_bn(pretrained=True).eval()
dummy_rec_input = torch.randn(1, 3, 32, 128)
torch.onnx.export(
    rec_model,
    dummy_rec_input,
    "doctr_rec.onnx",
    input_names=["input"],
    output_names=["output"],
    opset_version=14,
    dynamic_axes={"input": {0: "batch"}, "output": {0: "batch"}},
)
print("✅ Recognition model exported to doctr_rec.onnx")
