import torch
from doctr.models import ocr_predictor

model = ocr_predictor(pretrained=True)

save_path = "../models/fast_base.pt"  # choose your path
torch.save(model.state_dict(), save_path)

print(f"✅ Model downloaded and saved to {save_path}")


from doctr.models import ocr_predictor

# Download a pretrained recognition model
model = ocr_predictor(pretrained=True)
