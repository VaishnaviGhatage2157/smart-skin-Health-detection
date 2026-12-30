from pathlib import Path
import torch
from PIL import Image
from torchvision import transforms
from .model import build_model

PREPROCESS = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

def load_checkpoint(path="models/best_model.pth"):
    if not Path(path).exists():
        raise FileNotFoundError(f"Model checkpoint not found: {path}. Train the model first.")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(path, map_location=device)
    classes = ckpt["classes"]
    model = build_model(len(classes), pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    model.to(device).eval()
    return model, classes, device

@torch.inference_mode()
def predict(image: Image.Image, checkpoint="models/best_model.pth"):
    model, classes, device = load_checkpoint(checkpoint)
    x = PREPROCESS(image.convert("RGB")).unsqueeze(0).to(device)
    probs = torch.softmax(model(x), dim=1)[0].cpu().tolist()
    ranked = sorted(zip(classes, probs), key=lambda z: z[1], reverse=True)
    return [{"class": c, "probability": float(p)} for c, p in ranked]
