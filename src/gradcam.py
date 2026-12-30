import torch
import numpy as np
import cv2
from PIL import Image
from torchvision import transforms

def make_gradcam(model, image: Image.Image, device):
    """Grad-CAM for the final EfficientNet feature block; visualization is explanatory, not proof."""
    target_layer = model.features[-1]
    activations, gradients = {}, {}
    def forward_hook(_m, _i, out): activations["value"] = out
    def backward_hook(_m, _gi, go): gradients["value"] = go[0]
    h1 = target_layer.register_forward_hook(forward_hook)
    h2 = target_layer.register_full_backward_hook(backward_hook)
    tfm = transforms.Compose([
        transforms.Resize((224, 224)), transforms.ToTensor(),
        transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
    ])
    x = tfm(image.convert("RGB")).unsqueeze(0).to(device)
    model.zero_grad(set_to_none=True)
    logits = model(x)
    idx = int(logits.argmax(1).item())
    logits[0, idx].backward()
    acts, grads = activations["value"], gradients["value"]
    weights = grads.mean(dim=(2,3), keepdim=True)
    cam = torch.relu((weights * acts).sum(dim=1, keepdim=True))[0,0].detach().cpu().numpy()
    cam = cv2.resize(cam, image.size)
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
    base = np.array(image.convert("RGB"))
    heat = cv2.applyColorMap(np.uint8(255*cam), cv2.COLORMAP_JET)
    heat = cv2.cvtColor(heat, cv2.COLOR_BGR2RGB)
    overlay = np.uint8(0.55*base + 0.45*heat)
    h1.remove(); h2.remove()
    return Image.fromarray(overlay), idx
