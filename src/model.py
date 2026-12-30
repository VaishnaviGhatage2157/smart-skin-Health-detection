from torchvision import models
from torch import nn

def build_model(num_classes: int, pretrained: bool = True):
    weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
    model = models.efficientnet_b0(weights=weights)
    in_features = model.classifier[1].in_features
    model.classifier[1] = nn.Sequential(
        nn.Dropout(p=0.35),
        nn.Linear(in_features, num_classes)
    )
    return model
