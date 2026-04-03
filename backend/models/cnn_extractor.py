"""
CNN feature extractor (ResNet18) for visual emotion recognition.
"""
import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as T
import numpy as np


def get_cnn(pretrained=True):
    resnet = models.resnet18(weights="IMAGENET1K_V1" if pretrained else None)
    return nn.Sequential(*list(resnet.children())[:-1])


# Standard ImageNet normalization for ResNet
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

transform = T.Compose([
    T.ToPILImage(),
    T.Resize((224, 224)),
    T.ToTensor(),
    T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
])


def extract_features(cnn, frame_bgr, device="cpu"):
    """Extract 512-dim features from a BGR face image (H, W, 3)."""
    img = transform(frame_bgr)
    x = img.unsqueeze(0).to(device)
    cnn.eval()
    with torch.no_grad():
        out = cnn(x)
    return out.flatten().cpu().numpy()
